"""Multi-stage Gemma 4 E4B document extraction and FalkorDB ingestion pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from comprehender.checkpoints import CheckpointStore
from comprehender.chunker import chunk_text
from comprehender.config import Settings
from comprehender.graph import FalkorGraphStore
from comprehender.llm import StructuredLLM
from comprehender.models import (
    CastExtractionResult,
    ChunkExtraction,
    ClassificationResult,
    ExtractedCharacter,
    ExtractedLocation,
    ExtractedOrganization,
    LoadedDocument,
    RelationshipExtractionResult,
    TextChunk,
    WorldExtractionResult,
    normalize_name,
)
from comprehender.resolver import EntityResolver


def build_language_instruction(output_language: str) -> str:
    """Return a concise prompt directive controlling the language of extracted fields."""
    lang = (output_language or "auto").strip().lower()
    if lang in {"ja", "jp", "japanese", "日本語"}:
        return (
            "- LANGUAGE: Write all names, aliases, summaries, traits, goals, behavioral tendencies, "
            "descriptions, locations, events, world elements, society types, archetypes, and rationales "
            "in natural Japanese (日本語). Keep schema enum values (`Character`/`Organization`, sentiment, status) "
            "and `relationship_type` in ASCII UPPER_SNAKE_CASE English."
        )
    if lang in {"en", "eng", "english"}:
        return (
            "- LANGUAGE: Write all summaries, traits, goals, behavioral tendencies, descriptions, "
            "society types, archetypes, and rationales in English (preserve original non-English names in `aliases` when helpful)."
        )
    if lang == "auto":
        return (
            "- LANGUAGE: Match the primary language of the source passage for names, summaries, traits, "
            "goals, descriptions, locations, events, world elements, society types, and archetypes "
            "(for example, use Japanese for Japanese passages and English for English passages). "
            "Always keep schema enum values and `relationship_type` in ASCII UPPER_SNAKE_CASE English."
        )
    return (
        f"- LANGUAGE: Write all free-text fields in {output_language.strip()}. "
        "Keep schema enum values and `relationship_type` in ASCII UPPER_SNAKE_CASE English."
    )


@dataclass
class IngestionReport:
    """Summary metrics and optional dry-run payloads from ingesting one document."""

    source_id: str
    title: str
    total_chunks: int
    world_id: str | None = None
    world_name: str | None = None
    processed_chunks: int = 0
    skipped_chunks: int = 0
    characters_touched: set[str] = field(default_factory=set)
    organizations_touched: set[str] = field(default_factory=set)
    locations_touched: set[str] = field(default_factory=set)
    events_touched: set[str] = field(default_factory=set)
    world_elements_touched: set[str] = field(default_factory=set)
    relationships_upserted: int = 0
    classifications_upserted: int = 0
    dry_run_extractions: list[ChunkExtraction] = field(default_factory=list)


class ExtractionPipeline:
    """Four-stage extraction orchestrator designed for Gemma 4 E4B reliability."""

    def __init__(
        self,
        llm: StructuredLLM,
        settings: Settings,
        graph: FalkorGraphStore | None = None,
        checkpoints: CheckpointStore | None = None,
    ) -> None:
        self.llm = llm
        self.settings = settings
        self.graph = graph
        self.checkpoints = checkpoints

    # -----------------------------------------------------------------------
    # Focused 4-stage prompts tuned for Gemma 4 E4B
    # -----------------------------------------------------------------------

    def extract_cast(
        self,
        chunk_text_body: str,
        cast_context: str,
        *,
        extra_note: str | None = None,
    ) -> CastExtractionResult:
        """Stage A: Extract Characters and Organizations from a single chunk."""
        lang_rule = build_language_instruction(self.settings.output_language)
        extra_block = f"\n- {extra_note.strip()}" if extra_note and extra_note.strip() else ""
        system_prompt = (
            "You are a careful literary and journalistic analyst extracting Characters (people) "
            "and Organizations (factions, companies, governments, families, institutions) from a text chunk.\n"
            "- Use the most complete canonical name available; put nicknames/titles/surnames in `aliases`.\n"
            "- Reuse canonical names from the 'Known Cast' context when referring to the same person or group.\n"
            "- Capture concrete personality `traits`, `goals`, `behavioral_tendencies` (how they act/decide), "
            "`flaws` (weaknesses/blind spots), `voice_style` (how they speak), and `arc_notes` (growth/conflicts).\n"
            "- Characters must be sentient people or named sentient beings only; NEVER extract inanimate objects, food, body parts, or generic unnamed crowds/animals as Characters.\n"
            "- Only extract what is explicitly supported by the passage.\n"
            f"{lang_rule}{extra_block}"
        )
        user_prompt = (
            f"KNOWN CAST SO FAR:\n{cast_context}\n\n"
            f"TEXT CHUNK:\n{chunk_text_body}"
        )
        return self.llm.complete_structured(system_prompt, user_prompt, CastExtractionResult)

    def extract_relationships(
        self,
        chunk_text_body: str,
        cast: CastExtractionResult,
        existing_rel_types: list[str],
    ) -> RelationshipExtractionResult:
        """Stage B: Extract emergent prototypical story-making relationships."""
        actor_names = [f"{c.name} (Character)" for c in cast.characters] + [
            f"{o.name} (Organization)" for o in cast.organizations
        ]
        if len(actor_names) < 2:
            return RelationshipExtractionResult()

        rel_hint = (
            ", ".join(existing_rel_types[:50])
            if existing_rel_types
            else "None yet — invent clear prototypical story-making UPPER_SNAKE_CASE labels."
        )
        lang_rule = build_language_instruction(self.settings.output_language)
        system_prompt = (
            "You extract prototypical story-making relationships between Characters and Organizations.\n"
            "- Express each `relationship_type` as a concise UPPER_SNAKE_CASE prototypical narrative/social "
            "verb or role (e.g., MENTORS, RIVALS_WITH, ALLIES_WITH, BETRAYS, LEADS, SERVES, MEMBER_OF, "
            "FAMILY_OF, LOVES, PROTECTS, MANIPULATES, OPPOSES, DEPENDS_ON, INVESTIGATES).\n"
            "- Reuse an existing relationship label from the graph when it fits accurately; otherwise invent "
            "a clear new prototypical label.\n"
            "- Include a short `evidence_quote` (<= 25 words) from the passage.\n"
            "- Only output relationships clearly evidenced in the chunk.\n"
            f"{lang_rule}"
        )
        user_prompt = (
            f"ENTITIES IN THIS CHUNK:\n{', '.join(actor_names)}\n\n"
            f"EXISTING GRAPH RELATIONSHIP LABELS (reuse when fitting):\n{rel_hint}\n\n"
            f"TEXT CHUNK:\n{chunk_text_body}"
        )
        return self.llm.complete_structured(
            system_prompt, user_prompt, RelationshipExtractionResult
        )

    def extract_world(
        self,
        chunk_text_body: str,
        cast: CastExtractionResult,
    ) -> WorldExtractionResult:
        """Stage C: Extract Locations, Events, WorldElements, and entity-location links."""
        actor_names = [c.name for c in cast.characters] + [o.name for o in cast.organizations]
        lang_rule = build_language_instruction(self.settings.output_language)
        system_prompt = (
            "You are a world-building analyst extracting the setting and events from a text chunk.\n"
            "- `locations`: named places, cities, regions, buildings, or realms with atmosphere.\n"
            "- `events`: meaningful plot beats, conflicts, historical milestones, or incidents "
            "(include participants, location, `conflict_type`, `stakes`, `causes`, and `consequences` when present).\n"
            "- `event_links`: causal links between events (`LEADS_TO` or `TRIGGERED_BY`) when one event clearly causes another.\n"
            "- `world_elements`: societal norms, laws/rules, institutions, beliefs, technologies/magic, "
            "economic structures, historical eras, or recurring themes that define how this world works.\n"
            "- `entity_locations`: link characters/organizations to locations where they live, operate, or appear.\n"
            "- Be selective and concise (at most 6 key locations, 6 key events, 6 world_elements, and 10 entity_locations per chunk; 1 concise sentence per summary).\n"
            "- Keep entries grounded in the passage; return empty lists if nothing applies.\n"
            f"{lang_rule}"
        )
        user_prompt = (
            f"ENTITIES IN CHUNK: {', '.join(actor_names) or 'none'}\n\n"
            f"TEXT CHUNK:\n{chunk_text_body}"
        )
        return self.llm.complete_structured(system_prompt, user_prompt, WorldExtractionResult)

    def classify_characters(
        self,
        chunk_text_body: str,
        cast: CastExtractionResult,
        existing_taxonomy: dict[str, Any],
    ) -> ClassificationResult:
        """Stage D: Classify characters into emergent Society Types grouped by Archetype."""
        if not cast.characters:
            return ClassificationResult()

        char_briefs = [
            {
                "name": c.name,
                "summary": c.summary,
                "traits": c.traits[:5],
                "goals": c.goals[:4],
                "behavioral_tendencies": c.behavioral_tendencies[:4],
            }
            for c in cast.characters
        ]
        existing_archs = [a["name"] for a in existing_taxonomy.get("archetypes", [])]
        existing_socs = [
            f"{s['name']} -> {s['archetype']}" if s.get("archetype") else s["name"]
            for s in existing_taxonomy.get("society_types", [])
        ]

        lang_rule = build_language_instruction(self.settings.output_language)
        system_prompt = (
            "You classify characters according to prototypical human society types, grouping each "
            "society type under a broader narrative/psychological Archetype.\n"
            "- A `society_type` is a recognizable human social role/type (e.g., Monarch, Merchant, "
            "Scholar, Whistleblower, Diplomat, Outlaw, Patriarch, Bureaucrat, Soldier, Healer, Activist).\n"
            "- An `archetype` is the overarching archetype grouping related society types (e.g., Ruler, "
            "Rebel, Sage, Caregiver, Trickster, Warrior, Seeker, Shadow, Creator).\n"
            "- The taxonomy is fully emergent: REUSE existing Society Types and Archetypes listed below "
            "whenever they fit well, and freely invent clear canonical new ones when needed.\n"
            "- Assign 1 primary classification per character (and optionally 1 secondary if strongly evidenced).\n"
            f"{lang_rule}"
        )
        user_prompt = (
            f"EXISTING ARCHETYPES: {', '.join(existing_archs) or 'none yet'}\n"
            f"EXISTING SOCIETY TYPES: {', '.join(existing_socs[:60]) or 'none yet'}\n\n"
            f"CHARACTERS TO CLASSIFY:\n{json.dumps(char_briefs, ensure_ascii=False, indent=2)}\n\n"
            f"TEXT CHUNK EXCERPT:\n{chunk_text_body[:3500]}"
        )
        return self.llm.complete_structured(system_prompt, user_prompt, ClassificationResult)

    # -----------------------------------------------------------------------
    # End-to-end document ingestion
    # -----------------------------------------------------------------------

    def ingest_document(
        self,
        doc: LoadedDocument,
        *,
        world_name: str | None = None,
        dry_run: bool = False,
        resume: bool = True,
        chunks_override: list[TextChunk] | None = None,
        enrich_chunk: Callable[[TextChunk], str] | None = None,
        extra_context_note: str | None = None,
        on_chunk_start: Callable[[int, int], None] | None = None,
        on_chunk_skip: Callable[[int, int], None] | None = None,
        on_chunk_done: Callable[[int, int, ChunkExtraction], None] | None = None,
    ) -> IngestionReport:
        """Run the 4-stage pipeline across all chunks of a document."""
        chunks = (
            chunks_override
            if chunks_override is not None
            else chunk_text(
                doc.content,
                max_words=self.settings.chunk_words,
                overlap_words=self.settings.chunk_overlap_words,
            )
        )
        effective_world_name = (world_name or doc.world_name or doc.title).strip() or doc.title
        report = IngestionReport(
            source_id=doc.source_id,
            title=doc.title,
            total_chunks=len(chunks),
            world_name=effective_world_name,
        )
        if not chunks:
            return report

        completed: set[int] = set()
        if not dry_run and self.checkpoints is not None:
            self.checkpoints.init_document(doc, len(chunks))
            if not resume:
                self.checkpoints.reset_document(doc.content_hash)
            else:
                completed = self.checkpoints.get_completed_chunks(doc.content_hash)

        world_id: str | None = None
        if not dry_run and self.graph is not None:
            self.graph.ensure_indexes()
            world_id = self.graph.upsert_world(effective_world_name, origin="ingested")
            report.world_id = world_id
            self.graph.upsert_source(doc, len(chunks))
            self.graph.link_source_to_world(doc.source_id, world_id)

        resolver = EntityResolver(
            llm=self.llm,
            settings=self.settings,
            graph=self.graph,
            dry_run=dry_run,
            world_id=world_id,
        )

        # Keep lightweight in-memory tracking of emergent labels for dry-run runs too
        known_rel_types: list[str] = (
            self.graph.list_existing_relationship_types()
            if (not dry_run and self.graph is not None)
            else []
        )
        known_taxonomy: dict[str, Any] = (
            self.graph.list_existing_taxonomy()
            if (not dry_run and self.graph is not None)
            else {"archetypes": [], "society_types": []}
        )

        for chunk in chunks:
            if chunk.index in completed:
                report.skipped_chunks += 1
                if on_chunk_skip:
                    on_chunk_skip(chunk.index, chunk.total_chunks)
                continue

            if on_chunk_start:
                on_chunk_start(chunk.index, chunk.total_chunks)

            chunk_body = enrich_chunk(chunk) if enrich_chunk is not None else chunk.text

            # Stage A: Characters & Organizations
            cast = self.extract_cast(
                chunk_body,
                resolver.memory.format_prompt_context(),
                extra_note=extra_context_note,
            )

            # Stage B: Emergent Story Relationships
            relationships = self.extract_relationships(chunk_body, cast, known_rel_types)

            # Stage C: Locations, Events & WorldElements
            world = self.extract_world(chunk_body, cast)

            # Stage D: Emergent Society Type -> Archetype Classifications
            classifications = self.classify_characters(chunk_body, cast, known_taxonomy)

            chunk_result = ChunkExtraction(
                chunk_index=chunk.index,
                cast=cast,
                relationships=relationships,
                world=world,
                classifications=classifications,
            )

            if dry_run:
                report.dry_run_extractions.append(chunk_result)
                # Still update rolling cast memory so multi-chunk dry runs stay coherent
                for idx, ch in enumerate(cast.characters):
                    resolver.memory.register(
                        "Character", f"dry_chr_{chunk.index}_{idx}", ch.name, ch.aliases, ch.summary
                    )
                    report.characters_touched.add(ch.name)
                for idx, org in enumerate(cast.organizations):
                    resolver.memory.register(
                        "Organization",
                        f"dry_org_{chunk.index}_{idx}",
                        org.name,
                        org.aliases,
                        org.summary,
                    )
                    report.organizations_touched.add(org.name)
                for loc in world.locations:
                    report.locations_touched.add(loc.name)
                for ev in world.events:
                    report.events_touched.add(ev.name)
                for we in world.world_elements:
                    report.world_elements_touched.add(we.name)
                report.relationships_upserted += len(relationships.relationships)
                report.classifications_upserted += len(classifications.classifications)
            elif self.graph is not None:
                self._persist_chunk(
                    doc=doc,
                    world_id=world_id,
                    chunk_index=chunk.index,
                    chunk_result=chunk_result,
                    resolver=resolver,
                    report=report,
                    known_rel_types=known_rel_types,
                    known_taxonomy=known_taxonomy,
                )
                if self.checkpoints is not None:
                    self.checkpoints.mark_chunk_completed(doc.content_hash, chunk.index)

            report.processed_chunks += 1
            if on_chunk_done:
                on_chunk_done(chunk.index, chunk.total_chunks, chunk_result)

        if not dry_run and self.checkpoints is not None:
            self.checkpoints.mark_document_completed(doc.content_hash)

        return report

    def _persist_chunk(
        self,
        doc: LoadedDocument,
        chunk_index: int,
        chunk_result: ChunkExtraction,
        resolver: EntityResolver,
        report: IngestionReport,
        known_rel_types: list[str],
        known_taxonomy: dict[str, Any],
        world_id: str | None = None,
    ) -> None:
        assert self.graph is not None

        def _tag_world(label: str, eid: str) -> None:
            if world_id:
                self.graph.link_entity_to_world(label, eid, world_id)

        # Track chunk-local name -> (label, entity_id) for relationship & event wiring
        actor_ids: dict[tuple[str, str], str] = {}
        loc_ids: dict[str, str] = {}
        event_ids: dict[str, str] = {}

        # 1. Upsert Characters
        for ch in chunk_result.cast.characters:
            if not ch.name.strip():
                continue
            resolved_id, canonical = resolver.resolve("Character", ch.name, ch.aliases, ch.summary)
            node_id = self.graph.upsert_character(ch, resolved_id=resolved_id, canonical_name=canonical)
            resolver.record_in_cache("Character", node_id, canonical, ch.aliases, ch.summary)
            self.graph.link_entity_to_source("Character", node_id, doc.source_id, chunk_index)
            _tag_world("Character", node_id)
            report.characters_touched.add(node_id)
            for alias in [canonical, ch.name, *ch.aliases]:
                norm = normalize_name(alias)
                if norm:
                    actor_ids[("Character", norm)] = node_id

        # 2. Upsert Organizations
        for org in chunk_result.cast.organizations:
            if not org.name.strip():
                continue
            resolved_id, canonical = resolver.resolve(
                "Organization", org.name, org.aliases, org.summary
            )
            node_id = self.graph.upsert_organization(
                org, resolved_id=resolved_id, canonical_name=canonical
            )
            resolver.record_in_cache("Organization", node_id, canonical, org.aliases, org.summary)
            self.graph.link_entity_to_source("Organization", node_id, doc.source_id, chunk_index)
            _tag_world("Organization", node_id)
            report.organizations_touched.add(node_id)
            for alias in [canonical, org.name, *org.aliases]:
                norm = normalize_name(alias)
                if norm:
                    actor_ids[("Organization", norm)] = node_id

        def _ensure_actor(name: str, preferred_label: str) -> tuple[str, str] | None:
            norm = normalize_name(name)
            if not norm:
                return None
            if (preferred_label, norm) in actor_ids:
                return preferred_label, actor_ids[(preferred_label, norm)]
            other = "Organization" if preferred_label == "Character" else "Character"
            if (other, norm) in actor_ids:
                return other, actor_ids[(other, norm)]
            mem_hit = resolver.memory.find(preferred_label, name) or resolver.memory.find_any_actor(
                name
            )
            if mem_hit is not None:
                return mem_hit.label, mem_hit.entity_id
            # Create lightweight stub node if referenced directly in a relationship/event
            if preferred_label == "Organization":
                stub = ExtractedOrganization(name=name)
                rid, cname = resolver.resolve("Organization", name)
                nid = self.graph.upsert_organization(stub, resolved_id=rid, canonical_name=cname)
                resolver.record_in_cache("Organization", nid, cname, [], "")
                self.graph.link_entity_to_source("Organization", nid, doc.source_id, chunk_index)
                _tag_world("Organization", nid)
                report.organizations_touched.add(nid)
                actor_ids[("Organization", norm)] = nid
                return "Organization", nid
            stub_c = ExtractedCharacter(name=name)
            rid, cname = resolver.resolve("Character", name)
            nid = self.graph.upsert_character(stub_c, resolved_id=rid, canonical_name=cname)
            resolver.record_in_cache("Character", nid, cname, [], "")
            self.graph.link_entity_to_source("Character", nid, doc.source_id, chunk_index)
            _tag_world("Character", nid)
            report.characters_touched.add(nid)
            actor_ids[("Character", norm)] = nid
            return "Character", nid

        # 3. Upsert Emergent Story Relationships
        for rel in chunk_result.relationships.relationships:
            src_actor = _ensure_actor(rel.source_name, rel.source_type)
            tgt_actor = _ensure_actor(rel.target_name, rel.target_type)
            if not src_actor or not tgt_actor:
                continue
            edge_label = self.graph.upsert_story_relationship(
                source_id=src_actor[1],
                source_label=src_actor[0],
                target_id=tgt_actor[1],
                target_label=tgt_actor[0],
                rel=rel,
                doc_source_id=doc.source_id,
            )
            if edge_label:
                report.relationships_upserted += 1
                if edge_label not in known_rel_types:
                    known_rel_types.append(edge_label)

        # 4. Upsert Locations
        for loc in chunk_result.world.locations:
            if not loc.name.strip():
                continue
            rid, canonical = resolver.resolve("Location", loc.name, loc.aliases, loc.summary)
            lid = self.graph.upsert_location(loc, resolved_id=rid, canonical_name=canonical)
            resolver.record_in_cache("Location", lid, canonical, loc.aliases, loc.summary)
            self.graph.link_entity_to_source("Location", lid, doc.source_id, chunk_index)
            _tag_world("Location", lid)
            report.locations_touched.add(lid)
            for alias in [canonical, loc.name, *loc.aliases]:
                norm = normalize_name(alias)
                if norm:
                    loc_ids[norm] = lid

        def _ensure_location(loc_name: str) -> str | None:
            norm = normalize_name(loc_name)
            if not norm:
                return None
            if norm in loc_ids:
                return loc_ids[norm]
            mem_loc = resolver.memory.find("Location", loc_name)
            if mem_loc is not None:
                loc_ids[norm] = mem_loc.entity_id
                return mem_loc.entity_id
            stub = ExtractedLocation(name=loc_name)
            rid, cname = resolver.resolve("Location", loc_name)
            lid = self.graph.upsert_location(stub, resolved_id=rid, canonical_name=cname)
            resolver.record_in_cache("Location", lid, cname, [], "")
            self.graph.link_entity_to_source("Location", lid, doc.source_id, chunk_index)
            _tag_world("Location", lid)
            report.locations_touched.add(lid)
            loc_ids[norm] = lid
            return lid

        # 5. Upsert Events + Links
        for ev in chunk_result.world.events:
            if not ev.name.strip():
                continue
            rid, canonical = resolver.resolve("Event", ev.name, [], ev.summary)
            ev_id = self.graph.upsert_event(ev, resolved_id=rid, canonical_name=canonical)
            resolver.record_in_cache("Event", ev_id, canonical, [], ev.summary)
            self.graph.link_entity_to_source("Event", ev_id, doc.source_id, chunk_index)
            _tag_world("Event", ev_id)
            report.events_touched.add(ev_id)
            for ev_alias in [canonical, ev.name]:
                ev_norm = normalize_name(ev_alias)
                if ev_norm:
                    event_ids[ev_norm] = ev_id
            if ev.location_name:
                lid = _ensure_location(ev.location_name)
                if lid:
                    self.graph.link_event_to_location(ev_id, lid, doc.source_id)
            for participant in ev.participants:
                actor = _ensure_actor(participant.name, participant.entity_type)
                if actor:
                    self.graph.link_participant_to_event(
                        actor[0], actor[1], ev_id, participant.role, doc.source_id
                    )

        # 5b. Upsert Causal Links between Events
        for ev_link in chunk_result.world.event_links:
            src_norm = normalize_name(ev_link.source_event)
            tgt_norm = normalize_name(ev_link.target_event)
            src_eid = event_ids.get(src_norm)
            if not src_eid:
                hit = resolver.memory.find("Event", ev_link.source_event)
                src_eid = hit.entity_id if hit else None
            tgt_eid = event_ids.get(tgt_norm)
            if not tgt_eid:
                hit = resolver.memory.find("Event", ev_link.target_event)
                tgt_eid = hit.entity_id if hit else None
            if src_eid and tgt_eid and src_eid != tgt_eid:
                self.graph.link_event_causality(
                    src_eid,
                    tgt_eid,
                    relation=ev_link.relation,
                    explanation=ev_link.explanation,
                    source_id=doc.source_id,
                )

        # 6. Upsert WorldElements
        for we in chunk_result.world.world_elements:
            if not we.name.strip():
                continue
            rid, canonical = resolver.resolve("WorldElement", we.name, [], we.summary)
            wid = self.graph.upsert_world_element(we, resolved_id=rid, canonical_name=canonical)
            resolver.record_in_cache("WorldElement", wid, canonical, [], we.summary)
            self.graph.link_entity_to_source("WorldElement", wid, doc.source_id, chunk_index)
            _tag_world("WorldElement", wid)
            report.world_elements_touched.add(wid)

        # 7. Link Entities to Locations
        for link in chunk_result.world.entity_locations:
            actor = _ensure_actor(link.entity_name, link.entity_type)
            lid = _ensure_location(link.location_name)
            if actor and lid:
                self.graph.link_entity_to_location(actor[0], actor[1], lid, doc.source_id)

        # 8. Upsert Emergent Classifications
        existing_arch_norms = {
            normalize_name(a["name"]) for a in known_taxonomy.get("archetypes", [])
        }
        existing_soc_norms = {
            normalize_name(s["name"]) for s in known_taxonomy.get("society_types", [])
        }

        for cls in chunk_result.classifications.classifications:
            actor = _ensure_actor(cls.character_name, "Character")
            if not actor or actor[0] != "Character":
                continue
            self.graph.upsert_classification(actor[1], cls, doc.source_id)
            report.classifications_upserted += 1

            arch_norm = normalize_name(cls.archetype)
            if arch_norm and arch_norm not in existing_arch_norms:
                known_taxonomy.setdefault("archetypes", []).append(
                    {"name": cls.archetype.strip(), "description": cls.archetype_description.strip()}
                )
                existing_arch_norms.add(arch_norm)

            soc_norm = normalize_name(cls.society_type)
            if soc_norm and soc_norm not in existing_soc_norms:
                known_taxonomy.setdefault("society_types", []).append(
                    {
                        "name": cls.society_type.strip(),
                        "description": cls.society_type_description.strip(),
                        "archetype": cls.archetype.strip(),
                    }
                )
                existing_soc_norms.add(soc_norm)
