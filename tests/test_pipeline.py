"""End-to-end tests for the 4-stage pipeline, summarizer, and consolidator using in-memory fakes."""

from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from comprehender.checkpoints import CheckpointStore
from comprehender.config import Settings
from comprehender.consolidator import Consolidator
from comprehender.extractor import ExtractionPipeline
from comprehender.models import (
    CastExtractionResult,
    CharacterClassification,
    CharacterSummaryOutput,
    ClassificationResult,
    ConsolidationGroup,
    ConsolidationResult,
    EntityLocationLink,
    EventParticipant,
    ExtractedCharacter,
    ExtractedEvent,
    ExtractedLocation,
    ExtractedOrganization,
    ExtractedRelationship,
    ExtractedWorldElement,
    LoadedDocument,
    RelationshipExtractionResult,
    WorldExtractionResult,
    WorldSummaryOutput,
    dedupe_strings,
    normalize_name,
    sanitize_rel_type,
)
from comprehender.summarizer import Summarizer

T = TypeVar("T", bound=BaseModel)


class FakeGraphStore:
    """In-memory stand-in for FalkorGraphStore verifying pipeline contracts."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, dict[str, Any]]] = {
            "World": {},
            "Character": {},
            "Organization": {},
            "Location": {},
            "Event": {},
            "WorldElement": {},
            "Source": {},
        }
        self.archetypes: dict[str, dict[str, str]] = {}
        self.society_types: dict[str, dict[str, str]] = {}
        self.char_classifications: dict[str, list[dict[str, Any]]] = {}
        self.relationships: list[dict[str, Any]] = []
        self.global_world_summary: str | None = None
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq}"

    def ensure_indexes(self) -> None:
        pass

    def upsert_world(self, name: str, **kwargs: Any) -> str:
        norm = normalize_name(name)
        for wid, w in self.nodes["World"].items():
            if w["normalized_name"] == norm:
                return wid
        wid = self._next_id("wrl")
        self.nodes["World"][wid] = {
            "id": wid,
            "name": name,
            "normalized_name": norm,
            "origin": kwargs.get("origin", "ingested"),
        }
        return wid

    def link_source_to_world(self, source_id: str, world_id: str) -> None:
        pass

    def link_entity_to_world(self, label: str, entity_id: str, world_id: str) -> None:
        pass

    def link_event_causality(self, *args: Any, **kwargs: Any) -> None:
        pass

    def upsert_source(self, doc: LoadedDocument, chunk_count: int) -> None:
        self.nodes["Source"][doc.source_id] = {
            "id": doc.source_id,
            "title": doc.title,
            "location": doc.location,
            "chunk_count": chunk_count,
            "world_summary": "",
        }

    def list_existing_relationship_types(self, limit: int = 80) -> list[str]:
        return sorted({r["type"] for r in self.relationships})[:limit]

    def list_existing_taxonomy(self, limit: int = 120) -> dict[str, Any]:
        return {
            "archetypes": list(self.archetypes.values())[:limit],
            "society_types": list(self.society_types.values())[:limit],
        }

    def list_entities_for_resolution(
        self, label: str, *, world_id: str | None = None
    ) -> list[dict[str, Any]]:
        return list(self.nodes.get(label, {}).values())

    def upsert_character(
        self, char: ExtractedCharacter, resolved_id: str | None = None, canonical_name: str | None = None
    ) -> str:
        nid = resolved_id or self._next_id("chr")
        existing = self.nodes["Character"].get(nid, {})
        name = canonical_name or existing.get("name") or char.name
        self.nodes["Character"][nid] = {
            "id": nid,
            "name": name,
            "normalized_name": normalize_name(name),
            "aliases": dedupe_strings(list(existing.get("aliases", [])) + char.aliases),
            "summary": char.summary or existing.get("summary", ""),
            "traits": dedupe_strings(list(existing.get("traits", [])) + char.traits),
            "goals": dedupe_strings(list(existing.get("goals", [])) + char.goals),
            "behavioral_tendencies": dedupe_strings(
                list(existing.get("behavioral_tendencies", [])) + char.behavioral_tendencies
            ),
            "status": char.status,
        }
        return nid

    def upsert_organization(
        self, org: ExtractedOrganization, resolved_id: str | None = None, canonical_name: str | None = None
    ) -> str:
        nid = resolved_id or self._next_id("org")
        name = canonical_name or org.name
        self.nodes["Organization"][nid] = {
            "id": nid,
            "name": name,
            "normalized_name": normalize_name(name),
            "aliases": org.aliases,
            "org_type": org.org_type,
            "summary": org.summary,
        }
        return nid

    def upsert_location(
        self, loc: ExtractedLocation, resolved_id: str | None = None, canonical_name: str | None = None
    ) -> str:
        nid = resolved_id or self._next_id("loc")
        name = canonical_name or loc.name
        self.nodes["Location"][nid] = {
            "id": nid,
            "name": name,
            "normalized_name": normalize_name(name),
            "aliases": loc.aliases,
            "location_type": loc.location_type,
            "summary": loc.summary,
            "atmosphere": loc.atmosphere,
        }
        return nid

    def upsert_event(
        self, ev: ExtractedEvent, resolved_id: str | None = None, canonical_name: str | None = None
    ) -> str:
        nid = resolved_id or self._next_id("evt")
        name = canonical_name or ev.name
        self.nodes["Event"][nid] = {
            "id": nid,
            "name": name,
            "normalized_name": normalize_name(name),
            "aliases": [],
            "summary": ev.summary,
            "timeframe": ev.timeframe,
        }
        return nid

    def upsert_world_element(
        self, we: ExtractedWorldElement, resolved_id: str | None = None, canonical_name: str | None = None
    ) -> str:
        nid = resolved_id or self._next_id("wld")
        name = canonical_name or we.name
        self.nodes["WorldElement"][nid] = {
            "id": nid,
            "name": name,
            "normalized_name": normalize_name(name),
            "aliases": [],
            "category": we.category,
            "summary": we.summary,
        }
        return nid

    def upsert_story_relationship(
        self,
        source_id: str,
        source_label: str,
        target_id: str,
        target_label: str,
        rel: ExtractedRelationship,
        doc_source_id: str,
    ) -> str:
        label = sanitize_rel_type(rel.relationship_type)
        self.relationships.append(
            {
                "source_id": source_id,
                "source_label": source_label,
                "target_id": target_id,
                "target_label": target_label,
                "type": label,
                "description": rel.description,
                "strength": rel.strength,
                "sentiment": rel.sentiment,
                "status": rel.status,
                "evidence_quote": rel.evidence_quote,
                "source_id_doc": doc_source_id,
            }
        )
        return label

    def upsert_classification(
        self, character_id: str, cls: CharacterClassification, doc_source_id: str
    ) -> None:
        self.archetypes[normalize_name(cls.archetype)] = {
            "name": cls.archetype,
            "description": cls.archetype_description,
        }
        self.society_types[normalize_name(cls.society_type)] = {
            "name": cls.society_type,
            "description": cls.society_type_description,
            "archetype": cls.archetype,
        }
        self.char_classifications.setdefault(character_id, []).append(cls.model_dump())

    def link_entity_to_source(self, label: str, entity_id: str, source_id: str, chunk_index: int) -> None:
        pass

    def link_participant_to_event(
        self, entity_label: str, entity_id: str, event_id: str, role: str, source_id: str
    ) -> None:
        pass

    def link_event_to_location(self, event_id: str, location_id: str, source_id: str) -> None:
        pass

    def link_entity_to_location(
        self, entity_label: str, entity_id: str, location_id: str, source_id: str
    ) -> None:
        pass

    def get_character_dossier(self, name_or_id: str) -> dict[str, Any] | None:
        char = self.nodes["Character"].get(name_or_id)
        if char is None:
            for c in self.nodes["Character"].values():
                if normalize_name(c["name"]) == normalize_name(name_or_id):
                    char = c
                    break
        if char is None:
            return None
        rels = []
        for r in self.relationships:
            if r["source_id"] == char["id"]:
                other = self.nodes[r["target_label"]].get(r["target_id"], {})
                rels.append(
                    {
                        "direction": "outgoing",
                        "type": r["type"],
                        "other_label": r["target_label"],
                        "other_name": other.get("name", ""),
                        "description": r["description"],
                        "strength": r["strength"],
                        "sentiment": r["sentiment"],
                        "status": r["status"],
                        "evidence_quote": r["evidence_quote"],
                    }
                )
        return {
            "character": char,
            "classifications": self.char_classifications.get(char["id"], []),
            "relationships": rels,
            "events": list(self.nodes["Event"].values()),
            "locations": list(self.nodes["Location"].values()),
            "sources": [
                {"id": s["id"], "title": s["title"], "location": s["location"], "mentions": 1}
                for s in self.nodes["Source"].values()
            ],
        }

    def update_character_synthesis(
        self,
        char_id: str,
        summary: str,
        archetype_profile: str,
        behavioral_profile: str,
        key_relationships_overview: str,
    ) -> None:
        c = self.nodes["Character"][char_id]
        c["summary"] = summary
        c["archetype_profile"] = archetype_profile
        c["behavioral_profile"] = behavioral_profile
        c["key_relationships_overview"] = key_relationships_overview

    def find_source(self, source_query: str) -> dict[str, Any] | None:
        return self.nodes["Source"].get(source_query)

    def get_world_snapshot(
        self, source_id: str | None = None, *, world_id: str | None = None
    ) -> dict[str, Any]:
        return {
            "sources": list(self.nodes["Source"].values()),
            "characters": list(self.nodes["Character"].values()),
            "organizations": list(self.nodes["Organization"].values()),
            "locations": list(self.nodes["Location"].values()),
            "events": list(self.nodes["Event"].values()),
            "world_elements": list(self.nodes["WorldElement"].values()),
            "archetype_distribution": [
                {"archetype": s["archetype"], "society_type": s["name"], "count": 1}
                for s in self.society_types.values()
            ],
            "cached_world_summary": self.global_world_summary or "",
        }

    def update_source_world_summary(self, source_id: str, summary_markdown: str) -> None:
        self.nodes["Source"][source_id]["world_summary"] = summary_markdown

    def set_global_world_summary(self, summary_markdown: str) -> None:
        self.global_world_summary = summary_markdown

    def merge_taxonomy_nodes(
        self, label: Literal["SocietyType", "Archetype"], duplicate_name: str, canonical_name: str
    ) -> bool:
        store = self.society_types if label == "SocietyType" else self.archetypes
        dup_key = normalize_name(duplicate_name)
        if dup_key in store:
            del store[dup_key]
            return True
        return False


class FakePipelineLLM:
    """Deterministic fake LLM answering all structured schema calls."""

    def complete_structured(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        name = response_model.__name__
        if name == "CastExtractionResult":
            return response_model.model_validate(
                CastExtractionResult(
                    characters=[
                        ExtractedCharacter(
                            name="Captain Elena Vance",
                            aliases=["Vance"],
                            summary="Rebellious airship captain defying the guild.",
                            traits=["bold", "pragmatic"],
                            goals=["Expose the fuel monopoly"],
                            behavioral_tendencies=["Takes calculated risks under fire"],
                            status="active",
                        )
                    ],
                    organizations=[
                        ExtractedOrganization(
                            name="Aether Guild",
                            org_type="monopoly",
                            summary="Controls all sky-port fuel supplies.",
                        )
                    ],
                ).model_dump()
            )
        if name == "RelationshipExtractionResult":
            return response_model.model_validate(
                RelationshipExtractionResult(
                    relationships=[
                        ExtractedRelationship(
                            source_name="Captain Elena Vance",
                            source_type="Character",
                            target_name="Aether Guild",
                            target_type="Organization",
                            relationship_type="DEFIES",
                            description="Smuggles independent fuel past Guild blockades.",
                            strength=5,
                            sentiment="negative",
                            status="active",
                            evidence_quote="Vance swore never to pay the Guild tithe.",
                        )
                    ]
                ).model_dump()
            )
        if name == "WorldExtractionResult":
            return response_model.model_validate(
                WorldExtractionResult(
                    locations=[
                        ExtractedLocation(
                            name="Cloudspire Port",
                            location_type="city",
                            summary="High-altitude harbor ruled by Guild tariffs.",
                            atmosphere="tense and fog-drenched",
                        )
                    ],
                    events=[
                        ExtractedEvent(
                            name="Blockade of Cloudspire",
                            summary="The Guild sealed the port against free captains.",
                            timeframe="Autumn 1894",
                            location_name="Cloudspire Port",
                            participants=[
                                EventParticipant(
                                    name="Captain Elena Vance",
                                    entity_type="Character",
                                    role="blockade runner",
                                )
                            ],
                        )
                    ],
                    world_elements=[
                        ExtractedWorldElement(
                            name="Aether Tithe Law",
                            category="rule",
                            summary="Every vessel must surrender 40% of cargo to the Guild.",
                        )
                    ],
                    entity_locations=[
                        EntityLocationLink(
                            entity_name="Captain Elena Vance",
                            entity_type="Character",
                            location_name="Cloudspire Port",
                        )
                    ],
                ).model_dump()
            )
        if name == "ClassificationResult":
            return response_model.model_validate(
                ClassificationResult(
                    classifications=[
                        CharacterClassification(
                            character_name="Captain Elena Vance",
                            society_type="Smuggler Captain",
                            society_type_description="Independent maritime/airship trader outside the law.",
                            archetype="Rebel",
                            archetype_description="Challenger of entrenched authority.",
                            is_primary=True,
                            rationale="Openly defies the Aether Guild monopoly.",
                        )
                    ]
                ).model_dump()
            )
        if name == "CharacterSummaryOutput":
            return response_model.model_validate(
                CharacterSummaryOutput(
                    summary="Captain Elena Vance is an independent airship captain resisting the Aether Guild.",
                    archetype_profile="Classified as a Smuggler Captain under the Rebel archetype.",
                    behavioral_profile="Pragmatic and bold; takes calculated risks under pressure.",
                    key_relationships_overview="Locked in active defiance against the Aether Guild.",
                ).model_dump()
            )
        if name == "WorldSummaryOutput":
            return response_model.model_validate(
                WorldSummaryOutput(
                    overview="A sky-port world dominated by guild fuel monopolies.",
                    society_and_power="The Aether Guild rules ports while rebel captains operate on the margins.",
                    locations_and_atmosphere="Cloudspire Port is fog-drenched and heavily policed.",
                    key_events_and_tensions="The Blockade of Cloudspire escalated conflict over tariffs.",
                    themes_and_rules="The Aether Tithe Law enforces steep economic extraction.",
                ).model_dump()
            )
        if name == "ConsolidationResult":
            return response_model.model_validate(
                ConsolidationResult(
                    groups=[
                        ConsolidationGroup(
                            canonical_name="Rebel",
                            duplicates=["Rebels"],
                            reason="Plural variant of same archetype",
                        )
                    ]
                ).model_dump()
            )
        raise AssertionError(f"Unexpected model: {name}")

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"


def test_full_ingestion_checkpoint_resume_and_summarization(tmp_path: Path) -> None:
    settings = Settings(checkpoint_db=tmp_path / "cp.db", chunk_words=500, chunk_overlap_words=50)
    graph = FakeGraphStore()
    llm = FakePipelineLLM()
    checkpoints = CheckpointStore(settings.checkpoint_db)

    doc = LoadedDocument(
        source_id="src_test1",
        title="Skyport Chronicles",
        source_type="file",
        location="/tmp/skyport.txt",
        content="Captain Elena Vance guided her ship into Cloudspire Port, defying the Aether Guild.",
        content_hash="hash_skyport",
    )

    pipeline = ExtractionPipeline(
        llm=llm,
        settings=settings,
        graph=graph,  # type: ignore[arg-type]
        checkpoints=checkpoints,
    )
    report = pipeline.ingest_document(doc, dry_run=False, resume=True)
    assert report.processed_chunks == 1
    assert report.skipped_chunks == 0
    assert report.relationships_upserted == 1
    assert report.classifications_upserted == 1
    assert len(graph.nodes["Character"]) == 1
    assert len(graph.nodes["WorldElement"]) == 1

    # Second run with resume=True skips already-completed chunk
    report2 = pipeline.ingest_document(doc, dry_run=False, resume=True)
    assert report2.processed_chunks == 0
    assert report2.skipped_chunks == 1

    # Summarize Character & World
    summarizer = Summarizer(graph=graph, llm=llm)  # type: ignore[arg-type]
    char_md, _ = summarizer.summarize_character("Captain Elena Vance", refresh=True)
    assert "# Character Dossier: Captain Elena Vance" in char_md
    assert "Smuggler Captain (Rebel)" in char_md
    assert "DEFIES" in char_md

    world_md, _ = summarizer.summarize_world(refresh=True)
    assert "# World Summary: Global Knowledge Graph" in world_md
    assert "Cloudspire Port" in world_md
    assert graph.global_world_summary == world_md


def test_consolidator_merges_duplicate_archetypes() -> None:
    graph = FakeGraphStore()
    graph.archetypes["rebel"] = {"name": "Rebel", "description": "Defies authority"}
    graph.archetypes["rebels"] = {"name": "Rebels", "description": "Plural variant"}
    llm = FakePipelineLLM()

    consolidator = Consolidator(graph=graph, llm=llm)  # type: ignore[arg-type]
    preview = consolidator.consolidate_taxonomy(dry_run=True)
    assert len(preview.archetype_merges) == 1
    assert "rebels" in graph.archetypes

    applied = consolidator.consolidate_taxonomy(dry_run=False)
    assert applied.applied is True
    assert "rebels" not in graph.archetypes
