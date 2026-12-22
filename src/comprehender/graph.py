"""FalkorDB graph storage, Cypher upserts, dossier queries, and entity merging."""

from __future__ import annotations

import contextlib
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from falkordb import FalkorDB

from comprehender.config import Settings
from comprehender.models import (
    STRUCTURAL_EDGE_TYPES,
    CharacterClassification,
    ExtractedCharacter,
    ExtractedEvent,
    ExtractedLocation,
    ExtractedOrganization,
    ExtractedRelationship,
    ExtractedWorldElement,
    LoadedDocument,
    dedupe_strings,
    normalize_name,
    sanitize_rel_type,
)

ENTITY_LABELS = frozenset({"Character", "Organization", "Location", "Event", "WorldElement"})


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _merge_text(existing: str, incoming: str) -> str:
    existing = (existing or "").strip()
    incoming = (incoming or "").strip()
    if not incoming:
        return existing
    if not existing:
        return incoming
    if incoming.lower() in existing.lower():
        return existing
    if existing.lower() in incoming.lower():
        return incoming
    combined = f"{existing} {incoming}"
    return combined[:2400]


class FalkorGraphStore:
    """Manages the unified FalkorDB knowledge graph for Comprehender."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._db: FalkorDB | None = None
        self._graph: Any = None

    @property
    def graph(self) -> Any:
        if self._graph is None:
            self._db = FalkorDB(
                host=self.settings.falkordb_host,
                port=self.settings.falkordb_port,
                password=self.settings.effective_password,
            )
            self._graph = self._db.select_graph(self.settings.falkordb_graph)
        return self._graph

    def _query(self, cypher: str, params: dict[str, Any] | None = None) -> list[list[Any]]:
        result = self.graph.query(cypher, params or {})
        return list(result.result_set or [])

    def check_health(self) -> tuple[bool, str]:
        """Verify FalkorDB connectivity."""
        try:
            self._query("RETURN 1")
            return (
                True,
                (
                    f"Connected to FalkorDB at {self.settings.falkordb_host}:{self.settings.falkordb_port} "
                    f"(graph '{self.settings.falkordb_graph}')"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            return (
                False,
                (
                    f"Cannot reach FalkorDB at {self.settings.falkordb_host}:{self.settings.falkordb_port}: {exc}. "
                    "Start it with `docker compose up -d`."
                ),
            )

    def ensure_indexes(self) -> None:
        """Create helpful lookup indexes if they do not already exist."""
        index_statements = [
            "CREATE INDEX FOR (n:World) ON (n.id)",
            "CREATE INDEX FOR (n:World) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Character) ON (n.id)",
            "CREATE INDEX FOR (n:Character) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Organization) ON (n.id)",
            "CREATE INDEX FOR (n:Organization) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Location) ON (n.id)",
            "CREATE INDEX FOR (n:Location) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Event) ON (n.id)",
            "CREATE INDEX FOR (n:Event) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:WorldElement) ON (n.id)",
            "CREATE INDEX FOR (n:WorldElement) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:SocietyType) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Archetype) ON (n.normalized_name)",
            "CREATE INDEX FOR (n:Source) ON (n.id)",
        ]
        for stmt in index_statements:
            # Index may already exist or vary by FalkorDB version
            with contextlib.suppress(Exception):
                self._query(stmt)

    def reset_graph(self) -> bool:
        """Delete the target graph if it exists and recreate schema indexes cleanly."""
        deleted = False
        try:
            self.graph.delete()
            deleted = True
        except Exception:  # noqa: BLE001
            # Graph may not exist yet; proceed to initialize fresh graph + indexes
            deleted = False
        self._graph = None
        self.ensure_indexes()
        return deleted

    def get_stats(self) -> dict[str, int]:
        """Return node counts per label and total relationship count."""
        labels = [
            "World",
            "Character",
            "Organization",
            "Location",
            "Event",
            "WorldElement",
            "SocietyType",
            "Archetype",
            "Source",
        ]
        stats: dict[str, int] = {}
        for label in labels:
            rows = self._query(f"MATCH (n:{label}) RETURN count(n)")
            stats[label] = int(rows[0][0]) if rows else 0
        rel_rows = self._query("MATCH ()-[r]->() RETURN count(r)")
        stats["Relationships"] = int(rel_rows[0][0]) if rel_rows else 0
        return stats

    def list_existing_relationship_types(self, limit: int = 80) -> list[str]:
        """Return existing emergent story-making relationship types in the graph."""
        rows = self._query(
            "MATCH ()-[r]->() RETURN DISTINCT type(r) AS t ORDER BY t LIMIT $limit",
            {"limit": limit},
        )
        return [str(row[0]) for row in rows if row[0] and str(row[0]) not in STRUCTURAL_EDGE_TYPES]

    def list_existing_taxonomy(self, limit: int = 120) -> dict[str, Any]:
        """Return existing emergent Archetypes, SocietyTypes, and their groupings."""
        arch_rows = self._query(
            "MATCH (a:Archetype) RETURN a.name, a.description ORDER BY a.name LIMIT $limit",
            {"limit": limit},
        )
        soc_rows = self._query(
            """
            MATCH (s:SocietyType)
            OPTIONAL MATCH (s)-[:GROUPED_AS]->(a:Archetype)
            RETURN s.name, s.description, a.name
            ORDER BY s.name LIMIT $limit
            """,
            {"limit": limit},
        )
        return {
            "archetypes": [
                {"name": str(r[0]), "description": str(r[1] or "")} for r in arch_rows if r[0]
            ],
            "society_types": [
                {
                    "name": str(r[0]),
                    "description": str(r[1] or ""),
                    "archetype": str(r[2] or ""),
                }
                for r in soc_rows
                if r[0]
            ],
        }

    def list_entities_for_resolution(
        self,
        label: str,
        *,
        world_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return lightweight entity records for fuzzy matching and disambiguation.

        When `world_id` is provided, resolution is scoped strictly to entities belonging to
        that World, preventing accidental collisions across unrelated books/videos.
        """
        if label not in ENTITY_LABELS:
            raise ValueError(f"Unsupported entity label: {label}")
        if world_id:
            rows = self._query(
                f"""
                MATCH (n:{label})-[:BELONGS_TO_WORLD]->(:World {{id: $wid}})
                RETURN n.id, n.name, n.normalized_name, n.aliases, n.summary
                """,
                {"wid": world_id},
            )
        else:
            rows = self._query(
                f"""
                MATCH (n:{label})
                RETURN n.id, n.name, n.normalized_name, n.aliases, n.summary
                """
            )
        entities: list[dict[str, Any]] = []
        for row in rows:
            entities.append(
                {
                    "id": str(row[0]),
                    "name": str(row[1] or ""),
                    "normalized_name": str(row[2] or ""),
                    "aliases": list(row[3] or []) if isinstance(row[3], list) else [],
                    "summary": str(row[4] or ""),
                }
            )
        return entities

    # -----------------------------------------------------------------------
    # World nodes & Upsert operations
    # -----------------------------------------------------------------------

    def upsert_world(
        self,
        name: str,
        *,
        origin: Literal["ingested", "generated"] = "ingested",
        genre: str = "",
        tone: str = "",
        summary: str = "",
        magic_or_tech_rules: list[str] | None = None,
        core_conflicts: list[str] | None = None,
    ) -> str:
        """Create or merge a first-class World node by normalized name and return its ID."""
        clean_name = name.strip() or "Default World"
        norm = normalize_name(clean_name)
        now = _utc_now()

        existing_rows = self._query(
            "MATCH (w:World {normalized_name: $norm}) RETURN properties(w) LIMIT 1",
            {"norm": norm},
        )
        if existing_rows and existing_rows[0][0]:
            props = dict(existing_rows[0][0])
            world_id = str(props["id"])
            merged_summary = _merge_text(str(props.get("summary") or ""), summary)
            merged_rules = dedupe_strings(
                list(props.get("magic_or_tech_rules") or []) + list(magic_or_tech_rules or [])
            )
            merged_conflicts = dedupe_strings(
                list(props.get("core_conflicts") or []) + list(core_conflicts or [])
            )
            self._query(
                """
                MATCH (w:World {id: $id})
                SET w.genre = CASE WHEN $genre <> '' THEN $genre ELSE w.genre END,
                    w.tone = CASE WHEN $tone <> '' THEN $tone ELSE w.tone END,
                    w.summary = $summary,
                    w.magic_or_tech_rules = $rules,
                    w.core_conflicts = $conflicts,
                    w.updated_at = $now
                """,
                {
                    "id": world_id,
                    "genre": genre.strip(),
                    "tone": tone.strip(),
                    "summary": merged_summary,
                    "rules": merged_rules,
                    "conflicts": merged_conflicts,
                    "now": now,
                },
            )
            return world_id

        world_id = _make_id("wrl")
        self._query(
            """
            CREATE (w:World {
                id: $id,
                name: $name,
                normalized_name: $norm,
                origin: $origin,
                genre: $genre,
                tone: $tone,
                summary: $summary,
                magic_or_tech_rules: $rules,
                core_conflicts: $conflicts,
                world_summary: '',
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": world_id,
                "name": clean_name,
                "norm": norm,
                "origin": origin,
                "genre": genre.strip(),
                "tone": tone.strip(),
                "summary": summary.strip(),
                "rules": dedupe_strings(list(magic_or_tech_rules or [])),
                "conflicts": dedupe_strings(list(core_conflicts or [])),
                "now": now,
            },
        )
        return world_id

    def find_world(self, world_query: str) -> dict[str, Any] | None:
        """Find a World node by ID, normalized name, or substring."""
        q = world_query.strip()
        if not q:
            return None
        norm = normalize_name(q)
        rows = self._query(
            """
            MATCH (w:World)
            WHERE w.id = $q OR w.normalized_name = $norm OR toLower(w.name) CONTAINS toLower($q)
            RETURN properties(w) LIMIT 1
            """,
            {"q": q, "norm": norm},
        )
        return dict(rows[0][0]) if rows and rows[0][0] else None

    def link_source_to_world(self, source_id: str, world_id: str) -> None:
        self._query(
            """
            MATCH (s:Source {id: $sid}), (w:World {id: $wid})
            MERGE (s)-[:BELONGS_TO_WORLD]->(w)
            """,
            {"sid": source_id, "wid": world_id},
        )

    def link_entity_to_world(self, label: str, entity_id: str, world_id: str) -> None:
        if label not in ENTITY_LABELS:
            return
        self._query(
            f"""
            MATCH (e:{label} {{id: $eid}}), (w:World {{id: $wid}})
            MERGE (e)-[:BELONGS_TO_WORLD]->(w)
            """,
            {"eid": entity_id, "wid": world_id},
        )

    def ensure_default_world_migration(self, default_world_name: str = "Default World") -> int:
        """Attach any legacy Source or entity nodes without a BELONGS_TO_WORLD edge to Default World."""
        orphan_sources = self._query(
            "MATCH (s:Source) WHERE NOT (s)-[:BELONGS_TO_WORLD]->(:World) RETURN s.id"
        )
        orphan_entities_exist = False
        for label in ENTITY_LABELS:
            rows = self._query(
                f"MATCH (n:{label}) WHERE NOT (n)-[:BELONGS_TO_WORLD]->(:World) RETURN count(n)"
            )
            if rows and int(rows[0][0]) > 0:
                orphan_entities_exist = True
                break
        if not orphan_sources and not orphan_entities_exist:
            return 0

        world_id = self.upsert_world(default_world_name, origin="ingested")
        migrated = 0
        for row in orphan_sources:
            self.link_source_to_world(str(row[0]), world_id)
            migrated += 1
        for label in ENTITY_LABELS:
            rows = self._query(
                f"""
                MATCH (n:{label})
                WHERE NOT (n)-[:BELONGS_TO_WORLD]->(:World)
                MATCH (w:World {{id: $wid}})
                MERGE (n)-[:BELONGS_TO_WORLD]->(w)
                RETURN count(n)
                """,
                {"wid": world_id},
            )
            if rows:
                migrated += int(rows[0][0])
        return migrated

    def update_world_synthesis(
        self,
        world_id: str,
        *,
        summary_markdown: str,
        overview: str = "",
        genre: str = "",
        tone: str = "",
        magic_or_tech_rules: list[str] | None = None,
        core_conflicts: list[str] | None = None,
    ) -> None:
        self._query(
            """
            MATCH (w:World {id: $wid})
            SET w.world_summary = $markdown,
                w.summary = CASE WHEN $overview <> '' THEN $overview ELSE w.summary END,
                w.genre = CASE WHEN $genre <> '' THEN $genre ELSE w.genre END,
                w.tone = CASE WHEN $tone <> '' THEN $tone ELSE w.tone END,
                w.magic_or_tech_rules = CASE WHEN size($rules) > 0 THEN $rules ELSE w.magic_or_tech_rules END,
                w.core_conflicts = CASE WHEN size($conflicts) > 0 THEN $conflicts ELSE w.core_conflicts END,
                w.updated_at = $now
            """,
            {
                "wid": world_id,
                "markdown": summary_markdown,
                "overview": overview.strip(),
                "genre": genre.strip(),
                "tone": tone.strip(),
                "rules": dedupe_strings(list(magic_or_tech_rules or [])),
                "conflicts": dedupe_strings(list(core_conflicts or [])),
                "now": _utc_now(),
            },
        )

    def upsert_source(self, doc: LoadedDocument, chunk_count: int) -> None:
        """Create or update a Source provenance node."""
        self._query(
            """
            MERGE (s:Source {id: $id})
            ON CREATE SET
                s.title = $title,
                s.source_type = $source_type,
                s.location = $location,
                s.content_hash = $content_hash,
                s.chunk_count = $chunk_count,
                s.world_summary = '',
                s.ingested_at = $now
            ON MATCH SET
                s.title = $title,
                s.location = $location,
                s.chunk_count = $chunk_count,
                s.ingested_at = $now
            """,
            {
                "id": doc.source_id,
                "title": doc.title,
                "source_type": doc.source_type,
                "location": doc.location,
                "content_hash": doc.content_hash,
                "chunk_count": chunk_count,
                "now": _utc_now(),
            },
        )

    def _get_node_props(self, label: str, node_id: str) -> dict[str, Any] | None:
        rows = self._query(
            f"MATCH (n:{label} {{id: $id}}) RETURN properties(n)",
            {"id": node_id},
        )
        if not rows or not rows[0][0]:
            return None
        return dict(rows[0][0])

    def upsert_character(
        self,
        char: ExtractedCharacter,
        resolved_id: str | None = None,
        canonical_name: str | None = None,
    ) -> str:
        """Insert or merge a Character node, combining lists and summaries."""
        now = _utc_now()
        name = (canonical_name or char.name).strip()
        norm = normalize_name(name)
        node_id = resolved_id or _make_id("chr")

        existing = self._get_node_props("Character", node_id) if resolved_id else None
        if existing:
            aliases = dedupe_strings(
                list(existing.get("aliases") or []) + char.aliases + ([char.name] if normalize_name(char.name) != normalize_name(existing.get("name", "")) else [])
            )
            # Remove canonical name from aliases
            final_name = str(existing.get("name") or name)
            aliases = [a for a in aliases if normalize_name(a) != normalize_name(final_name)]
            traits = dedupe_strings(list(existing.get("traits") or []) + char.traits)
            goals = dedupe_strings(list(existing.get("goals") or []) + char.goals)
            behaviors = dedupe_strings(
                list(existing.get("behavioral_tendencies") or []) + char.behavioral_tendencies
            )
            flaws = dedupe_strings(list(existing.get("flaws") or []) + char.flaws)
            voice_style = _merge_text(str(existing.get("voice_style") or ""), char.voice_style)
            arc_notes = _merge_text(str(existing.get("arc_notes") or ""), char.arc_notes)
            summary = _merge_text(str(existing.get("summary") or ""), char.summary)
            status = (
                char.status
                if char.status and char.status != "unknown"
                else str(existing.get("status") or "unknown")
            )
            self._query(
                """
                MATCH (c:Character {id: $id})
                SET c.aliases = $aliases,
                    c.summary = $summary,
                    c.traits = $traits,
                    c.goals = $goals,
                    c.behavioral_tendencies = $behaviors,
                    c.flaws = $flaws,
                    c.voice_style = $voice_style,
                    c.arc_notes = $arc_notes,
                    c.status = $status,
                    c.updated_at = $now
                """,
                {
                    "id": node_id,
                    "aliases": aliases,
                    "summary": summary,
                    "traits": traits,
                    "goals": goals,
                    "behaviors": behaviors,
                    "flaws": flaws,
                    "voice_style": voice_style,
                    "arc_notes": arc_notes,
                    "status": status,
                    "now": now,
                },
            )
            return node_id

        aliases = [a for a in dedupe_strings(char.aliases) if normalize_name(a) != norm]
        self._query(
            """
            CREATE (c:Character {
                id: $id,
                name: $name,
                normalized_name: $norm,
                aliases: $aliases,
                summary: $summary,
                traits: $traits,
                goals: $goals,
                behavioral_tendencies: $behaviors,
                flaws: $flaws,
                voice_style: $voice_style,
                arc_notes: $arc_notes,
                status: $status,
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": node_id,
                "name": name,
                "norm": norm,
                "aliases": aliases,
                "summary": char.summary.strip(),
                "traits": dedupe_strings(char.traits),
                "goals": dedupe_strings(char.goals),
                "behaviors": dedupe_strings(char.behavioral_tendencies),
                "flaws": dedupe_strings(char.flaws),
                "voice_style": char.voice_style.strip(),
                "arc_notes": char.arc_notes.strip(),
                "status": char.status.strip() or "unknown",
                "now": now,
            },
        )
        return node_id

    def upsert_organization(
        self,
        org: ExtractedOrganization,
        resolved_id: str | None = None,
        canonical_name: str | None = None,
    ) -> str:
        """Insert or merge an Organization node."""
        now = _utc_now()
        name = (canonical_name or org.name).strip()
        norm = normalize_name(name)
        node_id = resolved_id or _make_id("org")

        existing = self._get_node_props("Organization", node_id) if resolved_id else None
        if existing:
            final_name = str(existing.get("name") or name)
            aliases = dedupe_strings(
                list(existing.get("aliases") or []) + org.aliases + ([org.name] if normalize_name(org.name) != normalize_name(final_name) else [])
            )
            aliases = [a for a in aliases if normalize_name(a) != normalize_name(final_name)]
            goals = dedupe_strings(list(existing.get("goals") or []) + org.goals)
            summary = _merge_text(str(existing.get("summary") or ""), org.summary)
            structure = _merge_text(str(existing.get("structure") or ""), org.structure)
            org_type = (
                org.org_type
                if org.org_type and org.org_type != "organization"
                else str(existing.get("org_type") or "organization")
            )
            self._query(
                """
                MATCH (o:Organization {id: $id})
                SET o.aliases = $aliases,
                    o.org_type = $org_type,
                    o.summary = $summary,
                    o.goals = $goals,
                    o.structure = $structure,
                    o.updated_at = $now
                """,
                {
                    "id": node_id,
                    "aliases": aliases,
                    "org_type": org_type,
                    "summary": summary,
                    "goals": goals,
                    "structure": structure,
                    "now": now,
                },
            )
            return node_id

        aliases = [a for a in dedupe_strings(org.aliases) if normalize_name(a) != norm]
        self._query(
            """
            CREATE (o:Organization {
                id: $id,
                name: $name,
                normalized_name: $norm,
                aliases: $aliases,
                org_type: $org_type,
                summary: $summary,
                goals: $goals,
                structure: $structure,
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": node_id,
                "name": name,
                "norm": norm,
                "aliases": aliases,
                "org_type": org.org_type.strip() or "organization",
                "summary": org.summary.strip(),
                "goals": dedupe_strings(org.goals),
                "structure": org.structure.strip(),
                "now": now,
            },
        )
        return node_id

    def upsert_location(
        self,
        loc: ExtractedLocation,
        resolved_id: str | None = None,
        canonical_name: str | None = None,
    ) -> str:
        """Insert or merge a Location node."""
        now = _utc_now()
        name = (canonical_name or loc.name).strip()
        norm = normalize_name(name)
        node_id = resolved_id or _make_id("loc")

        existing = self._get_node_props("Location", node_id) if resolved_id else None
        if existing:
            final_name = str(existing.get("name") or name)
            aliases = dedupe_strings(
                list(existing.get("aliases") or []) + loc.aliases + ([loc.name] if normalize_name(loc.name) != normalize_name(final_name) else [])
            )
            aliases = [a for a in aliases if normalize_name(a) != normalize_name(final_name)]
            summary = _merge_text(str(existing.get("summary") or ""), loc.summary)
            atmosphere = _merge_text(str(existing.get("atmosphere") or ""), loc.atmosphere)
            location_type = (
                loc.location_type
                if loc.location_type and loc.location_type != "place"
                else str(existing.get("location_type") or "place")
            )
            self._query(
                """
                MATCH (l:Location {id: $id})
                SET l.aliases = $aliases,
                    l.location_type = $location_type,
                    l.summary = $summary,
                    l.atmosphere = $atmosphere,
                    l.updated_at = $now
                """,
                {
                    "id": node_id,
                    "aliases": aliases,
                    "location_type": location_type,
                    "summary": summary,
                    "atmosphere": atmosphere,
                    "now": now,
                },
            )
            return node_id

        aliases = [a for a in dedupe_strings(loc.aliases) if normalize_name(a) != norm]
        self._query(
            """
            CREATE (l:Location {
                id: $id,
                name: $name,
                normalized_name: $norm,
                aliases: $aliases,
                location_type: $location_type,
                summary: $summary,
                atmosphere: $atmosphere,
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": node_id,
                "name": name,
                "norm": norm,
                "aliases": aliases,
                "location_type": loc.location_type.strip() or "place",
                "summary": loc.summary.strip(),
                "atmosphere": loc.atmosphere.strip(),
                "now": now,
            },
        )
        return node_id

    def upsert_event(
        self,
        event: ExtractedEvent,
        resolved_id: str | None = None,
        canonical_name: str | None = None,
    ) -> str:
        """Insert or merge an Event node."""
        now = _utc_now()
        name = (canonical_name or event.name).strip()
        norm = normalize_name(name)
        node_id = resolved_id or _make_id("evt")

        existing = self._get_node_props("Event", node_id) if resolved_id else None
        if existing:
            summary = _merge_text(str(existing.get("summary") or ""), event.summary)
            timeframe = _merge_text(str(existing.get("timeframe") or ""), event.timeframe)
            significance = _merge_text(str(existing.get("significance") or ""), event.significance)
            conflict_type = (
                event.conflict_type.strip()
                if event.conflict_type.strip()
                else str(existing.get("conflict_type") or "")
            )
            stakes = _merge_text(str(existing.get("stakes") or ""), event.stakes)
            causes = dedupe_strings(list(existing.get("causes") or []) + event.causes)
            consequences = dedupe_strings(
                list(existing.get("consequences") or []) + event.consequences
            )
            self._query(
                """
                MATCH (e:Event {id: $id})
                SET e.summary = $summary,
                    e.timeframe = $timeframe,
                    e.significance = $significance,
                    e.conflict_type = $conflict_type,
                    e.stakes = $stakes,
                    e.causes = $causes,
                    e.consequences = $consequences,
                    e.updated_at = $now
                """,
                {
                    "id": node_id,
                    "summary": summary,
                    "timeframe": timeframe,
                    "significance": significance,
                    "conflict_type": conflict_type,
                    "stakes": stakes,
                    "causes": causes,
                    "consequences": consequences,
                    "now": now,
                },
            )
            return node_id

        self._query(
            """
            CREATE (e:Event {
                id: $id,
                name: $name,
                normalized_name: $norm,
                aliases: [],
                summary: $summary,
                timeframe: $timeframe,
                significance: $significance,
                conflict_type: $conflict_type,
                stakes: $stakes,
                causes: $causes,
                consequences: $consequences,
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": node_id,
                "name": name,
                "norm": norm,
                "summary": event.summary.strip(),
                "timeframe": event.timeframe.strip(),
                "significance": event.significance.strip(),
                "conflict_type": event.conflict_type.strip(),
                "stakes": event.stakes.strip(),
                "causes": dedupe_strings(event.causes),
                "consequences": dedupe_strings(event.consequences),
                "now": now,
            },
        )
        return node_id

    def upsert_world_element(
        self,
        element: ExtractedWorldElement,
        resolved_id: str | None = None,
        canonical_name: str | None = None,
    ) -> str:
        """Insert or merge a WorldElement node."""
        now = _utc_now()
        name = (canonical_name or element.name).strip()
        norm = normalize_name(name)
        node_id = resolved_id or _make_id("wld")

        existing = self._get_node_props("WorldElement", node_id) if resolved_id else None
        if existing:
            summary = _merge_text(str(existing.get("summary") or ""), element.summary)
            category = element.category.strip() or str(existing.get("category") or "theme")
            self._query(
                """
                MATCH (w:WorldElement {id: $id})
                SET w.category = $category,
                    w.summary = $summary,
                    w.updated_at = $now
                """,
                {
                    "id": node_id,
                    "category": category,
                    "summary": summary,
                    "now": now,
                },
            )
            return node_id

        self._query(
            """
            CREATE (w:WorldElement {
                id: $id,
                name: $name,
                normalized_name: $norm,
                aliases: [],
                category: $category,
                summary: $summary,
                created_at: $now,
                updated_at: $now
            })
            """,
            {
                "id": node_id,
                "name": name,
                "norm": norm,
                "category": element.category.strip() or "theme",
                "summary": element.summary.strip(),
                "now": now,
            },
        )
        return node_id

    def upsert_story_relationship(
        self,
        source_id: str,
        source_label: str,
        target_id: str,
        target_label: str,
        rel: ExtractedRelationship,
        doc_source_id: str,
    ) -> str:
        """Upsert an emergent prototypical story-making relationship edge."""
        if source_id == target_id:
            return ""
        if source_label not in {"Character", "Organization"} or target_label not in {
            "Character",
            "Organization",
        }:
            return ""
        rel_label = sanitize_rel_type(rel.relationship_type)
        now = _utc_now()
        self._query(
            f"""
            MATCH (a:{source_label} {{id: $src_id}}), (b:{target_label} {{id: $tgt_id}})
            MERGE (a)-[r:{rel_label}]->(b)
            ON CREATE SET
                r.description = $description,
                r.strength = $strength,
                r.sentiment = $sentiment,
                r.status = $status,
                r.evidence_quote = $evidence_quote,
                r.source_id = $doc_source_id,
                r.updated_at = $now
            ON MATCH SET
                r.description = CASE
                    WHEN $description <> '' THEN $description
                    ELSE r.description
                END,
                r.strength = CASE
                    WHEN $strength > coalesce(r.strength, 0) THEN $strength
                    ELSE r.strength
                END,
                r.sentiment = $sentiment,
                r.status = $status,
                r.evidence_quote = CASE
                    WHEN $evidence_quote <> '' THEN $evidence_quote
                    ELSE r.evidence_quote
                END,
                r.source_id = $doc_source_id,
                r.updated_at = $now
            """,
            {
                "src_id": source_id,
                "tgt_id": target_id,
                "description": rel.description.strip(),
                "strength": rel.strength,
                "sentiment": rel.sentiment,
                "status": rel.status,
                "evidence_quote": rel.evidence_quote.strip()[:300],
                "doc_source_id": doc_source_id,
                "now": now,
            },
        )
        return rel_label

    def upsert_classification(
        self,
        character_id: str,
        classification: CharacterClassification,
        doc_source_id: str,
    ) -> None:
        """Upsert emergent SocietyType -> Archetype nodes and link to a Character."""
        soc_name = classification.society_type.strip()
        arch_name = classification.archetype.strip()
        if not soc_name or not arch_name:
            return
        soc_norm = normalize_name(soc_name)
        arch_norm = normalize_name(arch_name)
        now = _utc_now()

        self._query(
            """
            MERGE (a:Archetype {normalized_name: $arch_norm})
            ON CREATE SET
                a.name = $arch_name,
                a.description = $arch_desc,
                a.created_at = $now,
                a.updated_at = $now
            ON MATCH SET
                a.description = CASE
                    WHEN coalesce(a.description, '') = '' AND $arch_desc <> '' THEN $arch_desc
                    ELSE a.description
                END,
                a.updated_at = $now
            MERGE (s:SocietyType {normalized_name: $soc_norm})
            ON CREATE SET
                s.name = $soc_name,
                s.description = $soc_desc,
                s.created_at = $now,
                s.updated_at = $now
            ON MATCH SET
                s.description = CASE
                    WHEN coalesce(s.description, '') = '' AND $soc_desc <> '' THEN $soc_desc
                    ELSE s.description
                END,
                s.updated_at = $now
            MERGE (s)-[:GROUPED_AS]->(a)
            WITH s
            MATCH (c:Character {id: $char_id})
            MERGE (c)-[r:HAS_SOCIETY_TYPE]->(s)
            ON CREATE SET
                r.is_primary = $is_primary,
                r.rationale = $rationale,
                r.source_id = $source_id,
                r.updated_at = $now
            ON MATCH SET
                r.is_primary = CASE WHEN $is_primary THEN true ELSE r.is_primary END,
                r.rationale = CASE WHEN $rationale <> '' THEN $rationale ELSE r.rationale END,
                r.source_id = $source_id,
                r.updated_at = $now
            """,
            {
                "arch_norm": arch_norm,
                "arch_name": arch_name,
                "arch_desc": classification.archetype_description.strip(),
                "soc_norm": soc_norm,
                "soc_name": soc_name,
                "soc_desc": classification.society_type_description.strip(),
                "char_id": character_id,
                "is_primary": classification.is_primary,
                "rationale": classification.rationale.strip(),
                "source_id": doc_source_id,
                "now": now,
            },
        )

    def link_entity_to_source(
        self,
        label: str,
        entity_id: str,
        source_id: str,
        chunk_index: int,
    ) -> None:
        """Link an entity node to its provenance Source node."""
        if label not in ENTITY_LABELS:
            return
        self._query(
            f"""
            MATCH (e:{label} {{id: $eid}}), (s:Source {{id: $sid}})
            MERGE (e)-[r:MENTIONED_IN]->(s)
            ON CREATE SET r.mentions = 1, r.first_chunk = $chunk_index
            ON MATCH SET r.mentions = coalesce(r.mentions, 0) + 1
            """,
            {"eid": entity_id, "sid": source_id, "chunk_index": chunk_index},
        )

    def link_participant_to_event(
        self,
        entity_label: str,
        entity_id: str,
        event_id: str,
        role: str,
        source_id: str,
    ) -> None:
        if entity_label not in {"Character", "Organization"}:
            return
        self._query(
            f"""
            MATCH (e:{entity_label} {{id: $eid}}), (ev:Event {{id: $evid}})
            MERGE (e)-[r:PARTICIPATED_IN]->(ev)
            SET r.role = $role, r.source_id = $source_id
            """,
            {
                "eid": entity_id,
                "evid": event_id,
                "role": role.strip() or "participant",
                "source_id": source_id,
            },
        )

    def link_event_to_location(self, event_id: str, location_id: str, source_id: str) -> None:
        self._query(
            """
            MATCH (ev:Event {id: $evid}), (l:Location {id: $lid})
            MERGE (ev)-[r:OCCURRED_AT]->(l)
            SET r.source_id = $source_id
            """,
            {"evid": event_id, "lid": location_id, "source_id": source_id},
        )

    def link_event_causality(
        self,
        source_event_id: str,
        target_event_id: str,
        *,
        relation: Literal["LEADS_TO", "TRIGGERED_BY"] = "LEADS_TO",
        explanation: str = "",
        source_id: str = "",
    ) -> None:
        """Create a causal edge between two Event nodes."""
        if source_event_id == target_event_id:
            return
        if relation == "TRIGGERED_BY":
            # Normalize direction to cause -[:LEADS_TO]-> effect while keeping explanation
            cause_id, effect_id = target_event_id, source_event_id
        else:
            cause_id, effect_id = source_event_id, target_event_id
        self._query(
            """
            MATCH (a:Event {id: $cause}), (b:Event {id: $effect})
            MERGE (a)-[r:LEADS_TO]->(b)
            SET r.explanation = CASE WHEN $explanation <> '' THEN $explanation ELSE coalesce(r.explanation, '') END,
                r.source_id = $source_id
            """,
            {
                "cause": cause_id,
                "effect": effect_id,
                "explanation": explanation.strip(),
                "source_id": source_id,
            },
        )

    def link_entity_to_location(
        self,
        entity_label: str,
        entity_id: str,
        location_id: str,
        source_id: str,
    ) -> None:
        if entity_label not in {"Character", "Organization"}:
            return
        self._query(
            f"""
            MATCH (e:{entity_label} {{id: $eid}}), (l:Location {{id: $lid}})
            MERGE (e)-[r:LOCATED_IN]->(l)
            SET r.source_id = $source_id
            """,
            {"eid": entity_id, "lid": location_id, "source_id": source_id},
        )

    # -----------------------------------------------------------------------
    # Queries for Summaries & CLI
    # -----------------------------------------------------------------------

    def find_entity_id(self, label: str, name_or_id: str) -> str | None:
        """Resolve an entity's ID by exact ID, normalized name, or alias."""
        if label not in ENTITY_LABELS:
            raise ValueError(f"Unsupported entity label: {label}")
        query = name_or_id.strip()
        norm = normalize_name(query)
        rows = self._query(
            f"""
            MATCH (n:{label})
            WHERE n.id = $raw OR n.normalized_name = $norm
            RETURN n.id LIMIT 1
            """,
            {"raw": query, "norm": norm},
        )
        if rows:
            return str(rows[0][0])

        # Fallback: check aliases in Python for case/punctuation normalization
        for ent in self.list_entities_for_resolution(label):
            if any(normalize_name(a) == norm for a in ent["aliases"]):
                return str(ent["id"])
            if norm and norm in ent["normalized_name"]:
                return str(ent["id"])
        return None

    def get_character_dossier(self, name_or_id: str) -> dict[str, Any] | None:
        """Fetch full structured graph context for a character."""
        char_id = self.find_entity_id("Character", name_or_id)
        if not char_id:
            return None

        props = self._get_node_props("Character", char_id)
        if not props:
            return None

        tax_rows = self._query(
            """
            MATCH (c:Character {id: $id})-[r:HAS_SOCIETY_TYPE]->(s:SocietyType)
            OPTIONAL MATCH (s)-[:GROUPED_AS]->(a:Archetype)
            RETURN s.name, s.description, a.name, a.description, r.is_primary, r.rationale
            """,
            {"id": char_id},
        )
        classifications = [
            {
                "society_type": str(r[0] or ""),
                "society_type_description": str(r[1] or ""),
                "archetype": str(r[2] or ""),
                "archetype_description": str(r[3] or ""),
                "is_primary": bool(r[4]),
                "rationale": str(r[5] or ""),
            }
            for r in tax_rows
        ]

        out_rels = self._query(
            """
            MATCH (c:Character {id: $id})-[r]->(t)
            WHERE NOT type(r) IN $structural
            RETURN type(r), labels(t)[0], t.name, r.description, r.strength, r.sentiment, r.status, r.evidence_quote
            """,
            {"id": char_id, "structural": list(STRUCTURAL_EDGE_TYPES)},
        )
        in_rels = self._query(
            """
            MATCH (s)-[r]->(c:Character {id: $id})
            WHERE NOT type(r) IN $structural
            RETURN type(r), labels(s)[0], s.name, r.description, r.strength, r.sentiment, r.status, r.evidence_quote
            """,
            {"id": char_id, "structural": list(STRUCTURAL_EDGE_TYPES)},
        )

        relationships = [
            {
                "direction": "outgoing",
                "type": str(r[0]),
                "other_label": str(r[1] or ""),
                "other_name": str(r[2] or ""),
                "description": str(r[3] or ""),
                "strength": r[4],
                "sentiment": str(r[5] or ""),
                "status": str(r[6] or ""),
                "evidence_quote": str(r[7] or ""),
            }
            for r in out_rels
        ] + [
            {
                "direction": "incoming",
                "type": str(r[0]),
                "other_label": str(r[1] or ""),
                "other_name": str(r[2] or ""),
                "description": str(r[3] or ""),
                "strength": r[4],
                "sentiment": str(r[5] or ""),
                "status": str(r[6] or ""),
                "evidence_quote": str(r[7] or ""),
            }
            for r in in_rels
        ]

        event_rows = self._query(
            """
            MATCH (c:Character {id: $id})-[r:PARTICIPATED_IN]->(ev:Event)
            RETURN ev.name, ev.summary, ev.timeframe, r.role
            """,
            {"id": char_id},
        )
        events = [
            {
                "name": str(r[0] or ""),
                "summary": str(r[1] or ""),
                "timeframe": str(r[2] or ""),
                "role": str(r[3] or ""),
            }
            for r in event_rows
        ]

        loc_rows = self._query(
            "MATCH (c:Character {id: $id})-[:LOCATED_IN]->(l:Location) RETURN l.name, l.location_type",
            {"id": char_id},
        )
        locations = [{"name": str(r[0] or ""), "location_type": str(r[1] or "")} for r in loc_rows]

        src_rows = self._query(
            "MATCH (c:Character {id: $id})-[r:MENTIONED_IN]->(s:Source) RETURN s.id, s.title, s.location, r.mentions",
            {"id": char_id},
        )
        sources = [
            {
                "id": str(r[0] or ""),
                "title": str(r[1] or ""),
                "location": str(r[2] or ""),
                "mentions": int(r[3] or 1),
            }
            for r in src_rows
        ]

        world_rows = self._query(
            "MATCH (c:Character {id: $id})-[:BELONGS_TO_WORLD]->(w:World) RETURN w.id, w.name, w.origin",
            {"id": char_id},
        )
        worlds = [
            {"id": str(r[0] or ""), "name": str(r[1] or ""), "origin": str(r[2] or "ingested")}
            for r in world_rows
        ]

        return {
            "character": props,
            "classifications": classifications,
            "relationships": relationships,
            "events": events,
            "locations": locations,
            "sources": sources,
            "worlds": worlds,
        }

    def get_event_dossier(self, name_or_id: str) -> dict[str, Any] | None:
        """Fetch full structured graph context for an Event including participants and causal chains."""
        ev_id = self.find_entity_id("Event", name_or_id)
        if not ev_id:
            return None
        props = self._get_node_props("Event", ev_id)
        if not props:
            return None

        part_rows = self._query(
            """
            MATCH (a)-[r:PARTICIPATED_IN]->(ev:Event {id: $id})
            RETURN labels(a)[0], a.id, a.name, r.role
            """,
            {"id": ev_id},
        )
        participants = [
            {
                "label": str(r[0] or ""),
                "id": str(r[1] or ""),
                "name": str(r[2] or ""),
                "role": str(r[3] or "participant"),
            }
            for r in part_rows
        ]
        loc_rows = self._query(
            "MATCH (ev:Event {id: $id})-[:OCCURRED_AT]->(l:Location) RETURN l.id, l.name, l.location_type, l.atmosphere",
            {"id": ev_id},
        )
        locations = [
            {
                "id": str(r[0] or ""),
                "name": str(r[1] or ""),
                "location_type": str(r[2] or ""),
                "atmosphere": str(r[3] or ""),
            }
            for r in loc_rows
        ]
        leads_rows = self._query(
            "MATCH (ev:Event {id: $id})-[r:LEADS_TO]->(nxt:Event) RETURN nxt.id, nxt.name, r.explanation",
            {"id": ev_id},
        )
        triggered_rows = self._query(
            "MATCH (prev:Event)-[r:LEADS_TO]->(ev:Event {id: $id}) RETURN prev.id, prev.name, r.explanation",
            {"id": ev_id},
        )
        world_rows = self._query(
            "MATCH (ev:Event {id: $id})-[:BELONGS_TO_WORLD]->(w:World) RETURN w.id, w.name",
            {"id": ev_id},
        )
        return {
            "event": props,
            "participants": participants,
            "locations": locations,
            "leads_to": [
                {"id": str(r[0] or ""), "name": str(r[1] or ""), "explanation": str(r[2] or "")}
                for r in leads_rows
            ],
            "triggered_by": [
                {"id": str(r[0] or ""), "name": str(r[1] or ""), "explanation": str(r[2] or "")}
                for r in triggered_rows
            ],
            "worlds": [{"id": str(r[0] or ""), "name": str(r[1] or "")} for r in world_rows],
        }

    def get_entity_detail(self, label: str, name_or_id: str) -> dict[str, Any] | None:
        """Fetch a rich detail payload for any World or entity label (for CLI/Web Studio)."""
        if label == "World":
            w = self.find_world(name_or_id)
            if not w:
                return None
            return self.get_world_snapshot(world_id=str(w["id"]))
        if label == "Character":
            return self.get_character_dossier(name_or_id)
        if label == "Event":
            return self.get_event_dossier(name_or_id)
        if label not in ENTITY_LABELS:
            raise ValueError(f"Unsupported entity label: {label}")
        eid = self.find_entity_id(label, name_or_id)
        if not eid:
            return None
        props = self._get_node_props(label, eid)
        if not props:
            return None
        world_rows = self._query(
            f"MATCH (n:{label} {{id: $id}})-[:BELONGS_TO_WORLD]->(w:World) RETURN w.id, w.name",
            {"id": eid},
        )
        src_rows = self._query(
            f"MATCH (n:{label} {{id: $id}})-[:MENTIONED_IN]->(s:Source) RETURN s.id, s.title",
            {"id": eid},
        )
        return {
            "label": label,
            "entity": props,
            "worlds": [{"id": str(r[0] or ""), "name": str(r[1] or "")} for r in world_rows],
            "sources": [{"id": str(r[0] or ""), "title": str(r[1] or "")} for r in src_rows],
        }

    def update_character_synthesis(
        self,
        char_id: str,
        summary: str,
        archetype_profile: str,
        behavioral_profile: str,
        key_relationships_overview: str,
    ) -> None:
        """Persist synthesized dossier fields back onto a Character node."""
        self._query(
            """
            MATCH (c:Character {id: $id})
            SET c.summary = $summary,
                c.archetype_profile = $archetype_profile,
                c.behavioral_profile = $behavioral_profile,
                c.key_relationships_overview = $key_relationships_overview,
                c.updated_at = $now
            """,
            {
                "id": char_id,
                "summary": summary.strip(),
                "archetype_profile": archetype_profile.strip(),
                "behavioral_profile": behavioral_profile.strip(),
                "key_relationships_overview": key_relationships_overview.strip(),
                "now": _utc_now(),
            },
        )

    def find_source(self, source_query: str) -> dict[str, Any] | None:
        """Find a Source node by ID or title substring."""
        q = source_query.strip()
        rows = self._query(
            "MATCH (s:Source) WHERE s.id = $q OR toLower(s.title) CONTAINS toLower($q) RETURN properties(s) LIMIT 1",
            {"q": q},
        )
        return dict(rows[0][0]) if rows and rows[0][0] else None

    def get_world_snapshot(
        self,
        source_id: str | None = None,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch structured world data globally, scoped to a World, or scoped to a single Source."""
        world_props: dict[str, Any] | None = None
        if world_id:
            w_rows = self._query(
                "MATCH (w:World {id: $wid}) RETURN properties(w) LIMIT 1",
                {"wid": world_id},
            )
            world_props = dict(w_rows[0][0]) if w_rows and w_rows[0][0] else None
            src_rows = self._query(
                "MATCH (s:Source)-[:BELONGS_TO_WORLD]->(:World {id: $wid}) RETURN properties(s) ORDER BY s.ingested_at DESC",
                {"wid": world_id},
            )
            sources = [dict(r[0]) for r in src_rows if r[0]]
            params: dict[str, Any] = {"wid": world_id}
        elif source_id:
            src_rows = self._query(
                "MATCH (s:Source {id: $sid}) RETURN properties(s)",
                {"sid": source_id},
            )
            sources = [dict(r[0]) for r in src_rows if r[0]]
            params = {"sid": source_id}
        else:
            src_rows = self._query("MATCH (s:Source) RETURN properties(s) ORDER BY s.ingested_at DESC")
            sources = [dict(r[0]) for r in src_rows if r[0]]
            params = {}

        def _fetch(label: str, limit: int = 35) -> list[dict[str, Any]]:
            if world_id:
                rows = self._query(
                    f"MATCH (n:{label})-[:BELONGS_TO_WORLD]->(:World {{id: $wid}}) RETURN properties(n) LIMIT {limit}",
                    params,
                )
            elif source_id:
                rows = self._query(
                    f"MATCH (n:{label})-[:MENTIONED_IN]->(:Source {{id: $sid}}) RETURN properties(n) LIMIT {limit}",
                    params,
                )
            else:
                rows = self._query(f"MATCH (n:{label}) RETURN properties(n) LIMIT {limit}")
            return [dict(r[0]) for r in rows if r[0]]

        if world_id:
            arch_rows = self._query(
                """
                MATCH (c:Character)-[:BELONGS_TO_WORLD]->(:World {id: $wid})
                MATCH (c)-[:HAS_SOCIETY_TYPE]->(s:SocietyType)-[:GROUPED_AS]->(a:Archetype)
                RETURN a.name, s.name, count(DISTINCT c) AS cnt
                ORDER BY cnt DESC LIMIT 30
                """,
                params,
            )
        elif source_id:
            arch_rows = self._query(
                """
                MATCH (c:Character)-[:MENTIONED_IN]->(:Source {id: $sid})
                MATCH (c)-[:HAS_SOCIETY_TYPE]->(s:SocietyType)-[:GROUPED_AS]->(a:Archetype)
                RETURN a.name, s.name, count(DISTINCT c) AS cnt
                ORDER BY cnt DESC LIMIT 30
                """,
                params,
            )
        else:
            arch_rows = self._query(
                """
                MATCH (c:Character)-[:HAS_SOCIETY_TYPE]->(s:SocietyType)-[:GROUPED_AS]->(a:Archetype)
                RETURN a.name, s.name, count(DISTINCT c) AS cnt
                ORDER BY cnt DESC LIMIT 30
                """
            )

        cached_summary = ""
        if world_id and world_props:
            cached_summary = str(world_props.get("world_summary") or "")
        elif source_id and sources:
            cached_summary = str(sources[0].get("world_summary") or "")
        elif not source_id and not world_id:
            cached_summary = self.get_global_world_summary() or ""

        return {
            "world": world_props,
            "sources": sources,
            "characters": _fetch("Character", 30),
            "organizations": _fetch("Organization", 25),
            "locations": _fetch("Location", 25),
            "events": _fetch("Event", 25),
            "world_elements": _fetch("WorldElement", 30),
            "archetype_distribution": [
                {"archetype": str(r[0]), "society_type": str(r[1]), "count": int(r[2])}
                for r in arch_rows
            ],
            "cached_world_summary": cached_summary,
        }

    def get_subgraph_for_selection(
        self,
        *,
        world_ids: list[str] | None = None,
        character_ids: list[str] | None = None,
        event_ids: list[str] | None = None,
        location_ids: list[str] | None = None,
        organization_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Assemble full structured dossiers & pairwise edges for a user's Story Basket."""
        worlds_data: list[dict[str, Any]] = []
        for wid in world_ids or []:
            w = self.find_world(wid)
            if w:
                worlds_data.append(self.get_world_snapshot(world_id=str(w["id"])))

        characters_data: list[dict[str, Any]] = []
        resolved_char_ids: list[str] = []
        for cid in character_ids or []:
            dossier = self.get_character_dossier(cid)
            if dossier:
                characters_data.append(dossier)
                resolved_char_ids.append(str(dossier["character"]["id"]))

        events_data: list[dict[str, Any]] = []
        for eid in event_ids or []:
            ev = self.get_event_dossier(eid)
            if ev:
                events_data.append(ev)

        locations_data: list[dict[str, Any]] = []
        for lid in location_ids or []:
            detail = self.get_entity_detail("Location", lid)
            if detail and detail.get("entity"):
                locations_data.append(detail["entity"])

        orgs_data: list[dict[str, Any]] = []
        for oid in organization_ids or []:
            detail = self.get_entity_detail("Organization", oid)
            if detail and detail.get("entity"):
                orgs_data.append(detail["entity"])

        # Highlight direct relationships between any two picked characters
        pairwise_rels: list[dict[str, Any]] = []
        if len(resolved_char_ids) >= 2:
            rows = self._query(
                """
                MATCH (a:Character)-[r]->(b:Character)
                WHERE a.id IN $ids AND b.id IN $ids AND NOT type(r) IN $structural
                RETURN a.name, type(r), b.name, r.description, r.strength, r.sentiment, r.status
                """,
                {"ids": resolved_char_ids, "structural": list(STRUCTURAL_EDGE_TYPES)},
            )
            pairwise_rels = [
                {
                    "source": str(r[0] or ""),
                    "type": str(r[1] or ""),
                    "target": str(r[2] or ""),
                    "description": str(r[3] or ""),
                    "strength": r[4],
                    "sentiment": str(r[5] or ""),
                    "status": str(r[6] or ""),
                }
                for r in rows
            ]

        return {
            "worlds": worlds_data,
            "characters": characters_data,
            "events": events_data,
            "locations": locations_data,
            "organizations": orgs_data,
            "pairwise_relationships": pairwise_rels,
        }

    def list_searchable_documents(self, *, world_id: str | None = None) -> list[dict[str, Any]]:
        """Return flattened text cards for Worlds and entities for HybridSearchIndex indexing."""
        docs: list[dict[str, Any]] = []

        # Worlds
        if world_id:
            w_rows = self._query(
                "MATCH (w:World {id: $wid}) RETURN properties(w)",
                {"wid": world_id},
            )
        else:
            w_rows = self._query("MATCH (w:World) RETURN properties(w)")
        for row in w_rows:
            if not row or not row[0]:
                continue
            w = dict(row[0])
            text_parts = [
                str(w.get("name") or ""),
                str(w.get("genre") or ""),
                str(w.get("tone") or ""),
                str(w.get("summary") or ""),
                " ".join(w.get("magic_or_tech_rules") or []),
                " ".join(w.get("core_conflicts") or []),
            ]
            docs.append(
                {
                    "id": str(w["id"]),
                    "label": "World",
                    "name": str(w.get("name") or ""),
                    "world_id": str(w["id"]),
                    "world_name": str(w.get("name") or ""),
                    "origin": str(w.get("origin") or "ingested"),
                    "summary": str(w.get("summary") or ""),
                    "tags": dedupe_strings(
                        [str(w.get("genre") or ""), str(w.get("tone") or ""), str(w.get("origin") or "")]
                    ),
                    "archetypes": [],
                    "society_types": [],
                    "searchable_text": " | ".join(p for p in text_parts if p).strip(),
                    "props": w,
                }
            )

        # Characters (enriched with archetype, society types, traits, flaws, goals, world)
        w_match = (
            "MATCH (c:Character)-[:BELONGS_TO_WORLD]->(w:World {id: $wid})"
            if world_id
            else "MATCH (c:Character) OPTIONAL MATCH (c)-[:BELONGS_TO_WORLD]->(w:World)"
        )
        c_rows = self._query(
            f"""
            {w_match}
            OPTIONAL MATCH (c)-[:HAS_SOCIETY_TYPE]->(s:SocietyType)
            OPTIONAL MATCH (s)-[:GROUPED_AS]->(a:Archetype)
            RETURN properties(c), collect(DISTINCT w.id), collect(DISTINCT w.name),
                   collect(DISTINCT s.name), collect(DISTINCT a.name)
            """,
            {"wid": world_id} if world_id else {},
        )
        for row in c_rows:
            if not row or not row[0]:
                continue
            c = dict(row[0])
            wids = [str(x) for x in (row[1] or []) if x]
            wnames = [str(x) for x in (row[2] or []) if x]
            socs = [str(x) for x in (row[3] or []) if x]
            archs = [str(x) for x in (row[4] or []) if x]
            text_parts = [
                str(c.get("name") or ""),
                " ".join(c.get("aliases") or []),
                str(c.get("summary") or ""),
                " ".join(c.get("traits") or []),
                " ".join(c.get("flaws") or []),
                " ".join(c.get("goals") or []),
                " ".join(c.get("behavioral_tendencies") or []),
                str(c.get("voice_style") or ""),
                " ".join(socs),
                " ".join(archs),
                " ".join(wnames),
            ]
            docs.append(
                {
                    "id": str(c["id"]),
                    "label": "Character",
                    "name": str(c.get("name") or ""),
                    "world_id": wids[0] if wids else "",
                    "world_name": wnames[0] if wnames else "",
                    "summary": str(c.get("summary") or ""),
                    "tags": dedupe_strings(list(c.get("traits") or [])[:6] + archs + socs),
                    "archetypes": archs,
                    "society_types": socs,
                    "searchable_text": " | ".join(p for p in text_parts if p).strip(),
                    "props": c,
                }
            )

        # Other entity labels (Event, Location, Organization, WorldElement)
        for label in ("Event", "Location", "Organization", "WorldElement"):
            lw_match = (
                f"MATCH (n:{label})-[:BELONGS_TO_WORLD]->(w:World {{id: $wid}})"
                if world_id
                else f"MATCH (n:{label}) OPTIONAL MATCH (n)-[:BELONGS_TO_WORLD]->(w:World)"
            )
            e_rows = self._query(
                f"{lw_match} RETURN properties(n), collect(DISTINCT w.id), collect(DISTINCT w.name)",
                {"wid": world_id} if world_id else {},
            )
            for row in e_rows:
                if not row or not row[0]:
                    continue
                props = dict(row[0])
                wids = [str(x) for x in (row[1] or []) if x]
                wnames = [str(x) for x in (row[2] or []) if x]
                extra_fields = [
                    str(props.get("conflict_type") or ""),
                    str(props.get("stakes") or ""),
                    str(props.get("significance") or ""),
                    str(props.get("atmosphere") or ""),
                    str(props.get("location_type") or ""),
                    str(props.get("org_type") or ""),
                    str(props.get("category") or ""),
                    " ".join(props.get("goals") or []),
                    " ".join(props.get("causes") or []),
                    " ".join(props.get("consequences") or []),
                ]
                text_parts = [
                    str(props.get("name") or ""),
                    str(props.get("summary") or ""),
                    *extra_fields,
                    " ".join(wnames),
                ]
                tags = dedupe_strings(
                    [
                        str(props.get("conflict_type") or ""),
                        str(props.get("location_type") or ""),
                        str(props.get("org_type") or ""),
                        str(props.get("category") or ""),
                        str(props.get("timeframe") or ""),
                    ]
                )
                docs.append(
                    {
                        "id": str(props["id"]),
                        "label": label,
                        "name": str(props.get("name") or ""),
                        "world_id": wids[0] if wids else "",
                        "world_name": wnames[0] if wnames else "",
                        "summary": str(props.get("summary") or ""),
                        "tags": tags,
                        "archetypes": [],
                        "society_types": [],
                        "searchable_text": " | ".join(p for p in text_parts if p).strip(),
                        "props": props,
                    }
                )

        return docs

    def update_source_world_summary(self, source_id: str, summary_markdown: str) -> None:
        self._query(
            "MATCH (s:Source {id: $sid}) SET s.world_summary = $summary",
            {"sid": source_id, "summary": summary_markdown},
        )

    def get_global_world_summary(self) -> str | None:
        rows = self._query("MATCH (w:WorldOverview {id: 'global'}) RETURN w.summary LIMIT 1")
        if rows and rows[0][0]:
            return str(rows[0][0])
        return None

    def set_global_world_summary(self, summary_markdown: str) -> None:
        self._query(
            """
            MERGE (w:WorldOverview {id: 'global'})
            SET w.summary = $summary, w.updated_at = $now
            """,
            {"summary": summary_markdown, "now": _utc_now()},
        )

    def list_nodes(
        self,
        kind: str,
        limit: int = 50,
        *,
        world_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List graph nodes for CLI inspection (optionally scoped to a World)."""
        mapping = {
            "worlds": "World",
            "characters": "Character",
            "organizations": "Organization",
            "locations": "Location",
            "events": "Event",
            "world-elements": "WorldElement",
            "archetypes": "Archetype",
            "society-types": "SocietyType",
            "sources": "Source",
        }
        label = mapping.get(kind.lower())
        if not label:
            raise ValueError(f"Unknown list kind '{kind}'. Choose from: {', '.join(mapping)}")

        if label == "World":
            rows = self._query(
                """
                MATCH (w:World)
                OPTIONAL MATCH (s:Source)-[:BELONGS_TO_WORLD]->(w)
                OPTIONAL MATCH (c:Character)-[:BELONGS_TO_WORLD]->(w)
                OPTIONAL MATCH (ev:Event)-[:BELONGS_TO_WORLD]->(w)
                RETURN w.id, w.name, w.origin, w.genre, w.tone,
                       count(DISTINCT s), count(DISTINCT c), count(DISTINCT ev), w.summary
                ORDER BY w.name LIMIT $limit
                """,
                {"limit": limit},
            )
            return [
                {
                    "id": str(r[0]),
                    "name": str(r[1]),
                    "origin": str(r[2] or "ingested"),
                    "genre": str(r[3] or ""),
                    "tone": str(r[4] or ""),
                    "source_count": int(r[5] or 0),
                    "character_count": int(r[6] or 0),
                    "event_count": int(r[7] or 0),
                    "summary": str(r[8] or ""),
                }
                for r in rows
            ]

        if label == "Character":
            match_clause = (
                "MATCH (c:Character)-[:BELONGS_TO_WORLD]->(w:World {id: $wid})"
                if world_id
                else "MATCH (c:Character) OPTIONAL MATCH (c)-[:BELONGS_TO_WORLD]->(w:World)"
            )
            params: dict[str, Any] = {"limit": limit}
            if world_id:
                params["wid"] = world_id
            rows = self._query(
                f"""
                {match_clause}
                OPTIONAL MATCH (c)-[:HAS_SOCIETY_TYPE]->(s:SocietyType)
                OPTIONAL MATCH (s)-[:GROUPED_AS]->(a:Archetype)
                RETURN c.id, c.name, c.status, collect(DISTINCT s.name), collect(DISTINCT a.name),
                       c.summary, collect(DISTINCT w.name)
                ORDER BY c.name LIMIT $limit
                """,
                params,
            )
            return [
                {
                    "id": str(r[0]),
                    "name": str(r[1]),
                    "status": str(r[2] or ""),
                    "society_types": [str(x) for x in (r[3] or []) if x],
                    "archetypes": [str(x) for x in (r[4] or []) if x],
                    "summary": str(r[5] or ""),
                    "worlds": [str(x) for x in (r[6] or []) if x],
                }
                for r in rows
            ]

        if label == "SocietyType":
            rows = self._query(
                """
                MATCH (s:SocietyType)
                OPTIONAL MATCH (s)-[:GROUPED_AS]->(a:Archetype)
                OPTIONAL MATCH (c:Character)-[:HAS_SOCIETY_TYPE]->(s)
                RETURN s.name, a.name, count(DISTINCT c), s.description
                ORDER BY count(DISTINCT c) DESC, s.name LIMIT $limit
                """,
                {"limit": limit},
            )
            return [
                {
                    "name": str(r[0]),
                    "archetype": str(r[1] or ""),
                    "character_count": int(r[2] or 0),
                    "description": str(r[3] or ""),
                }
                for r in rows
            ]

        if label == "Archetype":
            rows = self._query(
                """
                MATCH (a:Archetype)
                OPTIONAL MATCH (s:SocietyType)-[:GROUPED_AS]->(a)
                OPTIONAL MATCH (c:Character)-[:HAS_SOCIETY_TYPE]->(s)
                RETURN a.name, count(DISTINCT s), count(DISTINCT c), a.description
                ORDER BY count(DISTINCT c) DESC, a.name LIMIT $limit
                """,
                {"limit": limit},
            )
            return [
                {
                    "name": str(r[0]),
                    "society_type_count": int(r[1] or 0),
                    "character_count": int(r[2] or 0),
                    "description": str(r[3] or ""),
                }
                for r in rows
            ]

        if world_id and label in (ENTITY_LABELS | {"Source"}):
            rows = self._query(
                f"""
                MATCH (n:{label})-[:BELONGS_TO_WORLD]->(:World {{id: $wid}})
                RETURN properties(n) ORDER BY coalesce(n.name, n.title) LIMIT $limit
                """,
                {"wid": world_id, "limit": limit},
            )
        else:
            rows = self._query(
                f"MATCH (n:{label}) RETURN properties(n) ORDER BY coalesce(n.name, n.title) LIMIT $limit",
                {"limit": limit},
            )
        return [dict(r[0]) for r in rows if r[0]]

    # -----------------------------------------------------------------------
    # Entity & Taxonomy Merging (pure OpenCypher, no APOC required)
    # -----------------------------------------------------------------------

    def merge_entities(self, label: str, source_query: str, target_query: str) -> tuple[str, str]:
        """Merge source entity node into target entity node, preserving properties and edges."""
        if label not in ENTITY_LABELS:
            raise ValueError(f"Unsupported entity label: {label}")
        src_id = self.find_entity_id(label, source_query)
        tgt_id = self.find_entity_id(label, target_query)
        if not src_id:
            raise ValueError(f"Source {label} not found: {source_query}")
        if not tgt_id:
            raise ValueError(f"Target {label} not found: {target_query}")
        if src_id == tgt_id:
            raise ValueError("Source and target resolve to the same node.")

        src_props = self._get_node_props(label, src_id) or {}
        tgt_props = self._get_node_props(label, tgt_id) or {}

        # Merge common properties
        tgt_name = str(tgt_props.get("name") or "")
        src_name = str(src_props.get("name") or "")
        merged_aliases = dedupe_strings(
            list(tgt_props.get("aliases") or [])
            + list(src_props.get("aliases") or [])
            + ([src_name] if src_name else [])
        )
        merged_aliases = [a for a in merged_aliases if normalize_name(a) != normalize_name(tgt_name)]
        merged_summary = _merge_text(
            str(tgt_props.get("summary") or ""), str(src_props.get("summary") or "")
        )

        update_params: dict[str, Any] = {
            "id": tgt_id,
            "aliases": merged_aliases,
            "summary": merged_summary,
            "now": _utc_now(),
        }
        set_clauses = [
            "n.aliases = $aliases",
            "n.summary = $summary",
            "n.updated_at = $now",
        ]
        for list_field in ("traits", "goals", "behavioral_tendencies", "flaws", "causes", "consequences"):
            if list_field in tgt_props or list_field in src_props:
                update_params[list_field] = dedupe_strings(
                    list(tgt_props.get(list_field) or []) + list(src_props.get(list_field) or [])
                )
                set_clauses.append(f"n.{list_field} = ${list_field}")

        self._query(
            f"MATCH (n:{label} {{id: $id}}) SET {', '.join(set_clauses)}",
            update_params,
        )

        # Rewire outgoing edges
        out_edges = self._query(
            f"""
            MATCH (s:{label} {{id: $src_id}})-[r]->(peer)
            RETURN type(r), properties(r), labels(peer)[0], coalesce(peer.id, peer.normalized_name),
                   CASE WHEN peer.id IS NOT NULL THEN 'id' ELSE 'normalized_name' END
            """,
            {"src_id": src_id},
        )
        for rel_type, rel_props, peer_label, peer_key, key_field in out_edges:
            if not peer_label or not peer_key:
                continue
            if peer_label == label and key_field == "id" and str(peer_key) == tgt_id:
                continue
            safe_rel = str(rel_type)
            self._query(
                f"""
                MATCH (t:{label} {{id: $tgt_id}}), (p:{peer_label} {{{key_field}: $peer_key}})
                MERGE (t)-[r:{safe_rel}]->(p)
                SET r += $props
                """,
                {
                    "tgt_id": tgt_id,
                    "peer_key": peer_key,
                    "props": dict(rel_props or {}),
                },
            )

        # Rewire incoming edges
        in_edges = self._query(
            f"""
            MATCH (peer)-[r]->(s:{label} {{id: $src_id}})
            RETURN type(r), properties(r), labels(peer)[0], coalesce(peer.id, peer.normalized_name),
                   CASE WHEN peer.id IS NOT NULL THEN 'id' ELSE 'normalized_name' END
            """,
            {"src_id": src_id},
        )
        for rel_type, rel_props, peer_label, peer_key, key_field in in_edges:
            if not peer_label or not peer_key:
                continue
            if peer_label == label and key_field == "id" and str(peer_key) == tgt_id:
                continue
            safe_rel = str(rel_type)
            self._query(
                f"""
                MATCH (p:{peer_label} {{{key_field}: $peer_key}}), (t:{label} {{id: $tgt_id}})
                MERGE (p)-[r:{safe_rel}]->(t)
                SET r += $props
                """,
                {
                    "tgt_id": tgt_id,
                    "peer_key": peer_key,
                    "props": dict(rel_props or {}),
                },
            )

        self._query(f"MATCH (s:{label} {{id: $src_id}}) DETACH DELETE s", {"src_id": src_id})
        return src_name or src_id, tgt_name or tgt_id

    def merge_taxonomy_nodes(
        self,
        label: Literal["SocietyType", "Archetype"],
        duplicate_name: str,
        canonical_name: str,
    ) -> bool:
        """Merge a duplicate SocietyType or Archetype into a canonical one."""
        dup_norm = normalize_name(duplicate_name)
        can_norm = normalize_name(canonical_name)
        if not dup_norm or not can_norm or dup_norm == can_norm:
            return False

        exists = self._query(
            f"MATCH (d:{label} {{normalized_name: $dup}}), (c:{label} {{normalized_name: $can}}) RETURN d.name, c.name",
            {"dup": dup_norm, "can": can_norm},
        )
        if not exists:
            return False

        if label == "SocietyType":
            self._query(
                """
                MATCH (ch:Character)-[r:HAS_SOCIETY_TYPE]->(d:SocietyType {normalized_name: $dup})
                MATCH (c:SocietyType {normalized_name: $can})
                MERGE (ch)-[nr:HAS_SOCIETY_TYPE]->(c)
                SET nr += properties(r)
                """,
                {"dup": dup_norm, "can": can_norm},
            )
            self._query(
                """
                MATCH (d:SocietyType {normalized_name: $dup})-[:GROUPED_AS]->(a:Archetype)
                MATCH (c:SocietyType {normalized_name: $can})
                MERGE (c)-[:GROUPED_AS]->(a)
                """,
                {"dup": dup_norm, "can": can_norm},
            )
        else:
            self._query(
                """
                MATCH (s:SocietyType)-[:GROUPED_AS]->(d:Archetype {normalized_name: $dup})
                MATCH (c:Archetype {normalized_name: $can})
                MERGE (s)-[:GROUPED_AS]->(c)
                """,
                {"dup": dup_norm, "can": can_norm},
            )

        self._query(
            f"MATCH (d:{label} {{normalized_name: $dup}}) DETACH DELETE d",
            {"dup": dup_norm},
        )
        return True
