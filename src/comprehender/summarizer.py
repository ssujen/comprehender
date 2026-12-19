"""Character and World dossier synthesis and Markdown rendering."""

from __future__ import annotations

import json
from typing import Any

from comprehender.extractor import build_language_instruction
from comprehender.graph import FalkorGraphStore
from comprehender.llm import StructuredLLM
from comprehender.models import CharacterSummaryOutput, WorldSummaryOutput


def render_character_markdown(dossier: dict[str, Any]) -> str:
    """Format a character graph dossier into clean Markdown."""
    c = dossier["character"]
    name = c.get("name", "Unknown Character")
    aliases = c.get("aliases") or []
    traits = c.get("traits") or []
    flaws = c.get("flaws") or []
    goals = c.get("goals") or []
    behaviors = c.get("behavioral_tendencies") or []
    voice_style = str(c.get("voice_style") or "").strip()
    arc_notes = str(c.get("arc_notes") or "").strip()

    lines: list[str] = [f"# Character Dossier: {name}", ""]
    if aliases:
        lines.append(f"**Aliases:** {', '.join(aliases)}")
    lines.append(f"**Status:** {c.get('status') or 'unknown'}")

    classifications = dossier.get("classifications") or []
    if classifications:
        cls_badges = []
        for item in classifications:
            tag = f"{item['society_type']} ({item['archetype']})" if item.get("archetype") else item["society_type"]
            if item.get("is_primary"):
                tag = f"**{tag}**"
            cls_badges.append(tag)
        lines.append(f"**Society Types & Archetypes:** {', '.join(cls_badges)}")
    lines.append("")

    if c.get("summary"):
        lines.extend(["## Summary", c["summary"], ""])
    if c.get("archetype_profile"):
        lines.extend(["## Archetype & Social Role", c["archetype_profile"], ""])
    if c.get("behavioral_profile"):
        lines.extend(["## Behavioral Profile", c["behavioral_profile"], ""])

    if traits or flaws or goals or behaviors or voice_style or arc_notes:
        lines.append("## Attributes")
        if traits:
            lines.append(f"- **Traits:** {', '.join(traits)}")
        if flaws:
            lines.append(f"- **Flaws & Weaknesses:** {', '.join(flaws)}")
        if goals:
            lines.append(f"- **Goals & Motivations:** {', '.join(goals)}")
        if behaviors:
            lines.append(f"- **Behavioral Tendencies:** {', '.join(behaviors)}")
        if voice_style:
            lines.append(f"- **Voice & Speech Style:** {voice_style}")
        if arc_notes:
            lines.append(f"- **Character Arc:** {arc_notes}")
        lines.append("")

    if c.get("key_relationships_overview"):
        lines.extend(["## Relationship Overview", c["key_relationships_overview"], ""])

    rels = dossier.get("relationships") or []
    if rels:
        lines.append("## Relationships")
        for r in rels:
            arrow = "→" if r["direction"] == "outgoing" else "←"
            meta_parts = [p for p in [r.get("sentiment"), r.get("status")] if p]
            if r.get("strength"):
                meta_parts.append(f"strength {r['strength']}/5")
            meta = f" *({', '.join(meta_parts)})*" if meta_parts else ""
            desc = f": {r['description']}" if r.get("description") else ""
            lines.append(f"- {arrow} **{r['type']}** **{r['other_name']}** ({r['other_label']}){meta}{desc}")
            if r.get("evidence_quote"):
                lines.append(f"  > \"{r['evidence_quote']}\"")
        lines.append("")

    events = dossier.get("events") or []
    if events:
        lines.append("## Key Events")
        for ev in events:
            tf = f" [{ev['timeframe']}]" if ev.get("timeframe") else ""
            role = f" — *role: {ev['role']}*" if ev.get("role") else ""
            lines.append(f"- **{ev['name']}**{tf}{role}: {ev.get('summary', '')}")
        lines.append("")

    locations = dossier.get("locations") or []
    if locations:
        loc_str = ", ".join(
            f"{loc['name']} ({loc['location_type']})" if loc.get("location_type") else loc["name"]
            for loc in locations
        )
        lines.extend(["## Associated Locations", loc_str, ""])

    sources = dossier.get("sources") or []
    if sources:
        lines.append("## Sources")
        for src in sources:
            lines.append(f"- {src['title']} (`{src['id']}`, mentions: {src['mentions']})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_world_markdown(
    title: str,
    summary_output: WorldSummaryOutput,
    snapshot: dict[str, Any],
) -> str:
    """Format a synthesized world summary and supporting graph data into Markdown."""
    lines: list[str] = [
        f"# World Summary: {title}",
        "",
    ]
    if summary_output.genre or summary_output.tone:
        meta = " | ".join(
            p
            for p in [
                f"**Genre:** {summary_output.genre}" if summary_output.genre else "",
                f"**Tone:** {summary_output.tone}" if summary_output.tone else "",
            ]
            if p
        )
        lines.extend([meta, ""])
    lines.extend(
        [
            "## Overview",
            summary_output.overview,
            "",
            "## Society & Power Structure",
            summary_output.society_and_power,
            "",
            "## Locations & Atmosphere",
            summary_output.locations_and_atmosphere,
            "",
            "## Key Events & Tensions",
            summary_output.key_events_and_tensions,
            "",
            "## Rules, Norms & Themes",
            summary_output.themes_and_rules,
            "",
        ]
    )
    if summary_output.magic_or_tech_rules:
        lines.append("## Governing World Rules")
        for rule in summary_output.magic_or_tech_rules:
            lines.append(f"- {rule}")
        lines.append("")
    if summary_output.core_conflicts:
        lines.append("## Core Conflicts")
        for conflict in summary_output.core_conflicts:
            lines.append(f"- {conflict}")
        lines.append("")

    arch_dist = snapshot.get("archetype_distribution") or []
    if arch_dist:
        lines.append("## Society Type & Archetype Distribution")
        for row in arch_dist[:20]:
            lines.append(
                f"- **{row['archetype']}** / {row['society_type']}: {row['count']} character(s)"
            )
        lines.append("")

    orgs = snapshot.get("organizations") or []
    if orgs:
        lines.append("## Major Organizations & Factions")
        for org in orgs[:15]:
            otype = f" ({org['org_type']})" if org.get("org_type") else ""
            lines.append(f"- **{org.get('name', 'Unknown')}**{otype}: {org.get('summary', '')}")
        lines.append("")

    locs = snapshot.get("locations") or []
    if locs:
        lines.append("## Notable Locations")
        for loc in locs[:15]:
            ltype = f" ({loc['location_type']})" if loc.get("location_type") else ""
            lines.append(f"- **{loc.get('name', 'Unknown')}**{ltype}: {loc.get('summary', '')}")
        lines.append("")

    sources = snapshot.get("sources") or []
    if sources:
        lines.append("## Sources Covered")
        for src in sources:
            lines.append(f"- {src.get('title', src.get('id'))} (`{src.get('id')}`)")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


class Summarizer:
    """Synthesizes Character and World dossiers from FalkorDB using Gemma 4 E4B."""

    def __init__(
        self,
        graph: FalkorGraphStore,
        llm: StructuredLLM,
        *,
        output_language: str = "auto",
    ) -> None:
        self.graph = graph
        self.llm = llm
        self.output_language = output_language

    def summarize_character(
        self,
        name_or_id: str,
        *,
        refresh: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Generate (or return cached) Markdown dossier for a Character."""
        dossier = self.graph.get_character_dossier(name_or_id)
        if dossier is None:
            raise ValueError(f"Character not found in FalkorDB: {name_or_id}")

        char = dossier["character"]
        needs_synthesis = refresh or not char.get("archetype_profile")
        if needs_synthesis:
            lang_rule = build_language_instruction(self.output_language)
            system_prompt = (
                "You synthesize a concise, insightful Character Dossier for storytelling and world analysis "
                "from structured knowledge-graph facts.\n"
                "- `summary`: 2-4 sentence narrative portrait.\n"
                "- `archetype_profile`: explain their emergent human society type(s) and archetype(s).\n"
                "- `behavioral_profile`: explain their motivations, habits, and likely behavior under stress.\n"
                "- `key_relationships_overview`: synthesize their most important alliances, rivalries, and loyalties.\n"
                "Stay grounded strictly in the provided graph facts.\n"
                f"{lang_rule}"
            )
            compact_payload = {
                "name": char.get("name"),
                "aliases": char.get("aliases", []),
                "raw_summary": char.get("summary", ""),
                "traits": char.get("traits", []),
                "flaws": char.get("flaws", []),
                "goals": char.get("goals", []),
                "behavioral_tendencies": char.get("behavioral_tendencies", []),
                "voice_style": char.get("voice_style", ""),
                "arc_notes": char.get("arc_notes", ""),
                "status": char.get("status", "unknown"),
                "classifications": dossier.get("classifications", []),
                "relationships": dossier.get("relationships", [])[:25],
                "events": dossier.get("events", [])[:15],
                "locations": dossier.get("locations", [])[:10],
            }
            output = self.llm.complete_structured(
                system_prompt,
                json.dumps(compact_payload, ensure_ascii=False, indent=2),
                CharacterSummaryOutput,
            )
            self.graph.update_character_synthesis(
                char_id=str(char["id"]),
                summary=output.summary,
                archetype_profile=output.archetype_profile,
                behavioral_profile=output.behavioral_profile,
                key_relationships_overview=output.key_relationships_overview,
            )
            dossier = self.graph.get_character_dossier(str(char["id"])) or dossier

        return render_character_markdown(dossier), dossier

    def summarize_world(
        self,
        *,
        source_query: str | None = None,
        world_query: str | None = None,
        refresh: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Generate (or return cached) Markdown World Summary globally, for a World, or for a Source."""
        source_id: str | None = None
        world_id: str | None = None
        title = "Global Knowledge Graph"
        if world_query:
            w = self.graph.find_world(world_query)
            if not w:
                raise ValueError(f"World not found in FalkorDB: {world_query}")
            world_id = str(w["id"])
            title = str(w.get("name") or world_id)
        elif source_query:
            src = self.graph.find_source(source_query)
            if not src:
                raise ValueError(f"Source not found in FalkorDB: {source_query}")
            source_id = str(src["id"])
            title = str(src.get("title") or source_id)

        snapshot = self.graph.get_world_snapshot(source_id=source_id, world_id=world_id)
        if not snapshot["sources"] and not snapshot["characters"] and not snapshot["world_elements"]:
            raise ValueError("Graph is empty. Ingest at least one document first.")

        cached = snapshot.get("cached_world_summary", "").strip()
        if cached and not refresh:
            return cached, snapshot

        lang_rule = build_language_instruction(self.output_language)
        system_prompt = (
            "You synthesize a structured World Summary for storytelling and socio-narrative analysis "
            "from extracted knowledge-graph facts.\n"
            "- `overview`: high-level portrait of the world, era, and setting.\n"
            "- `society_and_power`: social hierarchy, key factions/organizations, and dominant human archetypes.\n"
            "- `locations_and_atmosphere`: key places and their tone/atmosphere.\n"
            "- `key_events_and_tensions`: major events, conflicts, and fault lines.\n"
            "- `themes_and_rules`: underlying cultural norms, laws, technologies/beliefs, and themes.\n"
            "- Also populate concise `genre`, `tone`, `magic_or_tech_rules` (list), and `core_conflicts` (list).\n"
            "Stay grounded in the provided graph facts.\n"
            f"{lang_rule}"
        )
        compact_snapshot = {
            "scope": title,
            "sources": [s.get("title") for s in snapshot["sources"][:15]],
            "archetype_distribution": snapshot["archetype_distribution"][:20],
            "characters": [
                {"name": c.get("name"), "summary": (c.get("summary") or "")[:180]}
                for c in snapshot["characters"][:20]
            ],
            "organizations": [
                {
                    "name": o.get("name"),
                    "type": o.get("org_type"),
                    "summary": (o.get("summary") or "")[:180],
                }
                for o in snapshot["organizations"][:15]
            ],
            "locations": [
                {
                    "name": loc.get("name"),
                    "type": loc.get("location_type"),
                    "atmosphere": loc.get("atmosphere"),
                    "summary": (loc.get("summary") or "")[:160],
                }
                for loc in snapshot["locations"][:15]
            ],
            "events": [
                {
                    "name": ev.get("name"),
                    "timeframe": ev.get("timeframe"),
                    "summary": (ev.get("summary") or "")[:160],
                }
                for ev in snapshot["events"][:15]
            ],
            "world_elements": [
                {
                    "name": we.get("name"),
                    "category": we.get("category"),
                    "summary": (we.get("summary") or "")[:180],
                }
                for we in snapshot["world_elements"][:25]
            ],
        }
        output = self.llm.complete_structured(
            system_prompt,
            json.dumps(compact_snapshot, ensure_ascii=False, indent=2),
            WorldSummaryOutput,
        )
        markdown = render_world_markdown(title, output, snapshot)
        if world_id:
            self.graph.update_world_synthesis(
                world_id,
                summary_markdown=markdown,
                overview=output.overview,
                genre=output.genre,
                tone=output.tone,
                magic_or_tech_rules=output.magic_or_tech_rules,
                core_conflicts=output.core_conflicts,
            )
        elif source_id:
            self.graph.update_source_world_summary(source_id, markdown)
        else:
            self.graph.set_global_world_summary(markdown)
        return markdown, snapshot
