"""Graph subgraph retrieval assembling full FalkorDB context for a StoryBrief."""

from __future__ import annotations

from typing import Any

from comprehender.graph import FalkorGraphStore
from comprehender.story.models import StoryBrief


class StoryContextRetriever:
    """Fetches structured, context-budgeted dossiers from FalkorDB for selected story elements."""

    def __init__(self, graph: FalkorGraphStore) -> None:
        self.graph = graph

    def retrieve_for_brief(self, brief: StoryBrief) -> dict[str, Any]:
        """Pull primary/secondary Worlds, Characters, Events, Locations, Orgs, and pairwise edges."""
        world_ids: list[str] = []
        if brief.primary_world_id:
            world_ids.append(brief.primary_world_id)
        elif brief.primary_world_name:
            world_ids.append(brief.primary_world_name)
        for sw in brief.secondary_world_ids:
            if sw and sw not in world_ids:
                world_ids.append(sw)

        char_refs = [c.entity_id or c.name for c in brief.characters if c.entity_id or c.name]
        event_refs = [e.entity_id or e.name for e in brief.events if e.entity_id or e.name]

        subgraph = self.graph.get_subgraph_for_selection(
            world_ids=world_ids,
            character_ids=char_refs,
            event_ids=event_refs,
            location_ids=brief.location_ids,
            organization_ids=brief.organization_ids,
        )

        # Compact into prompt-friendly JSON payload (bounded for 16k-32k local models)
        compact_worlds: list[dict[str, Any]] = []
        for idx, ws in enumerate(subgraph.get("worlds", [])):
            w = ws.get("world") or {}
            compact_worlds.append(
                {
                    "is_primary": idx == 0,
                    "id": w.get("id", ""),
                    "name": w.get("name", ""),
                    "genre": w.get("genre", ""),
                    "tone": w.get("tone", ""),
                    "summary": str(w.get("summary") or "")[:900],
                    "magic_or_tech_rules": (w.get("magic_or_tech_rules") or [])[:12],
                    "core_conflicts": (w.get("core_conflicts") or [])[:10],
                    "locations": [
                        {
                            "name": loc.get("name", ""),
                            "type": loc.get("location_type", ""),
                            "atmosphere": loc.get("atmosphere", ""),
                            "summary": str(loc.get("summary") or "")[:180],
                        }
                        for loc in (ws.get("locations") or [])[:12]
                    ],
                    "organizations": [
                        {
                            "name": org.get("name", ""),
                            "type": org.get("org_type", ""),
                            "summary": str(org.get("summary") or "")[:160],
                        }
                        for org in (ws.get("organizations") or [])[:10]
                    ],
                    "world_elements": [
                        {
                            "name": we.get("name", ""),
                            "category": we.get("category", ""),
                            "summary": str(we.get("summary") or "")[:180],
                        }
                        for we in (ws.get("world_elements") or [])[:15]
                    ],
                }
            )

        # Map picked overrides onto retrieved character dossiers
        dossier_by_id: dict[str, dict[str, Any]] = {}
        dossier_by_name: dict[str, dict[str, Any]] = {}
        for d in subgraph.get("characters", []):
            ch = d.get("character") or {}
            if ch.get("id"):
                dossier_by_id[str(ch["id"])] = d
            if ch.get("name"):
                dossier_by_name[str(ch["name"]).lower()] = d

        compact_characters: list[dict[str, Any]] = []
        for picked in brief.characters:
            dossier = (
                dossier_by_id.get(picked.entity_id or "")
                or dossier_by_name.get(picked.name.lower())
            )
            if dossier:
                ch = dossier["character"]
                worlds = dossier.get("worlds") or []
                cls_tags = [
                    f"{c['society_type']} ({c['archetype']})" if c.get("archetype") else c["society_type"]
                    for c in (dossier.get("classifications") or [])[:3]
                ]
                compact_characters.append(
                    {
                        "source_entity_id": ch.get("id"),
                        "name": ch.get("name") or picked.name,
                        "origin_world": worlds[0]["name"] if worlds else picked.source_world,
                        "requested_role": picked.role_in_story,
                        "user_notes": picked.custom_notes,
                        "summary": str(ch.get("summary") or "")[:500],
                        "traits": (ch.get("traits") or [])[:8],
                        "flaws": (ch.get("flaws") or [])[:6],
                        "goals": (ch.get("goals") or [])[:6],
                        "behavioral_tendencies": (ch.get("behavioral_tendencies") or [])[:6],
                        "voice_style": str(ch.get("voice_style") or "")[:200],
                        "arc_notes": str(ch.get("arc_notes") or "")[:240],
                        "archetypes_and_roles": cls_tags,
                        "behavioral_profile": str(ch.get("behavioral_profile") or "")[:400],
                        "key_relationships": [
                            {
                                "type": r.get("type"),
                                "other": r.get("other_name"),
                                "sentiment": r.get("sentiment"),
                                "description": str(r.get("description") or "")[:140],
                            }
                            for r in (dossier.get("relationships") or [])[:8]
                        ],
                    }
                )
            else:
                compact_characters.append(
                    {
                        "source_entity_id": None,
                        "name": picked.name,
                        "origin_world": picked.source_world or "Original Character",
                        "requested_role": picked.role_in_story,
                        "user_notes": picked.custom_notes,
                        "summary": picked.custom_notes or "User-created original character.",
                    }
                )

        ev_by_id = {
            str((d.get("event") or {}).get("id") or ""): d for d in subgraph.get("events", [])
        }
        ev_by_name = {
            str((d.get("event") or {}).get("name") or "").lower(): d
            for d in subgraph.get("events", [])
        }
        compact_events: list[dict[str, Any]] = []
        for picked_ev in brief.events:
            dossier = ev_by_id.get(picked_ev.entity_id or "") or ev_by_name.get(
                picked_ev.name.lower()
            )
            if dossier:
                ev = dossier["event"]
                worlds = dossier.get("worlds") or []
                compact_events.append(
                    {
                        "source_entity_id": ev.get("id"),
                        "name": ev.get("name") or picked_ev.name,
                        "origin_world": worlds[0]["name"] if worlds else picked_ev.source_world,
                        "placement_hint": picked_ev.placement_hint,
                        "adaptation_notes": picked_ev.adaptation_notes,
                        "summary": str(ev.get("summary") or "")[:500],
                        "conflict_type": ev.get("conflict_type", ""),
                        "stakes": ev.get("stakes", ""),
                        "causes": (ev.get("causes") or [])[:5],
                        "consequences": (ev.get("consequences") or [])[:5],
                        "original_participants": [
                            f"{p['name']} ({p['role']})"
                            for p in (dossier.get("participants") or [])[:8]
                        ],
                        "leads_to": [x["name"] for x in (dossier.get("leads_to") or [])[:4]],
                    }
                )
            else:
                compact_events.append(
                    {
                        "source_entity_id": None,
                        "name": picked_ev.name,
                        "origin_world": picked_ev.source_world,
                        "placement_hint": picked_ev.placement_hint,
                        "adaptation_notes": picked_ev.adaptation_notes,
                    }
                )

        return {
            "worlds": compact_worlds,
            "characters": compact_characters,
            "events": compact_events,
            "extra_locations": [
                {
                    "name": loc.get("name", ""),
                    "type": loc.get("location_type", ""),
                    "atmosphere": loc.get("atmosphere", ""),
                    "summary": str(loc.get("summary") or "")[:200],
                }
                for loc in subgraph.get("locations", [])
            ],
            "extra_organizations": [
                {
                    "name": org.get("name", ""),
                    "type": org.get("org_type", ""),
                    "summary": str(org.get("summary") or "")[:200],
                }
                for org in subgraph.get("organizations", [])
            ],
            "pairwise_relationships": subgraph.get("pairwise_relationships", []),
        }
