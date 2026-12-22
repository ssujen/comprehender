"""Phase-scoped Storyteller tool registry wrapping FalkorDB, HybridSearchIndex, and StoryOrchestrator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from comprehender.agent.protocol import ToolSpec
from comprehender.search import HybridSearchIndex
from comprehender.story.project import StoryOrchestrator

# ---------------------------------------------------------------------------
# Flat, small-model-friendly tool argument schemas
# ---------------------------------------------------------------------------


class SearchStoriesDBArgs(BaseModel):
    query: str = Field(description="Search phrase or theme to match in FalkorDB.")
    kind: str | None = Field(
        default=None,
        description="Optional entity kind: World, Character, Event, Location, Organization, WorldElement.",
    )
    world: str | None = Field(default=None, description="Optional World name or ID filter.")
    archetype: str | None = Field(default=None, description="Optional Character Archetype filter.")
    limit: int = Field(default=6, ge=1, le=20)


class WorldSnapshotArgs(BaseModel):
    world_name_or_id: str = Field(description="World name or ID to inspect.")


class EntityDossierArgs(BaseModel):
    label: Literal["Character", "Event", "Location", "Organization", "World", "WorldElement"] = Field(
        description="Graph label of the entity."
    )
    name_or_id: str = Field(description="Entity name or FalkorDB ID.")


class SelectionSubgraphArgs(BaseModel):
    world_ids: list[str] = Field(default_factory=list, description="World names or IDs.")
    character_ids: list[str] = Field(default_factory=list, description="Character names or IDs.")
    event_ids: list[str] = Field(default_factory=list, description="Event names or IDs.")


class ListWorldEntitiesArgs(BaseModel):
    kind: Literal["worlds", "characters", "organizations", "locations", "events", "world-elements"] = (
        Field(description="Entity list kind.")
    )
    world: str | None = Field(default=None, description="Optional World name or ID filter.")
    limit: int = Field(default=12, ge=1, le=40)


class EmptyArgs(BaseModel):
    pass


class UpdateBibleFieldArgs(BaseModel):
    field: Literal["premise", "tone", "style_guide", "add_world_rule", "add_relationship"] = Field(
        description="Target StoryBible field to update or append to."
    )
    value: str = Field(description="New value or rule/relationship line to add.")


class ReviseOutlineArgs(BaseModel):
    feedback: str = Field(description="Specific revision instructions for the Outline Architect.")


class InjectEntityArgs(BaseModel):
    entity_label: Literal["Character", "Event", "Location"] = Field(
        description="Entity kind to inject from FalkorDB."
    )
    entity_ref: str = Field(description="Entity name or ID from FalkorDB.")
    integration_note: str = Field(
        default="", description="How this entity should enter the active story."
    )


class SceneIdArgs(BaseModel):
    scene_id: str = Field(description="Scene identifier such as ch01_sc01.")


class ExportStoryArgs(BaseModel):
    format: Literal["md", "epub"] = Field(default="md", description="Export format: md or epub.")


class PublishStoryArgs(BaseModel):
    world_name: str | None = Field(
        default=None, description="Optional custom generated World name in FalkorDB."
    )


# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------


class StorytellerToolRegistry:
    """Produces compact, phase-scoped ToolSpec sets (3-6 tools each) for specialists."""

    def __init__(
        self,
        orchestrator: StoryOrchestrator,
        *,
        search_index: HybridSearchIndex | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.graph = orchestrator.graph
        self.store = orchestrator.store
        self.search_index = search_index

    def _resolve_world_id(self, world_ref: str | None) -> str | None:
        if not world_ref or not world_ref.strip():
            return None
        w = self.graph.find_world(world_ref.strip())
        return str(w["id"]) if w and w.get("id") else world_ref.strip()

    def _handle_search(self, args: SearchStoriesDBArgs) -> dict[str, Any]:
        world_id = self._resolve_world_id(args.world)
        labels = [args.kind.strip()] if args.kind and args.kind.strip() else None
        if self.search_index is not None:
            hits = self.search_index.search(
                self.graph,
                self.orchestrator.llm,
                args.query,
                labels=labels,
                world_id=world_id,
                archetype=args.archetype,
                limit=args.limit,
            )
            return {
                "count": len(hits),
                "hits": [
                    {
                        "id": h.entity_id,
                        "label": h.label,
                        "name": h.name,
                        "world": h.world_name,
                        "score": round(h.score, 3),
                        "snippet": h.snippet[:220],
                        "tags": h.tags[:5],
                    }
                    for h in hits
                ],
            }
        # Fallback direct graph list when no search index is attached
        kind_map = {
            "World": "worlds",
            "Character": "characters",
            "Event": "events",
            "Location": "locations",
            "Organization": "organizations",
            "WorldElement": "world-elements",
        }
        list_kind = kind_map.get(args.kind or "Character", "characters")
        rows = self.graph.list_nodes(list_kind, limit=args.limit, world_id=world_id)
        q_low = args.query.strip().lower()
        filtered = [
            r
            for r in rows
            if not q_low
            or q_low in str(r.get("name", "")).lower()
            or q_low in str(r.get("summary", "")).lower()
        ]
        return {"count": len(filtered), "hits": filtered[: args.limit]}

    def _handle_world_snapshot(self, args: WorldSnapshotArgs) -> dict[str, Any]:
        world_id = self._resolve_world_id(args.world_name_or_id)
        if not world_id:
            return {"found": False, "query": args.world_name_or_id}
        snap = self.graph.get_world_snapshot(world_id=world_id)
        world = snap.get("world") or {}
        return {
            "found": bool(world),
            "world": {
                "id": world.get("id", world_id),
                "name": world.get("name", args.world_name_or_id),
                "genre": world.get("genre", ""),
                "tone": world.get("tone", ""),
                "summary": str(world.get("summary") or "")[:600],
                "magic_or_tech_rules": (world.get("magic_or_tech_rules") or [])[:10],
                "core_conflicts": (world.get("core_conflicts") or [])[:8],
            },
            "characters": [
                {"id": c.get("id"), "name": c.get("name"), "summary": str(c.get("summary") or "")[:120]}
                for c in (snap.get("characters") or [])[:12]
            ],
            "events": [
                {"id": e.get("id"), "name": e.get("name"), "stakes": str(e.get("stakes") or "")[:120]}
                for e in (snap.get("events") or [])[:10]
            ],
            "locations": [
                {
                    "id": loc.get("id"),
                    "name": loc.get("name"),
                    "atmosphere": str(loc.get("atmosphere") or "")[:100],
                }
                for loc in (snap.get("locations") or [])[:10]
            ],
            "organizations": [
                {"id": o.get("id"), "name": o.get("name"), "type": o.get("org_type", "")}
                for o in (snap.get("organizations") or [])[:8]
            ],
        }

    def _handle_entity_dossier(self, args: EntityDossierArgs) -> dict[str, Any]:
        detail = self.graph.get_entity_detail(args.label, args.name_or_id)
        if detail is None:
            return {"found": False, "label": args.label, "query": args.name_or_id}
        return {"found": True, "label": args.label, "detail": detail}

    def _handle_selection_subgraph(self, args: SelectionSubgraphArgs) -> dict[str, Any]:
        sub = self.graph.get_subgraph_for_selection(
            world_ids=args.world_ids,
            character_ids=args.character_ids,
            event_ids=args.event_ids,
        )
        return {
            "worlds_count": len(sub.get("worlds", [])),
            "characters_count": len(sub.get("characters", [])),
            "events_count": len(sub.get("events", [])),
            "pairwise_relationships": sub.get("pairwise_relationships", [])[:15],
        }

    def _handle_list_entities(self, args: ListWorldEntitiesArgs) -> dict[str, Any]:
        world_id = self._resolve_world_id(args.world)
        rows = self.graph.list_nodes(args.kind, limit=args.limit, world_id=world_id)
        return {
            "kind": args.kind,
            "count": len(rows),
            "items": [
                {
                    "id": r.get("id", ""),
                    "name": r.get("name", ""),
                    "summary": str(r.get("summary") or "")[:140],
                }
                for r in rows
            ],
        }

    def research_tools(self) -> list[ToolSpec]:
        """5 focused read-only FalkorDB research tools for LoreResearcher."""
        return [
            ToolSpec(
                name="search_stories_db",
                description="Hybrid semantic + graph search across Worlds, Characters, Events, Locations, Organizations.",
                args_model=SearchStoriesDBArgs,
                handler=self._handle_search,
                category="research",
            ),
            ToolSpec(
                name="get_world_snapshot",
                description="Fetch a World's rules, conflicts, key cast, events, locations, and organizations.",
                args_model=WorldSnapshotArgs,
                handler=self._handle_world_snapshot,
                category="research",
            ),
            ToolSpec(
                name="get_entity_dossier",
                description="Fetch full FalkorDB dossier (traits, flaws, voice, relationships, causal links) for one entity.",
                args_model=EntityDossierArgs,
                handler=self._handle_entity_dossier,
                category="research",
            ),
            ToolSpec(
                name="get_selection_subgraph",
                description="Inspect pairwise relationships among selected Characters and Events in FalkorDB.",
                args_model=SelectionSubgraphArgs,
                handler=self._handle_selection_subgraph,
                category="research",
            ),
            ToolSpec(
                name="list_world_entities",
                description="List characters, events, locations, or organizations belonging to a World.",
                args_model=ListWorldEntitiesArgs,
                handler=self._handle_list_entities,
                category="research",
            ),
        ]

    def planning_tools(self, slug: str) -> list[ToolSpec]:
        """Focused StoryBible & StoryOutline tools for StoryPlanner."""

        def _update_bible(args: UpdateBibleFieldArgs) -> dict[str, Any]:
            bible = self.store.load_bible(slug)
            if bible is None:
                raise ValueError("StoryBible does not exist yet.")
            val = args.value.strip()
            if args.field == "premise":
                bible.premise = val
            elif args.field == "tone":
                bible.tone = val
            elif args.field == "style_guide":
                bible.style_guide = val
            elif args.field == "add_world_rule":
                if val and val not in bible.world_rules:
                    bible.world_rules.append(val)
            elif args.field == "add_relationship" and val and val not in bible.initial_relationships:
                bible.initial_relationships.append(val)
            self.store.save_bible(slug, bible)
            return {"updated": args.field, "value": val}

        def _revise_outline(args: ReviseOutlineArgs) -> dict[str, Any]:
            outline = self.orchestrator.revise_outline(slug, args.feedback)
            return {
                "logline": outline.logline,
                "chapters": len(outline.chapters),
                "scenes": [s.scene_id for s in outline.all_scenes()],
            }

        def _inject(args: InjectEntityArgs) -> dict[str, Any]:
            res = self.orchestrator.inject_entity(
                slug,
                entity_label=args.entity_label,
                entity_ref=args.entity_ref,
                integration_note=args.integration_note,
            )
            return res.model_dump()

        return [
            ToolSpec(
                name="get_entity_dossier",
                description="Look up a FalkorDB entity dossier to verify canon details.",
                args_model=EntityDossierArgs,
                handler=self._handle_entity_dossier,
                category="research",
            ),
            ToolSpec(
                name="update_bible_section",
                description="Patch premise, tone, style_guide, or add a world rule or initial relationship to bible.json.",
                args_model=UpdateBibleFieldArgs,
                handler=_update_bible,
                category="planning",
            ),
            ToolSpec(
                name="revise_outline",
                description="Revise the StoryOutline beats while preserving already-drafted scenes.",
                args_model=ReviseOutlineArgs,
                handler=_revise_outline,
                category="planning",
            ),
            ToolSpec(
                name="inject_db_entity",
                description="Harmonize a FalkorDB Character, Event, or Location into the active StoryBible & StoryState.",
                args_model=InjectEntityArgs,
                handler=_inject,
                category="planning",
                requires_approval=True,
            ),
        ]

    def lore_investigation_tools(self, slug: str) -> list[ToolSpec]:
        """3 lightweight verification tools for SceneCrafter during Critic-driven self-revision."""

        def _inspect_continuity(_: EmptyArgs) -> dict[str, Any]:
            state = self.store.load_state(slug)
            if state is None:
                return {"initialized": False}
            return {
                "timeline": state.current_timeline_marker,
                "completed_scenes": state.completed_scenes,
                "character_states": {
                    k: v.model_dump() for k, v in state.character_states.items()
                },
                "relationship_updates": state.relationship_updates[-10:],
                "open_plot_threads": state.open_plot_threads[-10:],
            }

        return [
            ToolSpec(
                name="get_entity_dossier",
                description="Fetch exact FalkorDB canon traits, flaws, voice, or event stakes for a character/entity.",
                args_model=EntityDossierArgs,
                handler=self._handle_entity_dossier,
                category="research",
            ),
            ToolSpec(
                name="search_stories_db",
                description="Search FalkorDB for relevant world rules, relationships, or lore facts.",
                args_model=SearchStoriesDBArgs,
                handler=self._handle_search,
                category="research",
            ),
            ToolSpec(
                name="inspect_continuity_state",
                description="Inspect the live StoryState ledger (character locations, secrets, open threads).",
                args_model=EmptyArgs,
                handler=_inspect_continuity,
                category="craft",
            ),
        ]

    def output_tools(self, slug: str) -> list[ToolSpec]:
        """Export and gated publish tools for OutputPublisher."""

        def _export(args: ExportStoryArgs) -> dict[str, Any]:
            path = (
                self.store.export_epub(slug)
                if args.format == "epub"
                else self.store.export_markdown(slug)
            )
            return {"format": args.format, "path": str(path)}

        def _publish(args: PublishStoryArgs) -> dict[str, Any]:
            return self.orchestrator.publish_to_graph(slug, world_name=args.world_name)

        return [
            ToolSpec(
                name="export_story",
                description="Export compiled story chapters to Markdown (.md) or EPUB (.epub).",
                args_model=ExportStoryArgs,
                handler=_export,
                category="output",
            ),
            ToolSpec(
                name="publish_story_to_graph",
                description="Publish finished story to FalkorDB as an isolated origin='generated' World.",
                args_model=PublishStoryArgs,
                handler=_publish,
                category="output",
                requires_approval=True,
            ),
        ]
