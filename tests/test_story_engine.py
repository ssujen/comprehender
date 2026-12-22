"""End-to-end tests for the staged Storyteller Agent, exports, mid-story injection, and graph publishing."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from comprehender.config import Settings
from comprehender.story.models import (
    ChapterPlan,
    CharacterBehaviorPlan,
    CharacterLiveState,
    CriticReport,
    HarmonizedCharacter,
    HarmonizedEvent,
    HarmonizedLocation,
    MidStoryInjectionResult,
    PickedCharacter,
    PickedEvent,
    SceneBeat,
    SceneBehaviorBrief,
    SceneStateDelta,
    StoryBible,
    StoryBrief,
    StoryOutline,
)
from comprehender.story.project import StoryOrchestrator, StoryProjectStore


class FakeStoryGraph:
    """In-memory graph stub for testing StoryContextRetriever, mid-story inject, and publish_to_graph."""

    def __init__(self) -> None:
        self.published_worlds: list[dict[str, Any]] = []
        self.published_chars: list[str] = []
        self.published_events: list[str] = []
        self.published_locs: list[str] = []
        self.published_orgs: list[str] = []
        self.published_rels: list[str] = []

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"

    def ensure_indexes(self) -> None:
        return None

    def get_stats(self) -> dict[str, int]:
        return {"World": 1 + len(self.published_worlds), "Character": 2, "Event": 1}

    def list_existing_taxonomy(self, limit: int = 120) -> dict[str, Any]:
        return {"archetypes": [{"name": "Rebel", "description": ""}], "society_types": []}

    def list_nodes(self, kind: str, limit: int = 50, *, world_id: str | None = None) -> list[dict[str, Any]]:
        if kind == "worlds":
            return [
                {
                    "id": "wrl_cloudspire",
                    "name": "Cloudspire",
                    "origin": "ingested",
                    "genre": "sky-fantasy",
                    "tone": "tense",
                    "source_count": 1,
                    "character_count": 2,
                    "event_count": 1,
                    "summary": "Floating harbor ruled by the Aether Guild.",
                }
            ]
        return []

    def find_world(self, q: str) -> dict[str, Any] | None:
        if "cloud" in q.lower() or q == "wrl_cloudspire":
            return {"id": "wrl_cloudspire", "name": "Cloudspire", "origin": "ingested"}
        return None

    def get_world_snapshot(
        self,
        source_id: str | None = None,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        if world_id == "wrl_cloudspire" or (source_id is None and world_id is None):
            return {
                "world": {
                    "id": "wrl_cloudspire",
                    "name": "Cloudspire",
                    "genre": "sky-fantasy",
                    "tone": "tense",
                    "summary": "Floating harbor ruled by the Aether Guild.",
                    "magic_or_tech_rules": ["Aether fuel requires guild seals."],
                    "core_conflicts": ["Smugglers vs. the Aether Guild"],
                },
                "characters": [{"id": "chr_elena", "name": "Captain Elena Vance", "summary": "Skyship smuggler."}],
                "events": [{"id": "evt_blockade", "name": "The Aether Blockade", "stakes": "Starvation of lower wards"}],
                "locations": [{"id": "loc_port", "name": "Cloudspire Port", "atmosphere": "Wind-whipped docks"}],
                "organizations": [{"id": "org_guild", "name": "Aether Guild", "org_type": "cartel"}],
            }
        return {"world": None, "characters": [], "events": [], "locations": [], "organizations": []}

    def find_entity_id(self, label: str, name_or_id: str) -> str | None:
        if label == "Character" and "elena" in name_or_id.lower():
            return "chr_elena"
        if label == "Character" and "kai" in name_or_id.lower():
            return "chr_kai"
        if label == "Event":
            return "evt_blockade"
        return None

    def get_subgraph_for_selection(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "worlds": [
                {
                    "world": {
                        "id": "wrl_cloudspire",
                        "name": "Cloudspire",
                        "genre": "sky-fantasy",
                        "tone": "tense",
                        "summary": "Floating city-port above the storm sea.",
                        "magic_or_tech_rules": ["Aether fuel is strictly rationed."],
                        "core_conflicts": ["Guild monopoly vs independent captains."],
                    },
                    "locations": [
                        {
                            "name": "Cloudspire Port",
                            "location_type": "harbor",
                            "atmosphere": "windswept and tense",
                            "summary": "Skyship docks.",
                        }
                    ],
                    "organizations": [{"name": "Aether Guild", "org_type": "guild", "summary": "Controls fuel."}],
                    "world_elements": [],
                }
            ],
            "characters": [
                {
                    "character": {
                        "id": "chr_elena",
                        "name": "Captain Elena Vance",
                        "traits": ["bold", "resourceful"],
                        "flaws": ["stubborn pride"],
                        "goals": ["break the blockade"],
                        "behavioral_tendencies": ["takes calculated risks under pressure"],
                        "voice_style": "crisp nautical brevity",
                        "summary": "Rebellious skyship captain.",
                    },
                    "classifications": [{"society_type": "Captain", "archetype": "Rebel"}],
                    "relationships": [],
                    "worlds": [{"id": "wrl_cloudspire", "name": "Cloudspire"}],
                }
            ],
            "events": [
                {
                    "event": {
                        "id": "evt_blockade",
                        "name": "The Aether Blockade",
                        "summary": "Guild chains seal the harbor.",
                        "conflict_type": "siege",
                        "stakes": "Starvation of the outer sky-islands.",
                    },
                    "participants": [{"name": "Captain Elena Vance", "role": "challenger"}],
                    "leads_to": [],
                    "worlds": [{"id": "wrl_cloudspire", "name": "Cloudspire"}],
                }
            ],
            "locations": [],
            "organizations": [],
            "pairwise_relationships": [],
        }

    def get_entity_detail(self, label: str, name_or_id: str) -> dict[str, Any] | None:
        if label == "Character" and "kai" in name_or_id.lower():
            return {
                "character": {
                    "id": "chr_kai",
                    "name": "Inspector Kai",
                    "traits": ["observant"],
                    "flaws": ["overly suspicious"],
                    "goals": ["uncover smuggled aether"],
                    "voice_style": "clipped and formal",
                },
                "worlds": [{"id": "wrl_noir", "name": "Neo-Tokyo Noir"}],
            }
        return None

    def list_searchable_documents(self, *, world_id: str | None = None) -> list[dict[str, Any]]:
        return [
            {
                "id": "wrl_cloudspire",
                "label": "World",
                "name": "Cloudspire",
                "world_id": "wrl_cloudspire",
                "world_name": "Cloudspire",
                "summary": "Floating harbor ruled by the Aether Guild.",
                "tags": ["sky-fantasy"],
                "archetypes": [],
                "society_types": [],
                "searchable_text": "Cloudspire sky-fantasy floating harbor Aether Guild",
                "props": {"id": "wrl_cloudspire", "name": "Cloudspire"},
            },
            {
                "id": "chr_elena",
                "label": "Character",
                "name": "Captain Elena Vance",
                "world_id": "wrl_cloudspire",
                "world_name": "Cloudspire",
                "summary": "Rebellious skyship captain.",
                "tags": ["bold", "Rebel"],
                "archetypes": ["Rebel"],
                "society_types": ["Captain"],
                "searchable_text": "Captain Elena Vance bold Rebel skyship captain",
                "props": {"id": "chr_elena", "name": "Captain Elena Vance"},
            },
        ]

    # Publish write hooks
    def upsert_world(self, name: str, **kwargs: Any) -> str:
        wid = f"wrl_gen_{len(self.published_worlds) + 1}"
        self.published_worlds.append({"id": wid, "name": name, **kwargs})
        return wid

    def upsert_source(self, doc: Any, chunk_count: int) -> None:
        return None

    def link_source_to_world(self, source_id: str, world_id: str) -> None:
        return None

    def upsert_character(self, ch: Any, **kwargs: Any) -> str:
        cid = f"chr_pub_{len(self.published_chars) + 1}"
        self.published_chars.append(ch.name)
        return cid

    def upsert_organization(self, org: Any, **kwargs: Any) -> str:
        oid = f"org_pub_{len(self.published_orgs) + 1}"
        self.published_orgs.append(org.name)
        return oid

    def upsert_location(self, loc: Any, **kwargs: Any) -> str:
        lid = f"loc_pub_{len(self.published_locs) + 1}"
        self.published_locs.append(loc.name)
        return lid

    def upsert_event(self, ev: Any, **kwargs: Any) -> str:
        eid = f"evt_pub_{len(self.published_events) + 1}"
        self.published_events.append(ev.name)
        return eid

    def link_entity_to_source(self, *args: Any) -> None:
        return None

    def link_entity_to_world(self, *args: Any) -> None:
        return None

    def link_participant_to_event(self, *args: Any) -> None:
        return None

    def link_event_to_location(self, *args: Any) -> None:
        return None

    def link_event_causality(self, *args: Any, **kwargs: Any) -> None:
        return None

    def upsert_story_relationship(self, **kwargs: Any) -> str:
        self.published_rels.append(kwargs["rel"].description)
        return "STORY_LINK"

    def ensure_default_world_migration(self) -> int:
        return 0


class FakeStoryLLM:
    """Deterministic StoryLLM returning valid structured artifacts and streaming prose."""

    def check_health(self) -> tuple[bool, str]:
        return True, "fake-story-llm ready"

    def complete_structured(
        self, system_prompt: str, user_prompt: str, response_model: type[Any]
    ) -> Any:
        if response_model is StoryBible:
            return StoryBible(
                title="Skybreaker",
                premise="Captain Elena defies the Aether Blockade with a stolen compass.",
                world_name="Cloudspire",
                genre="sky-fantasy",
                tone="tense",
                setting_overview="Wind-lashed floating docks above endless thunderclouds.",
                world_rules=["Aether fuel is strictly rationed."],
                locations=[
                    HarmonizedLocation(
                        name="Cloudspire Port",
                        location_type="harbor",
                        atmosphere="windswept",
                        summary="High-altitude shipyards.",
                    )
                ],
                organizations=["Aether Guild"],
                cast=[
                    HarmonizedCharacter(
                        source_entity_id="chr_elena",
                        name="Captain Elena Vance",
                        origin_world="Cloudspire",
                        role_in_story="protagonist",
                        adapted_background="Outlawed captain of the Dawnrunner.",
                        traits=["bold", "resourceful"],
                        flaws=["stubborn pride"],
                        goals=["break the blockade"],
                        behavioral_tendencies=["acts decisively under pressure"],
                        voice_style="crisp nautical brevity",
                        archetype="Rebel",
                        starting_location="Cloudspire Port",
                        starting_relationships=["Captain Elena Vance distrusts the Aether Guild."],
                    )
                ],
                adapted_events=[
                    HarmonizedEvent(
                        source_entity_id="evt_blockade",
                        name="The Aether Blockade",
                        origin_world="Cloudspire",
                        placement_hint="inciting_incident",
                        adapted_summary="Guild chains seal Cloudspire Port at dusk.",
                        stakes="Outer islands lose winter fuel.",
                        involved_characters=["Captain Elena Vance"],
                    )
                ],
                initial_relationships=["Captain Elena Vance opposes Aether Guild"],
                themes=["freedom vs monopoly"],
                style_guide="Sensory, brisk, weather-drenched.",
            )
        if response_model is StoryOutline:
            title_suffix = " (Revised)" if "user_feedback" in user_prompt else ""
            return StoryOutline(
                logline=f"Elena breaks the Cloudspire blockade{title_suffix}.",
                chapters=[
                    ChapterPlan(
                        chapter_number=1,
                        title=f"Chains in the Clouds{title_suffix}",
                        summary="Elena discovers the sealed harbor and plans a night run.",
                        scenes=[
                            SceneBeat(
                                scene_id="ch01_sc01",
                                chapter_number=1,
                                scene_number=1,
                                title="The Sealed Berth",
                                pov_character="Captain Elena Vance",
                                location="Cloudspire Port",
                                present_characters=["Captain Elena Vance"],
                                incorporated_events=["The Aether Blockade"],
                                dramatic_goal="Inspect the harbor chains.",
                                conflict="Guild patrols close in.",
                                outcome="Elena steals a signal cipher.",
                                emotional_shift="frustration -> cold resolve",
                            )
                        ],
                    )
                ],
            )
        if response_model is SceneBehaviorBrief:
            return SceneBehaviorBrief(
                scene_id="ch01_sc01",
                character_plans=[
                    CharacterBehaviorPlan(
                        character_name="Captain Elena Vance",
                        current_emotional_state="simmering anger",
                        immediate_objective="find a weak link in the blockade chains",
                        hidden_tension="her pride prevents her from asking the harbor master for help",
                        predicted_actions_and_reactions="bluffs past the sentry instead of retreating",
                        voice_cues="short sentences, dry humor",
                    )
                ],
                expected_friction_points=["Elena's pride clashes with stealth"],
            )
        if response_model is SceneStateDelta:
            return SceneStateDelta(
                scene_summary="Elena slipped past the Guild sentries and stole the signal cipher.",
                timeline_marker="Midnight, Day 1",
                updated_characters=[
                    CharacterLiveState(
                        name="Captain Elena Vance",
                        location="Lower Docks",
                        status="active",
                        emotional_state="determined",
                        known_facts_or_secrets=["Knows the midnight patrol cipher"],
                        active_goals=["run the blockade at dawn"],
                    )
                ],
                relationship_changes=["Aether Guild now actively hunts Captain Elena Vance"],
                new_open_threads=["Decode the stolen Guild cipher"],
                resolved_threads=[],
            )
        if response_model is CriticReport:
            return CriticReport(
                scene_id="ch01_sc01",
                in_character_score=5,
                world_consistency_score=5,
                pacing_score=4,
                strengths=["Sharp nautical voice"],
                issues=["Slight slowdown at paragraph two"],
                suggested_fixes=["Tighten the patrol confrontation"],
            )
        if response_model is MidStoryInjectionResult:
            return MidStoryInjectionResult(
                entity_label="Character",
                harmonized_character=HarmonizedCharacter(
                    source_entity_id="chr_kai",
                    name="Inspector Kai",
                    origin_world="Neo-Tokyo Noir",
                    role_in_story="rival",
                    adapted_background="Transferred customs investigator assigned to Cloudspire.",
                    traits=["observant"],
                    flaws=["overly suspicious"],
                    goals=["catch the cipher thief"],
                    voice_style="clipped and formal",
                    starting_location="Cloudspire Port",
                ),
                new_plot_hooks=["Inspector Kai inspects the missing cipher log"],
                relationship_hooks=["Inspector Kai suspects Captain Elena Vance"],
                integration_summary="Inspector Kai enters Cloudspire as a Guild customs investigator.",
            )
        raise AssertionError(f"Unexpected structured model: {response_model}")

    def complete_text(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> str:
        if "REVISION FEEDBACK" in user_prompt:
            return "# The Sealed Berth\n\nElena pocketed the brass cipher before the patrol boots struck the iron gangway."
        return "# The Sealed Berth\n\nThunder rolled beneath Cloudspire Port as Elena studied the Guild chains."

    def stream_text(
        self, system_prompt: str, user_prompt: str, **kwargs: Any
    ) -> Iterator[str]:
        text = self.complete_text(system_prompt, user_prompt, **kwargs)
        for chunk in text.split(" "):
            yield chunk + " "


def test_full_staged_storyteller_lifecycle(tmp_path: Path) -> None:
    settings = Settings(
        stories_dir=tmp_path / "stories",
        embedding_db=tmp_path / "embeddings.db",
        embedding_model="",
    )
    graph = FakeStoryGraph()
    llm = FakeStoryLLM()
    store = StoryProjectStore(settings.stories_dir)
    orch = StoryOrchestrator(settings, graph=graph, story_llm=llm, store=store)  # type: ignore[arg-type]

    # 1. Create Brief
    brief = StoryBrief(
        slug="skybreaker",
        title="Skybreaker",
        format="light_novel",
        primary_world_id="wrl_cloudspire",
        characters=[PickedCharacter(entity_id="chr_elena", name="Captain Elena Vance", role_in_story="protagonist")],
        events=[PickedEvent(entity_id="evt_blockade", name="The Aether Blockade", placement_hint="inciting_incident")],
        storyline="Elena steals a Guild cipher and breaks through the blockade at dawn.",
    )
    orch.create_or_update_brief(brief)
    assert (tmp_path / "stories" / "skybreaker" / "brief.yaml").exists()

    # 2. Stage 1: Harmonize
    bible = orch.harmonize("skybreaker")
    assert bible.world_name == "Cloudspire"
    assert len(bible.cast) == 1
    assert store.load_state("skybreaker") is not None

    # 3. Stage 2: Outline + Revise Outline
    outline = orch.generate_outline("skybreaker")
    assert outline.all_scenes()[0].scene_id == "ch01_sc01"
    revised_outline = orch.revise_outline("skybreaker", "Make the tension sharper.")
    assert "(Revised)" in revised_outline.logline

    # 4. Stage 3: Draft Scene + Critic + Revise Scene
    drafted = orch.draft_scene("skybreaker", "ch01_sc01", run_critic=True)
    assert "Cloudspire Port" in drafted["prose"]
    assert drafted["critic"]["in_character_score"] == 5
    state = store.load_state("skybreaker")
    assert state is not None
    assert "ch01_sc01" in state.completed_scenes
    assert "Decode the stolen Guild cipher" in state.open_plot_threads

    rev = orch.revise_scene("skybreaker", "ch01_sc01", "Tighten the patrol confrontation")
    assert "brass cipher" in rev["prose"]
    # Verify revision backup was written
    rev_backups = list((tmp_path / "stories" / "skybreaker" / "scenes" / "revisions").glob("ch01_sc01_*.md"))
    assert len(rev_backups) == 1

    # 5. Stage 4: Mid-Story Entity Injection
    inj = orch.inject_entity(
        "skybreaker",
        entity_label="Character",
        entity_ref="Inspector Kai",
        integration_note="Enters hunting the cipher thief",
    )
    assert inj.harmonized_character is not None
    updated_bible = store.load_bible("skybreaker")
    assert updated_bible is not None
    assert len(updated_bible.cast) == 2

    # 6. Export Markdown & EPUB
    md_path = store.export_markdown("skybreaker")
    assert md_path.exists()
    assert "brass cipher" in md_path.read_text(encoding="utf-8")

    epub_path = store.export_epub("skybreaker")
    assert epub_path.exists()
    assert zipfile.is_zipfile(epub_path)

    # 7. Opt-in Publish back into FalkorDB as isolated origin="generated" World
    pub = orch.publish_to_graph("skybreaker", world_name="Skybreaker Universe")
    assert pub["origin"] == "generated"
    assert pub["characters_published"] == 2
    assert graph.published_worlds[0]["name"] == "Skybreaker Universe"
    assert graph.published_worlds[0]["origin"] == "generated"
