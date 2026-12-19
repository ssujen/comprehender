"""Pydantic models for StoryBrief, StoryBible, StoryOutline, Behavior, StoryState, and Critic."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from comprehender.models import dedupe_strings

StoryFormat = Literal["short_story", "novel", "light_novel", "narration_script"]
RemixMode = Literal["harmonized_adaptation", "portal_crossover", "faithful"]
POVMode = Literal["third_limited", "first_person", "omniscient"]
SceneStatus = Literal["planned", "drafted", "revised"]


def slugify(text: str) -> str:
    """Convert a story title into a filesystem-safe slug."""
    cleaned = re.sub(r"[^\w\s-]", "", text.strip().lower())
    cleaned = re.sub(r"[\s_-]+", "-", cleaned).strip("-")
    return cleaned[:64] or "untitled-story"


def _clean_str_list(v: object) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return dedupe_strings([v])
    if isinstance(v, list):
        return dedupe_strings([str(x) for x in v])
    return []


# ---------------------------------------------------------------------------
# User Input: StoryBrief
# ---------------------------------------------------------------------------


class PickedCharacter(BaseModel):
    """A Character picked from FalkorDB (or an original user-created character)."""

    entity_id: str | None = Field(
        default=None,
        description="FalkorDB Character ID (None for original user-invented characters).",
    )
    name: str
    source_world: str = Field(default="")
    role_in_story: str = Field(
        default="supporting",
        description="Role in the new story (e.g., protagonist, antagonist, mentor, ally, rival, wildcard).",
    )
    custom_notes: str = Field(
        default="",
        description="Optional user overrides or twists for this character in the new story.",
    )


class PickedEvent(BaseModel):
    """An Event picked from FalkorDB to weave into the new story."""

    entity_id: str | None = None
    name: str
    source_world: str = Field(default="")
    placement_hint: str = Field(
        default="any",
        description="Where to place this event (e.g., inciting_incident, rising_action, midpoint, climax, resolution, any).",
    )
    adaptation_notes: str = Field(default="")


class StoryBrief(BaseModel):
    """Declarative user specification stored as `brief.yaml` in a Story Project."""

    slug: str
    title: str
    format: StoryFormat = "short_story"
    remix_mode: RemixMode = "harmonized_adaptation"
    language: str = Field(default="auto", description="Output story language: auto, en, ja.")
    tone: str = Field(default="dramatic and immersive")
    pov: POVMode = "third_limited"
    target_chapters: int = Field(default=3, ge=1, le=50)
    scenes_per_chapter: int = Field(default=2, ge=1, le=10)
    words_per_scene: int = Field(default=900, ge=250, le=5000)

    primary_world_id: str | None = Field(
        default=None,
        description="FalkorDB World ID or name serving as the main setting.",
    )
    primary_world_name: str = Field(default="")
    secondary_world_ids: list[str] = Field(default_factory=list)
    characters: list[PickedCharacter] = Field(default_factory=list)
    events: list[PickedEvent] = Field(default_factory=list)
    location_ids: list[str] = Field(default_factory=list)
    organization_ids: list[str] = Field(default_factory=list)

    storyline: str = Field(
        default="",
        description="The user's own plot idea, premise, twists, and desired ending.",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Optional hard creative rules (e.g., 'keep character X alive', 'no romance').",
    )

    @field_validator("secondary_world_ids", "location_ids", "organization_ids", "constraints", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


# ---------------------------------------------------------------------------
# Stage 1: StoryBible (Cast & World Harmonizer Output)
# ---------------------------------------------------------------------------


class HarmonizedCharacter(BaseModel):
    """A database or original character adapted into the target story world."""

    source_entity_id: str | None = None
    name: str
    origin_world: str = Field(default="")
    role_in_story: str = Field(default="supporting")
    adapted_background: str = Field(default="")
    traits: list[str] = Field(default_factory=list)
    flaws: list[str] = Field(default_factory=list)
    goals: list[str] = Field(default_factory=list)
    behavioral_tendencies: list[str] = Field(default_factory=list)
    voice_style: str = Field(default="")
    archetype: str = Field(default="")
    starting_location: str = Field(default="")
    starting_relationships: list[str] = Field(default_factory=list)

    @field_validator("traits", "flaws", "goals", "behavioral_tendencies", "starting_relationships", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class HarmonizedEvent(BaseModel):
    """A picked DB event adapted to fit the story's world and cast."""

    source_entity_id: str | None = None
    name: str
    origin_world: str = Field(default="")
    placement_hint: str = Field(default="any")
    adapted_summary: str = Field(default="")
    stakes: str = Field(default="")
    involved_characters: list[str] = Field(default_factory=list)

    @field_validator("involved_characters", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class HarmonizedLocation(BaseModel):
    """A key setting location available for scenes."""

    name: str
    location_type: str = Field(default="place")
    atmosphere: str = Field(default="")
    summary: str = Field(default="")


class StoryBible(BaseModel):
    """Stage 1 harmonized blueprint uniting the World, Cast, Events, and Rules."""

    title: str
    premise: str
    world_name: str
    genre: str = Field(default="")
    tone: str = Field(default="")
    setting_overview: str = Field(default="")
    world_rules: list[str] = Field(default_factory=list)
    locations: list[HarmonizedLocation] = Field(default_factory=list)
    organizations: list[str] = Field(default_factory=list)
    cast: list[HarmonizedCharacter] = Field(default_factory=list)
    adapted_events: list[HarmonizedEvent] = Field(default_factory=list)
    initial_relationships: list[str] = Field(default_factory=list)
    themes: list[str] = Field(default_factory=list)
    style_guide: str = Field(default="")

    @field_validator("world_rules", "organizations", "initial_relationships", "themes", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


# ---------------------------------------------------------------------------
# Stage 2: StoryOutline (Plot & Scene Beat Architect Output)
# ---------------------------------------------------------------------------


class SceneBeat(BaseModel):
    """A single actionable scene beat inside a chapter."""

    scene_id: str = Field(description="Unique ID such as ch01_sc01.")
    chapter_number: int = Field(ge=1)
    scene_number: int = Field(ge=1)
    title: str
    pov_character: str = Field(default="")
    location: str = Field(default="")
    present_characters: list[str] = Field(default_factory=list)
    incorporated_events: list[str] = Field(default_factory=list)
    dramatic_goal: str = Field(default="")
    conflict: str = Field(default="")
    outcome: str = Field(default="")
    emotional_shift: str = Field(default="")
    status: SceneStatus = "planned"

    @field_validator("present_characters", "incorporated_events", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class ChapterPlan(BaseModel):
    """A chapter grouping ordered scene beats."""

    chapter_number: int = Field(ge=1)
    title: str
    summary: str = Field(default="")
    scenes: list[SceneBeat] = Field(default_factory=list)


class StoryOutline(BaseModel):
    """Stage 2 structured chapter-by-chapter, scene-by-scene outline."""

    logline: str
    chapters: list[ChapterPlan] = Field(default_factory=list)

    def all_scenes(self) -> list[SceneBeat]:
        return [sc for ch in self.chapters for sc in ch.scenes]

    def get_scene(self, scene_id: str) -> SceneBeat | None:
        for ch in self.chapters:
            for sc in ch.scenes:
                if sc.scene_id == scene_id:
                    return sc
        return None


# ---------------------------------------------------------------------------
# Stage 3a: Behavior Prediction (Pre-Scene Simulation)
# ---------------------------------------------------------------------------


class CharacterBehaviorPlan(BaseModel):
    """Predicted in-character psychology, reaction, and voice cues for a scene."""

    character_name: str
    current_emotional_state: str = Field(default="")
    immediate_objective: str = Field(default="")
    hidden_tension: str = Field(default="")
    predicted_actions_and_reactions: str = Field(default="")
    voice_cues: str = Field(default="")


class SceneBehaviorBrief(BaseModel):
    """Pre-scene character behavior forecast grounded in traits, flaws, and live StoryState."""

    scene_id: str
    character_plans: list[CharacterBehaviorPlan] = Field(default_factory=list)
    expected_friction_points: list[str] = Field(default_factory=list)

    @field_validator("expected_friction_points", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


# ---------------------------------------------------------------------------
# Stage 3b: Live Continuity State & Critic
# ---------------------------------------------------------------------------


class CharacterLiveState(BaseModel):
    """Live tracking of a character's evolving state across scenes."""

    name: str
    location: str = Field(default="")
    status: str = Field(default="active")
    emotional_state: str = Field(default="")
    known_facts_or_secrets: list[str] = Field(default_factory=list)
    active_goals: list[str] = Field(default_factory=list)

    @field_validator("known_facts_or_secrets", "active_goals", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class StoryState(BaseModel):
    """Live continuity ledger persisted in `state.json` after each scene."""

    completed_scenes: list[str] = Field(default_factory=list)
    current_timeline_marker: str = Field(default="Beginning")
    character_states: dict[str, CharacterLiveState] = Field(default_factory=dict)
    relationship_updates: list[str] = Field(default_factory=list)
    open_plot_threads: list[str] = Field(default_factory=list)
    resolved_plot_threads: list[str] = Field(default_factory=list)
    scene_summaries: dict[str, str] = Field(default_factory=dict)


class SceneStateDelta(BaseModel):
    """Structured continuity diff extracted from a newly drafted scene."""

    scene_summary: str = Field(description="2-3 sentence summary of what actually happened in this scene.")
    timeline_marker: str = Field(default="")
    updated_characters: list[CharacterLiveState] = Field(default_factory=list)
    relationship_changes: list[str] = Field(default_factory=list)
    new_open_threads: list[str] = Field(default_factory=list)
    resolved_threads: list[str] = Field(default_factory=list)

    @field_validator("relationship_changes", "new_open_threads", "resolved_threads", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class CriticReport(BaseModel):
    """Automated continuity, voice, and pacing critique of a drafted scene."""

    scene_id: str
    in_character_score: int = Field(default=4, ge=1, le=5)
    world_consistency_score: int = Field(default=4, ge=1, le=5)
    pacing_score: int = Field(default=4, ge=1, le=5)
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    suggested_fixes: list[str] = Field(default_factory=list)

    @field_validator("in_character_score", "world_consistency_score", "pacing_score", mode="before")
    @classmethod
    def _clamp_score(cls, v: object) -> int:
        try:
            return max(1, min(5, round(float(v))))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 4

    @field_validator("strengths", "issues", "suggested_fixes", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)


class MidStoryInjectionResult(BaseModel):
    """Harmonized integration output when pulling a new DB entity into an active story."""

    entity_label: Literal["Character", "Event", "Location"]
    harmonized_character: HarmonizedCharacter | None = None
    harmonized_event: HarmonizedEvent | None = None
    harmonized_location: HarmonizedLocation | None = None
    new_plot_hooks: list[str] = Field(default_factory=list)
    relationship_hooks: list[str] = Field(default_factory=list)
    integration_summary: str = Field(default="")

    @field_validator("new_plot_hooks", "relationship_hooks", mode="before")
    @classmethod
    def _clean_lists(cls, v: object) -> list[str]:
        return _clean_str_list(v)
