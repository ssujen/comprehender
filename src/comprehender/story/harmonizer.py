"""Stage 1: Cast & World Harmonizer producing an editable StoryBible."""

from __future__ import annotations

import json
from typing import Any, Literal

from comprehender.llm import StructuredLLM
from comprehender.story.models import (
    MidStoryInjectionResult,
    StoryBible,
    StoryBrief,
    StoryState,
)


def build_story_language_directive(language: str) -> str:
    """Return a prompt instruction controlling story output language."""
    lang = (language or "auto").strip().lower()
    if lang in {"ja", "jp", "japanese", "日本語"}:
        return (
            "LANGUAGE: Write all story planning, names/descriptions, dialogue, and prose in natural, "
            "literary Japanese (日本語). Keep JSON field keys and enum values in English."
        )
    if lang in {"en", "eng", "english"}:
        return "LANGUAGE: Write all planning, descriptions, dialogue, and prose in rich, natural English."
    return (
        "LANGUAGE: Match the primary language of the user's Storyline and selected world/characters "
        "(use Japanese if the user's storyline is in Japanese; otherwise English)."
    )


class StoryHarmonizer:
    """Stage 1 agent: harmonizes remixed characters, events, and worlds into a coherent StoryBible."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def harmonize(
        self,
        brief: StoryBrief,
        context_bundle: dict[str, Any],
    ) -> StoryBible:
        """Build a cohesive StoryBible uniting selected DB elements with the user's storyline."""
        remix_rules = {
            "harmonized_adaptation": (
                "REMIX MODE — HARMONIZED ADAPTATION: Seamlessly adapt characters and events imported from "
                "other worlds so their backgrounds, gear, and social standing fit naturally inside the "
                "primary World's rules and era, WHILE strictly preserving each character's core personality "
                "traits, flaws, goals, behavioral tendencies, archetype, and distinctive voice."
            ),
            "portal_crossover": (
                "REMIX MODE — PORTAL CROSSOVER: Preserve characters' original-world backgrounds and abilities "
                "as genuine cross-world arrivals colliding with the primary World; clearly establish the rules "
                "and friction of that crossover."
            ),
            "faithful": (
                "REMIX MODE — FAITHFUL: Stay closely aligned with the primary World's established canon, "
                "rules, locations, and existing character relationships."
            ),
        }[brief.remix_mode]

        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a master Story Bible Architect and World-Cast Harmonizer.\n"
            "Your job is to take the user's Storyline plus their picked Worlds, Characters, Events, "
            "Locations, and Organizations from a Stories Knowledge Graph, and synthesize a tight, "
            "internally consistent StoryBible ready for outlining and chapter-by-chapter drafting.\n"
            f"- {remix_rules}\n"
            "- Establish clear starting relationships between ALL major picked characters (building on "
            "existing pairwise graph relationships where present, and inventing compelling narrative ties "
            "between characters pulled from different source worlds).\n"
            "- Preserve concrete `flaws`, `behavioral_tendencies`, and `voice_style` for every character so "
            "each character acts and speaks distinctly.\n"
            "- Adapt every picked Event into `adapted_events` showing how it connects to the user's storyline "
            "and which picked characters it affects.\n"
            "- Respect all user `constraints`.\n"
            f"- {lang_rule}"
        )

        user_payload = {
            "story_brief": {
                "title": brief.title,
                "format": brief.format,
                "tone": brief.tone,
                "pov": brief.pov,
                "remix_mode": brief.remix_mode,
                "storyline": brief.storyline,
                "constraints": brief.constraints,
            },
            "retrieved_database_context": context_bundle,
        }
        return self.llm.complete_structured(
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False, indent=2),
            StoryBible,
        )

    def harmonize_mid_story_injection(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        state: StoryState,
        entity_label: Literal["Character", "Event", "Location"],
        entity_dossier: dict[str, Any],
        integration_note: str,
    ) -> MidStoryInjectionResult:
        """Harmonize a newly picked DB Character, Event, or Location into an in-progress story."""
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Story Bible Continuity Architect integrating a newly selected database entity "
            f"({entity_label}) into an IN-PROGRESS story without contradicting prior completed scenes.\n"
            f"- Populate the matching field (`harmonized_character`, `harmonized_event`, or `harmonized_location`) "
            "adapted to the current World rules, tone, and live story state.\n"
            "- Propose concrete `new_plot_hooks` and `relationship_hooks` tying the newcomer into active threads.\n"
            f"- {lang_rule}"
        )
        payload = {
            "story_title": bible.title,
            "world_name": bible.world_name,
            "world_rules": bible.world_rules[:10],
            "current_cast": [
                {"name": c.name, "role": c.role_in_story, "goals": c.goals[:3]}
                for c in bible.cast[:12]
            ],
            "live_state": {
                "timeline": state.current_timeline_marker,
                "open_plot_threads": state.open_plot_threads[-10:],
                "recent_summaries": list(state.scene_summaries.values())[-3:],
            },
            "injected_entity_label": entity_label,
            "injected_entity_dossier": entity_dossier,
            "user_integration_note": integration_note,
        }
        return self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            MidStoryInjectionResult,
        )
