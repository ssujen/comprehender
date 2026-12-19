"""Stage 3a: Pre-scene Character Behavior & Reaction Predictor."""

from __future__ import annotations

import json
from typing import Any

from comprehender.llm import StructuredLLM
from comprehender.story.harmonizer import build_story_language_directive
from comprehender.story.models import (
    SceneBeat,
    SceneBehaviorBrief,
    StoryBible,
    StoryBrief,
    StoryState,
)


class CharacterBehaviorEngine:
    """Forecasts how present characters will think, speak, and act before drafting a scene."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def predict_scene_behavior(
        self,
        brief: StoryBrief,
        bible: StoryBible,
        scene: SceneBeat,
        state: StoryState,
    ) -> SceneBehaviorBrief:
        """Simulate in-character motivations, blind spots, reactions, and voice cues for a scene."""
        present_lower = {name.strip().lower() for name in scene.present_characters}
        if scene.pov_character:
            present_lower.add(scene.pov_character.strip().lower())

        matched_cast: list[dict[str, Any]] = []
        for ch in bible.cast:
            if not present_lower or ch.name.strip().lower() in present_lower:
                live = state.character_states.get(ch.name)
                matched_cast.append(
                    {
                        "name": ch.name,
                        "role": ch.role_in_story,
                        "archetype": ch.archetype,
                        "traits": ch.traits,
                        "flaws": ch.flaws,
                        "goals": ch.goals,
                        "behavioral_tendencies": ch.behavioral_tendencies,
                        "voice_style": ch.voice_style,
                        "starting_relationships": ch.starting_relationships,
                        "live_state": live.model_dump() if live else None,
                    }
                )

        if not matched_cast:
            matched_cast = [
                {
                    "name": c.name,
                    "role": c.role_in_story,
                    "traits": c.traits,
                    "flaws": c.flaws,
                    "goals": c.goals,
                    "behavioral_tendencies": c.behavioral_tendencies,
                    "voice_style": c.voice_style,
                }
                for c in bible.cast[:6]
            ]

        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Character Psychology & Behavior Predictor for fiction writing.\n"
            "Given each present character's traits, flaws, goals, behavioral tendencies, voice style, "
            "and current live story state, predict how each character will genuinely react during this scene.\n"
            "- Ground every prediction in their `flaws` and `behavioral_tendencies` (e.g., an impulsive "
            "prideful character escalates rather than apologizing; a secretive scholar withholds key truths).\n"
            "- Highlight `expected_friction_points` where characters' goals, secrets, or worldviews clash.\n"
            "- Provide concrete `voice_cues` (sentence rhythm, vocabulary, verbal habits) so their dialogue "
            "sounds unmistakable.\n"
            f"- {lang_rule}"
        )

        payload = {
            "scene_beat": scene.model_dump(),
            "world_rules": bible.world_rules[:8],
            "present_characters": matched_cast,
            "recent_relationship_updates": state.relationship_updates[-8:],
            "open_plot_threads": state.open_plot_threads[-8:],
            "recent_scene_summaries": list(state.scene_summaries.values())[-3:],
        }
        result = self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            SceneBehaviorBrief,
        )
        result.scene_id = scene.scene_id
        return result
