"""Stage 2: Interactive Plot & Scene Beat Architect."""

from __future__ import annotations

import json

from comprehender.llm import StructuredLLM
from comprehender.story.harmonizer import build_story_language_directive
from comprehender.story.models import StoryBible, StoryBrief, StoryOutline

_FORMAT_GUIDANCE: dict[str, str] = {
    "short_story": (
        "FORMAT — SHORT STORY: Tight dramatic focus, rapid inciting hook, focused cast, and a resonant payoff."
    ),
    "novel": (
        "FORMAT — MULTI-CHAPTER NOVEL: Layered character arcs, escalating subplots, rich world-building, "
        "and strong chapter cliffhangers/turns."
    ),
    "light_novel": (
        "FORMAT — LIGHT NOVEL: Snappy pacing, vivid character chemistry, sharp dialogue hooks, clear scene "
        "setpieces, and memorable chapter reveals."
    ),
    "narration_script": (
        "FORMAT — EPISODIC NARRATION / VIDEO SCRIPT: Strong cold-open hook per chapter/episode, visual beats, "
        "punchy spoken narration cadence, and dramatic cliffhangers suited to audio/video storytelling."
    ),
}


def _normalize_outline_ids(outline: StoryOutline) -> StoryOutline:
    """Guarantee clean deterministic scene_id numbering (`ch01_sc01`, etc.) across chapters."""
    for ch_idx, chapter in enumerate(outline.chapters, start=1):
        chapter.chapter_number = ch_idx
        for sc_idx, scene in enumerate(chapter.scenes, start=1):
            scene.chapter_number = ch_idx
            scene.scene_number = sc_idx
            scene.scene_id = f"ch{ch_idx:02d}_sc{sc_idx:02d}"
    return outline


class StoryArchitect:
    """Stage 2 agent: generates and iteratively revises chapter/scene beat sheets."""

    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def generate_outline(
        self,
        brief: StoryBrief,
        bible: StoryBible,
    ) -> StoryOutline:
        """Create a structured Chapter -> Scene beat sheet from StoryBrief + StoryBible."""
        fmt_rule = _FORMAT_GUIDANCE.get(brief.format, _FORMAT_GUIDANCE["short_story"])
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Master Plot & Scene Architect designing an actionable chapter-by-chapter, "
            "scene-by-scene beat sheet.\n"
            f"- {fmt_rule}\n"
            f"- Plan {brief.target_chapters} chapter(s) with roughly {brief.scenes_per_chapter} scene(s) "
            "per chapter.\n"
            "- Weave the user's `storyline` AND every adapted DB event in `adapted_events` (honoring "
            "`placement_hint` such as inciting_incident, midpoint, climax) into concrete scenes.\n"
            "- Every scene MUST specify: `scene_id` (e.g., `ch01_sc01`), `pov_character`, `location`, "
            "`present_characters`, `dramatic_goal`, `conflict`, `outcome`, and `emotional_shift`.\n"
            "- Ensure each scene changes something (new revelation, alliance shift, setback, or escalation) "
            "so no scene is filler.\n"
            "- Respect all user `constraints`.\n"
            f"- {lang_rule}"
        )
        payload = {
            "storyline": brief.storyline,
            "pov": brief.pov,
            "tone": brief.tone,
            "target_chapters": brief.target_chapters,
            "scenes_per_chapter": brief.scenes_per_chapter,
            "constraints": brief.constraints,
            "story_bible": bible.model_dump(),
        }
        outline = self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            StoryOutline,
        )
        return _normalize_outline_ids(outline)

    def revise_outline(
        self,
        brief: StoryBrief,
        bible: StoryBible,
        current_outline: StoryOutline,
        feedback: str,
    ) -> StoryOutline:
        """Revise an existing outline based on user feedback while preserving drafted scenes."""
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Master Plot & Scene Architect revising an existing StoryOutline based on "
            "the author's feedback.\n"
            "- Apply the user's requested changes thoroughly while maintaining narrative momentum and "
            "world/character consistency with the StoryBible.\n"
            "- Preserve the `status` (`drafted`/`revised`) and core events of scenes already marked "
            "`drafted` or `revised` unless the user explicitly asks to alter them.\n"
            "- Keep `scene_id` formatted as `ch01_sc01`, `ch01_sc02`, etc.\n"
            f"- {lang_rule}"
        )
        payload = {
            "user_feedback": feedback,
            "storyline": brief.storyline,
            "constraints": brief.constraints,
            "story_bible_summary": {
                "title": bible.title,
                "premise": bible.premise,
                "world_name": bible.world_name,
                "cast": [
                    {"name": c.name, "role": c.role_in_story, "goals": c.goals[:3]}
                    for c in bible.cast
                ],
                "adapted_events": [e.model_dump() for e in bible.adapted_events],
            },
            "current_outline": current_outline.model_dump(),
        }
        revised = self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            StoryOutline,
        )
        return _normalize_outline_ids(revised)
