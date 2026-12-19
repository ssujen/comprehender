"""Stage 3b & 4: Scene Writer (sync + streaming), Continuity State Updater, Critic & Reviser."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from comprehender.llm import StoryLLM
from comprehender.models import dedupe_strings
from comprehender.story.harmonizer import build_story_language_directive
from comprehender.story.models import (
    CharacterLiveState,
    CriticReport,
    SceneBeat,
    SceneBehaviorBrief,
    SceneStateDelta,
    StoryBible,
    StoryBrief,
    StoryOutline,
    StoryState,
)

_FORMAT_PROSE_RULES: dict[str, str] = {
    "short_story": (
        "Write polished literary fiction prose with tight sensory grounding, subtext-rich dialogue, "
        "and strong narrative momentum."
    ),
    "novel": (
        "Write immersive novel prose with deep POV interiority, vivid world atmosphere, natural pacing, "
        "and sharp dialogue."
    ),
    "light_novel": (
        "Write brisk, engaging light-novel prose with crisp paragraph rhythm, expressive character "
        "chemistry, vivid action/emotion beats, and punchy dialogue."
    ),
    "narration_script": (
        "Write an episodic narration/storytelling script formatted cleanly with narrator beats, spoken "
        "dialogue lines, and concise `[VISUAL / ATMOSPHERE]` cues suitable for YouTube/audio storytelling."
    ),
}


def initialize_story_state(bible: StoryBible) -> StoryState:
    """Seed an initial StoryState from the harmonized StoryBible before Scene 1."""
    char_states: dict[str, CharacterLiveState] = {}
    for ch in bible.cast:
        char_states[ch.name] = CharacterLiveState(
            name=ch.name,
            location=ch.starting_location or (bible.locations[0].name if bible.locations else ""),
            status="active",
            emotional_state="steady",
            known_facts_or_secrets=[],
            active_goals=list(ch.goals[:4]),
        )
    return StoryState(
        completed_scenes=[],
        current_timeline_marker="Opening",
        character_states=char_states,
        relationship_updates=list(bible.initial_relationships[:12]),
        open_plot_threads=[e.name for e in bible.adapted_events[:8]],
        resolved_plot_threads=[],
        scene_summaries={},
    )


def apply_state_delta(
    state: StoryState,
    scene_id: str,
    delta: SceneStateDelta,
) -> StoryState:
    """Apply a structured SceneStateDelta onto a StoryState copy."""
    updated = state.model_copy(deep=True)
    if scene_id not in updated.completed_scenes:
        updated.completed_scenes.append(scene_id)
    if delta.timeline_marker.strip():
        updated.current_timeline_marker = delta.timeline_marker.strip()
    if delta.scene_summary.strip():
        updated.scene_summaries[scene_id] = delta.scene_summary.strip()

    for ch_update in delta.updated_characters:
        name = ch_update.name.strip()
        if not name:
            continue
        existing = updated.character_states.get(name)
        if existing:
            updated.character_states[name] = CharacterLiveState(
                name=name,
                location=ch_update.location.strip() or existing.location,
                status=ch_update.status.strip() or existing.status,
                emotional_state=ch_update.emotional_state.strip() or existing.emotional_state,
                known_facts_or_secrets=dedupe_strings(
                    existing.known_facts_or_secrets + ch_update.known_facts_or_secrets
                )[-15:],
                active_goals=dedupe_strings(
                    ch_update.active_goals if ch_update.active_goals else existing.active_goals
                )[:6],
            )
        else:
            updated.character_states[name] = ch_update

    updated.relationship_updates = dedupe_strings(
        updated.relationship_updates + delta.relationship_changes
    )[-25:]

    resolved_lower = {t.strip().lower() for t in delta.resolved_threads if t.strip()}
    remaining_open = [
        t for t in updated.open_plot_threads if t.strip().lower() not in resolved_lower
    ]
    updated.open_plot_threads = dedupe_strings(remaining_open + delta.new_open_threads)[-20:]
    updated.resolved_plot_threads = dedupe_strings(
        updated.resolved_plot_threads + delta.resolved_threads
    )[-30:]
    return updated


class SceneWriterEngine:
    """Drafts scenes, updates live continuity state, critiques consistency, and revises prose."""

    def __init__(self, llm: StoryLLM) -> None:
        self.llm = llm

    def _build_draft_prompts(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        outline: StoryOutline,
        scene: SceneBeat,
        state: StoryState,
        behavior: SceneBehaviorBrief | None,
        previous_scene_tail: str = "",
    ) -> tuple[str, str]:
        fmt_rule = _FORMAT_PROSE_RULES.get(brief.format, _FORMAT_PROSE_RULES["short_story"])
        lang_rule = build_story_language_directive(brief.language)

        # Subset bible to relevant characters & location to keep prompt tight and focused
        present_lower = {n.strip().lower() for n in scene.present_characters}
        if scene.pov_character:
            present_lower.add(scene.pov_character.strip().lower())
        cast_cards = [
            c.model_dump()
            for c in bible.cast
            if not present_lower or c.name.strip().lower() in present_lower
        ] or [c.model_dump() for c in bible.cast[:6]]

        loc_card = next(
            (loc.model_dump() for loc in bible.locations if loc.name.lower() == scene.location.lower()),
            {"name": scene.location},
        )

        # Recent continuity summaries (last 3 scenes)
        recent_summaries = [
            {"scene_id": sid, "summary": state.scene_summaries[sid]}
            for sid in state.completed_scenes[-3:]
            if sid in state.scene_summaries and sid != scene.scene_id
        ]

        # Upcoming scene hint so transitions flow naturally
        all_scenes = outline.all_scenes()
        next_scene_hint = ""
        for idx, sc in enumerate(all_scenes):
            if sc.scene_id == scene.scene_id and idx + 1 < len(all_scenes):
                nxt = all_scenes[idx + 1]
                next_scene_hint = f"{nxt.scene_id}: {nxt.title} — {nxt.dramatic_goal}"
                break

        system_prompt = (
            "You are a master fiction author drafting a single scene from an approved Story Bible, "
            "Scene Beat, and Character Behavior Brief.\n"
            f"- {fmt_rule}\n"
            f"- POV: `{brief.pov}` (POV character: {scene.pov_character or 'narrator'}). Tone: {brief.tone}.\n"
            f"- Target length: approximately {brief.words_per_scene} words (or equivalent length in Japanese).\n"
            "- Show, don't tell: embody every character's traits, flaws, behavioral tendencies, and voice cues "
            "through action, choices, and dialogue rather than summarizing them.\n"
            "- Obey all World Rules and live continuity facts strictly (do not contradict what characters know "
            "or where they are).\n"
            "- Output ONLY the scene prose itself (with a clean Markdown scene heading `# ...` if helpful); "
            "do NOT include meta-commentary, notes, or JSON.\n"
            f"- {lang_rule}"
        )

        user_payload: dict[str, Any] = {
            "story_title": bible.title,
            "world_name": bible.world_name,
            "world_rules": bible.world_rules[:10],
            "style_guide": bible.style_guide,
            "constraints": brief.constraints,
            "scene_beat": scene.model_dump(),
            "setting_location": loc_card,
            "present_cast_cards": cast_cards,
            "behavior_brief": behavior.model_dump() if behavior else None,
            "live_continuity": {
                "timeline": state.current_timeline_marker,
                "character_states": {
                    k: v.model_dump()
                    for k, v in state.character_states.items()
                    if not present_lower or k.strip().lower() in present_lower
                },
                "recent_relationship_updates": state.relationship_updates[-8:],
                "open_plot_threads": state.open_plot_threads[-8:],
                "recent_scene_summaries": recent_summaries,
            },
            "next_scene_foreshadow_hint": next_scene_hint,
        }
        user_prompt = json.dumps(user_payload, ensure_ascii=False, indent=2)
        if previous_scene_tail.strip():
            user_prompt += (
                "\n\nTRAILING EXCERPT FROM IMMEDIATELY PRECEDING SCENE (for seamless continuity):\n"
                f"{previous_scene_tail.strip()[-1200:]}"
            )
        return system_prompt, user_prompt

    def draft_scene(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        outline: StoryOutline,
        scene: SceneBeat,
        state: StoryState,
        behavior: SceneBehaviorBrief | None = None,
        previous_scene_tail: str = "",
    ) -> str:
        """Draft full prose for a single scene synchronously."""
        sys_p, usr_p = self._build_draft_prompts(
            brief=brief,
            bible=bible,
            outline=outline,
            scene=scene,
            state=state,
            behavior=behavior,
            previous_scene_tail=previous_scene_tail,
        )
        return self.llm.complete_text(sys_p, usr_p)

    def stream_draft_scene(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        outline: StoryOutline,
        scene: SceneBeat,
        state: StoryState,
        behavior: SceneBehaviorBrief | None = None,
        previous_scene_tail: str = "",
    ) -> Iterator[str]:
        """Stream drafted prose tokens for a single scene."""
        sys_p, usr_p = self._build_draft_prompts(
            brief=brief,
            bible=bible,
            outline=outline,
            scene=scene,
            state=state,
            behavior=behavior,
            previous_scene_tail=previous_scene_tail,
        )
        yield from self.llm.stream_text(sys_p, usr_p)

    def extract_state_delta(
        self,
        *,
        brief: StoryBrief,
        scene: SceneBeat,
        state: StoryState,
        drafted_prose: str,
    ) -> SceneStateDelta:
        """Extract live continuity updates from a drafted scene."""
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Story Continuity Tracker extracting factual state updates from a newly drafted scene.\n"
            "- Summarize what actually happened in 2-3 crisp sentences (`scene_summary`).\n"
            "- Record updated locations, physical/social statuses, emotional states, new secrets/facts learned, "
            "and updated goals for characters who appeared.\n"
            "- Record concrete `relationship_changes`, `new_open_threads`, and `resolved_threads`.\n"
            "- Report ONLY facts explicitly shown in the drafted scene.\n"
            f"- {lang_rule}"
        )
        payload = {
            "scene_id": scene.scene_id,
            "scene_title": scene.title,
            "prior_open_threads": state.open_plot_threads[-10:],
            "prior_timeline": state.current_timeline_marker,
            "drafted_scene_prose": drafted_prose[:10000],
        }
        return self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            SceneStateDelta,
        )

    def critique_scene(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        scene: SceneBeat,
        state: StoryState,
        drafted_prose: str,
    ) -> CriticReport:
        """Evaluate a drafted scene for in-character consistency, world rules, and pacing."""
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a sharp Developmental Fiction Editor critiquing a drafted scene against its "
            "Story Bible, Scene Beat, and Continuity State.\n"
            "- Score 1-5 on `in_character_score`, `world_consistency_score`, and `pacing_score`.\n"
            "- List specific `issues` (out-of-character lines, broken world rules, continuity slips, "
            "flat pacing) and actionable `suggested_fixes`.\n"
            f"- {lang_rule}"
        )
        payload = {
            "scene_beat": scene.model_dump(),
            "world_rules": bible.world_rules[:10],
            "cast_profiles": [
                {
                    "name": c.name,
                    "traits": c.traits[:5],
                    "flaws": c.flaws[:4],
                    "behavioral_tendencies": c.behavioral_tendencies[:4],
                    "voice_style": c.voice_style,
                }
                for c in bible.cast
            ],
            "live_state_threads": state.open_plot_threads[-8:],
            "drafted_prose": drafted_prose[:10000],
        }
        report = self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            CriticReport,
        )
        report.scene_id = scene.scene_id
        return report

    def _build_revision_prompts(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        scene: SceneBeat,
        state: StoryState,
        current_prose: str,
        feedback: str,
    ) -> tuple[str, str]:
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a master fiction editor revising a drafted scene based on specific author/critic feedback.\n"
            "- Apply every requested change while preserving strong passages, character voices, world rules, "
            "and overall continuity.\n"
            "- Output ONLY the revised complete scene prose (no meta-commentary).\n"
            f"- {lang_rule}"
        )
        user_prompt = (
            f"REVISION FEEDBACK:\n{feedback.strip()}\n\n"
            f"SCENE BEAT:\n{json.dumps(scene.model_dump(), ensure_ascii=False, indent=2)}\n\n"
            f"WORLD RULES:\n{json.dumps(bible.world_rules[:10], ensure_ascii=False)}\n\n"
            f"OPEN PLOT THREADS:\n{json.dumps(state.open_plot_threads[-8:], ensure_ascii=False)}\n\n"
            f"CURRENT SCENE PROSE:\n{current_prose}"
        )
        return system_prompt, user_prompt

    def revise_scene(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        scene: SceneBeat,
        state: StoryState,
        current_prose: str,
        feedback: str,
    ) -> str:
        """Rewrite a drafted scene incorporating user or critic feedback."""
        sys_p, usr_p = self._build_revision_prompts(
            brief=brief,
            bible=bible,
            scene=scene,
            state=state,
            current_prose=current_prose,
            feedback=feedback,
        )
        return self.llm.complete_text(sys_p, usr_p)

    def stream_revise_scene(
        self,
        *,
        brief: StoryBrief,
        bible: StoryBible,
        scene: SceneBeat,
        state: StoryState,
        current_prose: str,
        feedback: str,
    ) -> Iterator[str]:
        """Stream a revised scene incorporating user or critic feedback."""
        sys_p, usr_p = self._build_revision_prompts(
            brief=brief,
            bible=bible,
            scene=scene,
            state=state,
            current_prose=current_prose,
            feedback=feedback,
        )
        yield from self.llm.stream_text(sys_p, usr_p)
