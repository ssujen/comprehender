"""Phase-scoped specialist sub-agents for the autonomous Storyteller Showrunner."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from comprehender.agent.models import ResearchDossier
from comprehender.agent.protocol import HybridToolExecutor, SpecialistLoopResult
from comprehender.agent.tools import StorytellerToolRegistry
from comprehender.story.harmonizer import build_story_language_directive
from comprehender.story.models import CriticReport, SceneBeat, StoryBible, StoryBrief


class LoreResearcherSpecialist:
    """Autonomously explores FalkorDB before Stage 1 to surface missed lore, rivals, and causal links."""

    def __init__(
        self,
        executor: HybridToolExecutor,
        registry: StorytellerToolRegistry,
    ) -> None:
        self.executor = executor
        self.registry = registry

    def run(
        self,
        brief: StoryBrief,
        goal: str,
        *,
        max_steps: int = 5,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        budget_check: Callable[[], bool] | None = None,
    ) -> tuple[ResearchDossier, SpecialistLoopResult]:
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are the Lore Researcher specialist for an autonomous storytelling team.\n"
            "Inspect the user's StoryBrief and mission goal, then use your FalkorDB research tools "
            "to uncover useful canon details that enrich the story:\n"
            "- Check the Primary World snapshot for magic/tech rules, core conflicts, and key factions.\n"
            "- Inspect picked characters' full dossiers and pairwise relationships.\n"
            "- Search for 1-2 compelling connected characters, locations, or causal events if helpful.\n"
            "- Be concise and efficient: stop and call finish once you have strong lore context (usually 2-4 tool calls).\n"
            f"- {lang_rule}"
        )
        user_payload = {
            "mission_goal": goal or brief.storyline,
            "story_title": brief.title,
            "primary_world": brief.primary_world_name or brief.primary_world_id or "",
            "picked_characters": [
                {"name": c.name, "role": c.role_in_story, "source_world": c.source_world}
                for c in brief.characters
            ],
            "picked_events": [
                {"name": e.name, "placement": e.placement_hint, "source_world": e.source_world}
                for e in brief.events
            ],
            "storyline": brief.storyline,
            "constraints": brief.constraints,
        }
        loop_res = self.executor.run_loop(
            specialist_name="lore_researcher",
            system_prompt=system_prompt,
            user_prompt=json.dumps(user_payload, ensure_ascii=False, indent=2),
            tools=self.registry.research_tools(),
            max_steps=max_steps,
            on_event=on_event,
            budget_check=budget_check,
        )

        queried = [
            f"{h['tool']}({json.dumps(h['arguments'], ensure_ascii=False)})"
            for h in loop_res.tool_history
            if h.get("ok")
        ]
        dossier = ResearchDossier(
            summary=loop_res.summary,
            queried_entities=queried[:12],
        )
        return dossier, loop_res


class SceneLoreInvestigator:
    """Targeted lore verifier invoked when a Critic flags character/world/continuity gaps."""

    def __init__(
        self,
        executor: HybridToolExecutor,
        registry: StorytellerToolRegistry,
    ) -> None:
        self.executor = executor
        self.registry = registry

    def investigate(
        self,
        slug: str,
        brief: StoryBrief,
        scene: SceneBeat,
        critic: CriticReport,
        *,
        max_steps: int = 3,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        budget_check: Callable[[], bool] | None = None,
    ) -> tuple[str, SpecialistLoopResult]:
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Continuity & Canon Fact-Checker supporting a fiction Scene Reviser.\n"
            "The Critic flagged character, world-rule, or continuity issues in a drafted scene.\n"
            "Use your tools (1-2 targeted calls) to verify the exact canon character flaws/voice, "
            "world rules, or live continuity facts needed to fix those issues, then finish with a "
            "crisp bullet list of verified facts.\n"
            f"- {lang_rule}"
        )
        payload = {
            "scene_id": scene.scene_id,
            "scene_title": scene.title,
            "present_characters": scene.present_characters,
            "location": scene.location,
            "critic_scores": {
                "in_character": critic.in_character_score,
                "world_consistency": critic.world_consistency_score,
                "pacing": critic.pacing_score,
            },
            "critic_issues": critic.issues,
            "suggested_fixes": critic.suggested_fixes,
        }
        loop_res = self.executor.run_loop(
            specialist_name="lore_investigator",
            system_prompt=system_prompt,
            user_prompt=json.dumps(payload, ensure_ascii=False, indent=2),
            tools=self.registry.lore_investigation_tools(slug),
            max_steps=max_steps,
            on_event=on_event,
            budget_check=budget_check,
        )
        return loop_res.summary, loop_res


class StoryBibleSteerer:
    """Applies author steering feedback onto an existing StoryBible cleanly."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def steer_bible(
        self,
        brief: StoryBrief,
        bible: StoryBible,
        feedback: str,
    ) -> StoryBible:
        lang_rule = build_story_language_directive(brief.language)
        system_prompt = (
            "You are a Story Bible Architect revising an existing StoryBible based on the author's "
            "steering feedback.\n"
            "- Apply every requested change thoroughly while keeping all other strong character traits, "
            "flaws, voice styles, locations, and adapted events intact.\n"
            "- Return the complete updated StoryBible JSON.\n"
            f"- {lang_rule}"
        )
        payload = {
            "author_feedback": feedback,
            "story_brief": {
                "title": brief.title,
                "storyline": brief.storyline,
                "tone": brief.tone,
                "constraints": brief.constraints,
            },
            "current_bible": bible.model_dump(),
        }
        return self.llm.complete_structured(
            system_prompt,
            json.dumps(payload, ensure_ascii=False, indent=2),
            StoryBible,
        )
