"""End-to-end tests for StoryShowrunner, specialists, approval gates, and Critic self-revision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from comprehender.agent.models import GateDecision, JsonAgentStep, RunBudget, RunConfig
from comprehender.agent.showrunner import StoryShowrunner
from comprehender.agent.store import AgentRunStore
from comprehender.config import Settings
from comprehender.story.models import (
    CriticReport,
    PickedCharacter,
    PickedEvent,
    StoryBible,
    StoryBrief,
)
from comprehender.story.project import StoryOrchestrator, StoryProjectStore
from tests.test_story_engine import FakeStoryGraph, FakeStoryLLM


class FakeAgentStoryLLM(FakeStoryLLM):
    """Extends FakeStoryLLM with scripted JsonAgentStep tool calls & escalating Critic scores."""

    def __init__(self, *, critic_scores: list[int]) -> None:
        super().__init__()
        self._critic_scores = list(critic_scores)
        self._agent_steps = [
            # LoreResearcher step 1: inspect world snapshot
            JsonAgentStep(
                thought="Check Cloudspire rules and cast",
                action="get_world_snapshot",
                arguments={"world_name_or_id": "Cloudspire"},
            ),
            # LoreResearcher step 2: finish research
            JsonAgentStep(
                thought="Got enough lore context",
                action="finish",
                final_summary="Cloudspire is governed by the Aether Guild; Elena clashes with the blockade.",
            ),
            # SceneLoreInvestigator step 1 (triggered when Critic < 4): check Elena's dossier
            JsonAgentStep(
                thought="Verify Elena's canon flaws and voice",
                action="get_entity_dossier",
                arguments={"label": "Character", "name_or_id": "Elena"},
            ),
            # SceneLoreInvestigator step 2: finish investigation
            JsonAgentStep(
                thought="Verified Elena's blunt voice and stubborn streak",
                action="finish",
                final_summary="Elena speaks briskly and refuses to back down under pressure.",
            ),
        ]

    def complete_with_tools(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Force local-first JSON fallback path in tests
        return {"supported": False, "content": "", "tool_calls": [], "finish_reason": "fallback"}

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
    ) -> Any:
        if response_model is JsonAgentStep:
            if self._agent_steps:
                return self._agent_steps.pop(0)
            return JsonAgentStep(thought="Done", action="finish", final_summary="Verified.")
        if response_model is CriticReport:
            score = self._critic_scores.pop(0) if self._critic_scores else 5
            return CriticReport(
                scene_id="ch01_sc01",
                in_character_score=score,
                world_consistency_score=score,
                pacing_score=score,
                issues=[] if score >= 4 else ["Elena sounded too passive for her canon flaws."],
                suggested_fixes=[] if score >= 4 else ["Make Elena confront the blockade captain directly."],
            )
        if response_model is StoryBible and "author_feedback" in user_prompt:
            bible = super().complete_structured(system_prompt, user_prompt, response_model)
            bible.premise = "Steered premise: Elena defies the Aether Guild with razor-sharp wit."
            return bible
        return super().complete_structured(system_prompt, user_prompt, response_model)


def _seed_brief(store: StoryProjectStore, slug: str = "skybreaker") -> StoryBrief:
    brief = StoryBrief(
        slug=slug,
        title="Skybreaker",
        format="short_story",
        primary_world_id="wrl_cloudspire",
        primary_world_name="Cloudspire",
        characters=[
            PickedCharacter(
                entity_id="chr_elena",
                name="Captain Elena Vance",
                source_world="Cloudspire",
                role_in_story="protagonist",
            )
        ],
        events=[
            PickedEvent(
                entity_id="evt_blockade",
                name="The Aether Blockade",
                source_world="Cloudspire",
                placement_hint="inciting_incident",
            )
        ],
        storyline="Elena defies the blockade at Cloudspire Port.",
    )
    store.save_brief(brief)
    return brief


def test_supervised_showrunner_gates_steer_critic_loop_and_publish(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        stories_dir=tmp_path / "stories",
        embedding_db=tmp_path / "embeddings.db",
        agent_db=tmp_path / "agent_runs.db",
        embedding_model="",
    )
    graph = FakeStoryGraph()
    llm = FakeAgentStoryLLM(critic_scores=[3, 5])
    proj_store = StoryProjectStore(settings.stories_dir)
    _seed_brief(proj_store)

    orch = StoryOrchestrator(settings, graph=graph, story_llm=llm, store=proj_store)  # type: ignore[arg-type]
    run_store = AgentRunStore(settings.agent_db, settings.stories_dir)
    runner = StoryShowrunner(orch, run_store)

    cfg = RunConfig(
        mode="supervised",
        tool_mode="auto",
        gates=["bible", "outline", "publish"],
        export_formats=["md", "epub"],
        allow_publish=True,
        budget=RunBudget(max_steps=40, max_revisions_per_scene=2, critic_min_score=4),
    )
    rec = runner.start_run("skybreaker", config=cfg)

    # 1. Runs LoreResearcher + Harmonize -> pauses at 'bible' gate
    rec = runner.step_until_pause_or_done(rec.run_id)
    assert rec.status == "waiting_approval"
    assert rec.pending_gate is not None
    assert rec.pending_gate.gate_kind == "bible"
    assert rec.usage.tool_calls_used >= 1

    # 2. Author steers Story Bible -> re-presents 'bible' gate with updated premise
    rec = runner.resolve_gate(
        rec.run_id, GateDecision(action="steer", feedback="Make Elena sharper and more rebellious")
    )
    assert rec.status == "waiting_approval"
    assert rec.pending_gate is not None
    assert "Steered premise" in rec.pending_gate.artifact_preview["premise"]

    # 3. Author approves Story Bible -> generates Outline -> pauses at 'outline' gate
    rec = runner.resolve_gate(rec.run_id, GateDecision(action="approve"))
    rec = runner.step_until_pause_or_done(rec.run_id)
    assert rec.status == "waiting_approval"
    assert rec.pending_gate is not None
    assert rec.pending_gate.gate_kind == "outline"

    # 4. Author approves Outline -> drafts scene -> Critic 3/5 -> LoreInvestigator -> Revise -> Critic 5/5 -> Exports -> pauses at 'publish' gate
    rec = runner.resolve_gate(rec.run_id, GateDecision(action="approve"))
    rec = runner.step_until_pause_or_done(rec.run_id)
    assert rec.status == "waiting_approval"
    assert rec.pending_gate is not None
    assert rec.pending_gate.gate_kind == "publish"
    assert rec.usage.scenes_drafted == 1
    assert rec.usage.revisions_used == 1
    assert len(rec.exports) == 2

    # 5. Author approves Publish -> completes cleanly & creates isolated generated World
    rec = runner.resolve_gate(rec.run_id, GateDecision(action="approve"))
    rec = runner.step_until_pause_or_done(rec.run_id)
    assert rec.status == "completed"
    assert rec.current_phase == "done"
    assert rec.published_world is not None
    assert rec.published_world["origin"] == "generated"
    assert len(graph.published_worlds) == 1

    # Verify persisted JSONL trace captured tool calls, critic scores, and gates
    trace = run_store.read_trace("skybreaker", rec.run_id)
    ev_names = {e.event for e in trace}
    assert {"run_started", "tool_call", "tool_result", "gate_waiting", "critic_report", "scene_revised", "run_completed"}.issubset(ev_names)
    snapshot_results = [
        e.data for e in trace if e.event == "tool_result" and e.data.get("tool") == "get_world_snapshot"
    ]
    assert snapshot_results and snapshot_results[0]["ok"] is True


def test_full_auto_respects_max_revisions_per_scene_cap(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        stories_dir=tmp_path / "stories",
        embedding_db=tmp_path / "embeddings.db",
        agent_db=tmp_path / "agent_runs.db",
        embedding_model="",
    )
    graph = FakeStoryGraph()
    # Critic stays at 2/5 forever -> must stop after max_revisions_per_scene=2
    llm = FakeAgentStoryLLM(critic_scores=[2, 2, 2, 2])
    proj_store = StoryProjectStore(settings.stories_dir)
    _seed_brief(proj_store, slug="stubborn-critic")

    orch = StoryOrchestrator(settings, graph=graph, story_llm=llm, store=proj_store)  # type: ignore[arg-type]
    run_store = AgentRunStore(settings.agent_db, settings.stories_dir)
    runner = StoryShowrunner(orch, run_store)

    cfg = RunConfig(
        mode="full_auto",
        tool_mode="json",
        export_formats=["md"],
        allow_publish=False,
        run_research=False,
        budget=RunBudget(max_steps=40, max_revisions_per_scene=2, critic_min_score=4),
    )
    rec = runner.start_run("stubborn-critic", config=cfg)
    rec = runner.step_until_pause_or_done(rec.run_id)
    assert rec.status == "completed"
    assert rec.usage.revisions_used == 2
    trace = run_store.read_trace("stubborn-critic", rec.run_id)
    assert any(e.event == "budget_warning" for e in trace)
