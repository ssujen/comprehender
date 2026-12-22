"""Showrunner orchestrator & background mission manager for autonomous storytelling."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from comprehender.agent.models import (
    AgentPhase,
    AgentRunRecord,
    GateDecision,
    PendingGate,
    RunConfig,
    TraceEvent,
)
from comprehender.agent.protocol import HybridToolExecutor
from comprehender.agent.specialists import (
    LoreResearcherSpecialist,
    SceneLoreInvestigator,
    StoryBibleSteerer,
)
from comprehender.agent.store import AgentRunStore
from comprehender.agent.tools import StorytellerToolRegistry
from comprehender.search import HybridSearchIndex
from comprehender.story.project import StoryOrchestrator


class StoryShowrunner:
    """State-machine orchestrator coordinating phase-scoped specialists, gates, and budgets."""

    def __init__(
        self,
        orchestrator: StoryOrchestrator,
        run_store: AgentRunStore,
        *,
        search_index: HybridSearchIndex | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.store = orchestrator.store
        self.run_store = run_store
        self.search_index = search_index
        self.registry = StorytellerToolRegistry(orchestrator, search_index=search_index)
        self._stop_signals: dict[str, str] = {}  # run_id -> "pause" | "abort"
        self._lock = threading.Lock()

    def request_pause(self, run_id: str) -> None:
        with self._lock:
            self._stop_signals[run_id] = "pause"

    def request_abort(self, run_id: str) -> None:
        with self._lock:
            self._stop_signals[run_id] = "abort"

    def _consume_signal(self, run_id: str) -> str | None:
        with self._lock:
            return self._stop_signals.pop(run_id, None)

    def _emit(
        self,
        record: AgentRunRecord,
        event_name: str,
        *,
        specialist: str = "showrunner",
        data: dict[str, Any] | None = None,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> TraceEvent:
        ev = TraceEvent(
            event=event_name,
            phase=record.current_phase,
            specialist=specialist,
            data=data or {},
        )
        ev = self.run_store.append_event(record, ev)
        if on_event is not None:
            on_event(ev)
        return ev

    def start_run(
        self,
        slug: str,
        *,
        goal: str = "",
        config: RunConfig | None = None,
    ) -> AgentRunRecord:
        # Validate project exists immediately
        brief = self.store.load_brief(slug)
        cfg = config or RunConfig(
            tool_mode=self.orchestrator.settings.agent_tool_mode,
        )
        record = self.run_store.create_run(
            brief.slug,
            goal=goal or brief.storyline,
            config=cfg,
        )
        self._emit(
            record,
            "run_started",
            data={
                "run_id": record.run_id,
                "slug": record.slug,
                "mode": record.mode,
                "goal": record.goal,
                "gates": cfg.gates,
                "budget": cfg.budget.model_dump(),
            },
        )
        return record

    def _check_budget_ok(self, record: AgentRunRecord, started_monotonic: float) -> bool:
        elapsed = time.monotonic() - started_monotonic
        return (
            record.usage.steps_used < record.config.budget.max_steps
            and (record.usage.elapsed_seconds + elapsed) < record.config.budget.max_wall_seconds
        )

    def _make_executor(self, record: AgentRunRecord) -> HybridToolExecutor:
        return HybridToolExecutor(
            self.orchestrator.llm,
            tool_mode=record.config.tool_mode,
            result_max_chars=record.config.budget.tool_result_max_chars,
        )

    def _gate_approved(self, run_id: str, gate_kind: str) -> bool:
        cp = self.run_store.load_checkpoint(run_id, "gates") or {}
        return bool(cp.get(gate_kind))

    def _mark_gate_approved(self, run_id: str, gate_kind: str) -> None:
        cp = self.run_store.load_checkpoint(run_id, "gates") or {}
        cp[gate_kind] = True
        self.run_store.save_checkpoint(run_id, "gates", cp)

    def resolve_gate(
        self,
        run_id: str,
        decision: GateDecision,
        *,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> AgentRunRecord:
        """Apply an author's Approve / Steer / Abort decision to a paused gate."""
        record = self.run_store.get_run(run_id)
        if record is None:
            raise FileNotFoundError(f"Agent run not found: {run_id}")
        if record.status != "waiting_approval" or record.pending_gate is None:
            raise ValueError(f"Run {run_id} is not waiting for approval (status={record.status}).")

        gate = record.pending_gate
        self._emit(
            record,
            "gate_resolved",
            data={
                "gate_kind": gate.gate_kind,
                "action": decision.action,
                "feedback": decision.feedback,
            },
            on_event=on_event,
        )

        if decision.action == "abort":
            record.status = "aborted"
            record.pending_gate = None
            self.run_store.save_run(record)
            self._emit(record, "run_aborted", data={"reason": decision.feedback or "Aborted at gate"}, on_event=on_event)
            return record

        if decision.action == "approve":
            self._mark_gate_approved(run_id, gate.gate_kind)
            record.pending_gate = None
            record.status = "running"
            # Advance past the gated phase cleanly
            if gate.gate_kind == "bible":
                record.current_phase = "outline"
            elif gate.gate_kind == "outline":
                record.current_phase = "drafting"
            elif gate.gate_kind == "publish":
                # Keep current_phase='publish' so runner executes publish now that gate is approved
                record.current_phase = "publish"
            self.run_store.save_run(record)
            return record

        # decision.action == "steer"
        feedback = decision.feedback.strip()
        if gate.gate_kind == "bible":
            brief = self.store.load_brief(record.slug)
            bible = self.store.load_bible(record.slug)
            if bible is not None and feedback:
                steerer = StoryBibleSteerer(self.orchestrator.llm)
                updated_bible = steerer.steer_bible(brief, bible, feedback)
                self.store.save_bible(record.slug, updated_bible)
                record.usage.steps_used += 1
                record.pending_gate = PendingGate(
                    gate_kind="bible",
                    title="Review Updated Story Bible",
                    summary=f"Applied steering feedback: {feedback[:140]}",
                    artifact_preview={
                        "world_name": updated_bible.world_name,
                        "premise": updated_bible.premise,
                        "cast": [
                            {"name": c.name, "role": c.role_in_story, "flaws": c.flaws[:3]}
                            for c in updated_bible.cast
                        ],
                        "world_rules": updated_bible.world_rules[:8],
                    },
                )
                self.run_store.save_run(record)
                self._emit(
                    record,
                    "gate_waiting",
                    specialist="story_planner",
                    data=record.pending_gate.model_dump(),
                    on_event=on_event,
                )
                return record
            self._mark_gate_approved(run_id, "bible")
            record.pending_gate = None
            record.status = "running"
            record.current_phase = "outline"
            self.run_store.save_run(record)
            return record

        if gate.gate_kind == "outline":
            if feedback:
                revised = self.orchestrator.revise_outline(record.slug, feedback)
                record.usage.steps_used += 1
                record.pending_gate = PendingGate(
                    gate_kind="outline",
                    title="Review Revised Story Outline",
                    summary=f"Applied outline feedback: {feedback[:140]}",
                    artifact_preview={
                        "logline": revised.logline,
                        "chapters": [
                            {
                                "chapter": ch.chapter_number,
                                "title": ch.title,
                                "scenes": [
                                    {"scene_id": s.scene_id, "title": s.title, "goal": s.dramatic_goal}
                                    for s in ch.scenes
                                ],
                            }
                            for ch in revised.chapters
                        ],
                    },
                )
                self.run_store.save_run(record)
                self._emit(
                    record,
                    "gate_waiting",
                    specialist="story_planner",
                    data=record.pending_gate.model_dump(),
                    on_event=on_event,
                )
                return record
            self._mark_gate_approved(run_id, "outline")
            record.pending_gate = None
            record.status = "running"
            record.current_phase = "drafting"
            self.run_store.save_run(record)
            return record

        if gate.gate_kind == "publish":
            if feedback:
                record.config.publish_world_name = feedback
            self._mark_gate_approved(run_id, "publish")
            record.pending_gate = None
            record.status = "running"
            record.current_phase = "publish"
            self.run_store.save_run(record)
            return record

        # Default fallback for inject or low-score gates
        self._mark_gate_approved(run_id, gate.gate_kind)
        record.pending_gate = None
        record.status = "running"
        self.run_store.save_run(record)
        return record

    def step_until_pause_or_done(
        self,
        run_id: str,
        *,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> AgentRunRecord:
        """Advance an autonomous run until completion, failure, budget exhaustion, or human gate."""
        record = self.run_store.get_run(run_id)
        if record is None:
            raise FileNotFoundError(f"Agent run not found: {run_id}")
        if record.status in {"completed", "aborted"}:
            return record
        if record.status == "waiting_approval":
            return record

        record.status = "running"
        self.run_store.save_run(record)
        started_monotonic = time.monotonic()

        def _check_interrupt() -> bool:
            sig = self._consume_signal(run_id)
            if sig == "pause":
                record.status = "paused"
                record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                self.run_store.save_run(record)
                self._emit(record, "run_paused", data={"phase": record.current_phase}, on_event=on_event)
                return True
            if sig == "abort":
                record.status = "aborted"
                record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                self.run_store.save_run(record)
                self._emit(record, "run_aborted", data={"reason": "Aborted by user"}, on_event=on_event)
                return True
            return False

        def _set_phase(next_phase: AgentPhase) -> None:
            record.current_phase = next_phase
            self.run_store.save_run(record)
            self._emit(record, "phase_changed", data={"phase": next_phase}, on_event=on_event)

        executor = self._make_executor(record)

        try:
            while record.status == "running" and record.current_phase != "done":
                if _check_interrupt():
                    return record

                if not self._check_budget_ok(record, started_monotonic):
                    self._emit(
                        record,
                        "budget_warning",
                        data={
                            "message": "Run budget exhausted; pausing before completing remaining phases.",
                            "usage": record.usage.model_dump(),
                        },
                        on_event=on_event,
                    )
                    record.status = "paused"
                    record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                    self.run_store.save_run(record)
                    return record

                phase = record.current_phase

                # ---- PHASE 1: LORE RESEARCH ----
                if phase == "research":
                    brief = self.store.load_brief(record.slug)
                    self._emit(
                        record,
                        "specialist_started",
                        specialist="lore_researcher",
                        data={"phase": "research", "slug": record.slug},
                        on_event=on_event,
                    )
                    researcher = LoreResearcherSpecialist(executor, self.registry)
                    dossier, loop_res = researcher.run(
                        brief,
                        record.goal,
                        max_steps=min(6, record.config.budget.max_tool_calls_per_stage),
                        on_event=lambda name, payload: self._emit(
                            record,
                            name,
                            specialist="lore_researcher",
                            data=payload,
                            on_event=on_event,
                        ),
                        budget_check=lambda: self._check_budget_ok(record, started_monotonic),
                    )
                    record.usage.steps_used += max(1, loop_res.steps_used)
                    record.usage.tool_calls_used += loop_res.tool_calls_made
                    self.run_store.save_checkpoint(run_id, "research", dossier.model_dump())
                    self._emit(
                        record,
                        "research_completed",
                        specialist="lore_researcher",
                        data={
                            "mode_used": loop_res.mode_used,
                            "tool_calls": loop_res.tool_calls_made,
                            "summary": dossier.summary[:500],
                        },
                        on_event=on_event,
                    )
                    _set_phase("harmonize")
                    continue

                # ---- PHASE 2: HARMONIZE STORY BIBLE ----
                if phase == "harmonize":
                    self._emit(
                        record,
                        "specialist_started",
                        specialist="story_planner",
                        data={"phase": "harmonize"},
                        on_event=on_event,
                    )
                    research_cp = self.run_store.load_checkpoint(run_id, "research")
                    brief = self.store.load_brief(record.slug)
                    # Fold research summary into brief constraints transiently if helpful
                    if research_cp and research_cp.get("summary"):
                        note = f"Lore Research Notes: {str(research_cp['summary'])[:500]}"
                        if note not in brief.constraints:
                            brief.constraints.append(note)
                            self.store.save_brief(brief)

                    bible = self.orchestrator.harmonize(record.slug)
                    record.usage.steps_used += 1
                    self._emit(
                        record,
                        "bible_ready",
                        specialist="story_planner",
                        data={
                            "world_name": bible.world_name,
                            "premise": bible.premise,
                            "cast_count": len(bible.cast),
                            "events_count": len(bible.adapted_events),
                        },
                        on_event=on_event,
                    )
                    if record.config.gate_enabled("bible") and not self._gate_approved(run_id, "bible"):
                        record.status = "waiting_approval"
                        record.pending_gate = PendingGate(
                            gate_kind="bible",
                            title="Approve Story Bible",
                            summary=f"Story Bible harmonized for '{bible.world_name}' ({len(bible.cast)} characters).",
                            artifact_preview={
                                "world_name": bible.world_name,
                                "premise": bible.premise,
                                "cast": [
                                    {"name": c.name, "role": c.role_in_story, "flaws": c.flaws[:3]}
                                    for c in bible.cast
                                ],
                                "world_rules": bible.world_rules[:8],
                            },
                        )
                        record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                        self.run_store.save_run(record)
                        self._emit(
                            record,
                            "gate_waiting",
                            specialist="story_planner",
                            data=record.pending_gate.model_dump(),
                            on_event=on_event,
                        )
                        return record
                    _set_phase("outline")
                    continue

                # ---- PHASE 3: OUTLINE ARCHITECT ----
                if phase == "outline":
                    self._emit(
                        record,
                        "specialist_started",
                        specialist="story_planner",
                        data={"phase": "outline"},
                        on_event=on_event,
                    )
                    outline = self.orchestrator.generate_outline(record.slug)
                    record.usage.steps_used += 1
                    self._emit(
                        record,
                        "outline_ready",
                        specialist="story_planner",
                        data={
                            "logline": outline.logline,
                            "chapters": len(outline.chapters),
                            "total_scenes": len(outline.all_scenes()),
                        },
                        on_event=on_event,
                    )
                    if record.config.gate_enabled("outline") and not self._gate_approved(run_id, "outline"):
                        record.status = "waiting_approval"
                        record.pending_gate = PendingGate(
                            gate_kind="outline",
                            title="Approve Story Outline",
                            summary=f"Generated {len(outline.chapters)} chapter(s), {len(outline.all_scenes())} scene(s).",
                            artifact_preview={
                                "logline": outline.logline,
                                "chapters": [
                                    {
                                        "chapter": ch.chapter_number,
                                        "title": ch.title,
                                        "scenes": [
                                            {
                                                "scene_id": s.scene_id,
                                                "title": s.title,
                                                "goal": s.dramatic_goal,
                                            }
                                            for s in ch.scenes
                                        ],
                                    }
                                    for ch in outline.chapters
                                ],
                            },
                        )
                        record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                        self.run_store.save_run(record)
                        self._emit(
                            record,
                            "gate_waiting",
                            specialist="story_planner",
                            data=record.pending_gate.model_dump(),
                            on_event=on_event,
                        )
                        return record
                    _set_phase("drafting")
                    continue

                # ---- PHASE 4: AUTONOMOUS SCENE CRAFT & CRITIC SELF-REVISION LOOP ----
                if phase == "drafting":
                    brief = self.store.load_brief(record.slug)
                    outline = self.store.load_outline(record.slug)
                    if outline is None:
                        _set_phase("outline")
                        continue

                    pending_scenes = [s for s in outline.all_scenes() if s.status == "planned"]
                    if not pending_scenes:
                        record.current_scene_id = None
                        _set_phase("export")
                        continue

                    investigator = SceneLoreInvestigator(executor, self.registry)
                    for scene in pending_scenes:
                        if _check_interrupt():
                            return record
                        if not self._check_budget_ok(record, started_monotonic):
                            self._emit(
                                record,
                                "budget_warning",
                                specialist="scene_crafter",
                                data={
                                    "message": f"Run budget reached before drafting {scene.scene_id}.",
                                    "usage": record.usage.model_dump(),
                                },
                                on_event=on_event,
                            )
                            record.status = "paused"
                            record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                            self.run_store.save_run(record)
                            return record

                        record.current_scene_id = scene.scene_id
                        self.run_store.save_run(record)
                        self._emit(
                            record,
                            "specialist_started",
                            specialist="scene_crafter",
                            data={
                                "scene_id": scene.scene_id,
                                "title": scene.title,
                                "location": scene.location,
                            },
                            on_event=on_event,
                        )

                        # Draft scene (streaming tokens live!)
                        for draft_ev in self.orchestrator.stream_draft_scene(record.slug, scene.scene_id):
                            ev_type = draft_ev.get("event", "")
                            ev_data = draft_ev.get("data") or {}
                            if ev_type == "behavior":
                                self._emit(
                                    record,
                                    "behavior_forecast",
                                    specialist="scene_crafter",
                                    data={"scene_id": scene.scene_id, "behavior": ev_data},
                                    on_event=on_event,
                                )
                            elif ev_type == "token":
                                self._emit(
                                    record,
                                    "prose_token",
                                    specialist="scene_crafter",
                                    data={"scene_id": scene.scene_id, "text": ev_data.get("text", "")},
                                    on_event=on_event,
                                )
                            elif ev_type == "done":
                                self._emit(
                                    record,
                                    "scene_drafted",
                                    specialist="scene_crafter",
                                    data={
                                        "scene_id": scene.scene_id,
                                        "word_count": len(str(ev_data.get("prose", "")).split()),
                                    },
                                    on_event=on_event,
                                )

                        record.usage.scenes_drafted += 1
                        record.usage.steps_used += 1
                        self.run_store.save_run(record)

                        # Critique & Autonomous Self-Revision Loop
                        critic = self.orchestrator.critique_scene(record.slug, scene.scene_id)
                        record.usage.steps_used += 1
                        self._emit(
                            record,
                            "critic_report",
                            specialist="scene_crafter",
                            data={"scene_id": scene.scene_id, "attempt": 0, **critic.model_dump()},
                            on_event=on_event,
                        )

                        revisions_done = 0
                        min_target = record.config.budget.critic_min_score
                        max_revs = record.config.budget.max_revisions_per_scene

                        while (
                            min(
                                critic.in_character_score,
                                critic.world_consistency_score,
                                critic.pacing_score,
                            )
                            < min_target
                            and revisions_done < max_revs
                            and self._check_budget_ok(record, started_monotonic)
                        ):
                            if _check_interrupt():
                                return record

                            verified_lore = ""
                            if (
                                critic.in_character_score < min_target
                                or critic.world_consistency_score < min_target
                            ):
                                verified_lore, inv_res = investigator.investigate(
                                    record.slug,
                                    brief,
                                    scene,
                                    critic,
                                    max_steps=3,
                                    on_event=lambda name, payload: self._emit(
                                        record,
                                        name,
                                        specialist="lore_investigator",
                                        data=payload,
                                        on_event=on_event,
                                    ),
                                    budget_check=lambda: self._check_budget_ok(
                                        record, started_monotonic
                                    ),
                                )
                                record.usage.steps_used += max(1, inv_res.steps_used)
                                record.usage.tool_calls_used += inv_res.tool_calls_made

                            feedback_parts = [
                                "Fix these Critic findings:",
                                *(f"- Issue: {i}" for i in critic.issues),
                                *(f"- Fix: {f}" for f in critic.suggested_fixes),
                            ]
                            if verified_lore.strip():
                                feedback_parts.append(
                                    f"Verified FalkorDB canon & continuity facts:\n{verified_lore.strip()}"
                                )
                            feedback_str = "\n".join(feedback_parts)

                            for rev_ev in self.orchestrator.stream_revise_scene(
                                record.slug, scene.scene_id, feedback_str
                            ):
                                if rev_ev.get("event") == "token":
                                    self._emit(
                                        record,
                                        "prose_token",
                                        specialist="scene_crafter",
                                        data={
                                            "scene_id": scene.scene_id,
                                            "revision": revisions_done + 1,
                                            "text": (rev_ev.get("data") or {}).get("text", ""),
                                        },
                                        on_event=on_event,
                                    )
                                elif rev_ev.get("event") == "done":
                                    self._emit(
                                        record,
                                        "scene_revised",
                                        specialist="scene_crafter",
                                        data={
                                            "scene_id": scene.scene_id,
                                            "revision": revisions_done + 1,
                                            "word_count": len(
                                                str((rev_ev.get("data") or {}).get("prose", "")).split()
                                            ),
                                        },
                                        on_event=on_event,
                                    )

                            revisions_done += 1
                            record.usage.revisions_used += 1
                            record.usage.steps_used += 1

                            critic = self.orchestrator.critique_scene(record.slug, scene.scene_id)
                            record.usage.steps_used += 1
                            self._emit(
                                record,
                                "critic_report",
                                specialist="scene_crafter",
                                data={
                                    "scene_id": scene.scene_id,
                                    "attempt": revisions_done,
                                    **critic.model_dump(),
                                },
                                on_event=on_event,
                            )
                            self.run_store.save_run(record)

                        final_min = min(
                            critic.in_character_score,
                            critic.world_consistency_score,
                            critic.pacing_score,
                        )
                        if final_min < min_target:
                            self._emit(
                                record,
                                "budget_warning",
                                specialist="scene_crafter",
                                data={
                                    "scene_id": scene.scene_id,
                                    "message": (
                                        f"Scene {scene.scene_id} finished below target score {min_target}/5 "
                                        f"(lowest={final_min}/5) after {revisions_done} revision(s)."
                                    ),
                                },
                                on_event=on_event,
                            )

                    record.current_scene_id = None
                    _set_phase("export")
                    continue

                # ---- PHASE 5: EXPORT ----
                if phase == "export":
                    self._emit(
                        record,
                        "specialist_started",
                        specialist="output_publisher",
                        data={"phase": "export", "formats": record.config.export_formats},
                        on_event=on_event,
                    )
                    exported: list[str] = []
                    for fmt in record.config.export_formats:
                        dest = (
                            self.store.export_epub(record.slug)
                            if fmt == "epub"
                            else self.store.export_markdown(record.slug)
                        )
                        exported.append(str(dest))
                        self._emit(
                            record,
                            "story_exported",
                            specialist="output_publisher",
                            data={"format": fmt, "path": str(dest)},
                            on_event=on_event,
                        )
                    record.exports = exported
                    record.usage.steps_used += 1
                    self.run_store.save_run(record)

                    if record.config.allow_publish:
                        _set_phase("publish")
                    else:
                        _set_phase("done")
                    continue

                # ---- PHASE 6: OPT-IN PUBLISH TO FALKORDB ----
                if phase == "publish":
                    if record.config.gate_enabled("publish") and not self._gate_approved(run_id, "publish"):
                        record.status = "waiting_approval"
                        record.pending_gate = PendingGate(
                            gate_kind="publish",
                            title="Approve Publish to FalkorDB",
                            summary=(
                                "Publish finished story into FalkorDB as an isolated `origin='generated'` World "
                                "for future sequels?"
                            ),
                            artifact_preview={
                                "slug": record.slug,
                                "world_name": record.config.publish_world_name or "(default story title)",
                                "exports": record.exports,
                            },
                        )
                        record.usage.elapsed_seconds += time.monotonic() - started_monotonic
                        self.run_store.save_run(record)
                        self._emit(
                            record,
                            "gate_waiting",
                            specialist="output_publisher",
                            data=record.pending_gate.model_dump(),
                            on_event=on_event,
                        )
                        return record

                    self._emit(
                        record,
                        "specialist_started",
                        specialist="output_publisher",
                        data={"phase": "publish"},
                        on_event=on_event,
                    )
                    pub = self.orchestrator.publish_to_graph(
                        record.slug,
                        world_name=record.config.publish_world_name,
                    )
                    record.published_world = pub
                    record.usage.steps_used += 1
                    self._emit(
                        record,
                        "story_published",
                        specialist="output_publisher",
                        data=pub,
                        on_event=on_event,
                    )
                    _set_phase("done")
                    continue

            record.status = "completed"
            record.usage.elapsed_seconds += time.monotonic() - started_monotonic
            self.run_store.save_run(record)
            self._emit(
                record,
                "run_completed",
                data={
                    "run_id": record.run_id,
                    "slug": record.slug,
                    "usage": record.usage.model_dump(),
                    "exports": record.exports,
                    "published_world": record.published_world,
                },
                on_event=on_event,
            )
            return record
        except Exception as exc:  # noqa: BLE001
            record.status = "failed"
            record.error_message = str(exc)
            record.usage.elapsed_seconds += time.monotonic() - started_monotonic
            self.run_store.save_run(record)
            self._emit(
                record,
                "run_failed",
                data={"error": str(exc), "phase": record.current_phase},
                on_event=on_event,
            )
            return record


class AgentRunManager:
    """Manages background Showrunner threads and SSE event fan-out for the FastAPI Studio."""

    def __init__(self, showrunner: StoryShowrunner) -> None:
        self.showrunner = showrunner
        self.run_store = showrunner.run_store
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._subscribers: dict[str, list[queue.Queue[TraceEvent | None]]] = {}

    def _publish_event(self, run_id: str, ev: TraceEvent) -> None:
        with self._lock:
            queues = list(self._subscribers.get(run_id, []))
        for q in queues:
            q.put(ev)

    def _close_subscribers(self, run_id: str) -> None:
        with self._lock:
            queues = list(self._subscribers.get(run_id, []))
        for q in queues:
            q.put(None)

    def _launch_worker(self, run_id: str) -> None:
        def _target() -> None:
            try:
                self.showrunner.step_until_pause_or_done(
                    run_id,
                    on_event=lambda ev: self._publish_event(run_id, ev),
                )
            finally:
                self._close_subscribers(run_id)
                with self._lock:
                    self._threads.pop(run_id, None)

        with self._lock:
            existing = self._threads.get(run_id)
            if existing is not None and existing.is_alive():
                return
            t = threading.Thread(target=_target, name=f"agent-{run_id}", daemon=True)
            self._threads[run_id] = t
            t.start()

    def launch(
        self,
        slug: str,
        *,
        goal: str = "",
        config: RunConfig | None = None,
    ) -> AgentRunRecord:
        record = self.showrunner.start_run(slug, goal=goal, config=config)
        self._launch_worker(record.run_id)
        return record

    def resume(self, run_id: str) -> AgentRunRecord:
        record = self.run_store.get_run(run_id)
        if record is None:
            raise FileNotFoundError(f"Agent run not found: {run_id}")
        if record.status in {"paused", "failed"}:
            record.status = "running"
            record.error_message = ""
            self.run_store.save_run(record)
        self._launch_worker(run_id)
        return self.run_store.get_run(run_id) or record

    def decide(self, run_id: str, decision: GateDecision) -> AgentRunRecord:
        record = self.showrunner.resolve_gate(
            run_id,
            decision,
            on_event=lambda ev: self._publish_event(run_id, ev),
        )
        if record.status == "running":
            self._launch_worker(run_id)
        else:
            self._close_subscribers(run_id)
        return record

    def pause(self, run_id: str) -> AgentRunRecord:
        record = self.run_store.get_run(run_id)
        if record is None:
            raise FileNotFoundError(f"Agent run not found: {run_id}")
        self.showrunner.request_pause(run_id)
        with self._lock:
            t = self._threads.get(run_id)
        if (t is None or not t.is_alive()) and record.status == "running":
            record.status = "paused"
            self.run_store.save_run(record)
        return self.run_store.get_run(run_id) or record

    def abort(self, run_id: str) -> AgentRunRecord:
        record = self.run_store.get_run(run_id)
        if record is None:
            raise FileNotFoundError(f"Agent run not found: {run_id}")
        self.showrunner.request_abort(run_id)
        with self._lock:
            t = self._threads.get(run_id)
        if t is None or not t.is_alive():
            record.status = "aborted"
            record.pending_gate = None
            self.run_store.save_run(record)
            self._close_subscribers(run_id)
        return self.run_store.get_run(run_id) or record

    def iter_sse_events(self, run_id: str, *, after_seq: int = 0) -> Iterator[dict[str, Any]]:
        """Yield persisted trace events followed by live events until pause/completion."""
        record = self.run_store.get_run(run_id)
        if record is None:
            yield {"event": "error", "data": {"error": f"Run not found: {run_id}"}}
            return

        q: queue.Queue[TraceEvent | None] = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(run_id, []).append(q)
            is_active = run_id in self._threads and self._threads[run_id].is_alive()

        try:
            seen_seq = after_seq
            for past in self.run_store.read_trace(record.slug, run_id, after_seq=after_seq):
                seen_seq = max(seen_seq, past.seq)
                yield {"event": past.event, "data": past.model_dump()}

            latest = self.run_store.get_run(run_id)
            if not is_active and latest is not None and latest.status != "running":
                yield {"event": "run_snapshot", "data": latest.model_dump()}
                return

            while True:
                try:
                    item = q.get(timeout=20.0)
                except queue.Empty:
                    yield {"event": "heartbeat", "data": {"run_id": run_id}}
                    with self._lock:
                        still_alive = run_id in self._threads and self._threads[run_id].is_alive()
                    if not still_alive:
                        break
                    continue
                if item is None:
                    break
                if item.seq <= seen_seq:
                    continue
                seen_seq = item.seq
                yield {"event": item.event, "data": item.model_dump()}

            final_rec = self.run_store.get_run(run_id)
            if final_rec is not None:
                yield {"event": "run_snapshot", "data": final_rec.model_dump()}
        finally:
            with self._lock:
                subs = self._subscribers.get(run_id, [])
                if q in subs:
                    subs.remove(q)
