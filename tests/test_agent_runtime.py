"""Tests for native hybrid tool-calling protocol, fallback, guardrails, and SQLite run ledger."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from comprehender.agent.models import JsonAgentStep, RunBudget, RunConfig, TraceEvent
from comprehender.agent.protocol import HybridToolExecutor, ToolSpec
from comprehender.agent.store import AgentRunStore


class LookupArgs(BaseModel):
    topic: str = Field(min_length=2)


class FakeNativeToolLLM:
    """Fake LLM supporting native OpenAI `complete_with_tools`."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        return self._responses.pop(0)


class FakeHybridFallbackLLM:
    """Fake LLM that rejects native tools and answers via `complete_structured(JsonAgentStep)`."""

    def __init__(self, steps: list[JsonAgentStep]) -> None:
        self._steps = list(steps)
        self.native_attempts = 0
        self.json_calls = 0

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.native_attempts += 1
        return {"supported": False, "content": "", "tool_calls": [], "finish_reason": "fallback"}

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
    ) -> Any:
        self.json_calls += 1
        assert response_model is JsonAgentStep
        return self._steps.pop(0)


def test_hybrid_executor_native_tool_loop_and_truncation() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    llm = FakeNativeToolLLM(
        [
            {
                "supported": True,
                "content": "Checking lore on cloudspire.",
                "tool_calls": [
                    {"id": "c1", "name": "lookup", "arguments_raw": '{"topic": "cloudspire"}'}
                ],
                "finish_reason": "tool_calls",
            },
            {
                "supported": True,
                "content": "Found floating harbor lore.",
                "tool_calls": [],
                "finish_reason": "stop",
            },
        ]
    )
    tool = ToolSpec(
        name="lookup",
        description="Look up topic.",
        args_model=LookupArgs,
        handler=lambda a: {"topic": a.topic, "notes": "X" * 2000},
    )
    executor = HybridToolExecutor(llm, tool_mode="auto", result_max_chars=500)
    res = executor.run_loop(
        specialist_name="lore_researcher",
        system_prompt="Research lore.",
        user_prompt="Check cloudspire.",
        tools=[tool],
        max_steps=4,
        on_event=lambda name, payload: events.append((name, payload)),
    )
    assert res.mode_used == "native"
    assert res.stopped_reason == "finish"
    assert res.tool_calls_made == 1
    assert "floating harbor" in res.summary
    tool_res_events = [p for n, p in events if n == "tool_result"]
    assert len(tool_res_events) == 1
    assert tool_res_events[0]["truncated"] is True


def test_hybrid_executor_falls_back_to_json_and_handles_validation_and_duplicate_calls() -> None:
    llm = FakeHybridFallbackLLM(
        [
            # Step 1: Invalid args (topic too short -> self-repair)
            JsonAgentStep(thought="Try lookup", action="lookup", arguments={"topic": "a"}),
            # Step 2: Valid call
            JsonAgentStep(thought="Fix arg", action="lookup", arguments={"topic": "elena"}),
            # Step 3: Exact duplicate call -> blocked by duplicate detector
            JsonAgentStep(thought="Repeat call", action="lookup", arguments={"topic": "elena"}),
            # Step 4: Finish cleanly
            JsonAgentStep(
                thought="Done",
                action="finish",
                final_summary="Verified Elena's background.",
            ),
        ]
    )
    seen: list[str] = []
    tool = ToolSpec(
        name="lookup",
        description="Look up topic.",
        args_model=LookupArgs,
        handler=lambda a: seen.append(a.topic) or {"found": a.topic},
    )
    events: list[str] = []
    executor = HybridToolExecutor(llm, tool_mode="auto")
    res = executor.run_loop(
        specialist_name="lore_researcher",
        system_prompt="Research.",
        user_prompt="Find Elena.",
        tools=[tool],
        max_steps=6,
        on_event=lambda name, _p: events.append(name),
    )
    assert llm.native_attempts == 1
    assert res.mode_used == "json"
    assert "protocol_fallback" in events
    assert res.stopped_reason == "finish"
    assert res.summary == "Verified Elena's background."
    # Tool handler only executed ONCE (step 1 failed validation, step 3 blocked as duplicate)
    assert seen == ["elena"]
    assert res.tool_history[0]["ok"] is False
    assert res.tool_history[1]["ok"] is True
    assert res.tool_history[2]["ok"] is False
    assert "Duplicate" in res.tool_history[2]["error"]


def test_agent_run_store_sqlite_checkpoints_and_jsonl_replay(tmp_path: Path) -> None:
    store = AgentRunStore(tmp_path / "agent_runs.db", tmp_path / "stories")
    cfg = RunConfig(mode="supervised", budget=RunBudget(max_steps=25))
    rec = store.create_run("Ashes of Eldoria", goal="Write Act 1", config=cfg)
    assert rec.slug == "ashes-of-eldoria"
    assert rec.status == "running"

    store.save_checkpoint(rec.run_id, "research", {"summary": "Found rival guild"})
    cp = store.load_checkpoint(rec.run_id, "research")
    assert cp == {"summary": "Found rival guild"}

    e1 = store.append_event(rec, TraceEvent(event="run_started", data={"slug": rec.slug}))
    e2 = store.append_event(rec, TraceEvent(event="tool_call", data={"tool": "search_stories_db"}))
    assert (e1.seq, e2.seq) == (1, 2)

    all_events = store.read_trace(rec.slug, rec.run_id)
    assert [e.seq for e in all_events] == [1, 2]
    delta_events = store.read_trace(rec.slug, rec.run_id, after_seq=1)
    assert [e.seq for e in delta_events] == [2]

    rec.status = "paused"
    store.save_run(rec)
    reloaded = store.get_run(rec.run_id)
    assert reloaded is not None
    assert reloaded.status == "paused"
    listed = store.list_runs(slug="ashes-of-eldoria")
    assert len(listed) == 1
    assert listed[0].run_id == rec.run_id
