"""Pydantic models for the native autonomous Storyteller agent runtime."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

ToolCategory = Literal["research", "planning", "craft", "output"]
AutonomyMode = Literal["supervised", "full_auto"]
GateKind = Literal["bible", "outline", "inject", "publish"]
RunStatus = Literal["running", "waiting_approval", "paused", "completed", "failed", "aborted"]
AgentPhase = Literal[
    "research",
    "harmonize",
    "outline",
    "drafting",
    "export",
    "publish",
    "done",
]


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(UTC).isoformat()


class JsonAgentStep(BaseModel):
    """Compact Pydantic JSON envelope used when native OpenAI tool calling falls back."""

    thought: str = Field(
        default="",
        description="Brief 1-2 sentence reasoning about what to do next.",
    )
    action: str = Field(
        description="Exact tool name to invoke, or 'finish' when the current objective is complete.",
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Flat JSON object matching the selected tool's parameters (empty if action='finish').",
    )
    final_summary: str = Field(
        default="",
        description="Concise summary of findings or outcome when action='finish'.",
    )


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by either native tools or JSON fallback."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result returned from executing a tool."""

    call_id: str
    name: str
    ok: bool = True
    output: Any = None
    error: str = ""
    truncated: bool = False


class RunBudget(BaseModel):
    """Hard execution budgets preventing runaway loops or unbounded token usage."""

    max_steps: int = Field(default=80, ge=5, le=500)
    max_revisions_per_scene: int = Field(default=2, ge=0, le=5)
    max_tool_calls_per_stage: int = Field(default=8, ge=1, le=30)
    critic_min_score: int = Field(default=4, ge=1, le=5)
    tool_result_max_chars: int = Field(default=4000, ge=500, le=32000)
    max_wall_seconds: float = Field(default=1800.0, ge=30.0, le=14400.0)


class RunConfig(BaseModel):
    """Configuration for a single autonomous Showrunner mission."""

    mode: AutonomyMode = "supervised"
    tool_mode: Literal["auto", "native", "json"] = "auto"
    gates: list[GateKind] = Field(default_factory=lambda: ["bible", "outline", "inject", "publish"])
    export_formats: list[Literal["md", "epub"]] = Field(default_factory=lambda: ["md"])
    allow_publish: bool = False
    publish_world_name: str | None = None
    pause_on_low_score: bool = False
    run_research: bool = True
    budget: RunBudget = Field(default_factory=RunBudget)

    def gate_enabled(self, kind: GateKind) -> bool:
        """Return True if this run should pause for human approval at `kind`."""
        if kind == "publish":
            if not self.allow_publish:
                return True
            return self.mode == "supervised" and kind in self.gates
        if self.mode == "full_auto":
            return False
        return kind in self.gates


class RunUsage(BaseModel):
    """Live resource consumption counters for an autonomous run."""

    steps_used: int = 0
    tool_calls_used: int = 0
    revisions_used: int = 0
    scenes_drafted: int = 0
    elapsed_seconds: float = 0.0


class PendingGate(BaseModel):
    """Approval gate awaiting author action (`approve`, `steer`, or `abort`)."""

    gate_kind: GateKind
    title: str
    summary: str
    artifact_preview: dict[str, Any] = Field(default_factory=dict)
    proposed_action: dict[str, Any] = Field(default_factory=dict)


class GateDecision(BaseModel):
    """Author resolution for a pending approval gate."""

    action: Literal["approve", "steer", "abort"]
    feedback: str = ""


class TraceEvent(BaseModel):
    """Single chronological event persisted to JSONL and streamed over SSE."""

    seq: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)
    event: str
    phase: AgentPhase | str = "research"
    specialist: str = "showrunner"
    data: dict[str, Any] = Field(default_factory=dict)


class ResearchDossier(BaseModel):
    """Structured lore discoveries returned by the Phase 1 LoreResearcher specialist."""

    summary: str = ""
    recommended_entities: list[dict[str, str]] = Field(default_factory=list)
    key_tensions: list[str] = Field(default_factory=list)
    lore_warnings: list[str] = Field(default_factory=list)
    queried_entities: list[str] = Field(default_factory=list)


class AgentRunRecord(BaseModel):
    """Persisted snapshot of an autonomous Showrunner run in SQLite."""

    run_id: str
    slug: str
    goal: str = ""
    mode: AutonomyMode = "supervised"
    status: RunStatus = "running"
    current_phase: AgentPhase = "research"
    current_scene_id: str | None = None
    pending_gate: PendingGate | None = None
    config: RunConfig = Field(default_factory=RunConfig)
    usage: RunUsage = Field(default_factory=RunUsage)
    exports: list[str] = Field(default_factory=list)
    published_world: dict[str, Any] | None = None
    error_message: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
