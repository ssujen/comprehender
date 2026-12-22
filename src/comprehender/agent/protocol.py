"""Hybrid tool-calling protocol (native OpenAI `tools` with Pydantic JSON Action fallback)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from comprehender.agent.models import JsonAgentStep, ToolCall, ToolCategory, ToolResult


@dataclass(slots=True)
class ToolSpec:
    """Declarative specification for a single specialist tool."""

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]
    category: ToolCategory = "research"
    requires_approval: bool = False

    def compact_parameters_schema(self) -> dict[str, Any]:
        """Return a flat, clean JSON Schema for `args_model` friendly to small local models."""
        raw = self.args_model.model_json_schema()
        return {
            "type": "object",
            "properties": raw.get("properties", {}),
            "required": raw.get("required", []),
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Format as an OpenAI chat completions function tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.compact_parameters_schema(),
            },
        }

    def to_compact_doc(self) -> str:
        """Render a concise one-line signature for local JSON-envelope fallback prompts."""
        schema = self.compact_parameters_schema()
        props = schema.get("properties", {})
        required = set(schema.get("required", []))
        parts: list[str] = []
        for pname, pinfo in props.items():
            ptype = pinfo.get("type", "any")
            if "enum" in pinfo:
                ptype = "|".join(str(v) for v in pinfo["enum"])
            opt = "" if pname in required else "?"
            parts.append(f"{pname}{opt}: {ptype}")
        sig = ", ".join(parts)
        return f"- {self.name}({sig}): {self.description}"


@dataclass(slots=True)
class SpecialistLoopResult:
    """Outcome of running one bounded specialist tool-calling loop."""

    summary: str
    steps_used: int = 0
    tool_calls_made: int = 0
    mode_used: Literal["native", "json"] = "native"
    stopped_reason: Literal["finish", "max_steps", "budget_exhausted"] = "finish"
    tool_history: list[dict[str, Any]] = field(default_factory=list)


def _truncate_json(value: Any, max_chars: int) -> tuple[str, bool]:
    """Serialize `value` to JSON string, capping length cleanly for 16K-32K local contexts."""
    if isinstance(value, BaseModel):
        serialized = value.model_dump_json(ensure_ascii=False)
    elif isinstance(value, str):
        serialized = value
    else:
        serialized = json.dumps(value, ensure_ascii=False, default=str)

    if len(serialized) <= max_chars:
        return serialized, False
    head = serialized[: max(200, max_chars - 80)]
    return f"{head}... [truncated {len(serialized) - len(head)} chars]", True


def _canonical_call_key(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"


class HybridToolExecutor:
    """Runs bounded specialist tool loops using native OpenAI tools with JSON envelope fallback."""

    def __init__(
        self,
        llm: Any,
        *,
        tool_mode: Literal["auto", "native", "json"] = "auto",
        result_max_chars: int = 4000,
    ) -> None:
        self.llm = llm
        self.tool_mode = tool_mode
        self.result_max_chars = result_max_chars
        self._native_available = (
            tool_mode != "json" and callable(getattr(llm, "complete_with_tools", None))
        )

    def _execute_tool(
        self,
        call: ToolCall,
        tools_by_name: dict[str, ToolSpec],
        last_call_key: str | None,
    ) -> tuple[ToolResult, str, str]:
        spec = tools_by_name.get(call.name)
        if spec is None:
            valid = ", ".join(sorted(tools_by_name))
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error=f"Unknown tool '{call.name}'. Available tools: {valid}",
            )
            return res, json.dumps({"ok": False, "error": res.error}), ""

        call_key = _canonical_call_key(call.name, call.arguments)
        if last_call_key is not None and call_key == last_call_key:
            msg = (
                f"Duplicate call to '{call.name}' with identical arguments skipped. "
                "Use the previous result, pick different arguments, or finish."
            )
            res = ToolResult(call_id=call.call_id, name=call.name, ok=False, error=msg)
            return res, json.dumps({"ok": False, "error": msg}), call_key

        try:
            validated_args = spec.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error=f"Invalid arguments for '{call.name}': {exc}",
            )
            return res, json.dumps({"ok": False, "error": res.error}), call_key

        try:
            raw_output = spec.handler(validated_args)
            serialized, truncated = _truncate_json(raw_output, self.result_max_chars)
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=True,
                output=raw_output if not truncated else serialized,
                truncated=truncated,
            )
            return res, serialized, call_key
        except Exception as exc:  # noqa: BLE001
            res = ToolResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error=f"Tool '{call.name}' failed: {exc}",
            )
            return res, json.dumps({"ok": False, "error": res.error}), call_key

    def run_loop(
        self,
        *,
        specialist_name: str,
        system_prompt: str,
        user_prompt: str,
        tools: list[ToolSpec],
        max_steps: int = 6,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        budget_check: Callable[[], bool] | None = None,
    ) -> SpecialistLoopResult:
        """Execute a bounded tool-calling loop, switching to JSON mode seamlessly if needed."""
        tools_by_name = {t.name: t for t in tools}
        if self._native_available and tools:
            native_res = self._run_native_loop(
                specialist_name=specialist_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tools=tools,
                tools_by_name=tools_by_name,
                max_steps=max_steps,
                on_event=on_event,
                budget_check=budget_check,
            )
            if native_res is not None:
                return native_res
            # Downgrade cleanly for remainder of this executor's lifetime
            self._native_available = False
            if on_event:
                on_event(
                    "protocol_fallback",
                    {
                        "specialist": specialist_name,
                        "reason": "Native OpenAI tools unsupported or malformed; switched to Pydantic JSON action mode.",
                    },
                )

        return self._run_json_loop(
            specialist_name=specialist_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            tools_by_name=tools_by_name,
            max_steps=max_steps,
            on_event=on_event,
            budget_check=budget_check,
        )

    def _run_native_loop(
        self,
        *,
        specialist_name: str,
        system_prompt: str,
        user_prompt: str,
        tools: list[ToolSpec],
        tools_by_name: dict[str, ToolSpec],
        max_steps: int,
        on_event: Callable[[str, dict[str, Any]], None] | None,
        budget_check: Callable[[], bool] | None,
    ) -> SpecialistLoopResult | None:
        openai_tools = [t.to_openai_tool() for t in tools]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt},
        ]
        steps_used = 0
        tool_calls_made = 0
        malformed_count = 0
        last_call_key: str | None = None
        history: list[dict[str, Any]] = []
        last_content = ""

        for _ in range(max_steps):
            if budget_check is not None and not budget_check():
                return SpecialistLoopResult(
                    summary=last_content or f"{specialist_name} stopped at run budget limit.",
                    steps_used=steps_used,
                    tool_calls_made=tool_calls_made,
                    mode_used="native",
                    stopped_reason="budget_exhausted",
                    tool_history=history,
                )

            resp = self.llm.complete_with_tools(messages, openai_tools)
            if not resp.get("supported", False):
                if steps_used == 0 and self.tool_mode == "auto":
                    return None
                return None

            steps_used += 1
            content = str(resp.get("content") or "").strip()
            if content:
                last_content = content
                if on_event:
                    on_event("thought", {"specialist": specialist_name, "text": content})

            raw_calls = resp.get("tool_calls") or []
            if not raw_calls:
                return SpecialistLoopResult(
                    summary=content or "Completed specialist objective.",
                    steps_used=steps_used,
                    tool_calls_made=tool_calls_made,
                    mode_used="native",
                    stopped_reason="finish",
                    tool_history=history,
                )

            assistant_tool_calls: list[dict[str, Any]] = []
            parsed_calls: list[ToolCall] = []
            for idx, rc in enumerate(raw_calls):
                tc_id = str(rc.get("id") or f"call_{steps_used}_{idx}")
                fn_name = str(rc.get("name") or "")
                raw_args = str(rc.get("arguments_raw") or "{}")
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(parsed_args, dict):
                        raise TypeError("Tool arguments must be a JSON object")
                except Exception:  # noqa: BLE001
                    malformed_count += 1
                    if malformed_count >= 2 and self.tool_mode == "auto" and tool_calls_made == 0:
                        return None
                    parsed_args = {}
                assistant_tool_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": raw_args},
                    }
                )
                parsed_calls.append(ToolCall(call_id=tc_id, name=fn_name, arguments=parsed_args))

            messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": assistant_tool_calls,
                }
            )

            for call in parsed_calls:
                if on_event:
                    on_event(
                        "tool_call",
                        {
                            "specialist": specialist_name,
                            "tool": call.name,
                            "arguments": call.arguments,
                            "mode": "native",
                        },
                    )
                result, serialized, call_key = self._execute_tool(call, tools_by_name, last_call_key)
                if call_key:
                    last_call_key = call_key
                tool_calls_made += 1
                history.append(
                    {
                        "tool": call.name,
                        "arguments": call.arguments,
                        "ok": result.ok,
                        "error": result.error,
                        "preview": serialized[:300],
                    }
                )
                if on_event:
                    on_event(
                        "tool_result",
                        {
                            "specialist": specialist_name,
                            "tool": call.name,
                            "ok": result.ok,
                            "error": result.error,
                            "preview": serialized[:320],
                            "truncated": result.truncated,
                        },
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "content": serialized,
                    }
                )

        return SpecialistLoopResult(
            summary=last_content or f"{specialist_name} reached max_steps ({max_steps}).",
            steps_used=steps_used,
            tool_calls_made=tool_calls_made,
            mode_used="native",
            stopped_reason="max_steps",
            tool_history=history,
        )

    def _run_json_loop(
        self,
        *,
        specialist_name: str,
        system_prompt: str,
        user_prompt: str,
        tools: list[ToolSpec],
        tools_by_name: dict[str, ToolSpec],
        max_steps: int,
        on_event: Callable[[str, dict[str, Any]], None] | None,
        budget_check: Callable[[], bool] | None,
    ) -> SpecialistLoopResult:
        tool_docs = "\n".join(t.to_compact_doc() for t in tools)
        json_system = (
            f"{system_prompt.strip()}\n\n"
            "TOOL-USE PROTOCOL (JSON ACTION MODE):\n"
            "Choose ONE action per step by returning a JSON object matching `JsonAgentStep`:\n"
            "- Set `action` to one of the tool names below and pass its parameters in `arguments`.\n"
            "- When you have gathered enough information or completed your goal, set `action` to `\"finish\"` "
            "and write your concise conclusion in `final_summary`.\n"
            f"AVAILABLE TOOLS:\n{tool_docs}"
        )

        transcript: list[str] = [user_prompt]
        steps_used = 0
        tool_calls_made = 0
        last_call_key: str | None = None
        history: list[dict[str, Any]] = []
        last_summary = ""

        for step_idx in range(1, max_steps + 1):
            if budget_check is not None and not budget_check():
                return SpecialistLoopResult(
                    summary=last_summary or f"{specialist_name} stopped at run budget limit.",
                    steps_used=steps_used,
                    tool_calls_made=tool_calls_made,
                    mode_used="json",
                    stopped_reason="budget_exhausted",
                    tool_history=history,
                )

            prompt_body = "\n\n".join(transcript)
            step = self.llm.complete_structured(json_system, prompt_body, JsonAgentStep)
            steps_used += 1

            if step.thought.strip():
                last_summary = step.thought.strip()
                if on_event:
                    on_event("thought", {"specialist": specialist_name, "text": step.thought.strip()})

            action = step.action.strip()
            if not action or action.lower() == "finish":
                return SpecialistLoopResult(
                    summary=step.final_summary.strip() or step.thought.strip() or "Completed.",
                    steps_used=steps_used,
                    tool_calls_made=tool_calls_made,
                    mode_used="json",
                    stopped_reason="finish",
                    tool_history=history,
                )

            call = ToolCall(
                call_id=f"json_call_{step_idx}",
                name=action,
                arguments=step.arguments if isinstance(step.arguments, dict) else {},
            )
            if on_event:
                on_event(
                    "tool_call",
                    {
                        "specialist": specialist_name,
                        "tool": call.name,
                        "arguments": call.arguments,
                        "mode": "json",
                    },
                )
            result, serialized, call_key = self._execute_tool(call, tools_by_name, last_call_key)
            if call_key:
                last_call_key = call_key
            tool_calls_made += 1
            history.append(
                {
                    "tool": call.name,
                    "arguments": call.arguments,
                    "ok": result.ok,
                    "error": result.error,
                    "preview": serialized[:300],
                }
            )
            if on_event:
                on_event(
                    "tool_result",
                    {
                        "specialist": specialist_name,
                        "tool": call.name,
                        "ok": result.ok,
                        "error": result.error,
                        "preview": serialized[:320],
                        "truncated": result.truncated,
                    },
                )
            transcript.append(
                f"STEP {step_idx} ACTION: {call.name}({json.dumps(call.arguments, ensure_ascii=False)})\n"
                f"STEP {step_idx} RESULT (ok={result.ok}):\n{serialized}"
            )
            # Keep transcript bounded for small local context windows
            if len(transcript) > 10:
                transcript = [transcript[0], *transcript[-8:]]

        return SpecialistLoopResult(
            summary=last_summary or f"{specialist_name} reached max_steps ({max_steps}).",
            steps_used=steps_used,
            tool_calls_made=tool_calls_made,
            mode_used="json",
            stopped_reason="max_steps",
            tool_history=history,
        )
