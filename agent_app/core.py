"""Явное состояние, бюджет LLM, наблюдения и проверяемые конечные исходы."""

from __future__ import annotations
from dataclasses import dataclass, field
import json, re, time
from typing import Literal
from pydantic import Field, ValidationInfo, model_validator
from review_app.client import APIError
from review_app.models import StrictModel
from review_app.generation import parse_json
from tools_app.domain import OrderId
from tools_app.runner import ToolAnswer


class TaskPlan(StrictModel):
    intent: Literal["status", "compare", "policy", "resolution"]
    order_ids: list[OrderId] = Field(max_length=3)
    topic: Literal["delivery", "return", "cancellation"] | None
    request_type: Literal["return", "cancel"] | None
    needs_clarification: bool

    @model_validator(mode="after")
    def valid_plan(self, info: ValidationInfo):
        query = (info.context or {}).get("query", "")
        if query and any(x not in query for x in self.order_ids):
            raise ValueError("order ids must occur in query")
        if self.needs_clarification and re.search(r"ORD-[0-9]{4}", query):
            raise ValueError("order id is present; do not claim it is missing")
        if self.intent == "policy" and self.topic is None:
            raise ValueError("policy requires topic")
        if not self.needs_clarification:
            if self.intent != "policy" and not self.order_ids:
                raise ValueError("order ids required")
            if self.intent == "resolution" and self.request_type is None:
                raise ValueError("resolution requires request_type")
        return self


class Outcome(StrictModel):
    disposition: Literal["answered", "needs_clarification", "unavailable"]
    answer: ToolAnswer | None
    reason: (
        Literal[
            "missing_order_id",
            "order_not_found",
            "service_unavailable",
            "temporary_unavailable",
            "tool_execution_error",
            "database_error",
        ]
        | None
    )
    explanation: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def supported_outcome(self, info: ValidationInfo):
        context = info.context or {}
        if self.disposition == "answered":
            if self.answer is None or self.reason is not None:
                raise ValueError("answered requires answer and null reason")
            if not self.answer.sources:
                raise ValueError(
                    "answered requires at least one successful tool source"
                )
        else:
            if self.answer is not None or self.reason is None:
                raise ValueError("refusal requires null answer and reason")
            if self.reason == "missing_order_id":
                if re.search(r"ORD-[0-9]{4}", context.get("query", "")):
                    raise ValueError("order id is present")
                if self.disposition != "needs_clarification":
                    raise ValueError("missing order requires clarification")
            elif self.reason not in context.get("errors", []):
                raise ValueError("refusal must match an observed tool error")
        return self


class StepLimit(Exception):
    pass


@dataclass
class State:
    query: str
    max_steps: int = 6
    max_tools: int = 8
    phase: str = "running"
    steps: int = 0
    tool_calls: int = 0
    events: list = field(default_factory=list)
    facts: dict = field(
        default_factory=lambda: {
            "statuses": {},
            "sources": set(),
            "options": set(),
            "policies": set(),
        }
    )
    errors: list = field(default_factory=list)
    attempts: dict = field(default_factory=dict)

    def context(self):
        return {
            "query": self.query,
            "facts": self.facts,
            "errors": self.errors,
            "analysis": None,
        }

    def observe(self, name, args, result, seconds):
        self.events.append(
            {
                "type": "tool",
                "name": name,
                "arguments": args,
                "result": result,
                "seconds": seconds,
            }
        )
        if result.get("ok"):
            data = result["data"]
            self.facts["sources"].add(name)
            if name == "get_order":
                self.facts["statuses"][data["order_id"]] = data["status"]
            if name == "get_policy":
                self.facts["policies"].add(data["code"])
            if name == "check_resolution_options":
                self.facts["policies"].add(data["policy_code"])
                self.facts["options"].update(data["allowed_options"])
        else:
            self.errors.append(
                result.get("error", {}).get("code", "tool_execution_error")
            )

    def serialise(self):
        return {
            "phase": self.phase,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "observed_orders": self.facts["statuses"],
            "observed_errors": self.errors,
        }


class RunClient:
    def __init__(self, base, state):
        self.base, self.state = base, state

    def _invoke(self, method, *args):
        if self.state.steps >= self.state.max_steps:
            raise StepLimit("step_limit")
        self.state.steps += 1
        start = time.perf_counter()
        try:
            result = getattr(self.base, method)(*args)
        except APIError as exc:
            self.state.events.append(
                {
                    "type": "llm",
                    "stage": method,
                    "error": exc.code,
                    "detail": exc.detail,
                    "usage": {},
                    "seconds": time.perf_counter() - start,
                }
            )
            raise
        if method == "chat":
            entry = {k: v for k, v in result.items() if k != "message"}
            entry["message"] = {
                k: v
                for k, v in result["message"].items()
                if k in ["role", "content", "tool_calls"]
            }
        else:
            entry = {
                "content": result.content,
                "usage": result.usage,
                "model": result.model,
                "generation_id": result.generation_id,
                "finish_reason": result.finish_reason,
            }
        self.state.events.append(
            {
                "type": "llm",
                "stage": method,
                **entry,
                "seconds": time.perf_counter() - start,
            }
        )
        return result

    def chat(self, *args):
        return self._invoke("chat", *args)

    def complete(self, *args):
        return self._invoke("complete", *args)


async def execute_tool(backend, state, name, args):
    if state.tool_calls >= state.max_tools:
        raise StepLimit("tool_limit")
    signature = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
    state.attempts[signature] = state.attempts.get(signature, 0) + 1
    if state.attempts[signature] > 2:
        raise StepLimit("repeat_limit")
    state.tool_calls += 1
    start = time.perf_counter()
    if (
        name == "check_resolution_options"
        and args.get("order_id") not in state.facts["statuses"]
    ):
        result = {
            "ok": False,
            "error": {"code": "get_order_required_first", "retryable": False},
        }
    else:
        try:
            result = await backend.call(name, args)
        except Exception:
            result = {
                "ok": False,
                "error": {"code": "tool_execution_error", "retryable": False},
            }
    state.observe(name, args, result, time.perf_counter() - start)
    return result


def finish(state, start, termination, outcome=None):
    state.phase = termination
    return {
        "termination": termination,
        "outcome": outcome.model_dump() if outcome else None,
        "seconds": time.perf_counter() - start,
        "state": state.serialise(),
        "trajectory": state.events,
    }


def terminal_error(state, code):
    reason = (
        "order_not_found"
        if code == "order_not_found"
        else (
            code
            if code
            in [
                "temporary_unavailable",
                "service_unavailable",
                "database_error",
                "tool_execution_error",
            ]
            else "tool_execution_error"
        )
    )
    if reason not in state.errors:
        state.errors.append(reason)
    value = {
        "disposition": (
            "needs_clarification" if reason == "order_not_found" else "unavailable"
        ),
        "answer": None,
        "reason": reason,
        "explanation": (
            "Данные недоступны; требуется уточнение номера."
            if reason == "order_not_found"
            else "Проверку выполнить не удалось; результат не выдумывается."
        ),
    }
    return Outcome.model_validate(value, context=state.context())
