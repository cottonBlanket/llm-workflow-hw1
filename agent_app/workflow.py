"""Фиксированный Sequential из ДЗ1–2: извлечь параметры -> Python-шаги -> ответ."""

import json, time
from review_app.client import APIError
from review_app.generation import StructuredGenerator
from .core import (
    State,
    RunClient,
    TaskPlan,
    Outcome,
    StepLimit,
    execute_tool,
    finish,
    terminal_error,
)

PLAN_PROMPT = """Извлеки параметры вопроса поддержки. Инструменты не вызывай. intent=status для одного
статуса, compare для нескольких, policy для текста правил без заказов, resolution для допустимости
заявки на отмену/возврат. order_ids только дословно из вопроса. Если нужного номера нет,
needs_clarification=true. topic: return/cancellation для соответствующей заявки, delivery для
правил доставки, иначе null. request_type return/cancel только для resolution, иначе null."""


async def run_workflow(base, backend, query, *, max_steps=6, max_tools=8):
    if not isinstance(query, str) or len(query) > 20000:
        raise ValueError("query too long")
    state = State(query, max_steps, max_tools)
    client = RunClient(base, state)
    start = time.perf_counter()
    generator = StructuredGenerator(client, max_retries=1)
    try:
        plan = generator.generate(
            {"query": query},
            TaskPlan,
            "json_schema",
            task=PLAN_PROMPT,
            context={"query": query},
        )
        state.events.append({"type": "validated_plan", "result": plan.as_dict()})
        if plan.value is None:
            return finish(state, start, "plan_failed")
        p = plan.value
        if p.needs_clarification:
            outcome = Outcome.model_validate(
                {
                    "disposition": "needs_clarification",
                    "answer": None,
                    "reason": "missing_order_id",
                    "explanation": "Уточните номер заказа формата ORD-XXXX.",
                },
                context=state.context(),
            )
            return finish(state, start, "completed", outcome)

        # Последовательность определяет Python. LLM её не меняет после наблюдений.
        async def call(name, args):
            result = await execute_tool(backend, state, name, args)
            if not result["ok"] and result["error"].get("retryable"):
                result = await execute_tool(
                    backend, state, name, args
                )  # один фиксированный retry, одинаковый допуск для обоих вариантов
            return result

        orders = {}
        for order_id in p.order_ids:
            result = await call("get_order", {"order_id": order_id})
            if not result["ok"]:
                return finish(
                    state,
                    start,
                    "completed",
                    terminal_error(state, result["error"]["code"]),
                )
            orders[order_id] = result["data"]
        if p.topic is not None:
            result = await call("get_policy", {"topic": p.topic})
            if not result["ok"]:
                return finish(
                    state,
                    start,
                    "completed",
                    terminal_error(state, result["error"]["code"]),
                )
        if p.intent == "resolution":
            for id, order in orders.items():
                result = await call(
                    "check_resolution_options",
                    {
                        "order_id": id,
                        "request_type": p.request_type,
                        "observed_status": order["status"],
                    },
                )
                if not result["ok"]:
                    return finish(
                        state,
                        start,
                        "completed",
                        terminal_error(state, result["error"]["code"]),
                    )
        payload = {
            "query": query,
            "validated_plan": p.model_dump(),
            "observations": [e for e in state.events if e["type"] == "tool"],
        }
        result = generator.generate(
            payload,
            Outcome,
            "prompt_only",
            task="Составь answered-ответ только по фактам наблюдений. Не обещай выполненные операции. Отказ допустим только при наблюдаемой ошибке.",
            context=state.context(),
        )
        state.events.append({"type": "validated_answer", "result": result.as_dict()})
        return finish(
            state, start, "completed" if result.value else "answer_failed", result.value
        )
    except StepLimit as exc:
        return finish(state, start, str(exc))
    except APIError as exc:
        state.events.append({"type": "stop", "error": exc.code})
        return finish(state, start, "transport_error")
