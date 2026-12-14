"""Этап 5: тот же bounded Observe-Decide-Act с новым инструментом и цитатами."""

import json, time, re
from pydantic import ValidationError
from review_app.client import APIError
from review_app.generation import parse_json
from tools_app.llm import validate_message
from agent_app.core import State, RunClient, StepLimit, execute_tool, finish
from .answers import Answer, PROMPT


def sources_from_events(events):
    sources = {}
    for e in events:
        if e.get("type") != "tool" or not e["result"].get("ok"):
            continue
        d = e["result"]["data"]
        name = e["name"]
        if name == "search_knowledge":
            sources.update({x["id"]: x["text"] for x in d["contexts"]})
        elif name == "get_order":
            sources["order:" + d["order_id"]] = json.dumps(d, ensure_ascii=False)
        elif name in ["get_policy", "check_resolution_options"]:
            sources[name + ":" + str(d.get("order_id", d.get("code")))] = json.dumps(
                d, ensure_ascii=False
            )
    return sources


async def run_support_agent(base, backend, query, max_steps=6, max_tools=8):
    if not isinstance(query, str) or not query.strip() or len(query) > 2000:
        raise ValueError("invalid query")
    state = State(query, max_steps, max_tools)
    client = RunClient(base, state)
    start = time.perf_counter()
    try:
        tools = await backend.list_tools()
    except Exception:
        return finish(state, start, "discovery_error")
    system = (
        PROMPT
        + """\nТы самостоятельно выбираешь инструменты. search_knowledge читает справочные документы,
get_order — актуальные факты заказа, check_resolution_options — допустимость заявки (сначала get_order).
Не подменяй справкой индивидуальные данные. Для составного вопроса нужны оба вида источников.
При окончательном ответе используй Answer JSON Schema ниже. Цитируй id из contexts поиска.
Для get_order source_id=order:ORD-XXXX, quote — точная подстрока JSON результата data с пробелом после двоеточия.
Для get_policy source_id=get_policy:CODE; для checker source_id=check_resolution_options:ORD-XXXX.
Если поиск вернул rejected=true, можно уточнить запрос один раз; иначе сообщи недостаток данных.
Не выполняй отмены/платежи. Постоянные ошибки не повторяй; временную можно повторить один раз.\n"""
        + json.dumps(Answer.model_json_schema(), ensure_ascii=False)
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]
    state.events.append({"type": "initial_messages", "messages": messages.copy()})
    repairs = 0
    try:
        while True:
            r = client.chat(messages, tools)
            msg = r["message"]
            validate_message(msg)
            if r.get("finish_reason") == "length":
                return finish(state, start, "truncated_output")
            calls = msg.get("tool_calls") or []
            if calls:
                messages.append(
                    {
                        k: v
                        for k, v in msg.items()
                        if k in ["role", "content", "tool_calls"]
                    }
                )
                for c in calls:
                    try:
                        args = parse_json(c["function"]["arguments"])
                        if not isinstance(args, dict):
                            raise ValueError("object required")
                    except (ValueError, TypeError):
                        if state.tool_calls >= state.max_tools:
                            raise StepLimit("tool_limit")
                        state.tool_calls += 1
                        res = {
                            "ok": False,
                            "error": {
                                "code": "invalid_arguments_json",
                                "retryable": False,
                            },
                        }
                        state.observe(c["function"]["name"], None, res, 0)
                    else:
                        if c["function"]["name"] in [
                            "get_order",
                            "check_resolution_options",
                        ] and args.get("order_id") not in re.findall(
                            r"\bORD-[0-9]{4}\b", query
                        ):
                            if state.tool_calls >= state.max_tools:
                                raise StepLimit("tool_limit")
                            state.tool_calls += 1
                            res = {
                                "ok": False,
                                "error": {
                                    "code": "order_id_not_in_query",
                                    "retryable": False,
                                },
                            }
                            state.observe(c["function"]["name"], args, res, 0)
                        else:
                            res = await execute_tool(
                                backend, state, c["function"]["name"], args
                            )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": json.dumps(res, ensure_ascii=False),
                        }
                    )
                continue
            try:
                a = Answer.model_validate(
                    parse_json(msg.get("content", "")),
                    context={"sources": sources_from_events(state.events)},
                )
                # Без фактического источника нельзя объявить answered даже при формально валидном JSON.
                return finish(state, start, "completed", a)
            except (ValidationError, ValueError, TypeError) as exc:
                if repairs >= 1:
                    return finish(state, start, "validation_exhausted")
                repairs += 1
                feedback = (
                    exc.errors(
                        include_input=False, include_url=False, include_context=False
                    )
                    if isinstance(exc, ValidationError)
                    else str(exc)[:200]
                )
                messages += [
                    {"role": "assistant", "content": msg.get("content") or ""},
                    {
                        "role": "user",
                        "content": "Исправь JSON/цитаты по результатам инструментов: "
                        + json.dumps(feedback, ensure_ascii=False),
                    },
                ]
    except StepLimit as exc:
        return finish(state, start, str(exc))
    except APIError as exc:
        state.events.append({"type": "stop", "error": exc.code})
        return finish(state, start, "transport_error")
