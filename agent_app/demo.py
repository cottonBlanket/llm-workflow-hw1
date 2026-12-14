"""Контрольные LLM-ответы, настоящие инструменты; не сетевой эксперимент."""

import json
from review_app.client import Completion
from tools_app.backends import open_backend
from .agent import run_agent
from .workflow import run_workflow
from .faults import FaultBackend


class ScriptedClient:
    def __init__(self, chat=(), complete=()):
        self.chat_values = iter(chat)
        self.complete_values = iter(complete)

    def chat(self, messages, tools):
        return next(self.chat_values)

    def complete(self, messages, mode, schema):
        return Completion(
            json.dumps(next(self.complete_values), ensure_ascii=False), {}
        )


def call_order(id="ORD-1042", call_id="call1"):
    return {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "arguments": json.dumps({"order_id": id}),
                    },
                }
            ],
        },
        "finish_reason": "tool_calls",
        "usage": {},
    }


def answered():
    return {
        "disposition": "answered",
        "reason": None,
        "explanation": "Статус подтверждён инструментом.",
        "answer": {
            "action": "thank",
            "reply": "Заказ передан в доставку.",
            "order_statuses": {"ORD-1042": "shipped"},
            "policy_codes": [],
            "allowed_options": [],
            "sources": ["get_order"],
        },
    }


def final(value):
    return {
        "message": {
            "role": "assistant",
            "content": json.dumps(value, ensure_ascii=False),
        },
        "finish_reason": "stop",
        "usage": {},
    }


async def demonstration(root, db, kind):
    fault = {"tool": "get_order", "order_id": "ORD-1042", "mode": "transient"}
    query = "Какой статус ORD-1042?"
    async with open_backend(kind, db, root) as raw:
        result = await run_agent(
            ScriptedClient(
                chat=[call_order(), call_order(call_id="call2"), final(answered())]
            ),
            FaultBackend(raw, fault),
            query,
        )
    plan = {
        "intent": "status",
        "order_ids": ["ORD-1042"],
        "topic": None,
        "request_type": None,
        "needs_clarification": False,
    }
    async with open_backend(kind, db, root) as raw:
        baseline = await run_workflow(
            ScriptedClient(complete=[plan, answered()]), FaultBackend(raw, fault), query
        )
    return {
        "source": "scripted_LLM_replies_actual_tools_not_live_LLM",
        "scenario": "first get_order fails once",
        "agent": result,
        "workflow": baseline,
    }
