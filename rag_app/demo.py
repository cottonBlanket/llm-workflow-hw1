"""Контрольный клиент: заданный выбор действий, реальные E5/поиск/SQLite/MCP."""

import json
from .agent import run_support_agent
from .backends import open_support_backend


class DemoClient:
    def __init__(self):
        self.n = 0

    def chat(self, messages, tools):
        self.n += 1
        if self.n == 1:
            calls = [
                ("get_order", {"order_id": "ORD-2007"}),
                (
                    "search_knowledge",
                    {
                        "query": "Условия возврата оплаченного доставленного заказа в течение 14 дней",
                        "k": 3,
                    },
                ),
            ]
            return {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": str(i),
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for i, (name, args) in enumerate(calls)
                    ],
                },
                "usage": {},
                "finish_reason": "tool_calls",
            }
        data = [
            json.loads(m["content"])["data"] for m in messages if m["role"] == "tool"
        ]
        order = next(x for x in data if "order_id" in x)
        search = next(x for x in data if "contexts" in x)
        source = next(x for x in search["contexts"] if x["section_id"] == "RET-ELIG")
        quote = source["text"].split("\n\n")[0]
        value = {
            "status": "answered",
            "claims": [
                {
                    "text": "У заказа ORD-2007 статус delivered.",
                    "source_id": "order:ORD-2007",
                    "quote": '"status": "delivered"',
                },
                {"text": quote, "source_id": source["id"], "quote": quote},
            ],
            "explanation": "Статус получен из SQLite, правило — из базы знаний. Допустимость конкретной заявки проверяется отдельным инструментом.",
        }
        return {
            "message": {
                "role": "assistant",
                "content": json.dumps(value, ensure_ascii=False),
            },
            "usage": {},
            "finish_reason": "stop",
        }


async def demo(root, kind):
    async with open_support_backend(kind, root) as b:
        names = [x["function"]["name"] for x in await b.list_tools()]
        result = await run_support_agent(
            DemoClient(), b, "Какой статус ORD-2007 и какие условия возврата?"
        )
    return {
        "source": "scripted_LLM_decisions_actual_E5_SQLite_tools_and_MCP",
        "backend": kind,
        "available_tools": names,
        "result": result,
    }
