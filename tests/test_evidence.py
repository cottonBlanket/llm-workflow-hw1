import json, tempfile, unittest
from pathlib import Path
from pydantic import ValidationError
from review_app.client import Completion, APIError
from rag_app.evidence import catalog, render, Selection, answer_extractive
from rag_app.evaluation import answers_experiment

CTX = [
    {
        "id": "RET-PROCESS",
        "section_id": "RET-PROCESS",
        "path": "knowledge/returns.md",
        "text": "Для обращения нужен номер заказа. Оператор выдаёт QR-код.\n\nПосылку принимают в пункте «Север».",
    }
]


class EvidenceTests(unittest.TestCase):
    def test_sentences_are_exact_substrings(self):
        rows = catalog(CTX)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(x["text"] in CTX[0]["text"] for x in rows))

    def test_render_cannot_paraphrase_or_invent_facts(self):
        items = catalog(CTX)
        r = render(
            {
                "status": "answered",
                "evidence_ids": [items[0]["evidence_id"], items[2]["evidence_id"]],
            },
            items,
            CTX,
        )
        self.assertEqual(len(r["claims"]), 2)
        self.assertTrue(all(c["text"] == c["quote"] for c in r["claims"]))

    def test_unknown_evidence_rejected(self):
        with self.assertRaises(ValidationError):
            render(
                {"status": "answered", "evidence_ids": ["invented"]}, catalog(CTX), CTX
            )

    def test_duplicates_rejected(self):
        id = catalog(CTX)[0]["evidence_id"]
        with self.assertRaises(ValidationError):
            render({"status": "answered", "evidence_ids": [id, id]}, catalog(CTX), CTX)

    def test_no_free_text_fields(self):
        with self.assertRaises(ValidationError):
            Selection.model_validate(
                {
                    "status": "insufficient",
                    "evidence_ids": [],
                    "text": "Деньги уже возвращены.",
                }
            )

    def test_model_selects_but_python_renders(self):
        class Client:
            def complete(self, messages, mode, schema):
                return Completion(
                    json.dumps(
                        {
                            "status": "answered",
                            "evidence_ids": [catalog(CTX)[1]["evidence_id"]],
                        }
                    ),
                    {},
                )

        r = answer_extractive(
            Client(), {"rejected": False, "contexts": CTX, "query": "Кто выдаёт код?"}
        )
        self.assertEqual(r["answer"]["claims"][0]["text"], "Оператор выдаёт QR-код.")

    def test_empty_answer_rejected(self):
        with self.assertRaises(ValidationError):
            render({"status": "answered", "evidence_ids": []}, catalog(CTX), CTX)

    def test_rate_limit_circuit_opens(self):
        class Limited:
            requests = 0
            model = "test"
            max_tokens = 10

            def complete(self, *args):
                self.requests += 1
                raise APIError("http_429")

        client = Limited()
        case = {
            "id": "01",
            "type": "fact",
            "query": "Кто выдаёт код?",
            "llm_subset": True,
            "relevant_sections": ["RET-PROCESS"],
            "expected_facts": [["оператор"]],
        }
        configs = ["baseline", "hybrid", "parent", "hybrid_parent"]
        rows = [
            {
                "id": "01",
                "config": c,
                "result": {
                    "rejected": False,
                    "contexts": [{**CTX[0], "id": CTX[0]["id"] + c}],
                    "query": case["query"],
                },
            }
            for c in configs
        ]
        with tempfile.TemporaryDirectory() as td:
            r = answers_experiment(client, [case], rows, Path(td))
        self.assertEqual(client.requests, 1)
        self.assertEqual(len(r), 4)
        self.assertTrue(all(x["generation"]["status"] == "error" for x in r))


class LocalControllerTests(unittest.TestCase):
    def test_controller_finishes_after_successful_search(self):
        from rag_app.local_client import LocalClient
        from rag_app.service import SearchArgs

        class Fake(LocalClient):
            requests = 1

            def __init__(self):
                pass

            def complete(self, messages, mode, schema):
                return Completion(
                    json.dumps(
                        {
                            "status": "answered",
                            "evidence_ids": [catalog(CTX)[0]["evidence_id"]],
                        }
                    ),
                    {},
                )

        msgs = [
            {"role": "system", "content": "Поддержка"},
            {"role": "user", "content": "Правила возврата?"},
            {
                "role": "tool",
                "tool_call_id": "s",
                "content": json.dumps({"ok": True, "data": {"contexts": CTX}}),
            },
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "parameters": SearchArgs.model_json_schema(),
                },
            }
        ]
        r = Fake().chat(msgs, tools)
        self.assertEqual(r["local_phase"], "controller_final_selection")
        self.assertEqual(r["local_available_tools"], [])
        self.assertEqual(
            json.loads(r["message"]["content"])["claims"][0]["text"],
            CTX[0]["text"].split(". ")[0] + ".",
        )

    def test_controller_rejects_unavailable_tool(self):
        from rag_app.local_client import LocalClient
        from rag_app.service import SearchArgs

        class Fake(LocalClient):
            requests = 1

            def __init__(self):
                pass

            def complete(self, *args):
                return Completion(
                    json.dumps(
                        {
                            "tool_calls": [
                                {
                                    "name": "execute_sql",
                                    "arguments": {"sql": "DROP TABLE orders"},
                                }
                            ],
                            "final": None,
                        }
                    ),
                    {},
                )

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "parameters": SearchArgs.model_json_schema(),
                },
            }
        ]
        with self.assertRaises(APIError):
            Fake().chat(
                [
                    {"role": "system", "content": "Поддержка"},
                    {"role": "user", "content": "Правила?"},
                ],
                tools,
            )

    def test_context_payload_volume_is_actual_serialization(self):
        from rag_app.evidence import payload

        text = json.dumps(payload(CTX), ensure_ascii=False)
        self.assertIn("evidence_id", text)
        self.assertTrue(all(x["text"] in CTX[0]["text"] for x in payload(CTX)))
