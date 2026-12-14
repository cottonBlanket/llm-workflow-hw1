import json, tempfile, unittest
from pathlib import Path
from pydantic import ValidationError
from review_app.client import APIError
from tools_app.domain import init_db
from tools_app.backends import open_backend
from agent_app.core import Outcome, TaskPlan
from agent_app.agent import run_agent
from agent_app.workflow import run_workflow
from agent_app.faults import FaultBackend
from agent_app.demo import ScriptedClient, call_order, final, answered, demonstration
from agent_app.experiment import evaluate, tokens

ROOT = Path(__file__).resolve().parents[1]
PLAN = {
    "intent": "status",
    "order_ids": ["ORD-1042"],
    "topic": None,
    "request_type": None,
    "needs_clarification": False,
}


class Contracts(unittest.TestCase):
    def test_clarification_cannot_ignore_present_id(self):
        bad = {**PLAN, "needs_clarification": True, "order_ids": []}
        with self.assertRaises(ValidationError):
            TaskPlan.model_validate(bad, context={"query": "Статус ORD-1042?"})

    def test_no_hallucinated_order_plan(self):
        with self.assertRaises(ValidationError):
            TaskPlan.model_validate(PLAN, context={"query": "Без номера"})

    def test_refusal_needs_observed_error(self):
        with self.assertRaises(ValidationError):
            Outcome.model_validate(
                {
                    "disposition": "unavailable",
                    "answer": None,
                    "reason": "service_unavailable",
                    "explanation": "Нет данных",
                },
                context={"query": "ORD-1042", "errors": []},
            )

    def test_missing_order_refusal_with_present_id(self):
        with self.assertRaises(ValidationError):
            Outcome.model_validate(
                {
                    "disposition": "needs_clarification",
                    "answer": None,
                    "reason": "missing_order_id",
                    "explanation": "Уточните",
                },
                context={"query": "ORD-1042", "errors": []},
            )

    def test_fabricated_answer_rejected(self):
        with self.assertRaises(ValidationError):
            Outcome.model_validate(
                answered(),
                context={
                    "facts": {
                        "statuses": {},
                        "sources": set(),
                        "options": set(),
                        "policies": set(),
                    }
                },
            )

    def test_cases_cover_requirements(self):
        data = json.loads((ROOT / "data/agent_cases.json").read_text())
        self.assertGreaterEqual(len(data), 10)
        self.assertTrue(
            {
                "simple",
                "multi_step",
                "temporary_failure",
                "permanent_failure",
                "missing_data",
                "step_limit",
            }
            <= {x["kind"] for x in data}
        )

    def test_unsent_budget_guard_does_not_consume_tokens(self):
        row = {
            "trajectory": [
                {"type": "llm", "usage": {"total_tokens": 20}},
                {"type": "llm", "error": "request_budget_exhausted", "usage": {}},
            ]
        }
        self.assertEqual(tokens(row), 20)

    def test_unknown_tokens_not_zero(self):
        self.assertIsNone(tokens({"trajectory": [{"type": "llm", "usage": {}}]}))


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "store.sqlite3"
        init_db(self.db, ROOT / "data/store_fixture.json")

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def test_simple(self):
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[call_order(), final(answered())]),
                b,
                "Статус ORD-1042?",
            )
        self.assertEqual(r["termination"], "completed")
        self.assertEqual(r["state"]["steps"], 2)

    async def test_transient_recovery(self):
        async with open_backend("direct", self.db, ROOT) as raw:
            b = FaultBackend(
                raw, {"tool": "get_order", "order_id": "ORD-1042", "mode": "transient"}
            )
            r = await run_agent(
                ScriptedClient(
                    chat=[call_order(), call_order(call_id="c2"), final(answered())]
                ),
                b,
                "Статус ORD-1042?",
            )
        self.assertEqual(r["outcome"]["disposition"], "answered")
        self.assertEqual(r["state"]["tool_calls"], 2)
        self.assertIn("temporary_unavailable", r["state"]["observed_errors"])

    async def test_permanent_failure_refusal(self):
        value = {
            "disposition": "unavailable",
            "answer": None,
            "reason": "service_unavailable",
            "explanation": "Сервис недоступен.",
        }
        async with open_backend("direct", self.db, ROOT) as raw:
            b = FaultBackend(
                raw, {"tool": "get_order", "order_id": "ORD-1042", "mode": "permanent"}
            )
            r = await run_agent(
                ScriptedClient(chat=[call_order(), final(value)]), b, "Статус ORD-1042?"
            )
        self.assertEqual(r["outcome"]["reason"], "service_unavailable")
        self.assertEqual(r["state"]["tool_calls"], 1)

    async def test_not_found(self):
        value = {
            "disposition": "needs_clarification",
            "answer": None,
            "reason": "order_not_found",
            "explanation": "Уточните номер.",
        }
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[call_order("ORD-9999"), final(value)]),
                b,
                "Статус ORD-9999?",
            )
        self.assertEqual(r["outcome"]["disposition"], "needs_clarification")

    async def test_no_order_no_tools(self):
        v = {
            "disposition": "needs_clarification",
            "answer": None,
            "reason": "missing_order_id",
            "explanation": "Уточните номер.",
        }
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[final(v)]), b, "Узнай статус моего заказа"
            )
        self.assertEqual(r["state"]["tool_calls"], 0)

    async def test_step_limit(self):
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[call_order()]), b, "Статус ORD-1042?", max_steps=1
            )
        self.assertEqual(r["termination"], "step_limit")
        self.assertIsNone(r["outcome"])
        self.assertEqual(r["state"]["steps"], 1)

    async def test_repeat_limit(self):
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[call_order()] * 3), b, "Статус ORD-1042?"
            )
        self.assertEqual(r["termination"], "repeat_limit")
        self.assertEqual(r["state"]["tool_calls"], 2)

    async def test_workflow_same_fault_retry(self):
        async with open_backend("direct", self.db, ROOT) as raw:
            r = await run_workflow(
                ScriptedClient(complete=[PLAN, answered()]),
                FaultBackend(
                    raw,
                    {"tool": "get_order", "order_id": "ORD-1042", "mode": "transient"},
                ),
                "Статус ORD-1042?",
            )
        self.assertEqual(r["outcome"]["disposition"], "answered")
        self.assertEqual(r["state"]["tool_calls"], 2)

    async def test_workflow_step_limit(self):
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_workflow(
                ScriptedClient(complete=[PLAN]), b, "Статус ORD-1042?", max_steps=1
            )
        self.assertEqual(r["termination"], "step_limit")

    async def test_completed_not_task_success(self):
        async with open_backend("direct", self.db, ROOT) as b:
            r = await run_agent(
                ScriptedClient(chat=[call_order(), final(answered())]),
                b,
                "Статус ORD-1042?",
            )
        case = {
            "max_steps": 6,
            "kind": "simple",
            "expected": {
                "disposition": "answered",
                "reason": None,
                "required_successful_tools": [],
                "facts": {"order_statuses": {"ORD-1042": "delivered"}},
            },
        }
        self.assertEqual(r["termination"], "completed")
        self.assertFalse(evaluate(r, case)["task_success"])

    async def test_continue_saved_final_uses_verified_observations(self):
        from agent_app.continuation import continue_final

        expected = answered()
        from tools_app.domain import Store
        from agent_app.core import State

        state = State("Статус ORD-1042?")
        state.observe(
            "get_order",
            {"order_id": "ORD-1042"},
            Store(self.db).dispatch("get_order", {"order_id": "ORD-1042"}),
            0,
        )
        source = Path(self.tmp.name) / "saved_runs.json"
        source.write_text(
            json.dumps(
                [
                    {
                        "id": "12",
                        "architecture": "workflow",
                        "fault": None,
                        "query": "Статус ORD-1042?",
                        "max_steps": 6,
                        "trajectory": [
                            {"type": "validated_plan", "result": {"output": PLAN}},
                            *state.events,
                            {"type": "llm", "error": "request_budget_exhausted"},
                        ],
                    }
                ],
                ensure_ascii=False,
            )
        )

        class Counted(ScriptedClient):
            requests = 0

            def complete(self, *args):
                self.requests += 1
                return super().complete(*args)

        client = Counted(complete=[expected])
        value = continue_final(
            client,
            source,
            Path(self.tmp.name) / "continued.json",
            self.db,
        )
        self.assertEqual(value["final_stage"]["status"], "success")
        self.assertEqual(client.requests, 1)

    async def test_real_mcp_integration(self):
        result = await demonstration(ROOT, self.db, "mcp")
        self.assertEqual(result["agent"]["outcome"]["disposition"], "answered")
        self.assertEqual(result["workflow"]["outcome"]["disposition"], "answered")

    async def test_input_limit(self):
        async with open_backend("direct", self.db, ROOT) as b:
            with self.assertRaises(ValueError):
                await run_agent(None, b, "x" * 20001)


if __name__ == "__main__":
    unittest.main()
