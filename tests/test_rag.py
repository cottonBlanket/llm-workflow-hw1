import asyncio, json, math, shutil, tempfile, unittest
from pathlib import Path
import numpy as np
from pydantic import ValidationError
from rag_app.answers import Answer, answer
from rag_app.evaluation import search_metrics, answer_scores
from rag_app.retrieval import BM25, rrf, Retriever
from rag_app.index import load, chunks
from rag_app.embeddings import E5
from rag_app.service import ToolService, SearchArgs
from rag_app.agent import run_support_agent
from rag_app.backends import open_support_backend
from rag_app.demo import demo
from agent_app.demo import ScriptedClient, final
from tools_app.domain import init_db

ROOT = Path(__file__).absolute().parents[1]
VALID = {
    "status": "answered",
    "claims": [
        {
            "text": "Доставка занимает от 2 до 5 рабочих дней.",
            "source_id": "A",
            "quote": "от 2 до 5 рабочих дней",
        }
    ],
    "explanation": "По правилу.",
}


class Contracts(unittest.TestCase):
    def test_metrics_use_all_relevant_sources(self):
        m = search_metrics(["b", "x", "a"], ["a", "b"])
        self.assertEqual(m["recall"], 1)
        self.assertEqual(m["precision"], 2 / 3)
        self.assertEqual(m["mrr"], 1)
        self.assertAlmostEqual(
            m["ndcg"], (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        )

    def test_no_answer_not_counted_as_retrieval_success(self):
        self.assertTrue(all(v is None for v in search_metrics(["a"], []).values()))

    def test_missing_source(self):
        with self.assertRaises(ValidationError):
            Answer.model_validate(VALID, context={"sources": {}})

    def test_invented_quote(self):
        with self.assertRaises(ValidationError):
            Answer.model_validate(
                VALID, context={"sources": {"A": "Нет такого обещания."}}
            )

    def test_valid_verbatim_quote(self):
        Answer.model_validate(
            VALID,
            context={
                "sources": {"A": "Доставка от 2 до 5 рабочих дней после передачи."}
            },
        )

    def test_refusal_cannot_contain_claims(self):
        with self.assertRaises(ValidationError):
            Answer.model_validate(
                {**VALID, "status": "insufficient"},
                context={"sources": {"A": VALID["claims"][0]["quote"]}},
            )

    def test_extra_field_forbidden(self):
        with self.assertRaises(ValidationError):
            SearchArgs.model_validate({"query": "возврат", "path": "/etc/passwd"})

    def test_k_is_strict(self):
        with self.assertRaises(ValidationError):
            SearchArgs.model_validate({"query": "возврат", "k": "3"})

    def test_k_bounded(self):
        with self.assertRaises(ValidationError):
            SearchArgs.model_validate({"query": "возврат", "k": 100})

    def test_bm25_exact_identifier(self):
        scores = BM25(
            ["код PAY-DUP2 двойное списание", "правила возврата товара"]
        ).score("PAY-DUP2")
        self.assertGreater(scores[0], scores[1])

    def test_rrf_combines_independent_rankings(self):
        order, s = rrf(np.array([3, 2, 1]), np.array([1, 2, 3]), constant=1)
        self.assertEqual(len(order), 3)
        self.assertAlmostEqual(s[0], s[2])

    def test_readonly_connection_enforces_no_writes(self):
        import sqlite3
        from tools_app.domain import Store

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "store.sqlite3"
            init_db(db, ROOT / "data/store_fixture.json")
            con = Store(db).connect()
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    con.execute("DELETE FROM orders")
            finally:
                con.close()

    def test_index_vector_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            shutil.copytree(ROOT / "knowledge", t / "knowledge")
            shutil.copytree(ROOT / "data/rag_index", t / "data/rag_index")
            p = t / "data/rag_index/vectors.npz"
            p.write_bytes(p.read_bytes() + b"corruption")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load(t)

    def test_provenance(self):
        parents, children = chunks(ROOT)
        ids = {x["id"] for x in parents}
        self.assertEqual(len(ids), len(parents))
        self.assertTrue(all(x["parent_id"] in ids for x in children))
        self.assertTrue(all((ROOT / x["path"]).is_file() for x in children))

    def test_cases_frozen_and_dev_disjoint(self):
        cases = json.loads((ROOT / "data/rag_cases.json").read_text())
        dev = json.loads((ROOT / "data/rag_dev.json").read_text())
        sections = {x["id"] for x in chunks(ROOT)[0]}
        self.assertGreaterEqual(len(cases), 15)
        self.assertTrue(all(set(c["relevant_sections"]) <= sections for c in cases))
        self.assertFalse({x["query"] for x in cases} & {x["query"] for x in dev})
        self.assertEqual(sum(c["llm_subset"] for c in cases), 10)

    def test_gate_never_calls_llm(self):
        class Failing:
            def complete(self, *args):
                raise AssertionError("No HTTP allowed")

        r = answer(Failing(), {"rejected": True})
        self.assertEqual(r["answer"]["status"], "insufficient")
        self.assertEqual(r["attempts"], [])

    def test_index_staleness(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            shutil.copytree(ROOT / "knowledge", t / "knowledge")
            shutil.copytree(ROOT / "data/rag_index", t / "data/rag_index")
            p = t / "knowledge/delivery.md"
            p.write_text(p.read_text() + "\nИзменение.")
            with self.assertRaisesRegex(ValueError, "stale"):
                load(t)


@unittest.skipUnless(
    (ROOT / ".models/e5/model_quantized.onnx").exists(),
    "Run download-model for real E5/MCP integration checks",
)
class RealRetrieval(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = E5(ROOT / ".models/e5")
        cls.search = Retriever(ROOT, cls.encoder)

    async def test_parent_preserves_ranking_and_expands(self):
        a = self.search.search("Что нужно для QR-RET14?", "baseline")
        b = self.search.search("Что нужно для QR-RET14?", "parent")
        self.assertEqual(a["ranked_sections"], b["ranked_sections"])
        self.assertGreater(b["context_chars"], a["context_chars"])
        self.assertIn(a["contexts"][0]["text"], b["contexts"][0]["text"])

    async def test_unknown_tool_denied(self):
        service = ToolService(ROOT, self.search)
        self.assertFalse(
            service.dispatch("execute_sql", {"sql": "DROP TABLE orders"})["ok"]
        )
        self.assertFalse(
            service.dispatch(
                "search_knowledge", {"query": "правила", "path": "/etc/passwd"}
            )["ok"]
        )

    async def test_real_mcp_equivalence(self):
        async with open_support_backend("mcp", ROOT) as b:
            names = [t["function"]["name"] for t in await b.list_tools()]
            self.assertIn("search_knowledge", names)
            r = await b.call(
                "search_knowledge", {"query": "Что нужно для QR-RET14?", "k": 3}
            )
        self.assertTrue(r["ok"])
        self.assertEqual(
            r["data"]["contexts"],
            self.search.search(
                "Что нужно для QR-RET14?",
                json.loads((ROOT / "data/selected_config.json").read_text())["config"],
            )["contexts"],
        )

    async def test_scripted_agent_real_tools(self):
        r = await demo(ROOT, "direct")
        self.assertEqual(r["result"]["termination"], "completed")
        self.assertEqual(r["result"]["outcome"]["status"], "answered")
        self.assertEqual(r["result"]["state"]["tool_calls"], 2)

    async def test_step_limit(self):
        from agent_app.demo import call_order

        async with open_support_backend("direct", ROOT, self.search) as b:
            r = await run_support_agent(
                ScriptedClient(chat=[call_order()]), b, "Статус ORD-1042?", max_steps=1
            )
        self.assertEqual(r["termination"], "step_limit")
        self.assertIsNone(r["outcome"])

    async def test_citation_without_search_rejected(self):
        async with open_support_backend("direct", ROOT, self.search) as b:
            r = await run_support_agent(
                ScriptedClient(chat=[final(VALID), final(VALID)]),
                b,
                "Сколько доставка?",
            )
        self.assertEqual(r["termination"], "validation_exhausted")


if __name__ == "__main__":
    unittest.main()
