"""Регрессия русского алфавита; реальная GPU-проверка включается явно."""

import importlib.util, json, os, string, unittest
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]


@unittest.skipUnless(
    importlib.util.find_spec("lmformatenforcer"), "Install requirements-local.txt"
)
class Grammar(unittest.TestCase):
    def test_russian_json_parser_alphabet(self):
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig
        from rag_app.answers import Answer

        alphabet = string.printable + "".join(chr(x) for x in range(0x400, 0x500))
        parser = JsonSchemaParser(
            Answer.model_json_schema(),
            config=CharacterLevelParserConfig(alphabet=alphabet),
        )
        target = json.dumps(
            {
                "status": "answered",
                "claims": [
                    {
                        "text": "Заказ передан в доставку.",
                        "source_id": "DEL-STATUS",
                        "quote": "Статус shipped означает, что заказ передан в доставку.",
                    }
                ],
                "explanation": "По учебному правилу.",
            },
            ensure_ascii=False,
        )
        for char in target:
            self.assertIn(char, parser.get_allowed_characters())
            parser = parser.add_character(char)
        self.assertTrue(parser.can_end())


@unittest.skipUnless(
    os.environ.get("RUN_LOCAL_LLM_TESTS") == "1",
    "Set RUN_LOCAL_LLM_TESTS=1 on Apple Silicon with GPU access",
)
class LocalGPU(unittest.TestCase):
    def test_actual_constrained_local_generation(self):
        from rag_app.local_client import LocalClient

        c = LocalClient(ROOT / ".models/qwen", max_tokens=80, max_requests=1)
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string", "maxLength": 100}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        r = c.complete(
            [
                {"role": "system", "content": "Верни JSON."},
                {"role": "user", "content": "Поздоровайся на русском одним словом."},
            ],
            "json_schema",
            schema,
        )
        value = json.loads(r.content)
        self.assertEqual(set(value), {"answer"})
        self.assertGreater(r.usage["total_tokens"], 0)
        self.assertEqual(r.usage["cost"], 0)
        from review_app.client import APIError

        with self.assertRaises(APIError):
            c.complete([], "json_schema", schema)
