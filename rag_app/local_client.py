"""Бесплатная локальная генерация MLX; та же схема валидируется после генерации.
JSON Schema направляет decoding через lm-format-enforcer. Смысл проверяется отдельно.
"""

import hashlib, json, re
from pathlib import Path
from review_app.client import Completion, APIError
from review_app.generation import parse_json

REPO = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
REVISION = "8b403126fc14f14cfc99bb4cfa72ecbc129ea677"


def download_local(root):
    import urllib.request

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    files = json.loads((Path(__file__).parent / "local_model_files.json").read_text())
    for name, digest in files.items():
        target = root / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        ):
            continue
        temp = target.with_suffix(".partial")
        try:
            with urllib.request.urlopen(
                f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120
            ) as src, temp.open("wb") as dst:
                while block := src.read(1024 * 1024):
                    dst.write(block)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError("local model checksum")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


class LocalClient:
    transport = "local_MLX"

    def __init__(self, path, *, max_tokens=1536, max_requests=100):
        import mlx.core as mx
        from mlx_lm import load

        path = Path(path)
        files = json.loads(
            (Path(__file__).parent / "local_model_files.json").read_text()
        )
        for name, digest in files.items():
            if (
                not (path / name).is_file()
                or hashlib.sha256((path / name).read_bytes()).hexdigest() != digest
            ):
                raise ValueError("Run download-local-model; missing/invalid " + name)
        self.network, self.tokenizer = load(str(path), trust_remote_code=False)
        self._tokenizer_data = None
        self.model = REPO + "@" + REVISION
        self.requests = 0
        self.max_requests = max_requests
        self.max_tokens = max_tokens

    def complete(self, messages, mode, schema):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if self.requests >= self.max_requests:
            raise APIError("request_budget_exhausted")
        self.requests += 1
        mx.random.seed(42)
        msgs = [dict(m) for m in messages]
        msgs[0]["content"] += "\nJSON Schema (никакого текста вне JSON): " + json.dumps(
            schema, ensure_ascii=False
        )
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        from .mlx_grammar import make_processor

        if self._tokenizer_data is None:
            from .mlx_grammar import tokenizer_data

            self._tokenizer_data = tokenizer_data(self.tokenizer)
        processor = make_processor(self._tokenizer_data, schema)
        text = ""
        last = None
        for chunk in stream_generate(
            self.network,
            self.tokenizer,
            prompt,
            max_tokens=self.max_tokens,
            sampler=make_sampler(temp=0),
            logits_processors=[processor],
        ):
            text += chunk.text
            last = chunk
        if last is None:
            raise APIError("empty_local_generation")
        usage = {
            "prompt_tokens": last.prompt_tokens,
            "completion_tokens": last.generation_tokens,
            "total_tokens": last.prompt_tokens + last.generation_tokens,
            "cost": 0,
            "measurement": "actual_local_tokenizer_counts",
        }
        return Completion(text, usage, last.finish_reason, None, self.model)

    def chat(self, messages, tools):
        # JSON action adapter: модель выбирает инструмент/аргументы, Python переводит в tool_calls.
        from .evidence import catalog, selection_schema, render

        contexts_by_id = {}
        successful_search = False
        search_observations = 0
        for m in messages:
            if m["role"] != "tool":
                continue
            data = parse_json(m["content"])
            if not data.get("ok"):
                continue
            d = data["data"]
            if "contexts" in d:
                search_observations += 1
                successful_search = successful_search or bool(d["contexts"])
                contexts_by_id.update({c["id"]: c for c in d["contexts"]})
            elif "order_id" in d and "status" in d:
                id = "order:" + d["order_id"]
                contexts_by_id[id] = {
                    "id": id,
                    "text": json.dumps(d, ensure_ascii=False),
                }
            elif "allowed_options" in d:
                id = "check_resolution_options:" + d["order_id"]
                contexts_by_id[id] = {
                    "id": id,
                    "text": json.dumps(d, ensure_ascii=False),
                }
            elif "code" in d:
                id = "get_policy:" + d["code"]
                contexts_by_id[id] = {
                    "id": id,
                    "text": json.dumps(d, ensure_ascii=False),
                }
        contexts = list(contexts_by_id.values())
        query_ids = set(re.findall(r"\bORD-[0-9]{4}\b", messages[1]["content"]))
        remaining_ids = sorted(
            id for id in query_ids if "order:" + id not in contexts_by_id
        )
        available = []
        for tool in tools:
            name = tool["function"]["name"]
            if name == "get_order" and not remaining_ids:
                continue
            if name == "check_resolution_options" and (
                not query_ids
                or remaining_ids
                or any(
                    id.startswith("check_resolution_options:") for id in contexts_by_id
                )
            ):
                continue
            if name == "search_knowledge" and (
                successful_search or search_observations >= 2
            ):
                continue
            if name == "get_policy" and (
                successful_search
                or any(id.startswith("get_policy:") for id in contexts_by_id)
            ):
                continue
            available.append(tool)
        tools = available
        items = catalog(contexts)
        final_schema = selection_schema(items)
        definitions = final_schema.pop("$defs", {})
        definitions["Selection"] = final_schema
        variants = []
        for tool in tools:
            f = tool["function"]
            variants.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"enum": [f["name"]]},
                        "arguments": f["parameters"],
                    },
                    "required": ["name", "arguments"],
                }
            )
        action_schema = {
            "type": "object",
            "additionalProperties": False,
            "$defs": definitions,
            "properties": {
                "tool_calls": {
                    "type": "array",
                    "maxItems": 4,
                    "items": {"anyOf": variants},
                },
                "final": {"anyOf": [{"$ref": "#/$defs/Selection"}, {"type": "null"}]},
            },
            "required": ["tool_calls", "final"],
        }
        if not variants:
            action_schema["properties"]["tool_calls"] = {
                "type": "array",
                "maxItems": 0,
                "items": {"type": "object"},
            }
            action_schema["properties"]["final"] = {"$ref": "#/$defs/Selection"}
        msgs = []
        for m in messages:
            if m["role"] == "tool":
                msgs.append(
                    {
                        "role": "user",
                        "content": "Результат инструмента "
                        + m["tool_call_id"]
                        + ": "
                        + m["content"],
                    }
                )
            elif m.get("tool_calls"):
                msgs.append(
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "tool_calls": [
                                    {
                                        "name": c["function"]["name"],
                                        "arguments": parse_json(
                                            c["function"]["arguments"]
                                        ),
                                    }
                                    for c in m["tool_calls"]
                                ],
                                "final": None,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            else:
                msgs.append(dict(m))
        if not tools:
            msgs[0]["content"] += (
                '\nФИНАЛЬНЫЙ ЭТАП: инструменты недоступны. Верни только Selection {"status":"answered или insufficient","evidence_ids":[]}. Выбери предложения для ответа из каталога: '
                + json.dumps(items, ensure_ascii=False)
            )
            r = self.complete(msgs, "json_schema", selection_schema(items))
            try:
                result = render(parse_json(r.content), items, contexts)
            except ValueError:
                result = {"invalid_selection": r.content}
            return {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(result, ensure_ascii=False),
                },
                "finish_reason": r.finish_reason,
                "usage": r.usage,
                "model": r.model,
                "generation_id": None,
                "local_raw": r.content,
                "local_available_tools": [],
                "local_phase": "controller_final_selection",
            }
        msgs[0]["content"] += (
            '\nЛОКАЛЬНЫЙ ФОРМАТ: на каждом шаге верни JSON {"tool_calls": [{"name": "имя", "arguments": {}}], "final": null}. Когда готов итог, tool_calls=[] и final содержит {"status":"answered или insufficient","evidence_ids":["id выбранного предложения"]}. Выбирай только предложения, необходимые для ответа. Нельзя повторно запрашивать уже полученные факты. Доступные инструменты: '
            + json.dumps(tools, ensure_ascii=False)
            + "\nПредложения из уже полученных результатов: "
            + json.dumps(items, ensure_ascii=False)
        )
        r = self.complete(msgs, "prompt_only", action_schema)
        try:
            value = parse_json(r.content)
            if not isinstance(value, dict) or not isinstance(
                value.get("tool_calls"), list
            ):
                raise ValueError("invalid action")
            calls = value["tool_calls"]
            if any(
                c.get("name") not in {t["function"]["name"] for t in tools}
                for c in calls
            ):
                raise ValueError("tool not available in controller state")
            msg = {"role": "assistant", "content": None}
            if calls:
                msg["tool_calls"] = [
                    {
                        "id": f"local-{self.requests}-{i}",
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for i, c in enumerate(calls)
                ]
            else:
                try:
                    result = render(value["final"], items, contexts)
                except ValueError:
                    result = {"invalid_selection": value["final"]}
                msg["content"] = json.dumps(result, ensure_ascii=False)
        except (ValueError, TypeError, KeyError) as exc:
            raise APIError("invalid_local_action") from exc
        return {
            "message": msg,
            "finish_reason": r.finish_reason,
            "usage": r.usage,
            "model": r.model,
            "generation_id": None,
            "local_raw": r.content,
            "local_available_tools": [t["function"]["name"] for t in tools],
        }
