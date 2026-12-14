"""Read-only инструмент агента; пользователь не выбирает файлы, URLs или конфигурацию."""

import json
from pathlib import Path
from pydantic import Field, ValidationError
from tools_app.domain import Args, Store, tool_definitions


class SearchArgs(Args):
    query: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=3, ge=1, le=5)


class ToolService:
    def __init__(self, root, retriever):
        self.root = Path(root)
        self.store = Store(self.root / "data/store.sqlite3")
        self.retriever = retriever
        self.config = json.loads((self.root / "data/selected_config.json").read_text())[
            "config"
        ]

    def definitions(self):
        return tool_definitions() + [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "description": "Поиск справочных правил магазина с источниками. Только чтение. Не содержит текущих личных данных или статуса заказа: для статуса используй get_order.",
                    "parameters": SearchArgs.model_json_schema(),
                },
            }
        ]

    def dispatch(self, name, args):
        if name != "search_knowledge":
            return self.store.dispatch(name, args)
        try:
            p = SearchArgs.model_validate(args)
        except ValidationError:
            return {
                "ok": False,
                "error": {"code": "invalid_arguments", "retryable": False},
            }
        try:
            return {
                "ok": True,
                "data": self.retriever.search(p.query, self.config, p.k),
            }
        except (ValueError, OSError):
            return {
                "ok": False,
                "error": {"code": "knowledge_unavailable", "retryable": False},
            }


class DirectKnowledgeBackend:
    def __init__(self, service):
        self.service = service

    async def list_tools(self):
        return self.service.definitions()

    async def call(self, name, args):
        return self.service.dispatch(name, args)
