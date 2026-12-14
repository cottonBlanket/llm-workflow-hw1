"""CLI этапа 5. Старые команды этапа 4 сохранены в stage4_app.py."""

import argparse, asyncio, json
from pathlib import Path
from review_app.client import OpenRouterClient, load_key
from tools_app.llm import ToolClient
from tools_app.domain import init_db
from rag_app.embeddings import E5, download
from rag_app.index import build
from rag_app.retrieval import Retriever, CONFIGS, calibrate
from rag_app.evaluation import (
    write,
    retrieval_experiment,
    answers_experiment,
    aggregate,
)
from rag_app.answers import answer
from rag_app.evidence import answer_extractive

ROOT = Path(__file__).parent.absolute()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "download-model",
            "download-local-model",
            "build",
            "calibrate",
            "retrieve-eval",
            "answers-eval",
            "report",
            "query",
            "agent",
            "demo",
            "init-db",
        ],
    )
    p.add_argument("--out", type=Path, default=Path("results/reproduction"))
    p.add_argument(
        "--retrieval", type=Path, default=Path("results/retrieval_final/retrieval.json")
    )
    p.add_argument("--query")
    p.add_argument("--config", choices=CONFIGS, default=None)
    p.add_argument("--env-file", type=Path)
    p.add_argument(
        "--answer-mode", choices=["extractive", "generative"], default="extractive"
    )
    p.add_argument("--provider", choices=["local", "openrouter"], default="local")
    p.add_argument("--model", default="nvidia/nemotron-3.5-super-vl:free")
    p.add_argument("--backend", choices=["direct", "mcp"], default="direct")
    p.add_argument("--max-requests", type=int, default=45)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    cases = json.loads((ROOT / "data/rag_cases.json").read_text())
    config = (
        a.config
        or json.loads((ROOT / "data/selected_config.json").read_text())["config"]
    )
    if a.command == "download-local-model":
        from rag_app.local_client import download_local

        download_local(ROOT / ".models/qwen")
        print("Локальная LLM скачана, SHA256 проверены.")
        return

    def make_client(tool=False):
        if a.provider == "local":
            from rag_app.local_client import LocalClient

            return LocalClient(
                ROOT / ".models/qwen", max_tokens=1536, max_requests=a.max_requests
            )
        return (ToolClient if tool else OpenRouterClient)(
            a.model, load_key(a.env_file), max_tokens=3072, max_requests=a.max_requests
        )

    if a.command == "download-model":
        download(ROOT / ".models/e5")
        print("Модель скачана, SHA256 проверены.")
        return
    if a.command == "init-db":
        init_db(ROOT / "data/store.sqlite3", ROOT / "data/store_fixture.json")
        print("База создана.")
        return
    if a.command == "report":
        from rag_app.report import report

        report(ROOT, a.retrieval, a.out)
        return
    if a.command == "answers-eval":
        c = make_client()
        rows = json.loads(a.retrieval.read_text())
        answers_experiment(c, cases, rows, a.out, a.answer_mode)
        write(
            a.out / "summary.json",
            aggregate(rows, json.loads((a.out / "answers.json").read_text())),
        )
        return
    if a.command == "demo":
        from rag_app.demo import demo

        value = asyncio.run(demo(ROOT, a.backend))
        write(a.out / "controlled_demo.json", value)
        print("Контрольный агент с заданными ответами модели завершён.")
        return
    if a.command == "agent":
        from rag_app.backends import open_support_backend
        from rag_app.agent import run_support_agent

        if not a.query:
            p.error("--query required")
        c = make_client(tool=True)

        async def run():
            async with open_support_backend(a.backend, ROOT) as b:
                return await run_support_agent(c, b, a.query)

        value = asyncio.run(run())
        write(a.out / "agent.json", value)
        print(json.dumps(value["outcome"], ensure_ascii=False, indent=2))
        return
    e = E5(ROOT / ".models/e5")
    if a.command == "build":
        print(json.dumps(build(ROOT, e), ensure_ascii=False, indent=2))
        return
    s = Retriever(ROOT, e)
    if a.command == "calibrate":
        # Перезапись меняет параметры эксперимента: старые результаты не обновляются автоматически.
        value = calibrate(s, json.loads((ROOT / "data/rag_dev.json").read_text()))
        write(ROOT / "data/calibration.json", value)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if a.command == "retrieve-eval":
        if a.repeats < 1:
            p.error("repeats must be positive")
        rows = retrieval_experiment(s, cases, a.out, a.repeats)
        write(a.out / "summary.json", aggregate(rows))
        print("Сохранено", len(rows), "результатов поиска.")
        return
    if a.command == "query":
        if not a.query:
            p.error("--query required")
        r = s.search(a.query, config)
        c = make_client()
        value = {
            "retrieval": r,
            "generation": (
                answer_extractive(c, r)
                if a.answer_mode == "extractive"
                else answer(c, r)
            ),
        }
        write(a.out / "query.json", value)
        print(json.dumps(value["generation"]["answer"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
