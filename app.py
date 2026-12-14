"""ДЗ4: агент и фиксированный workflow на одной предметной задаче."""

import argparse, asyncio, json
from pathlib import Path
from review_app.client import load_key, APIError
from tools_app.domain import init_db
from tools_app.backends import open_backend
from tools_app.llm import ToolClient
from agent_app.agent import run_agent
from agent_app.workflow import run_workflow
from agent_app.experiment import experiment

ROOT = Path(__file__).resolve().parent


async def execute(args):
    db = ROOT / "data/store.sqlite3"
    if args.command == "init-db":
        init_db(db, ROOT / "data/store_fixture.json")
        print("Учебная БД создана")
        return
    if args.command == "report":
        from agent_app.report import build_report

        build_report(ROOT, args.out or ROOT / "results/live")
        return
    if args.out and args.command == "query" and args.out.exists():
        raise FileExistsError("Choose a new --out")
    if not db.exists():
        raise FileNotFoundError("Сначала python app.py init-db")
    if args.command == "continue-final":
        from agent_app.continuation import continue_final

        client = ToolClient(
            args.model, load_key(args.env_file), interval=4, max_requests=2
        )
        value = continue_final(
            client,
            ROOT / "results/live/runs.json",
            args.out or ROOT / "results/continuation_reproduction.json",
            db,
        )
        print(
            json.dumps(
                {
                    "status": value["final_stage"]["status"],
                    "http_requests": value["http_requests"],
                },
                ensure_ascii=False,
            )
        )
        return
    if args.command == "demo":
        from agent_app.demo import demonstration

        value = await demonstration(ROOT, db, args.backend)
    else:
        client = ToolClient(
            args.model,
            load_key(args.env_file),
            interval=4,
            max_requests=args.max_requests,
        )
        if args.command == "experiment":
            await experiment(
                client, ROOT, db, args.out or ROOT / "results/live", args.backend
            )
            return
        async with open_backend(args.backend, db, ROOT) as backend:
            run = run_agent if args.architecture == "agent" else run_workflow
            value = await run(client, backend, args.query, max_steps=args.max_steps)
    if args.out:
        if args.out.exists():
            raise FileExistsError("Choose a new --out")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["init-db", "query", "experiment", "report", "demo", "continue-final"],
    )
    p.add_argument("--architecture", choices=["agent", "workflow"], default="agent")
    p.add_argument("--backend", choices=["direct", "mcp"], default="direct")
    p.add_argument("--model", default="nvidia/nemotron-3.5-super-vl:free")
    p.add_argument("--env-file", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--max-requests", type=int, default=48)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--query", default="Какой статус ORD-1042?")
    args = p.parse_args()
    try:
        asyncio.run(execute(args))
    except (APIError, ValueError, FileNotFoundError, FileExistsError) as exc:
        print(
            json.dumps(
                {
                    "status": "configuration_error",
                    "error": exc.code if isinstance(exc, APIError) else str(exc),
                },
                ensure_ascii=False,
            )
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
