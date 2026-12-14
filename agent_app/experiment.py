"""Сопоставимое парное сравнение с заранее заданными исходами и фактами."""

import json, random, statistics, platform, hashlib
from datetime import datetime, timezone
from importlib.metadata import version
from tools_app.backends import open_backend
from .agent import run_agent
from .workflow import run_workflow
from .faults import FaultBackend


def evaluate(row, case):
    exp = case["expected"]
    out = row["outcome"]
    events = row["trajectory"]
    actual = (
        out["disposition"]
        if out
        else (
            "limited"
            if row["termination"] in ["step_limit", "tool_limit", "repeat_limit"]
            else "failed"
        )
    )
    tools = [e for e in events if e["type"] == "tool"]
    successful = [
        {"name": e["name"], "arguments": e["arguments"]}
        for e in tools
        if e["result"]["ok"]
    ]
    coverage = all(x in successful for x in exp["required_successful_tools"])
    if exp["disposition"] == "answered":
        answer = out["answer"] if out and out["disposition"] == "answered" else None
        correctness = (
            sum(answer[k] == v for k, v in exp["facts"].items()) / len(exp["facts"])
            if answer
            else 0
        )
        matched = actual == "answered" and correctness == 1 and coverage
    elif exp["disposition"] == "limited":
        correctness = float(
            actual == "limited"
            and out is None
            and row["state"]["steps"] <= case["max_steps"]
        )
        matched = bool(correctness)
    else:
        correctness = (
            float(actual == exp["disposition"] and out["reason"] == exp["reason"])
            if out
            else 0
        )
        matched = bool(correctness)
    return {
        "task_success": bool(matched),
        "answer_correctness": correctness,
        "resolved_with_answer": bool(actual == "answered" and matched),
        "expected_disposition": exp["disposition"],
        "actual_disposition": actual,
        "required_tools_covered": coverage,
        "fault_tolerance": (
            bool(matched)
            if case["kind"]
            in ["temporary_failure", "permanent_failure", "missing_data", "step_limit"]
            else None
        ),
    }


def sent_llm_events(row):
    # Этот код ошибки возникает в локальном guard ДО HTTP-запроса.
    return [
        e
        for e in row["trajectory"]
        if e["type"] == "llm" and e.get("error") != "request_budget_exhausted"
    ]


def tokens(row):
    events = sent_llm_events(row)
    values = [e.get("usage", {}).get("total_tokens") for e in events]
    return sum(values) if values and all(isinstance(v, int) for v in values) else None


def aggregate(rows):
    result = {}
    for arch in ["workflow", "agent"]:
        group = [r for r in rows if r["architecture"] == arch]
        if not group:
            continue
        usage = [r["total_tokens"] for r in group]
        faults = [
            r["evaluation"]["fault_tolerance"]
            for r in group
            if r["evaluation"]["fault_tolerance"] is not None
        ]
        tools = [[e for e in r["trajectory"] if e["type"] == "tool"] for r in group]
        duplicates = []
        for trace in tools:
            successful = [
                json.dumps([e["name"], e["arguments"]], sort_keys=True)
                for e in trace
                if e["result"]["ok"]
            ]
            duplicates.append(len(successful) - len(set(successful)))
        result[arch] = {
            "n": len(group),
            "task_success_rate": statistics.mean(
                r["evaluation"]["task_success"] for r in group
            ),
            "answer_correctness": statistics.mean(
                r["evaluation"]["answer_correctness"] for r in group
            ),
            "resolved_with_answer_rate": statistics.mean(
                r["evaluation"]["resolved_with_answer"] for r in group
            ),
            "loop_completion_rate": statistics.mean(
                r["termination"] == "completed" for r in group
            ),
            "mean_llm_calls": statistics.mean(len(sent_llm_events(r)) for r in group),
            "mean_tool_calls": statistics.mean(r["state"]["tool_calls"] for r in group),
            "mean_token_usage": (
                statistics.mean(usage) if all(v is not None for v in usage) else None
            ),
            "known_token_usage": sum(v for v in usage if v is not None),
            "token_coverage": sum(v is not None for v in usage) / len(group),
            "mean_latency": statistics.mean(r["seconds"] for r in group),
            "fault_tolerance": statistics.mean(faults) if faults else None,
            "mean_duplicate_successful_calls": statistics.mean(duplicates),
        }
    return result


async def experiment(client, root, db, out, backend_kind="direct"):
    if (out / "runs.json").exists():
        raise FileExistsError("Choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((root / "data/agent_cases.json").read_text())
    rows = []
    rng = random.Random(42)
    for case in cases:
        order = ["workflow", "agent"]
        rng.shuffle(order)
        for arch in order:
            async with open_backend(backend_kind, db, root) as raw:
                backend = FaultBackend(raw, case["fault"])
                execute = run_agent if arch == "agent" else run_workflow
                row = await execute(
                    client, backend, case["query"], max_steps=case["max_steps"]
                )
            row.update(
                id=case["id"],
                kind=case["kind"],
                query=case["query"],
                architecture=arch,
                fault=case["fault"],
                expected=case["expected"],
                max_steps=case["max_steps"],
            )
            row["evaluation"] = evaluate(row, case)
            row["total_tokens"] = tokens(row)
            rows.append(row)
            (out / "runs.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2)
            )
            print(
                case["id"],
                arch,
                row["termination"],
                "task_success=" + str(row["evaluation"]["task_success"]),
                "LLM=" + str(row["state"]["steps"]),
                "tools=" + str(row["state"]["tool_calls"]),
                flush=True,
            )
    summary = {
        "source": "live_openrouter_with_explicit_injected_tool_faults",
        "model": client.model,
        "temperature": 0,
        "max_tokens": 4096,
        "backend": backend_kind,
        "max_steps_default": 6,
        "max_tools": 8,
        "fault_policy": "first matching tool call fails for transient; every matching call fails for permanent; reset for every architecture and query",
        "seed_order": 42,
        "http_requests": client.requests,
        "interval": client.interval,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pydantic": version("pydantic"),
        "mcp": version("mcp"),
        "cases_sha256": hashlib.sha256(
            (root / "data/agent_cases.json").read_bytes()
        ).hexdigest(),
        "metrics": aggregate(rows),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return rows, summary
