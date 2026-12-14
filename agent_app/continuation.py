"""Явное продолжение последнего этапа workflow после локального API-бюджета.
Исходный опыт не переписывается; результаты инструментов сверяются с той же БД.
"""

import json
from .core import State, RunClient, Outcome, TaskPlan
from review_app.generation import StructuredGenerator
from tools_app.domain import Store


def continue_final(client, source, destination, db, case_id="12"):
    if destination.exists():
        raise FileExistsError("Choose a new --out")
    rows = json.loads(source.read_text())
    candidates = [
        r for r in rows if r["id"] == case_id and r["architecture"] == "workflow"
    ]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one workflow row")
    row = candidates[0]
    if row["fault"] is not None or not any(
        e.get("error") == "request_budget_exhausted" for e in row["trajectory"]
    ):
        raise ValueError(
            "Only a no-fault workflow stopped by local API budget can be continued"
        )
    plan = next(
        (
            e["result"]["output"]
            for e in row["trajectory"]
            if e["type"] == "validated_plan"
        ),
        None,
    )
    TaskPlan.model_validate(plan, context={"query": row["query"]})
    state = State(row["query"], max_steps=row["max_steps"])
    state.steps = sum(
        e["type"] == "llm" and e.get("error") != "request_budget_exhausted"
        for e in row["trajectory"]
    )
    observations = [e for e in row["trajectory"] if e["type"] == "tool"]
    store = Store(db)
    for event in observations:
        if (
            not event["result"]["ok"]
            or store.dispatch(event["name"], event["arguments"]) != event["result"]
        ):
            raise ValueError(
                "Saved observation differs from the current immutable fixture"
            )
        state.tool_calls += 1
        state.observe(
            event["name"], event["arguments"], event["result"], event["seconds"]
        )
    run_client = RunClient(client, state)
    result = StructuredGenerator(run_client, max_retries=1).generate(
        {"query": row["query"], "validated_plan": plan, "observations": observations},
        Outcome,
        "prompt_only",
        task="Составь answered-ответ только по фактам наблюдений. Не обещай выполненные операции. Отказ допустим только при наблюдаемой ошибке.",
        context=state.context(),
    )
    value = {
        "source": "live_continuation_after_local_global_budget_stop",
        "original_case_id": case_id,
        "original_runs": "results/live/runs.json",
        "architecture": "workflow",
        "http_requests": client.requests,
        "saved_verified_plan_reused": True,
        "saved_successful_tool_results_reused": True,
        "final_stage": result.as_dict(),
        "new_events": [e for e in state.events if e["type"] == "llm"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    return value
