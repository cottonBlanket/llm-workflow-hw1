"""Разметка отделена от retrieval; метрики считаются после поиска."""

from pathlib import Path
import collections, hashlib, json, math, random, statistics, time, platform
from .retrieval import CONFIGS
from .answers import answer


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def search_metrics(ranked, relevant, k=3):
    if not relevant:
        return {
            "hit": None,
            "recall": None,
            "precision": None,
            "mrr": None,
            "ndcg": None,
        }
    flags = [int(x in relevant) for x in ranked[:k]]
    hits = sum(flags)
    dcg = sum(x / math.log2(i + 2) for i, x in enumerate(flags))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "hit": int(hits > 0),
        "recall": hits / len(relevant),
        "precision": hits / k,
        "mrr": next((1 / (i + 1) for i, x in enumerate(flags) if x), 0),
        "ndcg": dcg / ideal,
    }


def retrieval_experiment(retriever, cases, out, repeats=3):
    out = Path(out)
    if (out / "retrieval.json").exists():
        raise FileExistsError("Use a new --out to preserve primary results")
    # Warming is explicit, timings exclude loading model/index and include fresh query encode.
    retriever.search("Прогрев локального поиска", "baseline")
    tasks = [(c, config) for c in cases for config in CONFIGS]
    random.Random(42).shuffle(tasks)
    rows = []
    for case, config in tasks:
        trials = [retriever.search(case["query"], config) for _ in range(repeats)]
        r = trials[0]
        metrics = search_metrics(r["ranked_sections"], case["relevant_sections"])
        relevant = set(case["relevant_sections"])
        found = {x["section_id"] for x in r["contexts"]}
        rows.append(
            {
                "id": case["id"],
                "type": case["type"],
                "query": case["query"],
                "config": config,
                "relevant_sections": case["relevant_sections"],
                "metrics": metrics,
                "context_source_recall": (
                    len(found & relevant) / len(relevant) if relevant else None
                ),
                "gate_correct": r["rejected"] == (not relevant),
                "result": r,
                "timings_seconds": [x["retrieval_seconds"] for x in trials],
                "median_seconds": statistics.median(
                    x["retrieval_seconds"] for x in trials
                ),
            }
        )
        write(out / "retrieval.json", rows)
    return rows


def answer_scores(case, generation, retrieval):
    a = generation.get("answer")
    known = bool(case["relevant_sections"])
    if not a:
        return {
            "status_correct": False,
            "fact_coverage": 0 if known else None,
            "citation_valid": False,
            "source_precision": 0 if known else None,
        }
    text = " ".join(x["text"] for x in a["claims"]).lower()
    coverage = (
        sum(all(w.lower() in text for w in group) for group in case["expected_facts"])
        / len(case["expected_facts"])
        if known
        else None
    )
    cited = {
        x["section_id"]
        for x in retrieval["contexts"]
        if any(c["source_id"] == x["id"] for c in a["claims"])
    }
    return {
        "status_correct": (a["status"] == "answered") == known,
        "fact_coverage": coverage,
        "citation_valid": True,
        "source_precision": (
            len(cited & set(case["relevant_sections"])) / len(cited)
            if cited
            else (0 if known else None)
        ),
    }


def answers_experiment(client, cases, retrieval_rows, out, answer_mode="extractive"):
    from .evidence import answer_extractive

    generate = answer_extractive if answer_mode == "extractive" else answer
    out = Path(out)
    if (out / "answers.json").exists():
        raise FileExistsError("Use a new --out")
    by = {(r["id"], r["config"]): r for r in retrieval_rows}
    tasks = [(c, config) for c in cases if c["llm_subset"] for config in CONFIGS]
    random.Random(43).shuffle(tasks)
    rows = []
    cache = {}
    circuit_open = False
    for case, config in tasks:
        retrieval = by[case["id"], config]["result"]
        cache_key = hashlib.sha256(
            json.dumps(
                [case["query"], retrieval["contexts"], retrieval["rejected"]],
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        reused = cache_key in cache
        if reused:
            generation = cache[cache_key]["generation"]
            reused_from = cache[cache_key]["run_id"]
        else:
            generation = (
                {
                    "status": "error",
                    "answer": None,
                    "attempts": [],
                    "origin": "not_executed_after_rate_limit",
                    "llm_seconds": 0,
                }
                if circuit_open
                else generate(client, retrieval)
            )
            cache[cache_key] = {
                "generation": generation,
                "run_id": case["id"] + "/" + config,
            }
            reused_from = None
            if any(x.get("error") == "http_429" for x in generation["attempts"]):
                circuit_open = True
        rows.append(
            {
                "id": case["id"],
                "type": case["type"],
                "config": config,
                "query": case["query"],
                "generation": generation,
                "reused_identical_input": reused,
                "reused_from": reused_from,
                "scores": answer_scores(case, generation, retrieval),
            }
        )
        write(out / "answers.json", rows)
        print(
            case["id"],
            config,
            generation["status"],
            (
                generation.get("answer", {}).get("status")
                if generation.get("answer")
                else "error"
            ),
            "reused" if reused else "new",
            flush=True,
        )
    write(
        out / "api_summary.json",
        {
            "http_requests": (
                0
                if getattr(client, "transport", None) == "local_MLX"
                else client.requests
            ),
            "local_generations": (
                client.requests
                if getattr(client, "transport", None) == "local_MLX"
                else 0
            ),
            "transport": getattr(client, "transport", "OpenRouter"),
            "answer_mode": answer_mode,
            "model": client.model,
            "temperature": 0,
            "max_tokens": client.max_tokens,
            "seed_retrieval_order": 42,
            "seed_generation_order": 43,
            "deduplication": "Exact question + exact serialized contexts + gate flag, same model and prompt; reused outputs are marked. No new latency/cost assigned to reused rows.",
            "test_subset_ids": [c["id"] for c in cases if c["llm_subset"]],
            "python": platform.python_version(),
        },
    )
    return rows


def aggregate(retrieval_rows, answer_rows=None):
    summary = {}
    for config in CONFIGS:
        rows = [r for r in retrieval_rows if r["config"] == config]
        known = [r for r in rows if r["relevant_sections"]]
        absent = [r for r in rows if not r["relevant_sections"]]
        s = {
            name: statistics.mean(r["metrics"][name] for r in known)
            for name in ["hit", "recall", "precision", "mrr", "ndcg"]
        }
        s.update(
            {
                "n": len(rows),
                "known_n": len(known),
                "absent_n": len(absent),
                "mean_search_ms": 1000
                * statistics.mean(r["median_seconds"] for r in rows),
                "mean_context_chars": statistics.mean(
                    (
                        0
                        if r["result"]["rejected"]
                        else r["result"].get(
                            "answer_payload_chars", r["result"]["context_chars"]
                        )
                    )
                    for r in rows
                ),
                "mean_context_e5_tokens": statistics.mean(
                    (
                        0
                        if r["result"]["rejected"]
                        else r["result"].get(
                            "answer_payload_e5_tokens", r["result"]["context_e5_tokens"]
                        )
                    )
                    for r in rows
                ),
                "gate_refusal_accuracy_absent": statistics.mean(
                    r["result"]["rejected"] for r in absent
                ),
                "false_refusal_rate_known": statistics.mean(
                    r["result"]["rejected"] for r in known
                ),
                "context_source_recall": statistics.mean(
                    r["context_source_recall"] for r in known
                ),
            }
        )
        if answer_rows:
            a = [r for r in answer_rows if r["config"] == config]
            ak = [r for r in a if r["type"] != "absent"]
            an = [r for r in a if r["type"] == "absent"]
            s["answers"] = {
                "n": len(a),
                "status_accuracy": statistics.mean(
                    r["scores"]["status_correct"] for r in a
                ),
                "fact_coverage_proxy": statistics.mean(
                    r["scores"]["fact_coverage"] for r in ak
                ),
                "valid_citations_rate": statistics.mean(
                    r["scores"]["citation_valid"] for r in a
                ),
                "source_precision": statistics.mean(
                    r["scores"]["source_precision"] for r in ak
                ),
                "refusal_accuracy_absent": statistics.mean(
                    r["scores"]["status_correct"] for r in an
                ),
                "generation_errors": sum(
                    r["generation"]["status"] == "error" for r in a
                ),
            }
        summary[config] = s
    return summary
