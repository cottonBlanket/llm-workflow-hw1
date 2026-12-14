"""Таблицы и графики по сохранённым реальным траекториям; без новых LLM-запросов."""

import json, os, statistics, tempfile
from pathlib import Path


def build_report(root, out):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hw4_mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    from .experiment import aggregate, sent_llm_events

    rows = json.loads((out / "runs.json").read_text())
    metadata = json.loads((out / "summary.json").read_text())
    assert aggregate(rows) == metadata["metrics"]
    metrics = metadata["metrics"]
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    order = ["workflow", "agent"]
    labels = ["Workflow", "Агент"]
    colors = ["#64748b", "#0f766e"]
    plots = [
        ("Task Success Rate", "task_success_rate", 100, "%"),
        ("Answer Correctness", "answer_correctness", 100, "%"),
        ("LLM Calls", "mean_llm_calls", 1, "вызовы"),
        ("Token Usage", "mean_token_usage", 1, "токены"),
        ("Latency", "mean_latency", 1, "секунды"),
        ("Fault Tolerance", "fault_tolerance", 100, "%"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, (title, key, mult, unit) in zip(axes.flat, plots):
        vals = [metrics[a][key] for a in order]
        if any(v is None for v in vals):
            ax.text(
                0.5,
                0.5,
                "н/д: неполный usage",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            vals = [v * mult for v in vals]
            bars = ax.bar(labels, vals, color=colors, width=0.55)
            top = max(vals) * 1.25 if max(vals) > 0 else 1
            ax.set_ylim(0, 110 if unit == "%" else top)
            if unit == "%":
                ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=4)
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
        ax.set_title(title)
    fig.suptitle("Агент и фиксированный workflow — 12 сценариев", fontsize=15)
    fig.text(
        0.5,
        0.015,
        "TSR учитывает корректный отказ/остановку, а не только фактические ответы.\nWorkflow №12 остановлен общим API-бюджетом: разницу TSR нельзя приписывать архитектуре.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(figures / "comparison.png", dpi=180)
    plt.close(fig)
    ids = list(dict.fromkeys(r["id"] for r in rows))
    x = np.arange(len(ids))
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (title, extract, unit) in zip(
        axes.flat,
        [
            ("LLM-вызовы по сценариям", lambda r: len(sent_llm_events(r)), "вызовы"),
            ("Вызовы инструментов", lambda r: r["state"]["tool_calls"], "вызовы"),
            ("Время выполнения", lambda r: r["seconds"], "секунды"),
            ("Токены всех попыток", lambda r: r["total_tokens"], "токены"),
        ],
    ):
        for a, label, color in zip(order, labels, colors):
            group = {r["id"]: r for r in rows if r["architecture"] == a}
            vals = [extract(group[id]) for id in ids]
            ax.plot(
                x,
                [np.nan if v is None else v for v in vals],
                marker="o",
                label=label,
                color=color,
            )
        if unit == "вызовы":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xticks(x, ids)
        ax.set_title(title)
        ax.set_xlabel("Сценарий")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.15)
    axes[0, 0].legend()
    fig.suptitle("Стоимость и действия: простые задачи, сбои и лимиты", fontsize=14)
    fig.text(
        0.5,
        0.01,
        "Разрыв линии токенов означает отсутствующий usage. Сценарии: 09 — временный сбой, 10 — постоянный, 11 — лимит шага.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(figures / "by_scenario.png", dpi=180)
    plt.close(fig)
    fmt = lambda v: "н/д" if v is None else f"{v:.3f}"
    lines = [
        "# Результаты эксперимента ДЗ4",
        "",
        f'Источник: {metadata["source"]}. Модель: `{metadata["model"]}`. '
        f'Всего HTTP-запросов: {metadata["http_requests"]}. Порядок перемешан с seed=42.',
        "",
        "| Метрика | Workflow | Агент |",
        "|---|---:|---:|",
    ]
    for title, key in [
        ("Task Success Rate", "task_success_rate"),
        ("Answer Correctness", "answer_correctness"),
        ("Доля полученных правильных фактических ответов", "resolved_with_answer_rate"),
        ("Завершение цикла completed", "loop_completion_rate"),
        ("LLM Calls", "mean_llm_calls"),
        ("Tool Calls", "mean_tool_calls"),
        ("Token Usage", "mean_token_usage"),
        ("Покрытие токенов", "token_coverage"),
        ("Latency, с", "mean_latency"),
        ("Fault Tolerance", "fault_tolerance"),
        ("Повторы уже успешных вызовов", "mean_duplicate_successful_calls"),
    ]:
        lines.append(
            "|" + title + "|" + "|".join(fmt(metrics[a][key]) for a in order) + "|"
        )
    lines += [
        "",
        "## По отдельным сценариям",
        "",
        "| ID | Тип | Workflow: исход / успех | Агент: исход / успех |",
        "|---|---|---|---|",
    ]
    for id in ids:
        pair = {r["architecture"]: r for r in rows if r["id"] == id}
        cell = (
            lambda a: pair[a]["evaluation"]["actual_disposition"]
            + " / "
            + str(pair[a]["evaluation"]["task_success"])
        )
        lines.append(
            "|"
            + id
            + "|"
            + pair["agent"]["kind"]
            + "|"
            + cell("workflow")
            + "|"
            + cell("agent")
            + "|"
        )
    lines += ["", "## Фактические ответы и отказы", ""]
    for row in rows:
        outc = row["outcome"]
        text = (
            outc["answer"]["reply"]
            if outc and outc["answer"]
            else outc["explanation"] if outc else row["termination"]
        )
        lines += [f'### {row["id"]} — {row["architecture"]}', row["query"], text, ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("Таблицы и графики сохранены без вызовов LLM.")
