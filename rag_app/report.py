"""Таблицы и графики воспроизводятся по сохранённым данным без API/LLM/E5."""

from pathlib import Path
import json, os, statistics, tempfile
from .evaluation import aggregate, write
from .retrieval import CONFIGS

LABELS = ["Baseline", "Hybrid", "Parent–Child", "Hybrid + Parent"]


def report(root, retrieval_path, out):
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(retrieval_path).read_text())
    ap = out / "answers.json"
    answers = json.loads(ap.read_text()) if ap.exists() else None
    summary = aggregate(rows, answers)
    write(out / "summary.json", summary)
    lines = [
        "# Сравнение четырёх конфигураций RAG",
        "",
        "Метрики ranking@3 считаются по 16 answerable-запросам до общего gate. Контекст — после gate по всем 20 входам. При gate-отказе LLM не вызывается, передаваемый контекст считается нулевым; в журнале сохранено представление пустого списка.",
        "",
        "| Конфигурация | Hit@3 | Recall@3 | Precision@3 | MRR@3 | nDCG@3 | Поиск, мс | Контекст, символы | Контекст, токены E5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in zip(CONFIGS, LABELS):
        s = summary[key]
        lines.append(
            "|"
            + label
            + "|"
            + "|".join(
                f"{s[k]:.3f}"
                for k in [
                    "hit",
                    "recall",
                    "precision",
                    "mrr",
                    "ndcg",
                    "mean_search_ms",
                    "mean_context_chars",
                    "mean_context_e5_tokens",
                ]
            )
            + "|"
        )
    lines += [
        "",
        "Поиск: среднее по запросам от медианы трёх тёплых повторов, каждый с новым query embedding. Время загрузки модели/индекса и построения embeddings исключено. E5-токены — мера размера контекста; это не расход токенов генератора.",
        "",
        "| Конфигурация | Верный отказ: 4 absent | Ложный отказ: 16 known | Recall источников контекста после gate |",
        "|---|---:|---:|---:|",
    ]
    for key, label in zip(CONFIGS, LABELS):
        s = summary[key]
        lines.append(
            "|"
            + label
            + "|"
            + "|".join(
                f"{s[k]:.3f}"
                for k in [
                    "gate_refusal_accuracy_absent",
                    "false_refusal_rate_known",
                    "context_source_recall",
                ]
            )
            + "|"
        )
    if answers:
        lines += [
            "",
            "## Итоговые ответы: заранее выделенные 10 входов",
            "",
            "Скорость/стоимость повторно использованного ответа не считаются новым выполнением. Тождественные вопрос, контекст и gate могут использовать один результат, что явно отмечено в answers.json. Отказы gate не являются LLM-генерациями.",
            "",
            "| Конфигурация | Верный статус ответа/отказа | Полнота по ключевым словам (proxy) | Валидные цитаты/исход | Precision релевантных источников | Верный отказ: 2 absent | Ошибок генерации |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, label in zip(CONFIGS, LABELS):
            s = summary[key]["answers"]
            lines.append(
                "|"
                + label
                + "|"
                + "|".join(
                    f"{s[k]:.3f}"
                    for k in [
                        "status_accuracy",
                        "fact_coverage_proxy",
                        "valid_citations_rate",
                        "source_precision",
                        "refusal_accuracy_absent",
                        "generation_errors",
                    ]
                )
                + "|"
            )
        lines += [
            "",
            "Полнота по словам — диагностическая эвристика, чувствительная к синонимам и отрицаниям; она не заменяет смысловую оценку. Валидность цитаты подтверждает наличие точной подстроки, но не логическое следование text из quote. Отдельный качественный разбор приведён в README и qualitative_review.json.",
        ]
    audit_path = out / "qualitative_review.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        lines += [
            "",
            "## Смысловая проверка всех 32 answerable-ответов",
            "",
            "Не независимая и не слепая проверка по эталонным смысловым группам. Полнота и релевантность отделены от совпадения цитат с синтетическими источниками. Подробные решения — qualitative_review.json.",
            "",
            "| Конфигурация | Соответствие цитат источникам | Полнота групп | Релевантность предложений | Полных ответов |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in zip(CONFIGS, LABELS):
            s = audit["summary"][key]
            lines.append(
                "|"
                + label
                + "|"
                + "|".join(
                    f"{s[k]:.3f}"
                    for k in [
                        "faithfulness",
                        "mean_required_fact_coverage",
                        "mean_claim_relevance",
                        "complete_answer_rate",
                    ]
                )
                + "|"
            )
    lines += [
        "",
        "## Каждый тестовый запрос",
        "",
        "| № | Тип | Эталонные разделы | Baseline: ранги / gate | Hybrid: ранги / gate |",
        "|---|---|---|---|---|",
    ]
    ids = sorted({r["id"] for r in rows})
    for id in ids:
        b = next(r for r in rows if r["id"] == id and r["config"] == "baseline")
        h = next(r for r in rows if r["id"] == id and r["config"] == "hybrid")

        def show(r):
            return ", ".join(r["result"]["ranked_sections"]) + (
                " / отказ" if r["result"]["rejected"] else " / ответ"
            )

        lines.append(
            f'|{id}|{b["type"]}|{", ".join(b["relevant_sections"]) or "нет"}|{show(b)}|{show(h)}|'
        )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hw5-matplotlib")
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "hw5-font-cache")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    x = np.arange(4)
    colors = ["#64748b", "#0f766e", "#0369a1", "#c27c22"]
    ax = axes[0, 0]
    ax.bar(
        x - 0.16,
        [summary[k]["recall"] for k in CONFIGS],
        0.32,
        label="Recall@3",
        color="#0f766e",
    )
    ax.bar(
        x + 0.16,
        [summary[k]["mrr"] for k in CONFIGS],
        0.32,
        label="MRR@3",
        color="#64748b",
    )
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.set_title("Ranking до отказа: 16 запросов с ответом")
    for ax, key, title in [
        (axes[0, 1], "mean_search_ms", "Поиск с query embedding, мс"),
        (axes[1, 0], "mean_context_e5_tokens", "Контекст после gate, токены E5"),
    ]:
        values = [summary[k][key] for k in CONFIGS]
        ax.bar(x, values, color=colors)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax = axes[1, 1]
    if answers:
        ax.bar(
            x - 0.16,
            [summary[k]["answers"]["status_accuracy"] for k in CONFIGS],
            0.32,
            label="Статус: ответ/отказ",
            color="#0369a1",
        )
        ax.bar(
            x + 0.16,
            [summary[k]["answers"]["fact_coverage_proxy"] for k in CONFIGS],
            0.32,
            label="Полнота: keyword proxy",
            color="#c27c22",
        )
        ax.set_title("Итоговые ответы: 10 входов")
        ax.legend(fontsize=9)
        ax.set_ylim(0, 1.1)
    else:
        ax.bar(x, [summary[k]["context_source_recall"] for k in CONFIGS], color=colors)
        ax.set_title("Recall источников после gate")
        ax.set_ylim(0, 1.1)
    for ax in axes.flat:
        ax.set_xticks(x, LABELS, rotation=12)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Advanced RAG: одинаковая база, E5 и top-3; два независимых метода", fontsize=15
    )
    path = root / "figures"
    path.mkdir(exist_ok=True)
    fig.savefig(path / "rag_comparison.png", dpi=150)
    plt.close(fig)
    print(
        "Сохранены REPORT.md, summary.json и figures/rag_comparison.png без вызовов моделей."
    )
