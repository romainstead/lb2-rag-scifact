"""Produce the report tables and figure directly from the two result files."""

import argparse
import re
import sys
from pathlib import Path

from summarize import load_run, pair, summarize_rows


def pct(value):
    return f"{100 * value:.1f}".replace(".", ",") + "%"


def count(item):
    return f"{item['count']}/{item['n']} ({pct(item['value'])})" if item["n"] else "—"


def delta(item):
    return f"{100 * item['delta']:+.1f}".replace(".", ",")


def md_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def comparisons(before_after, groups, metric, positives=False):
    rows = []
    for before, after in before_after:
        item = pair(groups[before], groups[after], metric, positives_only=positives)
        rows.append([f"{before} → {after}", str(item["n"]), str(item["fixed"]),
                     str(item["broken"]), delta(item)])
    return rows


def tables(exp1, exp2):
    groups = {**load_run(exp1), **load_run(exp2)}
    for k in (1, 5):
        baseline = {r["claim_id"]: r["ranked_top5"] for r in groups["rag-k3"]}
        for row in groups[f"rag-k{k}"]:
            prior = baseline[row["claim_id"]]
            if ([r["doc_id"] for r in prior] != [r["doc_id"] for r in row["ranked_top5"]]
                    or any(abs(x["score"] - y["score"]) > 1e-6 for x, y in zip(prior, row["ranked_top5"]))):
                raise ValueError("Top five documents differ across RAG conditions")
    metrics = {name: summarize_rows(rows) for name, rows in groups.items()}
    classification = []
    for name in ("llm-only", "rag-k3"):
        item = metrics[name]
        classification.append([name, count(item["accuracy"]),
                               *(count(value) for value in item["class_recall"].values()),
                               count(item["correct_citation"])])
    oracle = [[name, count(metrics[name]["positive_accuracy"])]
              for name in ("llm-only", "rag-k3", "oracle")]
    pair_headers = ["Переход", "N", "Исправлено", "Испорчено", "Δ, п.п."]
    matches = [
        f"Серия `exp1`, run `{exp1.name}`. Ссылки оценены на 60 SUPPORT и CONTRADICT.",
        md_table(["Режим", "Accuracy", "Recall SUPPORT", "Recall CONTRADICT", "Recall NOINFO",
                  "Верная ссылка"], classification),
        md_table(pair_headers, comparisons([("llm-only", "rag-k3")], groups, "correct")),
        "**Сравнение с oracle на общих 60 утверждениях с обоснованием**",
        md_table(["Режим", "Accuracy"], oracle),
        md_table(pair_headers, comparisons([("llm-only", "oracle"), ("rag-k3", "oracle")],
                                           groups, "correct", positives=True)),
    ]
    retrieval = []
    for k in (1, 3, 5):
        item = metrics[f"rag-k{k}"]
        search = item["retrieval"]
        retrieval.append([str(k), count(search["hit"]), pct(search["recall"]), pct(search["mrr"]),
                          count(search["rationale_sent"]),
                          f"{item['sent_docs']['mean']:.2f} / {item['prompt_tokens']['mean']:.0f}".replace(".", ","),
                          count(item["accuracy"]), count(item["correct_citation"])])
    transitions = [("rag-k1", "rag-k3"), ("rag-k3", "rag-k5")]
    for values, name in ((comparisons(transitions, groups, "correct"), "Метка"),
                         (comparisons(transitions, groups, "correct_citation", positives=True), "Ссылка")):
        for row in values:
            row.insert(0, name)
        if name == "Метка":
            changes = values
        else:
            changes.extend(values)
    depths = [
        f"Серия `exp2`, run `{exp2.name}` (k = 1 и 5), и `exp1` (k = 3). Поиск и ссылки "
        "оценены на 60 утверждениях с обоснованием. Средние значения по контексту и Accuracy рассчитаны на 90.",
        md_table(["k", "Hit", "Recall", "MRR", "Обоснование передано", "Документы / токены",
                  "Accuracy", "Верная ссылка"], retrieval),
        md_table(["Критерий", *pair_headers], changes),
    ]
    return metrics, {"exp1": "\n\n".join(matches), "exp2": "\n\n".join(depths)}


def figure(metrics, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axis = plt.subplots(figsize=(7.1, 3.25), layout="constrained")
    ks = [1, 3, 5]
    items = [metrics[f"rag-k{k}"] for k in ks]
    if all(i["retrieval"]["hit"]["value"] == i["retrieval"]["rationale_sent"]["value"] for i in items):
        axis.plot(ks, [i["retrieval"]["hit"]["value"] for i in items], marker="o", linewidth=2,
                  label="Документ найден, обоснование передано", color="#127368")
    else:
        axis.plot(ks, [i["retrieval"]["hit"]["value"] for i in items], marker="o", linewidth=2,
                  label="Релевантный документ найден", color="#235b91")
        axis.plot(ks, [i["retrieval"]["rationale_sent"]["value"] for i in items], marker="s",
                  linewidth=2, label="Обоснование передано целиком", color="#127368")
    axis.plot(ks, [i["correct_citation"]["value"] for i in items], marker="o", linewidth=2,
              label="Ответ содержит верную ссылку", color="#984c22")
    axis.set(xlabel="Глубина поиска k", ylabel="Доля из 60 утверждений", xticks=ks, ylim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower center", fontsize=8, frameon=False, ncol=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("exp1", type=Path)
    parser.add_argument("exp2", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    metrics, sections = tables(args.exp1, args.exp2)
    if args.report:
        content = args.report.read_text(encoding="utf-8")
        for name, section in sections.items():
            start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
            content, replaced = re.subn(re.escape(start) + r".*?" + re.escape(end),
                                        lambda _: f"{start}\n\n{section}\n\n{end}", content, flags=re.S)
            if replaced != 1:
                raise ValueError(f"Expected exactly one block for {name} in the report")
        args.report.write_text(content, encoding="utf-8")
    else:
        print("\n\n".join(sections.values()))
    if args.figure:
        figure(metrics, args.figure)
