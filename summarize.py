"""Recompute metrics using only recorded outcomes and the saved plan."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml

from data_io import LABELS, read_jsonl, write_json


def condition(mode, k):
    return f"rag-k{k}" if mode == "rag" else mode


def distribution(values):
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "min": min(values), "max": max(values)} if values else {"n": 0}


def proportion(count, total):
    return {"count": count, "n": total, "value": count / total if total else None}


def summarize_rows(rows):
    positives = [row for row in rows if row["gold"] != "NOINFO"]
    eligible = [row for row in positives if row["mode"] != "llm-only"]
    classes = {label: [row for row in rows if row["gold"] == label] for label in LABELS}
    out = {
        "accuracy": proportion(sum(row["correct"] for row in rows), len(rows)),
        "class_recall": {label: proportion(sum(row["correct"] for row in subset), len(subset))
                         for label, subset in classes.items()},
        "positive_accuracy": proportion(sum(row["correct"] for row in positives), len(positives)),
        "correct_citation": proportion(sum(bool(row["correct_citation"]) for row in eligible), len(eligible)),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "sent_docs": distribution([len(row["sent"]) for row in rows]),
        "prompt_tokens": distribution([row["prompt_tokens"] for row in rows if row["prompt_tokens"] is not None]),
        "output_tokens": distribution([row["output_tokens"] for row in rows if row["output_tokens"] is not None]),
        "search_seconds": distribution([row["search_seconds"] for row in rows if row["search_seconds"] is not None]),
        "generation_seconds": distribution([row["generation_seconds"] for row in rows
                                            if row["generation_seconds"] is not None]),
    }
    if positives and rows[0]["mode"] == "rag":
        hit = sum(row["retrieval"]["hit"] for row in positives)
        out["retrieval"] = {
            "n": len(positives), "hit": proportion(hit, len(positives)),
            "recall": mean(row["retrieval"]["recall"] for row in positives),
            "mrr": mean(row["retrieval"]["rr"] for row in positives),
            "rationale_sent": proportion(sum(row["rationale_sent"] for row in positives), len(positives)),
            "not_found": len(positives) - hit,
            "found_not_sent": sum(row["retrieval"]["hit"] and not row["rationale_sent"] for row in positives),
            "sent_wrong_label": sum(row["rationale_sent"] and not row["correct"] for row in positives),
        }
    return out


def pair(before, after, key="correct", positives_only=False):
    left = {row["claim_id"]: row for row in before if not positives_only or row["gold"] != "NOINFO"}
    right = {row["claim_id"]: row for row in after if not positives_only or row["gold"] != "NOINFO"}
    if left.keys() != right.keys() or not left:
        raise ValueError("Paired comparisons require identical, nonempty ID sets")
    fixed = sum(not left[i][key] and bool(right[i][key]) for i in left)
    broken = sum(bool(left[i][key]) and not right[i][key] for i in left)
    return {"n": len(left), "fixed": fixed, "broken": broken, "delta": (fixed - broken) / len(left)}


def load_run(directory):
    plan = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))["plan"]
    rows = read_jsonl(directory / "results.jsonl")
    indexed = {(condition(row["mode"], row["k"]), row["claim_id"]): row for row in rows}
    expected = {(name, item["claim_id"]) for name, items in plan.items() for item in items}
    if indexed.keys() != expected or len(indexed) != len(rows):
        raise ValueError("Results must have exactly the planned claim/condition pairs")
    for name, items in plan.items():
        if any(indexed[name, item["claim_id"]]["gold"] != item["gold"] for item in items):
            raise ValueError("Recorded reference labels differ from the plan")
    return {name: [indexed[name, item["claim_id"]] for item in items] for name, items in plan.items()}


def summarize(directory):
    groups = load_run(directory)
    metrics = {"conditions": {name: summarize_rows(rows) for name, rows in groups.items()}}
    if "llm-only" in groups:
        metrics["accuracy_pair_llm_only_to_rag_k3"] = pair(groups["llm-only"], groups["rag-k3"])
        metrics["accuracy_pairs_on_positives"] = {
            f"{name}_to_oracle": pair(groups[name], groups["oracle"], positives_only=True)
            for name in ("llm-only", "rag-k3")
        }
    write_json(directory / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)
