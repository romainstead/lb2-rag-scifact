"""Reassemble saved RAG prompts at a smaller input budget, with zero chat completions."""

import argparse
from pathlib import Path

import yaml

from data_io import load_corpus, validate_data, write_json
from evaluation import has_rationale, load_annotations
from pipeline import LlamaClient, Prompt
from summarize import load_run, proportion


def compare(directory, budget):
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    if not 0 < budget <= config["input_budget"]:
        raise ValueError("The new budget must be positive and no larger than the original")
    root = Path(config["data_dir"])
    validate_data(root)
    corpus = load_corpus(root)
    gold = load_annotations(root / "claims_dev.jsonl", corpus)
    client = LlamaClient(config["llm"], config["seed"])
    rows = []
    for row in load_run(directory)["rag-k3"]:
        identifier = row["claim_id"]
        sent, _, _, tokens = Prompt(row["claim"], "rag", corpus).assemble(client, budget, row["found"])
        original = {doc["doc_id"]: set(doc["sentences"]) for doc in row["sent"]}
        if any(not set(item["sentences"]).issubset(original.get(item["doc_id"], set())) for item in sent):
            raise ValueError(f"Reduced budget did not preserve the original prefix: {identifier}")
        annotated = row["gold"] != "NOINFO"
        rows.append({"claim_id": identifier, "gold": row["gold"], "sent": sent, "prompt_tokens": tokens,
                     "rationale_before": row["rationale_sent"] if annotated else None,
                     "rationale_after": has_rationale(gold[identifier], sent) if annotated else None})
    positives = [row for row in rows if row["gold"] != "NOINFO"]
    return {
        "k": 3, "input_budget_before": config["input_budget"], "input_budget_after": budget,
        "generation_calls": 0, "rows": rows,
        "coverage_before": proportion(sum(row["rationale_before"] for row in positives), len(positives)),
        "coverage_after": proportion(sum(row["rationale_after"] for row in positives), len(positives)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--budget", type=int, default=1024)
    args = parser.parse_args()
    result = compare(args.run, args.budget)
    write_json(args.run / f"budget-{args.budget}.json", result)
    print(result["coverage_before"], "->", result["coverage_after"])
