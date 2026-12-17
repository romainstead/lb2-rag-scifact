"""Reproducible SciFact experiment runner with incremental result files."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml
from mlflow import MlflowClient

from checks import check_same_text, fixtures
from data_io import load_corpus, read_json, read_jsonl, sha256, validate_data, write_json
from evaluation import load_annotations, oracle_rationale, score
from index import DenseIndex, load_encoder
from pipeline import LlamaClient, Prompt, call
from summarize import condition, summarize


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def git_revision():
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if status:
        raise ValueError(f"Final runs require a clean Git worktree:\n{status}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def software_versions():
    names = ("torch", "sentence-transformers", "transformers", "huggingface-hub", "tokenizers",
             "safetensors", "scikit-learn", "scipy", "numpy", "mlflow", "requests", "PyYAML", "matplotlib")
    return {name: importlib.metadata.version(name) for name in names}


def device_info():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True, check=False,
    ).stdout.strip() if shutil.which("nvidia-smi") else ""
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {"os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "encoder": "cpu", "gpu": gpu}


def append_row(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def evaluate_call(identifier, gold, mode, k, ranked, search_time, corpus, client, budget, warmup=False):
    row = {
        "claim_id": identifier, "claim": gold["claim"], "mode": mode, "k": k, "warmup": warmup,
        "ranked_top5": ranked, "found": ranked[:k] if k is not None else [], "sent": [],
        "messages": None, "prompt": None, "prompt_tokens": None, "server_prompt_tokens": None,
        "output_tokens": None, "raw": None, "parsed": None, "error": None, "finish_reason": None,
        "search_seconds": search_time, "context_seconds": None, "generation_seconds": None,
    }
    oracle = oracle_rationale(gold) if mode == "oracle" else None
    started = time.perf_counter()
    try:
        row["sent"], row["messages"], row["prompt"], row["prompt_tokens"] = Prompt(
            gold["claim"], mode, corpus,
        ).assemble(client, budget, row["found"], oracle)
    except (requests.RequestException, ValueError, KeyError) as error:
        row.update(status="context_error", error=str(error))
    finally:
        row["context_seconds"] = time.perf_counter() - started
    if row["messages"] is not None:
        call(client, row, row["messages"])
    row.update(score(gold, row))
    return row


def search(index, claim):
    started = time.perf_counter()
    ranked = index.search(claim)
    return ranked, time.perf_counter() - started


def preflight(root, corpus, index, client, directory, config):
    test_count = fixtures()
    train = load_annotations(root / "claims_train.jsonl", corpus)
    identifier = min(i for i, gold in train.items() if gold["label"] in ("SUPPORT", "CONTRADICT"))
    gold = train[identifier]
    similarities = check_same_text(index.model, gold["claim"], config["encoder"])
    ranked, latency = search(index, gold["claim"])
    for mode, k in (("llm-only", None), ("rag", 3), ("oracle", None)):
        row = evaluate_call(identifier, gold, mode, k, ranked if k else [], latency if k else None,
                            corpus, client, config["input_budget"], warmup=True)
        append_row(directory / "warmup.jsonl", row)
        if row["status"] in ("context_error", "call_error", "protocol_error"):
            raise RuntimeError(f"Warm-up failed for {mode}: {row['error']}")
    write_json(directory / "checks.json", {
        "fixture_tests_passed": test_count, "warmup_claim_id": identifier, **similarities,
    })


def track(directory, config, metadata, metrics):
    tracking = Path(config["tracking_dir"]).resolve()
    tracking.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{(tracking / 'mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name("lr2")
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        "lr2", artifact_location=(tracking / "artifacts").as_uri(),
    )
    run = client.create_run(experiment_id, tags={
        "lab": "lr2", "series": config["active_series"], "commit": metadata["commit"],
        "model": config["llm"]["model"], "lr2_run_id": metadata["run_id"],
    }, run_name=config["active_series"])
    tracking_id = run.info.run_id
    metadata["mlflow_run_id"] = tracking_id
    write_json(directory / "metadata.json", metadata)
    try:
        for key in ("seed", "input_budget", "encoder", "llm", "series"):
            value = config[key] if key in ("seed", "input_budget") else json.dumps(config[key])
            client.log_param(tracking_id, key, value)
        for name, result in metrics["conditions"].items():
            for key in ("accuracy", "correct_citation", "positive_accuracy"):
                if result[key]["value"] is not None:
                    client.log_metric(tracking_id, f"{name}.{key}", result[key]["value"])
            for label, item in result["class_recall"].items():
                if item["value"] is not None:
                    client.log_metric(tracking_id, f"{name}.recall.{label}", item["value"])
            if "retrieval" in result:
                retrieval = result["retrieval"]
                for key in ("hit", "recall", "mrr", "rationale_sent"):
                    value = retrieval[key]
                    client.log_metric(tracking_id, f"{name}.retrieval.{key}",
                                      value["value"] if isinstance(value, dict) else value)
        client.log_artifacts(tracking_id, str(directory))
        client.set_terminated(tracking_id, "FINISHED")
    except BaseException:
        client.set_terminated(tracking_id, "FAILED")
        raise


def main(args):
    revision = git_revision()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(config["data_dir"])
    index_root = Path(config["index_dir"])
    manifest = validate_data(root)
    corpus = load_corpus(root)
    annotations = load_annotations(root / "claims_dev.jsonl", corpus)
    dev = sorted(manifest["split"]["dev"])
    if len(dev) != 90 or len(set(dev)) != 90 or set(dev) & set(manifest["split"]["holdout"]):
        raise ValueError("Invalid experiment ID split")
    config.update(active_series=args.series, tracking_dir=str(args.tracking_dir),
                  encoder_dir=str(args.encoder_dir) if args.encoder_dir else None)
    config["plan"] = {
        condition(mode, k): [{"claim_id": i, "gold": annotations[i]["label"]} for i in dev
                             if mode != "oracle" or annotations[i]["rationales"]]
        for mode, k in ((item["mode"], item["k"]) for item in config["series"][args.series])
    }
    input_files = [root / name for name in manifest["files"]] + [
        root / "manifest.json", index_root / "embeddings.npy", index_root / "doc_ids.json",
        index_root / "passport.json", args.config, Path("forecast.md"), Path("requirements.txt"),
        *sorted(Path("prompts").glob("*")),
    ]
    hashes = {str(path): sha256(path) for path in input_files}
    versions = software_versions()
    device = device_info()
    directory = args.resume or Path("runs") / uuid.uuid4().hex
    results = directory / "results.jsonl"
    if args.resume:
        metadata = read_json(directory / "metadata.json")
        if (metadata["status"] == "completed" or metadata["commit"] != revision
                or metadata["input_sha256"] != hashes or metadata["libraries"] != versions
                or metadata["device"] != device or metadata["python"] != platform.python_version()
                or yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8")) != config):
            raise ValueError("Resume requires an incomplete run with unchanged code, inputs and environment")
        metadata.update(status="running", finished_utc=None, error=None, resumed_utc=timestamp())
    else:
        directory.mkdir(parents=True)
        (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        shutil.copyfile("forecast.md", directory / "forecast.md")
        shutil.copyfile(root / "manifest.json", directory / "data_manifest.json")
        shutil.copyfile(index_root / "passport.json", directory / "index_passport.json")
        metadata = {
            "run_id": directory.name, "lab": "lr2", "series": args.series, "status": "running",
            "started_utc": timestamp(), "finished_utc": None, "commit": revision, "seed": config["seed"],
            "python": platform.python_version(), "libraries": versions, "device": device,
            "input_sha256": hashes, "model": config["llm"], "error": None,
        }
    write_json(directory / "metadata.json", metadata)
    print(f"{args.series} run: {directory}", flush=True)
    try:
        client = LlamaClient(config["llm"], config["seed"])
        encoder = load_encoder(config["encoder"], args.encoder_dir)
        index = DenseIndex(index_root, config["encoder"], manifest["files"]["corpus.jsonl"]["sha256"], encoder)
        if set(index.ids) != {str(i) for i in corpus}:
            raise ValueError("The index does not represent every corpus document")
        if config["input_budget"] + config["llm"]["max_tokens"] > config["llm"]["server_context"]:
            raise ValueError("The input and output limits exceed the server context")
        preflight(root, corpus, index, client, directory, config)
        existing = read_jsonl(results) if results.exists() else []
        done = {(condition(row["mode"], row["k"]), row["claim_id"]) for row in existing}
        cached = {row["claim_id"]: (row["ranked_top5"], row["search_seconds"])
                  for row in existing if row["mode"] == "rag"}
        total = sum(len(plan) for plan in config["plan"].values())
        for variant in config["series"][args.series]:
            mode, k = variant["mode"], variant["k"]
            name = condition(mode, k)
            for item in config["plan"][name]:
                identifier = item["claim_id"]
                if (name, identifier) in done:
                    continue
                gold = annotations[identifier]
                ranked, latency = [], None
                if mode == "rag":
                    if identifier not in cached:
                        cached[identifier] = search(index, gold["claim"])
                    ranked, latency = cached[identifier]
                row = evaluate_call(identifier, gold, mode, k, ranked, latency, corpus, client,
                                    config["input_budget"])
                append_row(results, row)
                done.add((name, identifier))
                if len(done) % 10 == 0:
                    print(f"{len(done)}/{total} {name}", flush=True)
        metrics = summarize(directory)
        metadata.update(status="completed", finished_utc=timestamp())
        track(directory, config, metadata, metrics)
    except BaseException as error:
        metadata.update(status="failed", finished_utc=timestamp(), error=f"{type(error).__name__}: {error}")
        write_json(directory / "metadata.json", metadata)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", choices=("exp1", "exp2"), required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--encoder-dir", type=Path)
    parser.add_argument("--tracking-dir", type=Path, default=Path(".local/mlflow"))
    parser.add_argument("--resume", type=Path)
    main(parser.parse_args())
