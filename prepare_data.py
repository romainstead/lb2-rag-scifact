import argparse
import hashlib
from collections import Counter
from pathlib import Path

from data_io import (
    ARCHIVE_SHA256, FILES, LABELS, SOURCE, load_corpus, read_json, read_jsonl, sha256, unpack_release, write_json,
)
from evaluation import load_annotations


def prepare(root, archive):
    unpack_release(root, archive)
    corpus = load_corpus(root)
    train = load_annotations(root / "claims_train.jsonl", corpus)
    claims = load_annotations(root / "claims_dev.jsonl", corpus)
    if len(corpus) != 5183 or len(claims) != 300 or set(train) & set(claims):
        raise ValueError("Unexpected SciFact release record counts or overlapping claim IDs")
    dev, holdout = [], []
    for label in LABELS:
        ids = sorted(
            (i for i, annotation in claims.items() if annotation["label"] == label),
            key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest(),
        )
        dev.extend(ids[:30])
        holdout.extend(ids[30:])
    distributions = {name: dict(Counter(claims[i]["label"] for i in ids))
                     for name, ids in (("dev", dev), ("holdout", holdout))}
    if distributions != {
        "dev": dict.fromkeys(LABELS, 30),
        "holdout": {"SUPPORT": 94, "CONTRADICT": 34, "NOINFO": 82},
    }:
        raise ValueError(f"Unexpected split distributions: {distributions}")
    manifest_path = root / "manifest.json"
    previous = read_json(manifest_path).get("previous_datasets", {}) if manifest_path.exists() else {}
    manifest = {
        "previous_datasets": previous,
        "dataset": "SciFact",
        "source": SOURCE,
        "version": "Official AI2 release/latest, pinned by SHA-256 (methodology dated 2026-09-25)",
        "archive_sha256": ARCHIVE_SHA256,
        "files": {name: {"sha256": sha256(root / name), "records": len(read_jsonl(root / name))}
                  for name in FILES},
        "split": {
            "input": "claims_dev.jsonl",
            "rule": "Within each label sort by SHA-256 of UTF-8 scifact:<id>. First 30 go to dev.",
            "dev": dev,
            "holdout": holdout,
            "class_counts": distributions,
            "excluded": [{"id": i, "reason": "mixed labels"} for i, item in claims.items()
                         if item["label"] is None],
        },
        "warmup": {"input": "claims_train.jsonl", "rule": "lowest ID with a single evidence label"},
        "index_passport": "../index/passport.json",
    }
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path(".local/scifact.tar.gz"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.data_dir, args.archive)
