"""Verified SciFact release and the unlabelled input interface."""

import hashlib
import json
import tarfile
from pathlib import Path

import requests

SOURCE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
FILES = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")
LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def keyed(rows, field):
    result = {}
    for row in rows:
        identifier = row[field]
        if type(identifier) is not int or identifier in result:
            raise ValueError(f"Invalid or duplicate {field}: {identifier!r}")
        result[identifier] = row
    if not result:
        raise ValueError(f"No records with {field}")
    return result


def load_corpus(root):
    corpus = keyed(read_jsonl(root / "corpus.jsonl"), "doc_id")
    for doc in corpus.values():
        if not isinstance(doc["title"], str) or not doc["title"].strip():
            raise ValueError(f"Empty or invalid title: {doc['doc_id']}")
        sentences = doc["abstract"]
        if not isinstance(sentences, list) or not sentences or any(
            not isinstance(sentence, str) or not sentence.strip() for sentence in sentences
        ):
            raise ValueError(f"Empty or invalid abstract: {doc['doc_id']}")
    return corpus


def validate_data(root):
    manifest = read_json(root / "manifest.json")
    if manifest["archive_sha256"] != ARCHIVE_SHA256 or set(manifest["files"]) != set(FILES):
        raise ValueError("Invalid SciFact manifest")
    for filename, entry in manifest["files"].items():
        if sha256(root / filename) != entry["sha256"]:
            raise ValueError(f"SciFact hash mismatch: {filename}")
    return manifest


def unpack_release(root, archive):
    root.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(SOURCE, timeout=90) as response:
            response.raise_for_status()
            archive.write_bytes(response.content)
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Unexpected SciFact archive SHA-256")
    with tarfile.open(archive, "r:gz") as source:
        for filename in FILES:
            with source.extractfile("data/" + filename) as stream:
                (root / filename).write_bytes(stream.read())
