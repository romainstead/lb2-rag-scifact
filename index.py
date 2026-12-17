"""Normalized dense SciFact embeddings and exact cosine retrieval."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from data_io import load_corpus, read_json, sha256, validate_data, write_json


def load_encoder(settings, local_path=None):
    torch.set_num_threads(settings["threads"])
    torch.set_num_interop_threads(1)
    if local_path is None:
        local_path = snapshot_download(
            repo_id=settings["name"], revision=settings["revision"],
            allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
            cache_dir=".local/huggingface",
        )
    if sha256(Path(local_path) / "model.safetensors") != settings["weights_sha256"]:
        raise ValueError("Unexpected encoder weights SHA-256")
    model = SentenceTransformer(str(Path(local_path).resolve()), device=settings["device"])
    if (model.max_seq_length != settings["max_tokens"]
            or model.get_sentence_embedding_dimension() != settings["dimensions"]):
        raise ValueError("Encoder dimensions or token limit differ from the config")
    return model


def document_text(doc):
    return doc["title"] + "\n" + " ".join(doc["abstract"])


def encode(model, texts, batch_size, progress=False):
    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=progress,
    )


def build_index(config, local_path):
    root = Path(config["data_dir"])
    manifest = validate_data(root)
    corpus = load_corpus(root)
    settings = config["encoder"]
    model = load_encoder(settings, local_path)
    directory = Path(config["index_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    ids = sorted(corpus)
    texts = [settings["document_prefix"] + document_text(corpus[i]) for i in ids]
    tokenizer = model.tokenizer
    counts = [len(tokens) for start in range(0, len(texts), 128)
              for tokens in tokenizer(texts[start:start + 128], truncation=False,
                                      add_special_tokens=True, verbose=False)["input_ids"]]
    started = time.perf_counter()
    matrix = encode(model, texts, settings["batch_size"], progress=True)
    elapsed = time.perf_counter() - started
    np.save(directory / "embeddings.npy", matrix, allow_pickle=False)
    write_json(directory / "doc_ids.json", [str(i) for i in ids])
    truncated = sum(count > settings["max_tokens"] for count in counts)
    write_json(directory / "passport.json", {
        **settings,
        "normalization": "L2",
        "document_text": "title + newline + abstract sentences joined with spaces",
        "matrix": {"dtype": str(matrix.dtype), "shape": list(matrix.shape),
                   "sha256": sha256(directory / "embeddings.npy")},
        "doc_ids_sha256": sha256(directory / "doc_ids.json"),
        "corpus_sha256": manifest["files"]["corpus.jsonl"]["sha256"],
        "truncated_documents": truncated,
        "truncated_fraction": truncated / len(ids),
        "encoding_seconds": elapsed,
    })


class DenseIndex:
    def __init__(self, directory, settings, corpus_sha256, model):
        self.settings = settings
        self.model = model
        self.ids = read_json(directory / "doc_ids.json")
        self.passport = read_json(directory / "passport.json")
        matrix_file = directory / "embeddings.npy"
        if (any(self.passport[key] != value for key, value in settings.items())
                or self.passport["corpus_sha256"] != corpus_sha256
                or sha256(matrix_file) != self.passport["matrix"]["sha256"]
                or sha256(directory / "doc_ids.json") != self.passport["doc_ids_sha256"]):
            raise ValueError("Index configuration, dataset or hashes do not match")
        self.matrix = np.load(matrix_file, allow_pickle=False)
        if (self.matrix.shape != (len(self.ids), settings["dimensions"])
                or list(self.matrix.shape) != self.passport["matrix"]["shape"]
                or len(set(self.ids)) != len(self.ids)
                or self.matrix.dtype != np.float32
                or not np.allclose(np.linalg.norm(self.matrix, axis=1), 1.0, atol=1e-5)):
            raise ValueError("Invalid dense index")

    def search(self, claim):
        query = self.settings["query_prefix"] + claim
        vector = encode(self.model, [query], self.settings["batch_size"])[0]
        similarities = self.matrix @ vector
        # Stable ties preserve the ascending document ID order of the stored matrix.
        top = np.argsort(-similarities, kind="stable")[:5]
        return [{"doc_id": self.ids[i], "score": float(similarities[i])} for i in top]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--encoder-dir", type=Path)
    args = parser.parse_args()
    build_index(yaml.safe_load(args.config.read_text(encoding="utf-8")), args.encoder_dir)
