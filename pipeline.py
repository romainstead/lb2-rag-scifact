"""Model I/O, sentence-aligned context assembly and verdict validation."""

import json
import time
from pathlib import Path

import requests

from data_io import LABELS, read_json


class LlamaClient:
    def __init__(self, settings, seed):
        self.settings = settings
        self.seed = seed
        self.base_url = settings["base_url"].rstrip("/")
        if not self.base_url.endswith("/v1"):
            raise ValueError("The llama.cpp base URL must end in /v1")
        self.root = self.base_url.removesuffix("/v1")
        self.session = requests.Session()
        self.session.trust_env = False
        self.schema = read_json(Path("prompts/response_format.json"))

    def post(self, url, payload):
        response = self.session.post(url, json=payload, timeout=(5, 120))
        if not response.ok:
            raise ValueError(f"{url} returned HTTP {response.status_code}: {response.text[:1500]}")
        return response.json()

    def chat_payload(self, messages):
        return {"messages": messages, "chat_template_kwargs": self.settings["chat_template_kwargs"]}

    def count(self, messages):
        prompt = self.post(self.root + "/apply-template", self.chat_payload(messages))["prompt"]
        tokens = self.post(self.root + "/tokenize", {
            "content": prompt, "add_special": True, "parse_special": True,
        })["tokens"]
        return prompt, len(tokens)

    def generate(self, messages):
        return self.post(self.base_url + "/chat/completions", {
            **self.chat_payload(messages), "model": self.settings["model"],
            "seed": self.seed, "temperature": self.settings["temperature"],
            "max_tokens": self.settings["max_tokens"], "response_format": self.schema,
        })


class Prompt:
    def __init__(self, claim, mode, corpus):
        self.claim = claim
        self.mode = mode
        self.corpus = corpus
        common = Path("prompts/common.txt").read_text(encoding="utf-8").strip()
        suffix = "llm-only" if mode == "llm-only" else "evidence"
        detail = Path(f"prompts/{suffix}.txt").read_text(encoding="utf-8").strip()
        self.system = common + "\n" + detail

    def messages(self, sent):
        user = f"Claim: {self.claim}"
        if self.mode != "llm-only":
            documents = []
            for entry in sent:
                doc = self.corpus[int(entry["doc_id"])]
                text = "\n".join(f"[{i}] {doc['abstract'][i]}" for i in entry["sentences"])
                documents.append(f"doc_id: {entry['doc_id']}\nTitle: {doc['title']}\n{text}")
            user += "\n\nDocuments:\n" + "\n\n".join(documents)
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user}]

    def assemble(self, client, budget, found, oracle=None):
        sent = []

        def candidate(doc_id, numbers):
            context = sent + [{"doc_id": doc_id, "sentences": numbers}]
            messages = self.messages(context)
            prompt, tokens = client.count(messages)
            return context, messages, prompt, tokens

        messages = self.messages(sent)
        prompt, tokens = client.count(messages)
        selected = sent, messages, prompt, tokens
        if tokens > budget:
            raise ValueError("Instructions and claim exceed the token budget")
        if oracle is not None:
            selected = candidate(*oracle)
            if selected[-1] > budget:
                raise ValueError("The Oracle rationale exceeds the token budget")
            return selected
        for item in found:
            doc_id = item["doc_id"]
            numbers = list(range(len(self.corpus[int(doc_id)]["abstract"])))
            full = candidate(doc_id, numbers)
            if full[-1] <= budget:
                selected = full
                sent = full[0]
                continue
            for end in range(1, len(numbers)):
                prefix = candidate(doc_id, numbers[:end])
                if prefix[-1] > budget:
                    break
                selected = prefix
            break
        return selected


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse_verdict(raw, mode, sent):
    verdict = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(verdict, dict) or set(verdict) != {"label", "doc_id", "sentences"}:
        raise ValueError("Unexpected JSON fields")
    label, doc_id, numbers = verdict["label"], verdict["doc_id"], verdict["sentences"]
    if label not in LABELS or not isinstance(numbers, list):
        raise ValueError("Invalid label or sentence list")
    if any(type(number) is not int or number < 0 for number in numbers):
        raise ValueError("Invalid sentence number")
    if mode == "llm-only" or label == "NOINFO":
        if doc_id is not None or numbers:
            raise ValueError("Expected null doc_id and empty sentences")
    else:
        available = {doc["doc_id"]: doc["sentences"] for doc in sent}
        if not isinstance(doc_id, str) or doc_id not in available or not numbers:
            raise ValueError("Expected a cited document from the prompt and nonempty sentences")
        if not set(numbers).issubset(available[doc_id]):
            raise ValueError("Cited sentence absent from the prompt")
    return verdict


def call(client, row, messages):
    started = time.perf_counter()
    try:
        output = client.generate(messages)
    except (requests.RequestException, ValueError) as error:
        row.update(status="call_error", error=str(error))
        return
    finally:
        row["generation_seconds"] = time.perf_counter() - started
    try:
        choice = output["choices"][0]
        usage = output["usage"]
        row.update(raw=choice["message"].get("content"), finish_reason=choice["finish_reason"],
                   server_prompt_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                   server_timings=output.get("timings"), server_fingerprint=output.get("system_fingerprint"))
        if (output["model"] != client.settings["model"]
                or row["server_fingerprint"] != client.settings["server_fingerprint"]):
            raise ValueError("Unexpected server build or model alias")
        if row["prompt_tokens"] != row["server_prompt_tokens"]:
            raise ValueError("Server prompt token count differs from the preflight count")
        if not 0 <= row["output_tokens"] <= client.settings["max_tokens"]:
            raise ValueError("Output exceeds the configured token limit")
    except (KeyError, IndexError, TypeError, ValueError) as error:
        row.update(status="protocol_error", error=str(error))
        return
    try:
        if row["finish_reason"] != "stop" or not isinstance(row["raw"], str):
            raise ValueError(f"Unexpected finish_reason or missing text: {row['finish_reason']}")
        row["parsed"] = parse_verdict(row["raw"], row["mode"], row["sent"])
    except (TypeError, ValueError) as error:
        row.update(status="parse_error", error=str(error))
    else:
        row["status"] = "ok"
