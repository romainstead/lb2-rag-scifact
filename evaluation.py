"""Read annotations, score responses and supply Oracle evidence for diagnostics."""

from data_io import LABELS, keyed, read_jsonl


def load_annotations(path, corpus):
    annotations = {}
    claims = keyed(read_jsonl(path), "id")
    for identifier, claim in claims.items():
        if not isinstance(claim["claim"], str) or not claim["claim"].strip():
            raise ValueError(f"Invalid claim {identifier}")
        evidence = claim["evidence"]
        if not isinstance(evidence, dict) or not isinstance(claim["cited_doc_ids"], list):
            raise ValueError(f"Invalid annotations for {identifier}")
        if any(type(doc) is not int or doc not in corpus for doc in claim["cited_doc_ids"]):
            raise ValueError(f"Unknown cited document for {identifier}")
        labels = set()
        rationales = {}
        for doc, items in evidence.items():
            document = corpus[int(doc)]
            if str(document["doc_id"]) != doc or not isinstance(items, list) or not items:
                raise ValueError(f"Invalid evidence document for {identifier}")
            rationales[doc] = []
            for item in items:
                label, numbers = item["label"], item["sentences"]
                if label not in LABELS[:2] or not isinstance(numbers, list) or not numbers:
                    raise ValueError(f"Invalid rationale for {identifier}")
                if any(type(i) is not int or not 0 <= i < len(document["abstract"]) for i in numbers):
                    raise ValueError(f"Invalid sentence number for {identifier}")
                labels.add(label)
                rationales[doc].append(sorted(set(numbers)))
        label = "NOINFO" if not evidence else next(iter(labels)) if len(labels) == 1 else None
        annotations[identifier] = {"claim": claim["claim"], "label": label, "rationales": rationales}
    return annotations


def oracle_rationale(gold):
    """Choose one rationale deterministically, by document ID then sentence indices."""
    doc = min(gold["rationales"], key=int)
    return doc, min(gold["rationales"][doc])


def has_rationale(gold, sent):
    return any(
        set(rationale).issubset(doc["sentences"])
        for doc in sent
        for rationale in gold["rationales"].get(doc["doc_id"], [])
    )


def retrieval_scores(gold, found):
    relevant = gold["rationales"].keys()
    ranks = [rank for rank, item in enumerate(found, 1) if item["doc_id"] in relevant]
    return {
        "hit": bool(ranks),
        "recall": len(ranks) / len(relevant),
        "rr": 1 / ranks[0] if ranks else 0.0,
    }


def score(gold, row):
    # A parsed verdict is accepted only when its mode-specific citation checks passed.
    result = row["parsed"] if row["status"] == "ok" else None
    correct = result is not None and result["label"] == gold["label"]
    annotated = bool(gold["rationales"])
    covered = has_rationale(gold, row["sent"]) if annotated else None
    citation = None
    if annotated and row["mode"] != "llm-only":
        citation = bool(correct and has_rationale(gold, [result]))
    return {
        "gold": gold["label"],
        "correct": correct,
        "correct_citation": citation,
        "rationale_sent": covered,
        "retrieval": retrieval_scores(gold, row["found"]) if annotated and row["mode"] == "rag" else None,
    }
