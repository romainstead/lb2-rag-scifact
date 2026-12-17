"""The four methodology checks, plus sentence truncation and denominator checks."""

import json
import math
import unittest

from evaluation import has_rationale, retrieval_scores, score
from pipeline import Prompt, parse_verdict
from summarize import pair


class FixtureChecks(unittest.TestCase):
    def setUp(self):
        self.gold = {"label": "SUPPORT", "rationales": {"23": [[1, 2]], "47": [[0]]}}
        self.found = [{"doc_id": doc} for doc in ("11", "15", "23")]
        self.sent = [{"doc_id": "23", "sentences": [0, 1, 2]}]

    def test_retrieval_metrics(self):
        self.assertEqual(retrieval_scores(self.gold, self.found),
                         {"hit": True, "recall": 0.5, "rr": 1 / 3})
        self.assertEqual(retrieval_scores(self.gold, self.found[:1]),
                         {"hit": False, "recall": 0.0, "rr": 0.0})

    def test_rationale_requires_all_sentences(self):
        self.assertTrue(has_rationale(self.gold, self.sent))
        self.assertFalse(has_rationale(self.gold, [{"doc_id": "23", "sentences": [0, 1]}]))

    def test_strict_verdict(self):
        valid = {"label": "SUPPORT", "doc_id": "23", "sentences": [1]}
        self.assertEqual(parse_verdict(json.dumps(valid), "rag", self.sent), valid)
        for invalid in (
            {**valid, "label": "UNKNOWN"}, {**valid, "extra": 0},
            {**valid, "sentences": [3]}, {**valid, "sentences": [True]},
            {**valid, "doc_id": "90"}, {**valid, "label": "NOINFO"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_verdict(json.dumps(invalid), "rag", self.sent)
        with self.assertRaises(ValueError):
            parse_verdict('{"label":"NOINFO","label":"SUPPORT","doc_id":null,"sentences":[]}',
                          "llm-only", [])

    def test_label_and_citation_are_scored_separately(self):
        row = {"mode": "rag", "status": "ok", "sent": self.sent, "found": self.found,
               "parsed": {"label": "SUPPORT", "doc_id": "23", "sentences": [1]}}
        self.assertTrue(score(self.gold, row)["correct"])
        self.assertFalse(score(self.gold, row)["correct_citation"])
        self.assertFalse(score(self.gold, {**row, "status": "parse_error"})["correct"])

    def test_context_retains_sentence_prefix_and_stops(self):
        class FakeTokenizer:
            def count(self, messages):
                text = messages[-1]["content"]
                return text, len(text)

        corpus = {23: {"title": "first", "abstract": ["fits", "x" * 50]},
                  47: {"title": "second", "abstract": ["y"]}}
        prompt = Prompt("Claim.", "rag", corpus)
        sent = [{"doc_id": "23", "sentences": [0]}]
        budget = len(prompt.messages(sent)[-1]["content"])
        actual, _, _, tokens = prompt.assemble(FakeTokenizer(), budget,
                                              [{"doc_id": "23"}, {"doc_id": "47"}])
        self.assertEqual(actual, sent)
        self.assertEqual(tokens, budget)

    def test_pair_keeps_failed_records(self):
        before = [{"claim_id": 1, "correct": False}, {"claim_id": 2, "correct": True}]
        after = [{"claim_id": 1, "correct": True}, {"claim_id": 2, "correct": False}]
        self.assertEqual(pair(before, after), {"n": 2, "fixed": 1, "broken": 1, "delta": 0})


def fixtures():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FixtureChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Preflight fixtures failed")
    return result.testsRun


def check_same_text(model, text, settings):
    from index import encode

    # A symmetric self-comparison uses exactly the same input on both sides.
    # Real queries use an instruction; compare that asymmetric pair separately.
    document = encode(model, [settings["document_prefix"] + text], 1)[0]
    query = encode(model, [settings["document_prefix"] + text], 1)[0]
    search_query = encode(model, [settings["query_prefix"] + text], 1)[0]
    sameness = float(query @ document)
    if not math.isclose(sameness, 1.0, abs_tol=1e-5):
        raise ValueError(f"Unnormalized embeddings or mismatched inputs: {sameness}")
    return {"identical_input_cosine": sameness, "bge_query_to_same_document_cosine": float(search_query @ document)}


if __name__ == "__main__":
    fixtures()
