"""Check the boundary between reported verdicts and diagnostic scores."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.eval.aggregate_faithfulness import aggregate
from scripts.ood.lenient_rescore import rescore


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.settings = dict(dataset="dev.jsonl", model="policy", template_version="v1",
                             num_samples=1, num_runs=2, temperature=0, max_new_tokens=512, top_p=1)
        (self.root / "summary.json").write_text(json.dumps(self.settings))
        self.write_run(1, 1)
        self.write_run(2, 0)

    def write_run(self, index, verdict, question="Where?", judge="local-judge"):
        run = self.root / f"run_{index:02d}"
        run.mkdir(exist_ok=True)
        record = dict(id=10, question=question, documents="Document 1", ground_truth=["Paris"],
                      supporting_ids=[1], full_response="<answer>Paris</answer>", template_version="v1")
        data = (json.dumps(record) + "\n").encode()
        (run / "results.jsonl").write_bytes(data)
        (run / "summary.json").write_text(json.dumps(dict(self.settings, run_index=index)))
        audit = dict(template_version="v1", num_samples=1, verdicts=[verdict], pass_rate=verdict,
                     strict_pass_rate=0, component_mean=0.75, disagreement_count=verdict,
                     disagreements=[{"index": 0}] if verdict else [], judge_model=judge,
                     judge_mode="local", predictions_sha256=hashlib.sha256(data).hexdigest())
        (run / "faithfulness.json").write_text(json.dumps(audit))

    def test_raw_and_strict_are_distinct(self):
        result = aggregate(self.root)
        self.assertEqual(result["pass_rate"], 0.5)
        self.assertEqual(result["strict_pass_rate"], 0)
        self.assertEqual(result["component_mean"], 0.75)
        self.assertEqual(result["disagreement_count"], 1)

    def test_refuse_stale_or_mixed_runs(self):
        (self.root / "run_02/results.jsonl").write_bytes(b"\n")
        with self.assertRaisesRegex(ValueError, "digest"):
            aggregate(self.root)
        for change in (dict(judge="other"), dict(question="When?")):
            self.write_run(2, 0, **change)
            with self.assertRaisesRegex(ValueError, "sample or judge"):
                aggregate(self.root)

    def test_reject_invalid_verdict_details(self):
        path = self.root / "run_01/faithfulness.json"
        original = json.loads(path.read_text())
        for changes in (dict(strict_pass_rate=1), dict(judge_temperature=1),
                        dict(disagreements=[{"index": 0, "id": 999}]),
                        dict(scores=[1.0]), dict(verdicts=[True])):
            path.write_text(json.dumps(dict(original, **changes)))
            with self.assertRaises(ValueError):
                aggregate(self.root)

    def test_cross_stage_hash_validation(self):
        dataset = self.root / "fixtures.jsonl"
        dataset.write_bytes(b"fixture")
        self.settings.update(dataset=str(dataset), dataset_sha256=hashlib.sha256(b"fixture").hexdigest())
        (self.root / "summary.json").write_text(json.dumps(self.settings))
        self.write_run(1, 1)
        self.write_run(2, 0)
        self.assertEqual(aggregate(self.root)["pass_rate"], 0.5)
        dataset.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "dataset digest"):
            aggregate(self.root)
        dataset.write_bytes(b"fixture")
        path = self.root / "run_02/summary.json"
        path.write_text(json.dumps(dict(self.settings, run_index=2, predictions_sha256="stale")))
        with self.assertRaisesRegex(ValueError, "prediction digest"):
            aggregate(self.root)

    def test_explicit_truncation_only(self):
        rows = [{"full_response": text, "ground_truth": ["York"], **info} for text, info in (
            ("York", {}), ("York", {"finish_reason": "stop"}), ("York", {"finish_reason": "length"}),
            ("Yorkshire", {"truncated": True}), ("York <answer>London</answer>", {"truncated": True}),
        )]
        path = self.root / "traces.jsonl"
        data = "\n".join(map(json.dumps, rows))
        path.write_text(data)
        summary = rescore(path)
        self.assertEqual(summary["strict_em"], 0)
        self.assertEqual(summary["truncated_without_answer"], 2)
        self.assertEqual(summary["reference_mentions"], 1)
        self.assertEqual(path.read_text(), data)
