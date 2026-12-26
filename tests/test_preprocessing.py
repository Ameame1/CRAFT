"""Check citation annotations and safe publication of generated JSONL files."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.preprocess.generate_eval_data import prepare
from scripts.preprocess.generate_grpo_data import generate_grpo_files
from src.eval.metrics import get_all_scores


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "raw"
        self.out = Path(tmp.name) / "out"
        self.out.mkdir()
        self.row = dict(id="missing", question="Where?", answers=["Paris"],
                        contexts=[{"title": "France", "content": "Paris."}])

    def write_dev(self, dataset, rows):
        directory = self.raw / dataset
        directory.mkdir(parents=True)
        (directory / "dev.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_unannotated_evaluation_rows_have_no_citation_score(self):
        rows = [self.row, dict(self.row, id="null", supporting_facts=None),
                dict(self.row, id="empty", supporting_facts=[])]
        for dataset in ("hotpotqa", "2wiki"):
            self.write_dev(dataset, rows)
            prepare(dataset, self.raw, self.out, ["v1", "v2"], len(rows), 42)
            for version in ("v1", "v2"):
                path = self.out / f"{dataset}_3_{version}.jsonl"
                records = [json.loads(line) for line in path.read_text().splitlines()]
                labels = {r["id"]: r["supporting_ids"] for r in records}
                self.assertEqual(labels, {"missing": None, "null": None, "empty": []})
                for key, ids in labels.items():
                    scores = get_all_scores("<gold_docs>[]</gold_docs>", ["Paris"], ids, version)
                    self.assertEqual(scores["relevance_score"], 1.0 if key == "empty" else None)

    def test_missing_training_labels_preserve_all_existing_files(self):
        rows = [dict(self.row, id="labeled", supporting_facts=[]), self.row]
        existing = self.out / "grpo_2_v5_messages.jsonl"
        existing.write_text("prior content")
        for version in ("v1", "v2"):
            with self.assertRaisesRegex(ValueError, f"Missing support labels for {version}.*missing"):
                generate_grpo_files(rows, self.out, ["v5", version], save_intermediate=True)
            self.assertEqual(list(self.out.iterdir()), [existing])
            self.assertEqual(existing.read_text(), "prior content")
        generate_grpo_files(rows, self.out, ["v5"], save_intermediate=True)
        self.assertEqual(len(existing.read_text().splitlines()), 2)
        self.assertEqual(len((self.out / "intermediate_2.jsonl").read_text().splitlines()), 2)

    def test_invalid_musique_data_preserves_existing_evaluation_file(self):
        self.write_dev("musique", [self.row])
        existing = self.out / "musique_1_v1.jsonl"
        existing.write_text("prior content")
        with self.assertRaisesRegex(ValueError, "Missing MuSiQue support labels"):
            prepare("musique", self.raw, self.out, ["v1"], 1, 42)
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertEqual(existing.read_text(), "prior content")
