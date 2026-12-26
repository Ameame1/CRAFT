"""Exercise per-pass joins and reports with deliberately divergent verdicts."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.analysis.case_study_select import render_cases
from scripts.analysis.report_data import load_run, output_path, paired_runs
from scripts.analysis.trace_efficiency_table import aggregate, render_md


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        return text.split() + (["special"] if add_special_tokens else [])


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "test.jsonl"
        self.dataset.write_text('{"fixture": true}\n')
        self.paths = {"Base": self.root / "base", "GRPO": self.root / "full"}
        self.make_run("Base", [1, 0, 0], [0, 0, 1])
        self.make_run("GRPO", [1, 1, 1], [1, 1, 1], reverse=True)

    def make_run(self, role, em, verdicts, *, version="v1", reverse=False, change=None):
        directory = self.paths[role]
        directory.mkdir(exist_ok=True)
        rows = []
        for idx, uid in enumerate([2, 1, 0] if reverse else [0, 1, 2]):
            row = dict(id=uid, idx=idx, template_version=version, question=f"Where {uid}?",
                       documents=f"Doc {uid}", ground_truth=["Paris"], supporting_ids=[1],
                       full_response="token " * (uid + 1), em_score=em[uid],
                       f1_score=em[uid], format_score=1)
            if change and uid == 0:
                row.update(change)
            rows.append(row)
        data = ("\r\n".join(map(json.dumps, rows)) + "\r\n").encode()
        (directory / "results.jsonl").write_bytes(data)
        summary = dict(template_version=version, model=role + "-model", dataset=str(self.dataset),
                       dataset_sha256=hashlib.sha256(self.dataset.read_bytes()).hexdigest(),
                       predictions_sha256=hashlib.sha256(data).hexdigest(),
                       stop_words=["stop"], num_samples=len(rows), run_index=1)
        (directory / "summary.json").write_text(json.dumps(summary))
        if version != "v5":
            audit = dict(template_version=version, judge_model="judge", judge_mode="local",
                         predictions_sha256=summary["predictions_sha256"], num_samples=len(rows),
                         verdicts=verdicts[::-1] if reverse else verdicts,
                         pass_rate=sum(verdicts)/len(rows), strict_pass_rate=0)
            (directory / "faithfulness.json").write_text(json.dumps(audit))

    def edit(self, name, **changes):
        path = self.paths["GRPO"] / name
        obj = json.loads(path.read_text())
        path.write_text(json.dumps(dict(obj, **changes)))

    def test_tiers_use_reported_verdict_and_exact_id(self):
        report = render_cases(paired_runs(self.paths))
        self.assertIn("Sample `0`", report.split("## B ·")[0])
        self.assertIn("Sample `1`", report.split("## B ·")[1])
        self.assertNotIn("Sample `2`", report)  # Base already faithful.
        self.assertIn("Base-model", report)
        self.assertNotIn("1.5B", report)

    def test_token_counts_and_no_fixed_findings(self):
        run = load_run(self.paths["Base"] / "results.jsonl")
        row = aggregate(run, Tokenizer())
        self.assertEqual((row["tokens_mean"], row["tokens_p50"], row["tokens_p99"]), (2, 2, 3))
        self.assertAlmostEqual(row["Faith"], 100 / 3)
        self.assertAlmostEqual(row["EM"], 100 / 3)
        md = render_md([row], "test-tokenizer")
        self.assertIn("test-tokenizer", md)
        self.assertNotIn("longest", md)
        with self.assertRaises(ValueError):
            render_md([], "test-tokenizer")

    def test_explicit_legacy_verdict_and_old_metric_names(self):
        path = self.root / "old.jsonl"
        row = dict(id="s", exact_match=1, f1=1, template_version="v2",
                   judge_scores=dict(overall_consistency=0, judge_reported_overall_consistency=1))
        path.write_text(json.dumps(row))
        loaded = load_run(path).rows[0]
        self.assertEqual((loaded["em"], loaded["f1"], loaded["faithfulness"]), (1, 1, 1))
        del row["judge_scores"]["judge_reported_overall_consistency"]
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "judge_reported"):
            load_run(path)

    def test_no_implicit_zero_or_dropped_rows(self):
        path = self.root / "empty.jsonl"
        for text in ("", "{", "null", '{"id": 0}', '{"id": 0, "em_score": 0, "f1_score": NaN}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                path.write_text(text)
                load_run(path)
        for change in [dict(idx=1), dict(id=2), dict(em_score=None), dict(exact_match=0),
                       dict(f1_score=2), dict(template_version="v3"), dict(model="wrong-model")]:
            self.make_run("GRPO", [1]*3, [1]*3, change=change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_run(self.paths["GRPO"])

    def test_misbound_or_incomplete_verdicts(self):
        for change in [dict(predictions_sha256="wrong"), dict(num_samples=8),
                       dict(verdicts=[1, 1]), dict(verdicts=[1, 1, 0.5]),
                       dict(pass_rate=0), dict(template_version="v2"), dict(judge_model=None)]:
            self.make_run("GRPO", [1]*3, [1]*3)
            self.edit("faithfulness.json", **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_run(self.paths["GRPO"])
        (self.paths["GRPO"] / "faithfulness.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing faithfulness"):
            load_run(self.paths["GRPO"])

    def test_summary_and_sample_alignment(self):
        for change in [dict(model="Base-model"), dict(predictions_sha256="bad"),
                       dict(stop_words=[]), dict(dataset_sha256="bad"), dict(em_score=0)]:
            self.make_run("GRPO", [1]*3, [1]*3)
            self.edit("summary.json", **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                paired_runs(self.paths)
        for change in [dict(id="other"), dict(documents="new docs"), dict(question="Different?")]:
            self.make_run("GRPO", [1]*3, [1]*3, change=change)
            with self.assertRaisesRegex(ValueError, "sample IDs or inputs"):
                paired_runs(self.paths)
        self.make_run("GRPO", [1]*3, [1]*3)
        self.edit("faithfulness.json", judge_model="different")
        with self.assertRaisesRegex(ValueError, "different template or judge"):
            paired_runs(self.paths)

    def test_disagreement_index_must_match_sample_and_verdict(self):
        item = dict(index=1, id=1, overall_consistency=1, strict_overall_consistency=0)
        self.edit("faithfulness.json", disagreement_count=1, disagreements=[item])
        self.assertEqual(load_run(self.paths["GRPO"]).rows[1]["faithfulness"], 1)
        for bad in (dict(id=0), dict(index=3), dict(overall_consistency=0)):
            self.edit("faithfulness.json", disagreements=[dict(item, **bad)])
            with self.assertRaisesRegex(ValueError, "disagreement"):
                load_run(self.paths["GRPO"])

    def test_summary_from_earlier_cli_and_bad_run_number(self):
        directory = self.paths["Base"]
        path = directory / "summary.json"
        summary = json.loads(path.read_text())
        for field in ("dataset_sha256", "predictions_sha256", "stop_words"):
            del summary[field]
        path.write_text(json.dumps(summary))
        self.assertEqual(load_run(directory).model, "Base-model")
        moved = directory.rename(self.root / "run_02")
        with self.assertRaisesRegex(ValueError, "run index"):
            load_run(moved)

    def test_legacy_missing_format_is_never_a_zero(self):
        path = self.root / "legacy.jsonl"
        path.write_text(json.dumps(dict(id="s", exact_match=1, f1=1, full_response="response",
                                        judge_scores=dict(judge_reported_overall_consistency=1))))
        run = load_run(path, version="v1")
        with self.assertRaisesRegex(ValueError, "format_score"):
            aggregate(run, Tokenizer())

    def test_answer_only_and_input_protection(self):
        path = self.paths["Base"]
        (path / "faithfulness.json").unlink()
        self.make_run("Base", [1]*3, [], version="v5")
        run = load_run(path, allow_v5=True)
        self.assertIsNone(aggregate(run, Tokenizer())["Faith"])
        with self.assertRaises(ValueError):
            load_run(path)
        with self.assertRaises(ValueError):
            output_path(path / "results.jsonl", [run])
        (path / "faithfulness.json").write_text("{}")
        with self.assertRaises(ValueError):
            load_run(path, allow_v5=True)
