"""Input isolation, document identity, context limits and run ownership."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.ood import build_fanoutqa_v1, build_multihoprag_v1, run_suite
from scripts.ood.convert_to_train_format import convert_record, main as convert_main
from scripts.ood.v1_data import write_records
from scripts.ood.rescore_fanoutqa import rescore
from src.templates import get_template


class OODTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = [dict(url=f"url{i}", title=f"Title {i}", body=f"Article {i} text")
                       for i in range(14)]
        self.first = dict(query="First question?", answer="Hidden reference",
                          evidence_list=[dict(url=f"url{i}") for i in range(6)])
        self.second = dict(query="New question?", answer="Unanswerable", evidence_list=[])
        self.rows = list(build_multihoprag_v1.build_rows([self.first, self.second], self.corpus))

    def test_seed_order_gold_cap_and_nulls(self):
        rows = list(build_multihoprag_v1.build_rows([self.first, self.second], self.corpus))
        self.assertEqual(rows, self.rows)
        first, second = rows
        for row in rows:
            self.assertEqual(len(set(row["corpus_indices"])), 10)
            self.assertEqual(len(row["corpus_indices"]), 10)
            expected = get_template("v1").format(query=row["question"], docs=row["documents"])
            self.assertEqual(row["prompt"], [dict(role="user", content=expected)])
            self.assertNotIn("Hidden reference", expected)
        ids = first["corpus_indices"]
        self.assertEqual({ids[i - 1] for i in first["supporting_ids"]}, set(range(5)))
        self.assertNotIn(5, ids)
        self.assertEqual(second["supporting_ids"], [])
        self.assertNotIn(self.first["query"], second["prompt"][0]["content"])
        self.assertEqual(list(build_multihoprag_v1.build_rows(
            [self.first, self.second], self.corpus, require_evidence=True)), [first])

    def test_do_not_guess_evidence(self):
        def generate(refs, corpus):
            return list(build_multihoprag_v1.build_rows([dict(self.first, evidence_list=refs)], corpus))

        self.assertEqual(len(generate([dict(title="Title 1"), dict(url="url1")],
                                      self.corpus)[0]["supporting_ids"]), 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            generate([], self.corpus + self.corpus[:1])
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            generate([dict(title="Title 1")], self.corpus + [dict(self.corpus[1], url="other")])
        with self.assertRaisesRegex(ValueError, "lacks"):
            generate([dict(url="url1", fact="Missing evidence")], self.corpus)
        with self.assertRaisesRegex(ValueError, "distractors"):
            generate(self.first["evidence_list"], self.corpus[:10])

    def test_no_filled_example_in_system_message(self):
        first, second = self.rows
        self.assertEqual(convert_record(second), second)
        legacy = dict(second)
        legacy.pop("question")
        legacy.pop("documents")
        legacy["prompt"] = [dict(first["prompt"][0], role="system"), *second["prompt"]]
        self.assertEqual(convert_record(legacy), second)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            convert_record(dict(second, question="Wrong question?"))

    def test_fanout_uses_only_current_row(self):
        pairs = [dict(question=q, answer="Reference", pos_doc="{{Short description|a}}[[X|%s]]" % page)
                 for q, page in [("Old?", "First page"), ("New?", "Second page")]]
        one, two = build_fanoutqa_v1.build_rows(pairs)
        self.assertEqual(one["documents"], "1. First page")
        self.assertEqual(two["documents"], "1. Second page")
        self.assertNotIn("First page", two["prompt"][0]["content"])
        self.assertNotIn("Old?", two["prompt"][0]["content"])

    def test_fanout_can_be_selected_for_tf_without_changing_default_suite(self):
        data = self.root / 'data'
        source = data / 'test_ood' / 'fanoutqa_v1.jsonl'
        pairs = [dict(question="Q?", answer="A", pos_doc="Paired text")]
        write_records(build_fanoutqa_v1.build_rows(pairs), source)
        with patch.object(sys, 'argv', ['convert', '--datasets', 'fanoutqa', '--data-dir', str(data)]):
            convert_main()
        selected = run_suite.dataset_paths(self.root, 'tf', ['fanoutqa'])
        self.assertEqual(selected['fanoutqa'], data / 'test_tf' / 'fanoutqa_v1.jsonl')
        self.assertEqual(json.loads(selected['fanoutqa'].read_text()), json.loads(source.read_text()))
        defaults = ('hotpotqa', 'musique', '2wiki', 'multihoprag')
        for name in defaults:
            write_records(self.rows, data / 'test_tf' / f'{name}_v1.jsonl')
        self.assertEqual(tuple(run_suite.dataset_paths(self.root, 'tf', [])), defaults)

    def test_value_scoring_ignores_reasons(self):
        path = self.root / "predictions.jsonl"
        record = dict(ground_truth=['{"color": "blue"}'], full_response="blue", prediction="red")
        path.write_text(json.dumps(record))
        self.assertEqual(rescore(path)["value_em"], 0)
        del record["ground_truth"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "reference"):
            rescore(path)

    def test_atomic_writes_and_context_guard(self):
        class Tokenizer:
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
                return [1, 2, 3]

        path = self.root / "test.jsonl"
        write_records(self.rows, path)
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            write_records([self.rows[1]] * 2, path)
        self.assertEqual(path.read_bytes(), original)
        data = run_suite.check_lengths(path, Tokenizer(), 515, 512)
        self.assertEqual(data, dict(count=2, sha256=hashlib.sha256(original).hexdigest()))
        with self.assertRaisesRegex(ValueError, "needs 515"):
            run_suite.check_lengths(path, Tokenizer(), 514, 512)

    def test_failure_and_wrong_results_abort(self):
        name = "multihoprag"
        sample = self.root / "data/test_ood/multihoprag_v1.jsonl"
        write_records(self.rows, sample)
        files = run_suite.dataset_paths(self.root, "ood", [name])
        digest = hashlib.sha256(sample.read_bytes()).hexdigest()
        args = files, "policy", self.root, {name: dict(count=2, sha256=digest)}, {}
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "eval")):
            with self.assertRaises(subprocess.CalledProcessError):
                run_suite.evaluate(*args)
        target = self.root / name
        summary = dict(model="policy", template_version="v1", num_samples=2, dataset=str(sample),
                       dataset_sha256=digest)

        def complete(**changes):
            def write(cmd, **kwargs):
                self.assertTrue(kwargs["check"])
                self.assertEqual(cmd[cmd.index("--model") + 1], "policy")
                target.mkdir()
                (target / "summary.json").write_text(json.dumps(dict(summary, **changes)))
            return write

        for change in (dict(model="other"), dict(dataset_sha256="wrong"), dict(num_samples=3)):
            with patch.object(subprocess, "run", side_effect=complete(**change)):
                with self.assertRaisesRegex(ValueError, "wrong"):
                    run_suite.evaluate(*args)
            (target / "summary.json").unlink()
            target.rmdir()
        with patch.object(subprocess, "run", side_effect=complete()):
            run_suite.evaluate(*args)
        with self.assertRaises(FileExistsError):
            run_suite.evaluate(*args)
