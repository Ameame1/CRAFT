"""Regression tests for document annotations, format gating and judge output."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.preprocess.download_datasets import (
    convert_2wiki_sample, convert_hotpotqa_sample, convert_musique_sample,
)
from scripts.preprocess.generate_grpo_data import apply_template, compute_supporting_ids
from src.craft.client import CRAFTClient
from src.eval import metrics
from src.rewards import craft_rewards as rewards
from src.templates import get_template


class EvidenceLabels(unittest.TestCase):
    def test_musique_preserves_paragraph_positions_and_legacy_cache(self):
        text = "This same sentence also occurs under a different title."
        paragraphs = [
            {"idx": i, "title": title, "paragraph_text": body, "is_supporting": flag}
            for i, (title, body, flag) in enumerate([
                ("Title", text, True), ("Title", "Distractor.", False),
                ("Other", text, False), ("Title", "Second fact.", True),
            ])
        ]
        row = convert_musique_sample(dict(id="one", question="Q", answer="Paris", paragraphs=paragraphs))
        self.assertEqual([d["idx"] for d in row["contexts"]], [0, 1, 2, 3])
        self.assertEqual([d["is_supporting"] for d in row["contexts"]], [True, False, False, True])
        fresh = apply_template(row, get_template("v1"), "v1")
        self.assertEqual(fresh["supporting_ids"], [1, 4])
        for key in ("contexts", "supporting_facts"):
            for doc in row[key]:
                del doc["is_supporting"], doc["idx"]
        self.assertEqual(apply_template(row, get_template("v1"), "v1"), fresh)
        row["contexts"].append(row["contexts"][0].copy())
        with self.assertRaisesRegex(ValueError, "--force"):
            apply_template(row, get_template("v1"), "v1")

    def test_incomplete_flags_are_not_guessed(self):
        contexts = [dict(title="One", is_supporting=True), dict(title="Two")]
        with self.assertRaisesRegex(ValueError, "--force"):
            compute_supporting_ids(contexts, [], "musique")

    def test_missing_musique_cache_labels_and_explicit_unanswerable_examples(self):
        row = dict(id="musique_42", question="Q", contexts=[{"title": "Name", "content": "Text"}])
        for facts in (None, []):
            if facts is not None:
                row["supporting_facts"] = facts
            with self.assertRaisesRegex(ValueError, "--force"):
                apply_template(row, "{docs}", "v1")
            unanswerable = dict(row, metadata={"answerable": False})
            self.assertEqual(apply_template(unanswerable, "{docs}", "v1")["supporting_ids"], [])
        row["contexts"][0]["is_supporting"] = False
        with self.assertRaisesRegex(ValueError, "--force"):
            apply_template(row, "{docs}", "v1")
        self.assertEqual(apply_template(dict(row, answerable=False), "{docs}", "v1")["supporting_ids"], [])
        self.assertEqual(compute_supporting_ids(row["contexts"], [], "hotpotqa"), [])

    def test_musique_flags_and_fact_copies_must_agree(self):
        first = dict(title="Name", content="Text", idx=0, is_supporting=True)
        other = dict(first, idx=1, is_supporting=False)
        docs = [first, other]
        for facts in ([], [dict(first, idx=1)], [dict(first, content="Changed")], [other]):
            with self.assertRaisesRegex(ValueError, "--force"):
                compute_supporting_ids(docs, facts, "musique")
        self.assertEqual(compute_supporting_ids(docs, [first], "musique"), [1])
        self.assertEqual(compute_supporting_ids(docs, None, "musique"), [1])

    def test_title_datasets_use_exact_titles_even_with_repeated_sentences(self):
        sentence = "This sentence is repeated in several documents."
        sample = {
            "_id": "42", "question": "Q", "answer": "Paris",
            "context": [[title, [sentence]] for title in ("Name", "name", "Other", "Name", "Final")],
            "supporting_facts": [["Name", 0], ["Final", 902]],
        }
        for convert in (convert_hotpotqa_sample, convert_2wiki_sample):
            row = convert(sample)
            self.assertEqual(row["supporting_facts"][1]["sent_idx"], 902)
            self.assertEqual(apply_template(row, "{docs}", "v2")["supporting_ids"], [1, 4, 5])
            for doc in row["contexts"]:
                del doc["is_supporting"]
            self.assertEqual(apply_template(row, "{docs}", "v2")["supporting_ids"], [1, 4, 5])


class TraceScoring(unittest.TestCase):
    def test_legacy_format_uses_line_end_anchor_and_gates_training_rewards(self):
        plan, docs, reason = "<plan>P</plan>", "<gold_docs>[1]</gold_docs>", "<reason>R</reason>"
        prefixes = [plan + docs + reason, docs + reason, plan + reason, reason, ""]
        for i, prefix in enumerate(prefixes, 1):
            version = f"v{i}"
            valid = prefix + "<answer>Paris</answer>"
            for suffix in ("", "\n", "\nextra", "\n<answer>Paris</answer>"):
                self.assertEqual(metrics.format_score(valid + suffix, version), 1)
            for suffix in ("extra", " \r\n\n"):
                extra = valid + suffix
                self.assertEqual(metrics.format_score(extra, version), 0)
                self.assertEqual(rewards.accuracy_score(extra, ["Paris"], version), 0)
                if i <= 2:
                    self.assertEqual(rewards.relevance_score(extra, [1], version), 0)
                # EM/F1 evaluation scores the extracted answer independently.
                self.assertEqual(metrics.get_all_scores(extra, ["Paris"], [1], version)["em_score"], 1)

    def test_missing_answers_and_empty_normalizations(self):
        for text in ("<answer>A", "<answer>  </answer>", "no answer"):
            self.assertEqual(metrics.get_all_scores(text, ["A", "The"], [], "v5")["em_score"], 0)
        self.assertEqual(metrics.exact_match_score("A", [" a "]), 1)
        self.assertEqual(metrics.exact_match_score("A", ["The"]), 0)
        self.assertEqual(metrics.exact_match_score("!", ["A", "The"]), 0)
        self.assertEqual(metrics.exact_match_score("The Eiffel_Tower", ["Eiffel Tower"]), 1)

    def test_repeated_fields_rejected_by_both_xml_parsers(self):
        for rationale in ("OK", "Unclosed <reason> here"):
            for field in ("overall_consistency", "reason_answer_consistency"):
                for first, last in ((1, 0), (0, 1), (1, 1)):
                    xml = (f"<evaluation><{field}>{first}</{field}><rationale>{rationale}</rationale>"
                           f"<{field}>{last}</{field}></evaluation>")
                    self.assertEqual(rewards.parse_judge_xml(xml)["failure_modes"], ["parse_error"])

    @patch("src.rewards.craft_rewards.get_judge_client")
    def test_retry_discards_ambiguous_verdict(self, client):
        def reply(extra):
            xml = (f"<evaluation>{extra}<overall_consistency>0</overall_consistency>"
                   "<reason_answer_consistency>1</reason_answer_consistency>"
                   "<evidence_grounded_faithfulness>0</evidence_grounded_faithfulness>"
                   "<rationale>Unclosed <reason></rationale></evaluation>")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=xml))])

        create = client.return_value.chat.completions.create
        create.side_effect = [reply("<overall_consistency>1</overall_consistency>"), reply("")]
        with patch("time.sleep"), patch.object(rewards, "_judge_call_stats", []), \
                patch.dict("os.environ", JUDGE_RETRY_DEADLINE_S="20", JUDGE_STATS_FILE=""):
            result = rewards._call_judge_api("Q", "D", "Trace", "v4")
            self.assertEqual(result["overall_consistency"], 0)
            self.assertEqual(create.call_count, 2)
            self.assertEqual(len(rewards.get_judge_call_stats()), 1)


class ClientInputs(unittest.TestCase):
    @patch("src.craft.client.OpenAI")
    def test_model_selection_and_document_fields(self, api):
        served = api.return_value.models.list.return_value
        served.data = [SimpleNamespace(id="one"), SimpleNamespace(id="two")]
        for name in (None, "absent", ""):
            with self.assertRaises(ValueError):
                CRAFTClient(model_name=name)
        client = CRAFTClient(model_name="two")
        create = api.return_value.chat.completions.create
        create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="<answer>A</answer>"))]
        for key in ("content", "contents", "text"):
            client.generate("Q", [{"title": "T", key: "The body."}])
            self.assertIn("1. T: The body.", create.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(create.call_args.kwargs["model"], "two")
        with self.assertRaises(ValueError):
            client.generate("Q", [{"title": "T"}])
        client.chat([], temperature=0.0)
        self.assertEqual(create.call_args.kwargs["temperature"], 0)
        served.data = [SimpleNamespace(id="one")]
        self.assertEqual(CRAFTClient().model_name, "one")
        served.data = []
        with self.assertRaises(ValueError):
            CRAFTClient()
