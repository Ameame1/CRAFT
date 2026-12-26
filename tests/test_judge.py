"""Offline regression tests for the CRAFT judge and data path."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.eval import faithfulness_eval as faith
from scripts.preprocess.generate_grpo_data import apply_template, load_templates
from src.rewards import craft_rewards as rewards


def reply(xml):
    message = SimpleNamespace(content=xml)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# Deliberately conflicting verdict to verify both metrics independently.
XML = """<evaluation>
<plan_reason_consistency>1</plan_reason_consistency>
<receipt_reason_consistency>1</receipt_reason_consistency>
<reason_answer_consistency>1</reason_answer_consistency>
<evidence_grounded_faithfulness>0</evidence_grounded_faithfulness>
<overall_consistency>1</overall_consistency>
</evaluation>"""


class JudgeTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, JUDGE_RETRY_DEADLINE_S="0", JUDGE_CONC_FILE="", JUDGE_STATS_FILE="")
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("JUDGE_MODE", None)
        os.environ.pop("LOCAL_JUDGE_URL", None)
        os.environ.pop("JUDGE_URL", None)
        settings = patch.multiple(rewards, client=None, _judge_mode="local", _judge_cache={},
                                  _judge_model=rewards.LOCAL_JUDGE_MODEL, _template_version="v1",
                                  _batch_reward_workers=1, _judge_call_stats=[])
        settings.start()
        self.addCleanup(settings.stop)
        api = patch.object(rewards, "OpenAI")
        self.client = api.start()
        self.addCleanup(api.stop)
        self.create = self.client.return_value.chat.completions.create
        self.create.return_value = reply(XML)

    def test_reward_defaults_follow_the_training_profile(self):
        rewards.set_template_version("v5")
        answer = ["<answer>Paris</answer>"]
        self.assertEqual(rewards.format_reward(answer), [1.0])
        self.assertEqual(rewards.accuracy_reward(answer, [["Paris"]]), [1.0])
        self.assertEqual(rewards.format_reward(answer, template_version="v1"), [0.0])

    def test_training_data_and_message_fallback(self):
        sample = {"question": "Where?", "context": [["Source", ["The city is Berlin."]]]}
        for version, template in load_templates().items():
            row = apply_template(sample, template, version)
            self.assertEqual(row["question"], sample["question"])
            self.assertEqual(row["documents"], "1. Source: The city is Berlin.")
            self.assertEqual(rewards.extract_question_documents_from_messages([row["messages"]]),
                             ([row["question"]], [row["documents"]]))
        old = [[{"role": "user", "content": "<question>Q</question><documents>D</documents>"}]]
        score = rewards.judge_overall_consistency_reward([[{"content": "Trace"}]], messages=old)
        self.assertEqual(score, [0.75])
        self.assertIn("<query>\nQ\n</query>", self.create.call_args.kwargs["messages"][0]["content"])

    def test_template_components_and_evaluation_cache_isolation(self):
        train = rewards.judge_overall_consistency_reward
        for version, expected in (("v1", 3 / 4), ("v2", 2 / 3), ("v3", 2 / 3), ("v4", 1 / 2)):
            self.assertEqual(train(["T"], ["Q"], ["D"], template_version=[version]), [expected])
        self.assertEqual(train(["T"], ["Q"], ["D"]), [0.75])
        self.assertEqual(self.create.call_count, 4)
        summary = faith.evaluate_faithfulness([{"question": "Q", "documents": "D", "prediction": "T"}])
        self.assertEqual(self.create.call_count, 5)
        self.assertEqual(summary["component_mean"], 0.75)
        self.assertEqual(summary["strict_pass_rate"], 0)
        self.assertEqual(summary["pass_rate"], 1)
        self.assertEqual(summary["disagreement_count"], 1)
        self.assertEqual(summary["disagreements"][0]["checks"]["evidence_grounded_faithfulness"], 0)

    def test_local_cli_full_trace_and_digest(self):
        row = dict(id="demo", question="Q", documents="D", full_response="<reason>Long</reason>",
                   prediction="SHORT_ANSWER")
        data = (json.dumps(row) + "\r\n\r\n").encode()
        with tempfile.TemporaryDirectory() as path:
            source, output = Path(path) / "results.jsonl", Path(path) / "summary.json"
            source.write_bytes(data)
            with patch.object(sys, "argv", ["faithfulness_eval.py", "--predictions", str(source),
                                            "--template-version", "v1", "--output", str(output)]):
                faith.main()
            summary = json.loads(output.read_text())
        self.assertEqual(summary["predictions_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(summary["num_samples"], 1)
        self.assertEqual(summary["disagreements"][0]["id"], "demo")
        self.assertEqual(summary["judge_mode"], "local")
        self.assertEqual(self.client.call_args.kwargs["base_url"], "http://localhost:8000/v1")
        request = self.create.call_args.kwargs
        self.assertEqual(request["model"], "Qwen/Qwen3-30B-A3B")
        self.assertEqual(request["temperature"], 0)
        self.assertEqual(request["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertIn(row["full_response"], request["messages"][0]["content"])
        self.assertNotIn(row["prediction"], request["messages"][0]["content"])

    def test_incomplete_inputs_fail_before_requests(self):
        for args in [([], [], [], "v1"), (["T"], [""], ["D"], "v1"), (["T"], ["Q"], [" "], "v1"),
                     (["T"], ["Q"], [], "v1"), (["T"], ["Q"], ["D"], "v5")]:
            with self.assertRaises(ValueError):
                rewards.judge_traces(*args)
        with self.assertRaises(ValueError):
            apply_template({"question": "Q", "context": []}, "{query}{docs}", "v1")
        with self.assertRaises(ValueError):
            faith.evaluate_faithfulness([])
        self.create.assert_not_called()

    def test_missing_or_nonbinary_verdict_is_not_scored(self):
        for content in ("<evaluation/>", XML.replace(">1</overall", ">0.5</overall")):
            self.create.return_value = reply(content)
            with self.assertRaisesRegex(RuntimeError, "Missing or non-binary"):
                rewards.judge_traces(["T"], ["Q"], ["D"], "v1")
        self.assertEqual(rewards.get_judge_call_stats(), [])

    def test_nested_verdicts_rejected_even_when_rationale_needs_repair(self):
        for field in ("overall_consistency", "reason_answer_consistency"):
            for extra in (f"<{field}>1</{field}>", f"<{field}>0</{field}>", f"<{field}/>"):
                for text in ("OK", "Unclosed <reason> here"):
                    extra_xml = f"<failure_modes><mode>{extra}</mode></failure_modes><rationale>{text}</rationale>"
                    xml = XML.replace("</evaluation>", extra_xml + "</evaluation>")
                    self.assertEqual(rewards.parse_judge_xml(xml)["failure_modes"], ["parse_error"])
        for nested in ("<wrapper><overall_consistency>1</overall_consistency></wrapper>",
                       "<overall_consistency>1<subfield>0</subfield></overall_consistency>"):
            xml = XML.replace("<overall_consistency>1</overall_consistency>", nested)
            self.assertEqual(rewards.parse_judge_xml(xml)["failure_modes"], ["parse_error"])

    def test_quoted_scores_do_not_contribute_to_verdict(self):
        quote = "<overall_consistency>0</overall_consistency>"
        self.assertNotIn("overall_consistency", rewards.parse_judge_xml(f"<rationale>{quote}</rationale>"))
        for text in (f"Quoted {quote}", f"Quoted {quote} under <reason> & <doc [3]>"):
            xml = XML.replace("</evaluation>", f"<rationale>{text}</rationale></evaluation>")
            result = rewards.parse_judge_xml(xml)
            self.assertEqual(result["overall_consistency"], 1)
            self.assertEqual(result["rationale"], text)
            missing = xml.replace("<overall_consistency>1</overall_consistency>", "")
            self.assertNotIn("overall_consistency", rewards.parse_judge_xml(missing))

    def test_direct_client_and_mode_switch_follow_yaml_defaults(self):
        config = dict(mode="volcengine", volcengine_model="ark-model", api_model="qwen3-test",
                      volcengine_base="https://ark.example/v3", batch_reward_workers=3)
        os.environ.pop("VOLC_API_BASE", None)
        with patch.object(rewards, "load_config", return_value=config), \
                patch.object(rewards, "_load_dotenv_if_present"), \
                patch.multiple(rewards, _judge_model=None, _batch_reward_workers=None), \
                patch.dict(os.environ, VOLCENGINE="test", QWEN_API_KEY="test"):
            rewards.judge_traces(["T"], ["Q"], ["D"], "v1")
            self.assertEqual(rewards._judge_mode, "volcengine")
            self.assertEqual(rewards._batch_reward_workers, 3)
            self.assertEqual(self.client.call_args.kwargs["base_url"], "https://ark.example/v3")
            self.assertEqual(self.create.call_args.kwargs["model"], "ark-model")
            rewards.set_judge_mode("api")
            rewards.judge_traces(["T"], ["Q"], ["D"], "v1")
            self.assertEqual(self.create.call_args.kwargs["model"], "qwen3-test")
            self.assertEqual(self.create.call_args.kwargs["extra_body"], {"enable_thinking": False})
            rewards.set_judge_model("training-model")
            self.assertEqual(rewards.get_judge_model(), "training-model")

    def test_evaluation_cli_overrides_environment_and_yaml(self):
        config = dict(mode="api", model="served-model", port=8081)
        with tempfile.TemporaryDirectory() as path, patch.object(rewards, "load_config", return_value=config):
            source, output = Path(path) / "input.jsonl", Path(path) / "audit.json"
            source.write_text(json.dumps(dict(question="Q", documents="D", full_response="Trace")) + "\n")
            args = ["evaluate", "--predictions", str(source), "--output", str(output)]
            with patch.object(sys, "argv", args), self.assertRaises(SystemExit):
                faith.main()  # Hosted evaluation needs an explicit model ID.
            self.client.assert_not_called()
            with patch.dict(os.environ, JUDGE_MODE="local"), patch.object(sys, "argv", args):
                faith.main()
            self.assertEqual(self.client.call_args.kwargs["base_url"], "http://localhost:8081/v1")
            self.assertEqual(json.loads(output.read_text())["judge_model"], "served-model")
            args.extend(["--judge-mode", "local", "--judge-model", "cli-model", "--judge-url", "http://cli/v1"])
            with patch.dict(os.environ, JUDGE_MODE="volcengine", LOCAL_JUDGE_URL="http://env/v1"), \
                    patch.object(sys, "argv", args):
                faith.main()
            self.assertEqual(self.client.call_args.kwargs["base_url"], "http://cli/v1")
            self.assertEqual(json.loads(output.read_text())["judge_model"], "cli-model")
            self.assertEqual(json.loads(output.read_text())["judge_mode"], "local")

    def test_training_preflight_and_worker_agree_on_mode(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            shutil.copytree(root / "src", sandbox / "src", ignore=shutil.ignore_patterns("__pycache__"))
            for script in ("scripts/python_env.sh", "scripts/train/grpo.sh"):
                (sandbox / script).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(root / script, sandbox / script)
            (sandbox / "openai.py").write_text("OpenAI = BadRequestError = None\n")
            (sandbox / "src/craft/run_grpo.py").write_text(
                'import os\nprint("worker", os.getenv("JUDGE_MODE"), os.getenv("LOCAL_JUDGE_URL"))\n')
            (sandbox / "cfg").mkdir()
            (sandbox / "prompts.jsonl").touch()
            trainer = sandbox / "cfg/train.yaml"
            profile = ("dataset: prompts.jsonl\ntemplate_version: v1\njudge_model: profile-id\n"
                       "reward_funcs: [judge_overall_consistency_reward]\n")
            trainer.write_text(profile)
            judge = sandbox / "cfg/judge.yaml"
            judge.write_text("mode: api\nport: 8123\n")

            def run(*args):
                return subprocess.run(
                    ["bash", "scripts/train/grpo.sh", "--config-name", "train", "--gpus", "1", *args],
                    cwd=sandbox, env={**os.environ, "PYTHON": sys.executable, "TEMPLATE_VERSION": ""},
                    text=True, capture_output=True, timeout=20,
                )

            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("worker api None", result.stdout)
            with patch.dict(os.environ, JUDGE_MODE="volcengine"):
                self.assertIn("worker volcengine None", run().stdout)
                result = run("--judge-mode", "local", "--skip-judge-check")
                self.assertIn("worker local http://localhost:8123/v1", result.stdout, result.stderr)
            judge.write_text("mode: unknown\n")
            self.assertIn("Unknown judge mode", run().stderr)
            trainer.write_text(profile.replace("v1", "v5"))
            self.assertIn("v5 cannot use a judge", run().stderr)
            trainer.write_text("dataset: prompts.jsonl\ntemplate_version: v5\nreward_funcs: [accuracy_reward]\n")
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("skipping judge server check", result.stdout)
