"""Offline checks for supervised data, shell launchers and rejection sampling."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.preprocess import generate_grpo_data
from scripts.preprocess.generate_grpo_data import apply_template, load_templates
from scripts.preprocess.prepare_sft_data import prepare
from scripts.rscraft import sample_candidates, score_candidates, select_best, stage_e_eval
from src.craft import run_grpo, run_sft
from src.train.grpo_trainer import GRPOTrainer
from src.train.sft_trainer import SFTTrainer, validate_dataset
from src.utils import load_config


ROOT = Path(__file__).resolve().parents[1]
TRACE = '<plan>Identify capital.</plan><gold_docs>[1]</gold_docs><reason>Doc 1.</reason><answer>Paris</answer>'


def run_cli(module, *args):
    with patch.object(sys, 'argv', [module.__name__, *map(str, args)]):
        module.main()


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts = self.root / 'prompts.jsonl'
        self.demos = self.root / 'demo.jsonl'
        self.sft = self.root / 'supervised.jsonl'
        self.sample = {
            'id': 'p1', 'question': 'Capital of France?', 'answers': ['Paris'],
            'contexts': [{'title': 'France', 'content': 'Paris.', 'is_supporting': True}],
        }
        self.record = apply_template(self.sample, load_templates()['v1'], 'v1')
        self.prompts.write_text(json.dumps(self.record) + '\n')
        self.demo = {'id': 'p1', 'template_version': 'v1', 'assistant': TRACE}
        self.demos.write_text(json.dumps(self.demo) + '\n')

    def test_console_exit_status(self):
        for entry, cls in [(run_grpo, 'GRPOTrainer'), (run_sft, 'SFTTrainer')]:
            with patch.object(entry, cls) as trainer, patch.object(sys, 'argv', ['craft']):
                trainer.return_value.run.return_value = {'step': 1}
                self.assertIsNone(entry.main())
                trainer.return_value.run.side_effect = RuntimeError("Training failed")
                with self.assertRaisesRegex(RuntimeError, "Training failed"):
                    entry.main()

    def test_intermediate_file_must_match_requested_sample_count(self):
        source = self.root / 'intermediate.jsonl'
        source.write_text(json.dumps(self.sample) + '\n\n')
        output = self.root / 'generated'
        args = ['--intermediate-file', source, '--output-dir', output, '--versions', 'v1']
        with patch.object(sys, 'stderr', StringIO()) as errors, self.assertRaises(SystemExit) as exc:
            run_cli(generate_grpo_data, *args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn('Requested 20000 training examples, found 1', errors.getvalue())
        self.assertFalse(output.exists())
        run_cli(generate_grpo_data, *args, '--samples', 1)
        self.assertEqual(json.loads((output / 'grpo_1_v1_messages.jsonl').read_text()), self.record)

    def test_grpo_resume_requires_explicit_config(self):
        old = self.root / 'checkpoint-123'
        old.mkdir()
        trainer = GRPOTrainer('unused', {'format_reward': float})
        data = dict(output_dir=str(self.root), reward_funcs=['format_reward'])
        modules = {
            'swift.pipelines': SimpleNamespace(rlhf_main=lambda args: args),
            'swift.arguments': SimpleNamespace(RLHFArguments=SimpleNamespace),
        }
        with patch.dict(sys.modules, modules), patch.object(trainer, 'setup_environment'):
            with patch.object(trainer, 'load_config', return_value=data.copy()):
                args = trainer.run()
                self.assertFalse(hasattr(args, 'resume_from_checkpoint'))
                self.assertEqual(args.reward_funcs, [float])
            with patch.object(trainer, 'load_config', return_value=dict(data, resume_from_checkpoint=str(old))):
                self.assertEqual(trainer.run().resume_from_checkpoint, str(old))

    def test_join_and_resolve_version(self):
        prepare(self.prompts, self.demos, self.sft, 'v1', 1)
        self.assertEqual(json.loads(self.sft.read_text())['messages'][-1]['content'], TRACE)
        with self.assertRaisesRegex(ValueError, 'assistant'):
            validate_dataset(self.prompts, 'v1')
        with self.assertRaisesRegex(ValueError, 'expected template v3'):
            validate_dataset(self.sft, 'v3')
        with patch.dict(os.environ, CRAFT_SFT_DATASET=str(self.sft),
                        CRAFT_TEMPLATE_VERSION='v1', CRAFT_SFT_MODEL='served-model'):
            cfg = SFTTrainer('sft').load_config()
        self.assertEqual((cfg['dataset'], cfg['model']), (str(self.sft), 'served-model'))
        self.assertEqual((cfg['learning_rate'], cfg['num_train_epochs']), (2e-5, 3))
        self.assertEqual(cfg['eval_strategy'], 'no')
        self.assertEqual(load_config('sft_rscraft')['eval_strategy'], 'no')
        with patch.dict(os.environ, CRAFT_SFT_DATASET='', CRAFT_TEMPLATE_VERSION='v4'):
            with self.assertRaisesRegex(FileNotFoundError, 'sft_20000_v4_messages'):
                SFTTrainer('sft', str(self.root)).load_config()

    def test_rscraft_sft_passes_fsdp_file_to_swift(self):
        prepare(self.prompts, self.demos, self.sft, 'v1', 1)
        modules = {
            'swift.pipelines': SimpleNamespace(sft_main=lambda args: args),
            'swift.arguments': SimpleNamespace(SftArguments=SimpleNamespace),
        }
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, CRAFT_TEMPLATE_VERSION='v1', CRAFT_SFT_DATASET=str(self.sft)
        ):
            os.environ.pop('FSDP_STATE_DICT_TYPE', None)
            args = SFTTrainer('sft_rscraft').run()
            self.assertFalse(hasattr(args, 'fsdp_config'))
            fsdp = json.loads(Path(args.fsdp).read_text())
            self.assertEqual(fsdp['fsdp'], 'full_shard auto_wrap')
            settings = fsdp['fsdp_config']
            self.assertEqual(settings['fsdp_version'], 2)
            self.assertEqual(settings['transformer_layer_cls_to_wrap'], ['Qwen2DecoderLayer'])
            self.assertEqual(settings['state_dict_type'], 'FULL_STATE_DICT')
            self.assertEqual(os.environ['FSDP_STATE_DICT_TYPE'], settings['state_dict_type'])

    def test_invalid_demonstrations_do_not_replace_prior_output(self):
        self.sft.write_text('existing file')
        for change in ({'id': 'other'}, {'template_version': 'v2'}, {'assistant': ' '},
                       {'assistant': '<answer>Paris</answer>'}):
            self.demos.write_text(json.dumps({**self.demo, **change}) + '\n')
            with self.assertRaises(ValueError):
                prepare(self.prompts, self.demos, self.sft, 'v1', 1)
        self.demos.write_text((json.dumps(self.demo) + '\n') * 2)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            prepare(self.prompts, self.demos, self.sft, 'v1', 2)
        self.assertEqual(self.sft.read_text(), 'existing file')

    @patch.object(sample_candidates, 'check_server', return_value=True)
    @patch.object(sample_candidates, 'OpenAI')
    def test_sample_score_select_and_resume(self, client, _server):
        candidates = self.root / 'candidates.jsonl'
        scored = self.root / 'scored.jsonl'
        cfg = load_config('rscraft')
        self.assertEqual(cfg['selected_path'], load_config('sft_rscraft')['dataset'])
        api = client.return_value
        api.models.list.return_value.data = [
            SimpleNamespace(id='wrong'), SimpleNamespace(id=cfg['base_model']),
        ]
        with self.assertRaisesRegex(ValueError, 'Expected model'):
            sample_candidates.resolve_model_name(api, 'missing')
        create = api.chat.completions.create
        create.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content=trace))
            for trace in ['malformed', TRACE, TRACE.replace('Paris', 'Rome'), '']
        ]
        args = ['--input', self.prompts, '--output', candidates]
        run_cli(sample_candidates, *args)
        run_cli(sample_candidates, *args)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.kwargs['model'], cfg['base_model'])
        self.assertEqual(create.call_args.kwargs['n'], 4)
        self.assertEqual(json.loads(candidates.with_suffix('.sessions.jsonl').read_text())['rows_processed'], 1)
        with self.assertRaisesRegex(ValueError, 'stale'):
            run_cli(sample_candidates, *args, '--n', 2)
        verdict = {'checks': {'plan_reason_consistency': 1, 'receipt_reason_consistency': 1,
                              'reason_answer_consistency': 0, 'evidence_grounded_faithfulness': 0},
                   'component_mean': .5, 'overall_consistency': 1, 'strict_overall_consistency': 0}
        with patch.object(score_candidates, 'configure_judge'), \
                patch.object(score_candidates, 'judge_traces', return_value=[verdict, verdict]) as judge:
            run_cli(score_candidates, '--input', candidates, '--output', scored)
        self.assertEqual(judge.call_args.kwargs['question'], ['Capital of France?'] * 2)
        self.assertFalse(judge.call_args.kwargs['use_cache'])
        run_cli(select_best, '--input', scored, '--output', self.sft)
        record = json.loads(self.sft.read_text())
        self.assertEqual(record['messages'][-1]['content'], TRACE)
        self.assertEqual(record['selected_scores']['R_faith'], .5)
        self.assertEqual(record['selected_scores']['R_total'], .875)
        self.assertEqual(record['judge_breakdown']['overall_consistency'], 1)
        self.assertEqual(record['judge_breakdown']['strict_overall_consistency'], 0)
        self.assertEqual(validate_dataset(self.sft, 'v1'), 1)

    @patch.object(stage_e_eval.subprocess, 'run')
    def test_audit_uses_exact_current_run(self, runner):
        out = self.root / 'results dir'
        stage_e_eval.evaluate('musique', out, 'model-id', 2, 'judge-id', 'http://localhost:8000/v1')
        calls = [call.args[0] for call in runner.call_args_list]
        self.assertIn('model-id', calls[0])
        self.assertIn(str(out / 'run_01/results.jsonl'), calls[1])
        self.assertIn(str(out / 'run_02/results.jsonl'), calls[2])
        self.assertEqual(Path(calls[-1][1]).name, 'aggregate_faithfulness.py')
        self.assertTrue(all(call.kwargs['check'] for call in runner.call_args_list))

    def test_no_judge_comment_and_training_failure(self):
        for rel in ('scripts/python_env.sh', 'scripts/train/grpo.sh',
                    'scripts/baseline/run_grpo_no_judge_baseline.sh', 'src/utils/configs.py',
                    'src/utils/__init__.py'):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / rel, path)
        (self.root / 'src/__init__.py').touch()
        (self.root / 'cfg').mkdir()
        (self.root / 'cfg/test.yaml').write_text(
            'dataset: prompts.jsonl\ntemplate_version: v1\nreward_funcs: [accuracy_reward]\n'
            '# judge_overall_consistency_reward deliberately omitted\n')
        (self.root / 'src/craft').mkdir()
        (self.root / 'src/craft/run_grpo.py').write_text('raise SystemExit(17)\n')
        result = subprocess.run(
            ['bash', 'scripts/baseline/run_grpo_no_judge_baseline.sh', '--config', 'test', '--gpus', '1'],
            cwd=self.root, env={**os.environ, 'PYTHON': sys.executable, 'TEMPLATE_VERSION': 'v1'},
            text=True, capture_output=True,
        )
        self.assertIn('skipping judge server check', result.stdout, result.stderr)
        self.assertEqual(result.returncode, 17, result.stderr)
