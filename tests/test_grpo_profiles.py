"""Check the GRPO profiles without downloading models or starting training."""

import unittest
from pathlib import Path

from src.utils import CFG_DIR, load_config


class GRPOProfileTests(unittest.TestCase):
    def test_dataset_matches_template(self):
        for path in sorted(Path(CFG_DIR).glob('grpo*.yaml')):
            with self.subTest(profile=path.stem):
                config = load_config(path.stem)
                version = config['template_version']
                self.assertIn(version, ('v1', 'v2', 'v3', 'v4', 'v5'))
                self.assertEqual(config['dataset'], f'data/train/grpo/grpo_20000_{version}_messages.jsonl')
                self.assertEqual(len(config['reward_funcs']), len(config['reward_weights']))

    def test_paper_profiles(self):
        sizes = {'0p5b': '0.5B', '1p5b': '1.5B', '3b': '3B', '7b': '7B'}
        for size, model in sizes.items():
            for version in ('v1', 'v2', 'v3', 'v4', 'v5'):
                name = f'grpo_{size}_{version}_20k_full_8gpu_offline'
                with self.subTest(profile=name):
                    config = load_config(name)
                    self.assertEqual(config['model'], f'Qwen/Qwen2.5-{model}-Instruct')
                    self.assertEqual(config['template_version'], version)
                    # Appendix A, Table 4. The 7B runs use a different rate and output budget.
                    self.assertEqual(config['per_device_train_batch_size'], 8)
                    self.assertEqual(config['gradient_accumulation_steps'], 16)
                    self.assertEqual(config['learning_rate'], 3e-6 if size == '7b' else 5e-6)
                    self.assertEqual(config['lr_scheduler_type'], 'cosine')
                    self.assertEqual(config['warmup_ratio'], 0.1)
                    self.assertEqual(config['epsilon'], 0.2)
                    self.assertEqual(config['beta'], 0.04)
                    self.assertTrue(config['bf16'])
                    self.assertEqual(config['torch_dtype'], 'bfloat16')
                    self.assertEqual(config['attn_impl'], 'flash_attn')
                    self.assertEqual(config['vllm_max_model_len'], 8192)
                    self.assertEqual(config['max_length'], 8192)
                    self.assertEqual(config['num_generations'], 8)
                    self.assertEqual(config['max_completion_length'], 512 if size == '7b' else 256)
                    self.assertEqual(config['max_new_tokens'], config['max_completion_length'])

                    # Four policy GPUs process 512 completions per optimizer step.
                    batch = 4 * config['per_device_train_batch_size'] * config['gradient_accumulation_steps']
                    self.assertEqual(batch, 512)
                    self.assertEqual(config['max_steps'], 20_000 // (batch // config['num_generations']))

                    rewards = ['format_reward', 'accuracy_reward']
                    if version != 'v5':
                        rewards.append('judge_overall_consistency_reward')
                    if version in ('v1', 'v2'):
                        rewards.append('relevance_reward')
                    self.assertEqual(config['reward_funcs'], rewards)
                    self.assertEqual(config['reward_weights'], [1.0] * len(rewards))
                    judge_model = load_config('judge')['model'] if version != 'v5' else None
                    self.assertEqual(config.get('judge_model'), judge_model)
