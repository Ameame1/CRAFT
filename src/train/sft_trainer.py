"""Supervised fine-tuning on CRAFT chat records with assistant demonstrations."""

import json
import os
from pathlib import Path

from src.eval.metrics import FORMAT_CHECKERS, extract_answer, valid_demonstration_format
from src.utils import load_config, setup_training_env


def validate_record(row, version, location):
    """Check the actual conversation before passing it to either SFT backend."""
    messages = row.get('messages')
    if (not isinstance(messages, list) or
            not all(isinstance(m, dict) and isinstance(m.get('content'), str)
                    and m['content'].strip() for m in messages) or
            [m.get('role') for m in messages] not in (
                ['user', 'assistant'], ['system', 'user', 'assistant'])):
        raise ValueError(f'{location} requires a user prompt and a nonempty assistant demonstration')
    if row.get('template_version') != version:
        raise ValueError(f'{location} expected template {version}')
    answer = messages[-1]['content'].strip()
    if not valid_demonstration_format(answer, version) or not extract_answer(answer).strip():
        raise ValueError(f'{location} invalid {version} assistant demonstration')
    identifier = row.get('id')
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError(f'{location} missing training ID')
    return identifier


def validate_dataset(path, version, expected_count=None):
    """Reject prompt-only data, mixed templates and duplicate IDs before training."""
    seen = set()
    with Path(path).open(encoding='utf-8') as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            key = validate_record(json.loads(line), version, f'{path}:{i}')
            if key in seen:
                raise ValueError(f'{path}:{i} duplicate ID {key}')
            seen.add(key)
    if not seen or (expected_count is not None and len(seen) != expected_count):
        raise ValueError(f'{path} expected {expected_count or "at least one"} records, got {len(seen)}')
    return len(seen)


class SFTTrainer:
    """Resolve the same input for the shell launcher and Python entry point."""

    def __init__(self, config_name: str, project_root: str = None):
        self.config_name = config_name
        self.project_root = project_root or str(Path(__file__).resolve().parents[2])

    def setup_environment(self):
        setup_training_env(self.project_root)

    def load_config(self):
        config = load_config(self.config_name)
        if not config:
            raise ValueError(f'Failed to load config: {self.config_name}')
        version = os.environ.get('CRAFT_TEMPLATE_VERSION', 'v1')
        if version not in FORMAT_CHECKERS:
            raise ValueError(f'Unsupported template {version}')
        if self.config_name == 'sft_rscraft' and version != 'v1':
            raise ValueError('The RS-CRAFT profile uses v1')
        custom_data = os.environ.get('CRAFT_SFT_DATASET')
        path = custom_data or config['dataset'].replace('{version}', version)
        path = Path(self.project_root) / path
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing {path}. Prepare supervised examples with '
                'scripts/preprocess/prepare_sft_data.py or specify --dataset.'
            )
        expected = 20000 if self.config_name == 'sft' and not custom_data else None
        count = validate_dataset(path, version, expected)
        config['dataset'] = str(path)
        config['output_dir'] = config['output_dir'].replace('{version}', version)
        config['model'] = os.environ.get('CRAFT_SFT_MODEL') or config['model']
        print(f"SFT {config['model']} {version} using {count} demonstrations from {path}")
        return config

    def run(self):
        self.setup_environment()
        config = self.load_config()
        fsdp = config.get('fsdp')
        if isinstance(fsdp, str) and fsdp.endswith('.json'):
            path = Path(self.project_root) / fsdp
            config['fsdp'] = str(path)
            # Accelerate reads the checkpoint format from the environment.
            options = json.loads(path.read_text(encoding='utf-8')).get('fsdp_config', {})
            if options.get('state_dict_type'):
                os.environ.setdefault('FSDP_STATE_DICT_TYPE', options['state_dict_type'])
        from swift.pipelines import sft_main
        from swift.arguments import SftArguments

        return sft_main(SftArguments(**config))
