"""
CRAFT GRPO Trainer.

Provides a reusable GRPO training class that handles environment setup,
config loading, and training with custom reward functions.
"""

import os


class GRPOTrainer:
    """
    GRPO trainer that handles environment setup, config loading, and training.

    Uses ms-swift for Group Relative Policy Optimization training.
    """

    def __init__(self, config_name: str, reward_func_map: dict, project_root: str = None):
        """
        Initialize GRPO trainer.

        Args:
            config_name: Name of the config file (without .yaml extension)
            reward_func_map: Dictionary mapping reward function names to callables
            project_root: Path to project root (auto-detected if not provided)
        """
        self.config_name = config_name
        self.reward_func_map = reward_func_map

        # Auto-detect project root if not provided
        if project_root is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.project_root = os.path.dirname(os.path.dirname(script_dir))
        else:
            self.project_root = project_root

    def setup_environment(self):
        """Set up training environment variables and paths."""
        from src.utils import setup_training_env
        setup_training_env(self.project_root)

    def load_config(self):
        """Load training configuration from YAML file."""
        from src.utils import load_config
        config = load_config(self.config_name)
        if not config:
            raise ValueError(f"Failed to load config: {self.config_name}")
        return config

    def prepare_reward_functions(self, config: dict) -> dict:
        """
        Extract and prepare reward functions from config.

        Args:
            config: Configuration dictionary

        Returns:
            Updated config with reward functions replaced by callables
        """
        # Extract reward function configuration
        reward_func_names = config.pop('reward_funcs', None)
        reward_weights = config.pop('reward_weights', None)

        # Replace string names with actual callables
        if reward_func_names:
            config['reward_funcs'] = [
                self.reward_func_map[name] for name in reward_func_names
            ]

        if reward_weights:
            config['reward_weights'] = reward_weights

        return config

    def run(self):
        """
        Run GRPO training.

        Returns:
            Training result from rlhf_main
        """
        # Setup environment
        self.setup_environment()

        # Load config
        config = self.load_config()

        # Prepare reward functions
        config = self.prepare_reward_functions(config)

        # A directory may contain runs with different samples or reward settings.
        # Swift resumes only when the chosen profile specifies resume_from_checkpoint.
        # Configure CRAFT-specific settings separately from RLHFArguments.
        unsupported_params = ['batch_reward_workers', 'judge_model', 'template_version']
        custom_config = {k: config.pop(k) for k in unsupported_params if k in config}

        from src.rewards.craft_rewards import (
            set_batch_reward_workers, set_judge_model, set_template_version,
        )
        if 'batch_reward_workers' in custom_config:
            set_batch_reward_workers(custom_config['batch_reward_workers'])
        if 'judge_model' in custom_config:
            set_judge_model(custom_config['judge_model'])
        if 'template_version' in custom_config:
            set_template_version(custom_config['template_version'])

        # Import Swift RLHF (ms-swift 4.x layout)
        from swift.pipelines import rlhf_main
        from swift.arguments import RLHFArguments

        # Create RLHFArguments directly from config
        args = RLHFArguments(**config)

        return rlhf_main(args)
