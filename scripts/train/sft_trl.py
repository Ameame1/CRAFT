#!/usr/bin/env python3
"""Optional TRL SFT on filtered v1 traces. Run scripts/train/sft_trl.sh."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.train.sft_trainer import validate_dataset
from datasets import load_dataset
from transformers import AutoTokenizer

from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)


def main():
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_config = parser.parse_args_and_config()

    validate_dataset(script_args.dataset_name, "v1")
    quantization_config = get_quantization_config(model_config)
    # Use a serializable dtype for TRL argument logging.
    dtype = getattr(model_config, "dtype", None) or getattr(model_config, "torch_dtype", None)
    dtype_str = str(dtype or "bfloat16").replace("torch.", "")
    model_kwargs = dict(
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
        attn_implementation=model_config.attn_implementation,
        dtype=dtype_str,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    training_args.model_init_kwargs = model_kwargs

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
        use_fast=True,
    )
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=script_args.dataset_name)
    train_size = len(dataset["train"])
    if train_size < 5000:
        dataset = dataset["train"].train_test_split(test_size=0.1, seed=training_args.seed)
    else:
        dataset = dataset["train"].train_test_split(test_size=500, seed=training_args.seed)
    print(f"train dataset size: {len(dataset['train'])}")
    print(f"test dataset size : {len(dataset['test'])}")

    trainer = SFTTrainer(
        model=model_config.model_name_or_path,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
        peft_config=get_peft_config(model_config),
    )

    trainer.train()

    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    main()
