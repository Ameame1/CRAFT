"""Prepare one CRAFT release for local Transformers or vLLM inference."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "Ameame1002/CRAFT"
REVISION = "c96b98762586c6d0b9a6497bd63610b8cf1f4748"
SHARDS = {"0.5B": 1, "1.5B": 1, "3B": 2, "7B": 4}
BASE_FILES = ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "LICENSE")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def index_weights(directory, filenames):
    """Read only the safetensors headers, without allocating model tensors."""
    weight_map = {}
    total_size = 0
    for name in filenames:
        path = directory / name
        with safe_open(path, framework="np") as shard:
            keys = shard.keys()
            if not keys or weight_map.keys() & set(keys):
                raise ValueError(f"Empty shard or duplicate tensors in {name}")
            weight_map.update(dict.fromkeys(keys, name))
        with path.open("rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
        total_size += path.stat().st_size - 8 - header_size
    if len(filenames) > 1:
        write_json(directory / "model.safetensors.index.json", {
            "metadata": {"total_size": total_size}, "weight_map": weight_map,
        })


def prepare(name, output_root):
    scale, variant = name.split("_")
    config = json.loads((ROOT / "cfg" / "inference" / f"{scale}.json").read_text(encoding="utf-8"))
    base = config["base_model"]
    target = output_root / name
    if target.exists():
        raise FileExistsError(f"{target} already exists. Choose a different --output-root.")
    output_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root) as tmp:
        directory = Path(tmp) / name
        directory.mkdir()
        for filename in BASE_FILES:
            path = hf_hub_download(base, filename, revision=config["base_revision"], local_dir=tmp)
            Path(path).rename(directory / filename)
        tokenizer = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
        (directory / "chat_template.jinja").write_text(tokenizer["chat_template"], encoding="utf-8")
        for filename, data in config["v5" if variant == "v5" else "v1-v4"].items():
            path = directory / filename
            if filename == "tokenizer.json":
                # Preserve the left padding used by the smaller v5 checkpoints.
                data = {**json.loads(path.read_text(encoding="utf-8")), **data}
            write_json(path, data)

        notice = (
            "Built with Qwen\n"
            f"Base model: https://huggingface.co/{base}\n"
            f"Modified model: CRAFT {scale} {variant}\n\n"
            "The CRAFT authors modified the base model weights through GRPO fine-tuning.\n"
            "The accompanying LICENSE contains the upstream terms for this model size.\n"
        )
        if scale == "3B":
            notice = ("Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, "
                      "Copyright (c) Alibaba Cloud. All Rights Reserved.\n\n") + notice
        (directory / "Notice").write_text(notice, encoding="utf-8")

        count = SHARDS[scale]
        filenames = ["model.safetensors"] if count == 1 else [
            f"model-{i:05d}-of-{count:05d}.safetensors" for i in range(1, count + 1)
        ]
        for shard in filenames:
            hf_hub_download(WEIGHTS, f"{name}/{shard}", revision=REVISION, local_dir=tmp)
        index_weights(directory, filenames)
        directory.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[f"{size}_v{i}" for size in SHARDS for i in range(1, 6)])
    parser.add_argument("--output-root", type=Path, default=ROOT / "models" / "CRAFT")
    args = parser.parse_args()
    print(prepare(args.name, args.output_root))


if __name__ == "__main__":
    main()
