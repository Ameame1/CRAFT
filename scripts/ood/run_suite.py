"""Run auxiliary benchmarks in a fresh directory against one verified model."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

if __package__:
    from .v1_data import DATASETS, ROOT, TF_DEFAULTS
else:
    from v1_data import DATASETS, ROOT, TF_DEFAULTS


def check_lengths(path, tokenizer, limit, max_new_tokens):
    """Fail before generation rather than pruning examples or clipping evidence."""
    digest = hashlib.sha256()
    ids = set()
    with path.open("rb") as src:
        for line in src:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            uid = row.get("id")
            if type(uid) not in (int, str) or not str(uid).strip() or uid in ids:
                raise ValueError(f"{path}: missing or duplicate example ID {uid!r}")
            if row.get("template_version") != "v1":
                raise ValueError(f"{path} sample {uid}: expected v1")
            ids.add(uid)
            prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
            required = len(prompt) + max_new_tokens
            if required > limit:
                raise ValueError(f"{path} sample {row['id']} needs {required} tokens including output "
                                 f"budget, limit {limit}. Use an appropriate model/context setting "
                                 "or a separately documented passage set.")
    if not ids:
        raise ValueError(f"Empty dataset: {path}")
    return {"count": len(ids), "sha256": digest.hexdigest()}


def dataset_paths(root, mode, datasets):
    names = datasets or (TF_DEFAULTS if mode == "tf" else DATASETS[mode])
    if len(names) != len(set(names)) or not set(names).issubset(DATASETS[mode]):
        raise ValueError(f"Expected unique datasets from {DATASETS[mode]}")
    files = {name: root / "data" / f"test_{mode}" / f"{name}_v1.jsonl" for name in names}
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


@contextmanager
def local_server(model, limit, directory):
    import requests

    devices = os.getenv("CUDA_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3"
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model,
        "--host", host, "--port", str(port), "--dtype", "bfloat16",
        "--tensor-parallel-size", str(len(devices.split(","))), "--max-model-len", str(limit),
        "--enable-prefix-caching",
    ]
    log = directory / "server.log"
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=environment)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited early. See {log}")
                try:
                    response = requests.get(f"http://{host}:{port}/v1/models", timeout=5)
                    response.raise_for_status()
                except requests.RequestException:
                    time.sleep(2)
                    continue
                if model not in [r["id"] for r in response.json()["data"]]:
                    raise ValueError(f"The new server does not expose {model}")
                yield dict(os.environ, VLLM_HOST=f"http://{host}", VLLM_PORT=str(port))
                return
            raise TimeoutError(f"Timed out starting server. See {log}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def evaluate(files, model, output, inputs, env):
    for name, path in files.items():
        dest = output / name
        if dest.exists():
            raise FileExistsError(dest)
        subprocess.run([
            sys.executable, str(ROOT / "src/craft/run_eval.py"), "--dataset", str(path),
            "--version", "v1", "--model", model, "--output-dir", str(dest),
        ], cwd=ROOT, check=True, env=env)
        summary = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        if (summary["model"] != model or Path(summary["dataset"]).resolve() != path.resolve()
                or summary["num_samples"] != inputs[name]["count"] or summary["template_version"] != "v1"
                or summary["dataset_sha256"] != inputs[name]["sha256"]):
            raise ValueError(f"{dest}: wrong model, dataset, sample count, template or input digest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=DATASETS)
    parser.add_argument("model")
    parser.add_argument("tag", help="New run name under data/results/ood or data/results/tf")
    parser.add_argument("datasets", nargs="*", help="Optional subset, e.g. multihoprag")
    parser.add_argument("--max-model-len", type=int, default=int(os.getenv("MAX_MODEL_LEN", "16384")))
    parser.add_argument("--check-only", action="store_true",
                        help="Check input lengths with the model tokenizer, without starting vLLM")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-][\w.-]*", args.tag):
        parser.error("Use a simple run name, without a directory path")
    files = dataset_paths(ROOT, args.mode, [n for part in args.datasets for n in part.split()])
    output = ROOT / "data" / "results" / args.mode / args.tag
    if not args.check_only and output.exists():
        raise FileExistsError(f"Choose a new run name. {output} already exists")

    from transformers import AutoTokenizer
    import yaml

    config = yaml.safe_load((ROOT / "cfg/eval.yaml").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = {name: check_lengths(path, tokenizer, args.max_model_len, config["max_new_tokens"])
              for name, path in files.items()}
    print(f"Checked {inputs} with the tokenizer for {args.model}")
    if args.check_only:
        return
    output.mkdir(parents=True, exist_ok=False)
    with local_server(args.model, args.max_model_len, output) as env:
        evaluate(files, args.model, output, inputs, env)
    (output / "completed.json").write_text(
        json.dumps({"model": args.model, "inputs": inputs}, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {output}")


if __name__ == "__main__":
    main()
