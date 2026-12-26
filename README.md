<p align="center">
  <img src="https://raw.githubusercontent.com/Ameame1/CRAFT/main/docs/assets/craft-logo.svg" alt="CRAFT: linked evidence and verified reasoning" width="420">
</p>

<h1 align="center">Does Faithfulness-Guided Alignment Hurt Accuracy?<br>Unlocking Accurate and Faithful Post-Retrieval Reasoning</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2602.01348"><img src="https://img.shields.io/badge/arXiv-2602.01348-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="arXiv paper"></a>
  <a href="https://aclanthology.org/2026.emnlp-main.1447/"><img src="https://img.shields.io/badge/EMNLP_2026-Main-108a96?style=flat-square" alt="EMNLP 2026 Main Conference"></a>
  <a href="https://ameame1.github.io/CRAFT/"><img src="https://img.shields.io/badge/Page-108a96?style=flat-square&amp;logo=githubpages&amp;logoColor=white" alt="Project page"></a>
  <a href="https://github.com/Ameame1/CRAFT"><img src="https://img.shields.io/badge/Code-29233f?style=flat-square&amp;logo=github&amp;logoColor=white" alt="GitHub code"></a>
  <a href="https://huggingface.co/Ameame1002/CRAFT"><img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=171717" alt="Hugging Face model weights"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/BibTeX-d6336c?style=flat-square" alt="Citation"></a>
</p>

<p align="center"><b>Structured traces. Rule-based rewards. Semantic faithfulness audits.</b></p>

<p align="center"><a href="#overview">Overview</a> &middot; <a href="#models">Models</a> &middot; <a href="#installation">Quick Start</a> &middot; <a href="#evaluation">Evaluation</a></p>

## News

Published in the **EMNLP 2026 Main Conference**.
[ACL Anthology](https://aclanthology.org/2026.emnlp-main.1447/) ·
[Paper (PDF)](https://aclanthology.org/2026.emnlp-main.1447.pdf) ·
[DOI](https://doi.org/10.18653/2026.emnlp-main.1447)

## Overview

CRAFT is a GRPO framework for structured, machine-auditable post-retrieval
reasoning in multi-hop question answering. Its central research question is
whether faithfulness-guided alignment can unlock task-specific reasoning
capacity without sacrificing answer accuracy.

CRAFT trains a policy to produce structured reasoning traces over fixed retrieved
documents. Its objective combines format compliance, answer correctness, citation
validity, and judge-based semantic faithfulness. Five trace variants expose a
capacity-dependent trade-off between auditability and learnability.

<p align="center">
  <a href="https://raw.githubusercontent.com/Ameame1/CRAFT/main/docs/assets/craft-framework-cropped.png"><img src="https://raw.githubusercontent.com/Ameame1/CRAFT/main/docs/assets/craft-framework-cropped.png" alt="CRAFT framework: trace variants, decomposed reward auditor, and faithfulness audit principle" width="100%"></a>
</p>

*Figure 2 of the [published paper](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=4) shows the trace variants and reward components.*

## Code

The release includes prompt templates, training configurations, inference
servers, and answer/faithfulness evaluation.

1. Normalize the three QA benchmarks and render a selected trace template.
2. Train with deterministic rewards and, for structured variants, a local judge.
3. Generate answers over fixed retrieved documents.
4. Evaluate answer correctness and audit the emitted reasoning traces.

```text
cfg/                 Training, evaluation, vLLM, and DeepSpeed configurations
scripts/preprocess/  Dataset download and template rendering
scripts/train/       SFT and GRPO launchers
scripts/eval/        Answer and faithfulness evaluation
src/templates/       CRAFT v1-v5 prompt templates
src/rewards/         Deterministic and judge-based rewards
src/train/           SFT and GRPO trainer wrappers
src/eval/            Parsing and evaluation metrics
index.html           Interactive project page
```

## Models

CRAFT model weights are available on [Hugging Face](https://huggingface.co/Ameame1002/CRAFT).

## Trace Variants

| Variant | Output structure | Training rewards |
| --- | --- | --- |
| CRAFT v1 | `plan + gold_docs + reason + answer` | format, answer, citation, faithfulness |
| CRAFT v2 | `gold_docs + reason + answer` | format, answer, citation, faithfulness |
| CRAFT v3 | `plan + reason + answer` | format, answer, faithfulness |
| CRAFT v4 | `reason + answer` | format, answer, faithfulness |
| CRAFT v5 | `answer` | format, answer |

In the released prompts, v1–v4 cite documents inline in `reason`. Only v1
and v2 also declare a separate `gold_docs` list for the citation reward.
The judge checks evidence support in all four reasoning variants.

## Installation

The training environment targets Linux, Python 3.12, CUDA 12.8 and compatible
NVIDIA GPUs. Clone the repository, then run the remaining commands from
its root. The launchers use the active Conda or virtual environment.

```bash
git clone https://github.com/Ameame1/CRAFT.git
cd CRAFT
conda env create -f environment.yml
conda activate craft
python -m pip install -e .
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

### Prepare a checkpoint

For inference with CRAFT 7B v1, run this command from the GitHub checkout.

```bash
python scripts/prepare_checkpoint.py 7B_v1
```

The script downloads the selected weights and the matching Qwen tokenizer
and license from pinned revisions. It adds the CRAFT configuration, chat
template and notice, and builds an index for sharded weights. Use
`./models/CRAFT/7B_v1` as the local model path. For another checkpoint,
use its [release directory name](https://huggingface.co/Ameame1002/CRAFT/tree/main) and select the same variant
when preparing prompts and scoring responses.

## Training data

The GRPO data builder reads normalized training splits from
`data/raw/<benchmark>/train.jsonl`.

All [GRPO training configurations](https://github.com/Ameame1/CRAFT/tree/main/cfg)
use **20,000 examples per template**. The command below samples 10,000
MuSiQue, 5,000 HotpotQA and 5,000 2WikiMultiHopQA examples once and renders
that same set in each of the five formats (v1–v5).

```bash
python scripts/preprocess/generate_grpo_data.py \
  --samples 20000 \
  --hotpotqa-ratio 0.25 \
  --wiki2-ratio 0.25 \
  --musique-ratio 0.50 \
  --seed 42
```

The five training files are named `data/train/grpo/grpo_20000_v1_messages.jsonl`
through `grpo_20000_v5_messages.jsonl`. Git excludes generated inputs and checkpoints.

## GRPO Training

[Appendix A](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13)
describes four H100 GPUs for policy training and four for the judge server.
For v1–v4, start the server in a separate terminal. The server exposes a
high-capacity language model through an OpenAI-compatible API.

```bash
CUDA_DEVICES=4,5,6,7 ./scripts/server/start_judge.sh
```

Launch the 7B v1 profile after the judge is ready.

```bash
JUDGE_MODE=local NUM_GPUS=4 CUDA_DEVICES=0,1,2,3 \
  ./scripts/train/grpo.sh --config-name grpo_7b_v1_20k_full_8gpu_offline
```

See the [experiment guide](https://github.com/Ameame1/CRAFT/blob/main/docs/reproduction.md) for SFT,
RS-CRAFT, MultiHopRAG and FanOutQA inputs and commands.

## Evaluation

The repository includes the three complete [development splits](data/README.md)
under `data/evaluation/`. The CRAFT evaluation quick start reads these files
and randomly samples 1,000 questions.
The example below runs a single evaluation pass on HotpotQA.
For the paper's evaluation protocol, see
[Appendix A](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13).

For v1–v4, the judge returns a binary score for each applicable check through
the API. The faithfulness training reward is the mean of those scores.
In [offline evaluation](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13),
the same judge scores saved traces from a frozen policy at temperature 0.0.
**Faithfulness** is the fraction of traces with a positive
`overall_consistency` verdict. Answer-only v5 is evaluated for answer accuracy.

The released judge prompts ask for one to five key claims that can be checked against
the cited documents. [Table 3](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=8)
reports 93.0% observed agreement with human labels, macro-averaged over four
checks on 500 randomly sampled CRAFT 7B MuSiQue traces (mean Cohen’s κ of 0.78).

The evaluation scripts use greedy answer decoding by default. Loading a model
with its bundled generation defaults can yield different outputs. For new runs,
regenerate inputs from the original support annotations and keep the predictions
with their matching summaries and judge verdicts.

The format reward checks the required tags in template order. A format error
sets the training rewards for answer and citation to zero. In v1 and v2,
citation scoring reads `gold_docs` as a JSON array of positive document IDs.
Offline evaluation reports EM, F1 and citation scores independently of format.

### Prepare evaluation inputs

Generate evaluation inputs from the included development sets. To compare
variants, pass the required versions together to use the same sampled questions.

```bash
python scripts/preprocess/generate_eval_data.py \
  --raw-dir data/evaluation --datasets hotpotqa musique 2wiki \
  --versions v1 --samples 1000
```

### Evaluate answers

Start a policy server in another terminal using the [prepared checkpoint](#prepare-a-checkpoint).

```bash
CUDA_DEVICES=0 MODEL="$PWD/models/CRAFT/7B_v1" ./scripts/server/start_craft.sh
```

Choose a new output directory. When the server offers several models, pass
`--model` with the exact served ID. A dataset name resolves to
`data/test/<dataset>_1000_<version>.jsonl`. A JSONL path also works.

```bash
RUN_DIR=data/results/hotpotqa_v1
./scripts/eval/eval.sh --dataset hotpotqa --version v1 \
  --runs 1 --output-dir "$RUN_DIR"
```

The output directory contains `results.jsonl` and `summary.json`. The
summary reports EM and F1 as fractions. Citation scores apply to v1 and v2,
and the citation mean uses annotated `supporting_ids`. An explicit `[]`
indicates no supporting documents. For custom JSONL, any separate `question`
and `documents` must match the corresponding sections of the CRAFT prompt.

### Audit the saved traces

With the [local judge](#grpo-training) running, score the saved responses
using the same template version as the answer pass.

```bash
RUN_DIR=data/results/hotpotqa_v1
python scripts/eval/faithfulness_eval.py --judge-mode local \
  --predictions "$RUN_DIR/results.jsonl" --template-version v1 \
  --output "$RUN_DIR/faithfulness.json"
```

Use `pass_rate` in `faithfulness.json` for reported Faithfulness. It measures
how often the judge returns a positive overall verdict. The prompts ask the
judge to pass a trace only if all applicable checks pass. The evaluator
also computes `strict_pass_rate` from the individual checks and records
any disagreement with the judge's overall verdict. The training reward averages the
individual checks (`component_mean`). Single-run files also expose this
component mean under the legacy name `average_faithfulness`.

For multiple passes, see the [experiment guide](docs/reproduction.md#multiple-evaluation-passes).

The standalone `scripts/ood/lenient_rescore.py` diagnostic searches for
reference mentions only when a response is explicitly marked as truncated
and lacks a complete answer. Its heuristic scores are separate from EM and F1
in the main evaluation. The auxiliary experiments under `scripts/rscraft/`
use their own datasets and settings. See the
[analysis guide](https://github.com/Ameame1/CRAFT/blob/main/docs/reproduction.md#analyze-one-pass) for paired comparisons,
case selection and output-token counts.

## Results and Provenance

The [project page](https://ameame1.github.io/CRAFT/#results) summarizes the
published [scale comparison](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=6)
and the [7B v1 judge-reward ablation on MuSiQue](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=7).

To check the displayed numbers and evaluation description, download the
[conference PDF](https://aclanthology.org/2026.emnlp-main.1447.pdf) and install
Poppler's `pdftotext`. This check compares the page against the paper without
running inference.

```bash
python scripts/analysis/check_project_page.py \
  --paper /path/to/2026.emnlp-main.1447.pdf --page index.html
```

## Scope

CRAFT treats retrieved documents as fixed inputs. Faithfulness measures
consistency and evidence support in the emitted trace. It cannot establish
the model's internal reasoning process.

## Citation

```bibtex
@inproceedings{liu-etal-2026-faithfulness,
  title = {{Does Faithfulness-Guided Alignment Hurt Accuracy?
            Unlocking Accurate and Faithful Post-Retrieval Reasoning}},
  author = {Yu Liu and Wenxiao Zhang and Diandian Guo and Cong Cao and
            Fangfang Yuan and Qiang Sun and Yanbing Liu and Jin B. Hong and Zhiyuan Ma},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year = {2026},
  pages = {33054--33072},
  url = {https://aclanthology.org/2026.emnlp-main.1447/},
  doi = {10.18653/2026.emnlp-main.1447}
}
```

## License

The CRAFT code is distributed under the [MIT License](https://github.com/Ameame1/CRAFT/blob/main/LICENSE).

**Built with Qwen.** The [preparation script](#prepare-a-checkpoint) writes
the upstream `LICENSE` and a `Notice` identifying the fine-tuned model into
each local model directory.

| Qwen2.5-Instruct base model | Terms |
| --- | --- |
| [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE), [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE), [7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/LICENSE) | Apache License 2.0 |
| [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) | Qwen Research License Agreement for non-commercial research or evaluation. Contact the licensor for commercial use. |
