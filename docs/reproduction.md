# Running and checking CRAFT experiments

Use the [main guide](../README.md#installation) for installation, prompt
generation, [checkpoint preparation](../README.md#prepare-a-checkpoint) and
standard evaluation. The [cfg directory](../cfg/) contains the 20 main GRPO
profiles for four sizes and five variants. Pass the filename without `.yaml`
to `scripts/train/grpo.sh --config-name`. Run commands from the repository
root and save the model revision, tokenizer, input files and commands with each run.

## Data and scores

- **Training.** [Appendix A](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13)
  specifies 20,000 examples per template. All GRPO configurations use
  this mixture. The builder uses seed 42 to sample 10,000 MuSiQue, 5,000 HotpotQA and
  5,000 2WikiMultiHopQA examples and renders them for each variant.
  The 20 main profiles use 312 optimizer steps, 64 prompts per step,
  eight generations per prompt and four policy GPUs. The 8,192-token
  training context includes up to 256 completion tokens for 0.5B–3B
  or 512 for 7B. Auxiliary profiles share the input files and can use
  different step counts and reward weights.
  The public GRPO profiles use `main` for the base-model revision. Before
  training, resolve it to a commit SHA and save that SHA with the run
  configuration. Check the length of each fully rendered chat prompt with
  the policy tokenizer.
  The templates include the question and documents in both the input
  description and the final user block.
  GRPO starts a new run by default. Set `resume_from_checkpoint` in the
  chosen YAML file only to resume a matching run at an explicit path.
- **Support.** Citation scoring uses one-based document positions. MuSiQue
  supplies per-paragraph flags. HotpotQA and 2Wiki identify supporting facts
  by title and sentence index. Keep the source order and original titles.
  A normalized cache with ambiguous MuSiQue evidence requires rebuilding
  from the source. Recreate the derived JSONL files before comparing runs.
  The v1–v2 training builder needs support labels for the citation reward.
  In evaluation, missing or null `supporting_ids` produce a null citation
  score and are excluded from the mean. The summary records the denominator
  as `num_relevance_samples`. An explicit empty list is a valid annotation.
- **Format.** The format reward checks the required tags in template order.
  Citation scoring for v1–v2 reads `gold_docs` as a JSON array of positive
  integer positions. During training a format failure zeros the answer
  and citation rewards. Offline evaluation computes
  answer accuracy, EM, token F1 and citation scores independently of the
  format score. A missing answer receives zero EM, even when a
  reference such as `A` normalizes to an empty string. When normalization
  erases a nonempty answer, EM compares the trimmed case-folded strings.
- **Judging.** The judge is a high-capacity language model accessed through
  an API. The GRPO launcher and offline judge select the backend from
  `--judge-mode`, then `JUDGE_MODE`, then `mode` in [judge.yaml](../cfg/judge.yaml).
  Training reads `judge_model` from the profile. Hosted offline judges require
  `--judge-model`. Answer-only v5 skips judging. Training averages the applicable
  checks. Offline Faithfulness counts positive binary overall verdicts.
  The scripts reject missing, nested, duplicate or nonbinary required
  fields and retry within the configured budget. An exhausted budget
  stops the job. Read `pass_rate` for Faithfulness. The legacy per-run
  field `average_faithfulness` is an alias for `component_mean`.
- **Servers.** The local judge and answer server read [judge.yaml](../cfg/judge.yaml)
  and [server.yaml](../cfg/server.yaml), respectively. Set `MODEL`, `PORT` or
  `CUDA_DEVICES` to override a launcher setting. If you change a port, point
  the corresponding client to the same endpoint with `LOCAL_JUDGE_URL`
  (including `/v1`) or `VLLM_PORT`. The training profile's `judge_model`
  must match the served model ID.
- **Evaluation settings.** The answer server uses a 16,384-token context
  by default. The client requests temperature 0, top-p 1 and up to 512
  output tokens. Keep the
  dataset and prediction files with their recorded SHA-256 digests.
  The separate [format analysis in Table 12](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=18)
  uses 2,000 examples per benchmark.

## Multiple evaluation passes

For a new multi-pass evaluation, set `--runs` to the desired count. Each
pass writes `results.jsonl` and `summary.json` under `run_01`, `run_02`,
and so on. The parent `summary.json` reports mean EM and F1. Greedy decoding
can produce identical responses across passes.

For v1–v4, apply `faithfulness_eval.py` to each pass's `results.jsonl` and
save the corresponding `faithfulness.json` alongside it. Then run
`python scripts/eval/aggregate_faithfulness.py <output-directory>`.
The aggregator checks run settings, sample identities, judge IDs and
prediction file hashes. See
[Appendix A](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13)
for the protocol behind the published results.

## Judge ablation

For the 7B comparison in [Table 2](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=7),
copy the corresponding 7B v1–v4 profile, remove
`judge_overall_consistency_reward` and its matching weight, and choose
a fresh `output_dir`. Keep the other rewards, training inputs and schedule
fixed. Use the offline judge to evaluate both conditions. The released
[1.5B timing script](../scripts/baseline/run_grpo_no_judge_baseline.sh)
runs 50 steps. [Table 6](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=14)
reports a separate 7B comparison over 312 steps.

## Supervised baseline

The paper uses cross-entropy, a learning rate of `2e-5` and three epochs on
the same training examples. Generate the GRPO prompts first. Supply one
JSONL record per prompt with `id`, `template_version` and `assistant`. The
`assistant` field must contain a complete tagged demonstration. Use the
same nonempty string IDs in prompts and demonstrations.

```bash
python scripts/preprocess/prepare_sft_data.py \
  --version v1 --demonstrations /path/to/v1.jsonl
./scripts/train/sft.sh --version v1 --model Qwen/Qwen2.5-7B-Instruct
```

The join rejects mismatched IDs, counts, versions and malformed traces. It
writes `data/train/sft/sft_20000_v1_messages.jsonl`. Check demonstration
correctness separately. Replace the model and variant as needed. The default
SFT model is 1.5B.

## RS-CRAFT

This auxiliary rejection sampling experiment generates four candidates with
a 7B base model and selects formatted traces for SFT. The selection budget
is specific to this experiment. The local judge runs on GPUs 4–7 as in the
[main guide](../README.md#grpo-training). Start the base server separately.

```bash
CUDA_DEVICES=0 MODEL=Qwen/Qwen2.5-7B-Instruct ./scripts/server/start_craft.sh
```

Run stages A through C after the servers are ready.

```bash
./scripts/rscraft/run_pipeline.sh A
./scripts/rscraft/run_pipeline.sh B
./scripts/rscraft/run_pipeline.sh C
```

Stage C writes `data/train/rscraft/rscraft_best_of_4_v1.jsonl`. Stop the
base server to free the policy GPUs before running stage D. The optional
`scripts/train/sft_trl.sh` uses its own validation split and training settings.

```bash
./scripts/rscraft/run_pipeline.sh D
```

For stage E, prepare the three evaluation datasets and serve the trained
checkpoint alongside the judge. Pass the exact ID returned by `/v1/models`.

```bash
./scripts/rscraft/run_pipeline.sh E --model /path/to/served/checkpoint --runs 10
```

## MultiHopRAG

[Appendix B.1 and Table 5](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=14)
compare the base and CRAFT 7B models under v1 with up to five gold documents,
corpus distractors and ten documents in total.

Prepare a fixed passage corpus using the `MultiHopRAG.json` and `corpus.json`
formats from the public dataset `yixuantt/MultiHopRAG` at revision
`71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`.
Keep the annotated evidence in each passage and record the source revision
and passage selection method. The builder records the zero-based corpus
indices in prompt order and excludes all gold articles from the distractor
pool. It keeps queries without annotated evidence by default.
`--require-evidence` filters these queries and reports the exclusion count.

```bash
python scripts/ood/build_multihoprag_v1.py --source /path/to/passage-corpus
./scripts/ood/run_one_model_ood.sh "$PWD/models/CRAFT/7B_v1" craft7b \
  multihoprag --check-only
```

Use the same generated inputs for both models and a fresh tag for each run.
After validation, omit `--check-only` to start a single answer pass.
The wrapper starts and stops its own server on `CUDA_DEVICES`, defaulting to GPUs 0–3. It verifies
the served model, input digest, template and sample count before recording
completion. For each pass run the [offline judge](../README.md#audit-the-saved-traces)
on `data/results/ood/<tag>/multihoprag/results.jsonl`.

## FanOutQA

This optional diagnostic uses a Parquet file with `question`, `answer` and
`pos_doc` columns. It keeps up to eight paired pages and the first 1,200
cleaned characters per page. The builder already renders the v1 training
template. Request `fanoutqa` explicitly because it requires a separate corpus.

```bash
MODEL="$PWD/models/CRAFT/7B_v1"
python scripts/ood/build_fanoutqa_v1.py --source /path/to/paired.parquet
./scripts/ood/run_one_model_ood.sh "$MODEL" fanout_v1 fanoutqa --check-only
```

For older inputs, the following commands rebuild the prompt with the current
v1 template and check it under `data/test_tf/`. With freshly built inputs
both routes produce the same prompts, so one evaluation is sufficient.

```bash
python scripts/ood/convert_to_train_format.py --datasets fanoutqa
./scripts/ood/run_one_model_tf.sh "$MODEL" fanout_tf fanoutqa --check-only
```

Omit `--check-only` to run inference. Use a fresh tag for each run. Pass
each result file explicitly to `scripts/ood/rescore_fanoutqa.py` for the
value-matching diagnostic, which uses extracted answers only.

## Analyze one pass

Pass a run directory or its `results.jsonl`. Retain the adjacent `summary.json`,
the original input file and, for v1–v4, `faithfulness.json`. Match models on
the same sample, template, decoding settings and judge. The following examples
use two model runs with the same benchmark and template.

```bash
BASE=data/results/base_v1/run_01
GRPO=data/results/hotpotqa_v1/run_01
python scripts/analysis/trace_efficiency_table.py "$GRPO" \
  --tokenizer ./models/CRAFT/7B_v1 --out-md report.md --out-csv report.csv
python scripts/analysis/case_study_select.py --base "$BASE" \
  --grpo-full "$GRPO" --out cases.md
python scripts/analysis/compare_base_grpo.py --base "$BASE" \
  --grpo "$GRPO" --output comparison.png
python scripts/analysis/correlation_plot.py "$GRPO" --output correlations.png
```

The efficiency report counts response tokens only and shows one row per
pass. Case selection reports its criteria and match counts. Selected cases
illustrate specific outcomes. The project page summarizes the HotpotQA example
from Table 15 using the paper's document numbers. A new sample can have a
different order.

To run the offline tests, install `pytest` and run `python -m pytest -q tests`.
These tests cover data construction and scoring without training or inference.
