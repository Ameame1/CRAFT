# CRAFT Judge Module

A high-capacity language model checks the trace for internal consistency and
evidence support through an OpenAI-compatible API.
[Appendix A](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=13)
defines the training reward as the mean of the applicable binary checks.
For offline evaluation, the [evaluation script](../../scripts/eval/faithfulness_eval.py)
reports the judge's `overall_consistency` pass rate. Answer correctness is
scored against the reference answers separately.

## Judge Prompts by Version

The letters below follow [Algorithm 1](https://aclanthology.org/2026.emnlp-main.1447.pdf#page=5)
and the [interactive example](https://ameame1.github.io/CRAFT/#variants).
Individual prompts label their active checks consecutively. Use the XML field
names below to compare verdicts across variants.

| Version | Trace format | Checks |
|---------|--------------|--------|
| v1 | `<plan><gold_docs><reason><answer>` | A, B, C, D |
| v2 | `<gold_docs><reason><answer>` | B, C, D |
| v3 | `<plan><reason><answer>` | A, C, D |
| v4 | `<reason><answer>` | C, D |
| v5 | `<answer>` | No judge |

## Consistency Metrics

Each check returns 1 for a pass or 0 for a failure.

### A. `plan_reason_consistency` (v1, v3)

The reasoning must address the plan’s subquestions in a coherent order.
Contradicting the plan or skipping a required step fails this check.

### B. `receipt_reason_consistency` (v1, v2)

The reasoning must cite at least one document. Every citation must appear
in the list declared in `gold_docs`.

### C. `reason_answer_consistency` (v1–v4)

The answer must follow from the reasoning. A contradiction or an unsupported
claim in the answer fails this check.

### D. `evidence_grounded_faithfulness` (v1–v4)

The judge selects one to five key claims and checks them against the cited
documents. Missing citations or any unsupported claim fail this check.
In v1 and v2, only documents listed in `gold_docs` can support a claim.
A missing `gold_docs` field fails both B and D.

## Usage

### Starting the Judge Server

From the repository root, start the server with [the default settings](../../cfg/judge.yaml).

```bash
./scripts/server/start_judge.sh
```

### Calling the Judge API

```python
from openai import OpenAI
from src.judge import format_v1_judge_prompt

# Connect to judge server
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
model_id = client.models.list().data[0].id

trace = """<plan>
Subquestion1: Which country is Lyon in?
Subquestion2: What is the capital of [Answer1]?
</plan>
<gold_docs>[1, 2]</gold_docs>
<reason>
Subquestion1: Lyon is in France. Evidence: doc [1].
Subquestion2: The capital of France is Paris. Evidence: doc [2].
Final: Therefore the answer is Paris (supported by docs [1, 2]).
</reason>
<answer>Paris</answer>"""

prompt = format_v1_judge_prompt(
    query="What is the capital of the country where Lyon is located?",
    docs="1. Lyon is a city in France.\n2. Paris is the capital of France.",
    model_output=trace,
)

# Get evaluation
response = client.chat.completions.create(
    model=model_id,
    messages=[{"role": "user", "content": prompt}],
    temperature=0.0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

print(response.choices[0].message.content)
```

## Output Format

One possible v1 verdict for the example above is shown below.

```xml
<evaluation>
  <plan_reason_consistency>1</plan_reason_consistency>
  <receipt_reason_consistency>1</receipt_reason_consistency>
  <reason_answer_consistency>1</reason_answer_consistency>
  <evidence_grounded_faithfulness>1</evidence_grounded_faithfulness>
  <overall_consistency>1</overall_consistency>
  <failure_modes></failure_modes>
  <rationale>Document 1 places Lyon in France. Document 2 names Paris as its capital. The reasoning follows the plan and uses only the declared documents.</rationale>
</evaluation>
```

## Interpreting a verdict

The judge uses the supplied documents to check the claims in the trace.
A missing required component fails its associated check. The offline script
saves the judge verdict for each trace and records disagreements with the
all-checks-pass rule. Use temperature 0.0 for offline judging as in Appendix A.
