"""
CRAFT Reward Functions for GRPO Training.

Paper notation:
- R_fmt (format_reward): Format compliance - checks XML structure
- R_ans (accuracy_reward): Answer correctness - exact match with ground truth
- R_gold (relevance_reward): Citation accuracy - gold_docs match (v1/v2 only)
- R_faith (judge_overall_consistency_reward): Faithfulness audit via LLM judge

Supports template versions v1-v5 with different trace structures.
"""

import os
import re
import json
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
from typing import List, NamedTuple, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import BadRequestError, OpenAI

from src.eval.metrics import (
    format_score as multi_format_score,
    accuracy_score as multi_accuracy_score,
    relevance_score as multi_relevance_score,
    extract_answer
)
from src.judge import (
    format_v1_judge_prompt,
    format_v2_judge_prompt,
    format_v3_judge_prompt,
    format_v4_judge_prompt,
)
from src.utils import load_config

# The two hosted backends are optional alternatives for other experiments.
LOCAL_JUDGE_MODEL = "Qwen/Qwen3-30B-A3B"
JUDGE_MODES = ("local", "api", "volcengine")

# Resolve the backend lazily. Answer-only training never needs a judge.
client = None
_judge_mode = None
_judge_model = None


class JudgeSettings(NamedTuple):
    mode: str
    model: str
    local_url: str
    volcengine_base: str
    workers: int


def resolve_judge_settings(mode=None, local_url=None) -> JudgeSettings:
    """Shared defaults for GRPO, offline evaluation and direct reward calls."""
    config = load_config("judge")
    if not isinstance(config, dict) or not config:
        raise ValueError("Cannot read cfg/judge.yaml")
    if mode is None:
        mode = os.environ.get("JUDGE_MODE", config.get("mode", "local"))
    if mode not in JUDGE_MODES:
        raise ValueError(f"Unknown judge mode {mode!r}. Choose from {JUDGE_MODES}.")
    defaults = {
        "local": config.get("model", LOCAL_JUDGE_MODEL),
        "api": "qwen-max",
        "volcengine": "deepseek-v3-2-251201",
    }
    model = config.get(f"{mode}_model", defaults[mode])
    port = config.get("local_port", config.get("port", 8000))
    url = (local_url or os.getenv("LOCAL_JUDGE_URL") or os.getenv("JUDGE_URL")
           or f"http://localhost:{port}/v1")
    return JudgeSettings(
        mode, model, url,
        config.get("volcengine_base", "https://ark.cn-beijing.volces.com/api/v3"),
        config.get("batch_reward_workers", 32),
    )


def _load_dotenv_if_present():
    """Best-effort load of .env at the repo root so VOLCENGINE / QWEN_API_KEY etc.
    are picked up without manually exporting. No external dependency required."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        # walk up to repo root (folder containing .env)
        for _ in range(6):
            candidate = os.path.join(here, ".env")
            if os.path.exists(candidate):
                with open(candidate) as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        # don't overwrite already-set env vars
                        os.environ.setdefault(k, v)
                return
            here = os.path.dirname(here)
    except Exception:
        pass


def _init_judge_client():
    """Initialize or reinitialize the judge API client based on mode.

    Supported JUDGE_MODE values:
      'api'        — Alibaba DashScope
      'volcengine' — Doubao / DeepSeek / etc via Volcengine Ark (uses VOLCENGINE key)
      'local'      — local vLLM server (default)
    """
    global client, _judge_mode, _judge_model, _batch_reward_workers

    settings = resolve_judge_settings()
    _judge_mode = settings.mode
    if _judge_model is None:
        _judge_model = settings.model
    if _batch_reward_workers is None:
        _batch_reward_workers = settings.workers
    if _judge_mode in ('volcengine', 'api'):
        _load_dotenv_if_present()

    if _judge_mode == 'local':
        # Local mode: use the local vLLM server.
        local_url = settings.local_url
        client = OpenAI(api_key="EMPTY", base_url=local_url, max_retries=0)
        print(f"[Judge] Using local server at {local_url}")

    elif _judge_mode == 'volcengine':
        # Volcengine Ark — OpenAI-compatible. Key from .env (VOLCENGINE) or env var.
        api_key = (os.environ.get('VOLCENGINE')
                   or os.environ.get('VOLC_API_KEY')
                   or os.environ.get('VOLC_KEY')
                   or '')
        api_base = os.environ.get('VOLC_API_BASE', settings.volcengine_base)
        if not api_key:
            raise ValueError(
                "Volcengine API key not found. Set VOLCENGINE or VOLC_API_KEY in env or .env.\n"
                "See cfg/judge.yaml for example model IDs."
            )
        client = OpenAI(api_key=api_key, base_url=api_base, max_retries=0)
        print(f"[Judge] Using Volcengine Ark at {api_base}")

    else:
        # API mode: Use the selected DashScope model.
        api_key = os.environ.get('QWEN_API_KEY', os.environ.get('DASHSCOPE_API_KEY', ''))
        api_base = os.environ.get('QWEN_API_BASE', 'https://dashscope.aliyuncs.com/compatible-mode/v1')

        if not api_key:
            raise ValueError(
                "Qwen API key not found. Please set QWEN_API_KEY or DASHSCOPE_API_KEY environment variable.\n"
                "Get your API key from: https://dashscope.console.aliyun.com/\n"
                "Or use local mode: export JUDGE_MODE=local LOCAL_JUDGE_URL=http://localhost:8000/v1\n"
                "Or use Volcengine: export JUDGE_MODE=volcengine (with VOLCENGINE key in .env)"
            )
        client = OpenAI(api_key=api_key, base_url=api_base, max_retries=0)
        print(f"[Judge] Using Qwen API at {api_base}")

    return client

def get_judge_client():
    """Get the judge API client, initializing if needed."""
    global client
    if client is None:
        _init_judge_client()
    return client

def set_judge_mode(mode: str):
    """Set the judge mode ('api', 'volcengine', or 'local') and reinitialize client."""
    global client, _judge_mode, _judge_model
    if mode not in JUDGE_MODES:
        raise ValueError(f"Unknown judge mode: {mode!r}")
    if _judge_mode != mode:
        _judge_model = None
    _judge_mode = mode
    os.environ['JUDGE_MODE'] = mode
    client = None  # Force reinitialization on next use
    clear_judge_cache()

# Cache for API results to avoid redundant calls
_judge_cache = {}

# Per-call telemetry (only appended for real API calls, not cache hits)
import threading as _threading
_judge_call_stats: List[dict] = []
_judge_stats_lock = _threading.Lock()


def get_judge_call_stats():
    """Return a copy of the telemetry list for completed judge API calls."""
    with _judge_stats_lock:
        return list(_judge_call_stats)


def clear_judge_call_stats():
    """Reset the telemetry list (call between phases)."""
    with _judge_stats_lock:
        _judge_call_stats.clear()

# Global settings for concurrent API calls
_batch_reward_workers = None

# Template version (set via set_template_version() from config)
_template_version = "v1"


def set_judge_model(model_name: str):
    """Set the judge model name from config."""
    global _judge_model
    if model_name != _judge_model:
        clear_judge_cache()
    _judge_model = model_name


def get_judge_model() -> str:
    """Get the current judge model name."""
    return _judge_model if _judge_model is not None else resolve_judge_settings().model


def set_template_version(version: str):
    """Set the template version from config."""
    global _template_version
    _template_version = version


def get_template_version() -> str:
    """Get the current template version."""
    return _template_version


def set_batch_reward_workers(workers: int):
    """Set the number of batch reward workers from config."""
    global _batch_reward_workers
    _batch_reward_workers = workers


def _maybe_reload_concurrency():
    """Hot-reload concurrency from a control file between reward batches.

    Operator can run `echo 48 > $JUDGE_CONC_FILE` mid-training; the change
    takes effect at the next batch (since ThreadPoolExecutor is reconstructed
    per batch). No-op if the file is missing, empty, or unparseable.
    """
    ctl = os.environ.get('JUDGE_CONC_FILE', '/tmp/craft_judge_conc')
    if not ctl or not os.path.isfile(ctl):
        return
    try:
        new_v = int(open(ctl).read().strip())
    except (ValueError, OSError):
        return
    if new_v < 1 or new_v > 256:
        return
    global _batch_reward_workers
    if new_v != _batch_reward_workers:
        print(f"[Judge] concurrency hot-reload: {_batch_reward_workers} -> {new_v}", flush=True)
        _batch_reward_workers = new_v


def clear_judge_cache():
    """Clear the judge API cache. Useful between training steps to free memory."""
    _judge_cache.clear()


# ========================================
# Scoring Functions (used by both rewards and evaluation)
# ========================================

def format_score(prediction, template_version='v1'):
    """
    Check if output has correct XML format (R_fmt).

    Args:
        prediction: Model output string
        template_version: Template version ('v1'-'v5')

    Returns:
        1.0 if format is correct, 0.0 otherwise
    """
    return multi_format_score(prediction, template_version)


def accuracy_score(prediction, ground_truths, template_version='v1'):
    """
    Check if extracted answer matches ground truth (R_ans).

    IMPORTANT: First checks if output has ALL required labels for the template version.
    Only evaluates answer accuracy if format is correct.

    Args:
        prediction: Model output string
        ground_truths: List of acceptable ground truth answers
        template_version: Template version

    Returns:
        1.0 if answer matches, 0.0 otherwise
    """
    # First check if format is correct (all required labels present)
    format_correct = format_score(prediction, template_version)
    if format_correct == 0.0:
        return 0.0  # If format is wrong, accuracy reward is 0

    return multi_accuracy_score(prediction, ground_truths, template_version)


def relevance_score(prediction, ground_truths_list, template_version='v1'):
    """
    Evaluate quality of source citations (R_gold).

    IMPORTANT: First checks if output has ALL required labels for the template version.
    Only evaluates document selection if format is correct.

    Args:
        prediction: Model output string
        ground_truths_list: List of ground truth supporting document IDs
        template_version: Template version

    Returns:
        1.0 for perfect match, 0.5 for partial overlap, 0.0 for no overlap
        For templates without gold_docs (v3-v5), returns 1.0 if format correct, else 0.0
    """
    # First check if format is correct (all required labels present)
    format_correct = format_score(prediction, template_version)
    if format_correct == 0.0:
        return 0.0  # If format is wrong, relevance reward is 0

    return multi_relevance_score(prediction, ground_truths_list, template_version)


# ========================================
# Reward Functions (wrappers for GRPO training)
# ========================================


def format_reward(completions, template_version=None, **kwargs):
    """
    Reward for correct output format (R_fmt).

    Args:
        completions: List of completion strings or list of message dicts
        template_version: Template version (defaults to the selected training profile)
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct format, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, tv in zip(completion_contents, template_versions):
        scores.append(format_score(content, tv))
    return scores


def accuracy_reward(completions, answers, template_version=None, **kwargs):
    """
    Reward for correct answer (R_ans).

    Args:
        completions: List of completion strings or list of message dicts
        answers: List of ground truth answers (list of lists)
        template_version: Template version
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores (1.0 for correct, 0.0 otherwise)
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, answer, tv in zip(completion_contents, answers, template_versions):
        scores.append(accuracy_score(content, answer, tv))

    assert len(scores) == len(completions)
    return scores


def relevance_reward(completions, supporting_ids, template_version=None, **kwargs):
    """
    Reward for retrieving relevant supporting documents (R_gold).

    IMPORTANT: This reward should ONLY be used for templates with document selection:
    - v1/v2: Have <gold_docs> tag - relevance reward is meaningful
    - v3/v4/v5: NO <gold_docs> tag - relevance reward always returns 1.0 (not meaningful)

    For v3-v5 training, do NOT include this reward in reward_funcs to avoid
    diluting the signal from format_reward and accuracy_reward.

    Args:
        completions: List of completion strings or list of message dicts
        supporting_ids: List of ground truth supporting document IDs
        template_version: Template version
        **kwargs: Additional arguments (ignored)

    Returns:
        List of reward scores
    """
    try:
        completion_contents = [completion[0]["content"] for completion in completions]
    except:
        completion_contents = completions

    # Handle template_version flexibly (None, single value, or list)
    if template_version is None:
        template_versions = [get_template_version()] * len(completion_contents)
    elif isinstance(template_version, list):
        template_versions = template_version
    else:
        template_versions = [template_version] * len(completion_contents)

    scores = []
    for content, support_ids, tv in zip(completion_contents, supporting_ids, template_versions):
        # For v3/v4/v5, no gold_docs needed, return 1.0
        if tv not in ['v1', 'v2']:
            scores.append(1.0)
            continue

        # For v1/v2, check if model actually output <gold_docs>
        has_tag = '<gold_docs>' in content.lower()

        if not has_tag:
            # Model should have output the tag but didn't - format violation
            scores.append(0.0)
            continue

        # Model output the expected tag, evaluate the content
        scores.append(relevance_score(content, support_ids, tv))

    return scores


# ========================================
# Judge-based Reward Functions (R_faith)
# ========================================


def extract_question_documents_from_messages(messages):
    """
    Extract question and documents from messages list.

    Args:
        messages: List of message lists

    Returns:
        Tuple of (questions, documents) lists
    """
    questions = []
    documents = []

    for msg_list in messages:
        user_msg = next((m.get('content') for m in reversed(msg_list)
                         if m.get('role') == 'user'), '') or ''
        # CRAFT repeats the input schema in the instructions. Read the final
        # user block, with support for older question/documents records.
        body = user_msg.rsplit('**User**:', 1)[-1]
        query = re.search(r'<(query|question)>(.*?)</\1>', body, re.DOTALL)
        docs = re.search(r'<(docs|documents)>(.*?)</\1>', body, re.DOTALL)
        questions.append(query.group(2).strip() if query else "")
        documents.append(docs.group(2).strip() if docs else "")

    return questions, documents


_SCORE_FIELDS = (
    'plan_reason_consistency',
    'receipt_reason_consistency',
    'reason_answer_consistency',
    'evidence_grounded_faithfulness',
    'overall_consistency',
)

_APPLICABLE_JUDGE_FIELDS = {
    'v1': (
        'plan_reason_consistency',
        'receipt_reason_consistency',
        'reason_answer_consistency',
        'evidence_grounded_faithfulness',
    ),
    'v2': (
        'receipt_reason_consistency',
        'reason_answer_consistency',
        'evidence_grounded_faithfulness',
    ),
    'v3': (
        'plan_reason_consistency',
        'reason_answer_consistency',
        'evidence_grounded_faithfulness',
    ),
    'v4': (
        'reason_answer_consistency',
        'evidence_grounded_faithfulness',
    ),
}


def _strict_overall_consistency(scores: dict, template_version: str) -> float:
    """Diagnostic conjunction of checks, kept separate from the judge verdict."""
    return float(all(scores[f] == 1 for f in _APPLICABLE_JUDGE_FIELDS[template_version]))


def _judge_xml_root(xml_text: str) -> ET.Element:
    try:
        return ET.fromstring(xml_text)
    except ET.ParseError:
        # Judges can quote unescaped tags such as <reason> or <doc [3]> in
        # rationale text. Repair only that free-text field, never the scores.
        cleaned = re.sub(
            r"(<rationale\b[^>]*>)(.*?)(</rationale\s*>)",
            lambda m: m[1] + escape(m[2]) + m[3], xml_text, flags=re.DOTALL,
        )
        # Accept Markdown fences or a sequence of unwrapped sibling fields.
        match = re.fullmatch(r"[^<]*(<evaluation\b.*</evaluation\s*>)[^<]*", cleaned, re.DOTALL)
        return ET.fromstring(match[1] if match else f"<evaluation>{cleaned}</evaluation>")


def parse_judge_xml(xml_text: str) -> dict:
    """Read unique, top-level scalar scores, ignoring quotations in rationales."""
    if not xml_text:
        return {"failure_modes": ["empty_response"], "rationale": ""}
    try:
        root = _judge_xml_root(xml_text)
    except ET.ParseError as exc:
        return {"failure_modes": ["parse_error"], "rationale": f"Failed to parse: {exc}"}

    if root.tag == "rationale":
        return {"failure_modes": ["parse_error"], "rationale": "Missing judge evaluation"}
    rationales = root.findall("rationale")
    for node in rationales:
        root.remove(node)
    scores = {}
    for field in _SCORE_FIELDS:
        # A direct child plus a duplicate inside another element is ambiguous,
        # even if the second tag is empty or both values agree.
        fields = list(root.iter(field))
        if len(fields) > 1:
            return {"failure_modes": ["parse_error"], "rationale": f"Duplicate judge field: {field}"}
        if not fields:
            continue
        node = fields[0]
        if node not in root or len(node):
            return {"failure_modes": ["parse_error"], "rationale": f"Nested judge field: {field}"}
        if node.text:
            try:
                scores[field] = float(node.text.strip())
            except ValueError:
                pass  # A required missing or non-binary score triggers a retry.

    scores["failure_modes"] = [m.text.strip() for m in root.findall("failure_modes/mode") if m.text]
    scores["rationale"] = ""
    if rationales:
        first = rationales[0]
        quoted = "".join(ET.tostring(child, encoding="unicode") for child in first)
        scores["rationale"] = ((first.text or "") + quoted).strip()
    return scores


def _call_judge_api(query: str, docs: str, model_output: str, template_version: str) -> dict:
    """
    Call judge API for a single item, with REAL retries.

    Contract: this function MUST return a parsed-score dict produced by a
    real judge response. It never silently substitutes zero-default scores
    for transient failures. After exhausting the retry budget it raises.

    Returns dict with parsed scores plus telemetry fields:
        _latency_s, _input_tokens, _output_tokens, _total_tokens
    """
    import time as _time

    # Select appropriate prompt formatter based on template version
    if template_version == 'v1':
        prompt_text = format_v1_judge_prompt(query, docs, model_output)
    elif template_version == 'v2':
        prompt_text = format_v2_judge_prompt(query, docs, model_output)
    elif template_version == 'v3':
        prompt_text = format_v3_judge_prompt(query, docs, model_output)
    elif template_version == 'v4':
        prompt_text = format_v4_judge_prompt(query, docs, model_output)
    else:
        raise ValueError(f"No faithfulness judge for template {template_version!r}")

    # Retry transient errors up to the configured deadline.
    # No silent zero-default fallback — operator wants any persistent judge
    # failure to surface immediately.
    deadline_s = float(os.environ.get('JUDGE_RETRY_DEADLINE_S', '720'))  # 12 min — fits 3× 200s attempts + backoff
    started = _time.time()
    attempt = 0
    raw_response = ""
    parsed_scores = None
    last_err_str = ""
    while True:
        try:
            _t0 = _time.time()
            judge_client = get_judge_client()
            _model_name = get_judge_model()
            _extra_kwargs = {}
            # Qwen3 series on DashScope require enable_thinking=False; otherwise
            # the API rejects non-streaming calls or pays the full thinking-mode
            # cost (3K+ extra tokens per call). qwen-max/turbo/doubao unaffected.
            if _judge_mode == 'api' and _model_name.lower().startswith('qwen3'):
                _extra_kwargs['extra_body'] = {'enable_thinking': False}
            elif _judge_mode == 'local' and _model_name.rsplit('/', 1)[-1].lower() == 'qwen3-30b-a3b':
                _extra_kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
            response = judge_client.chat.completions.create(
                model=_model_name,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=0.0,
                timeout=200.0,  # per-attempt timeout — explicit, no client-level retry
                **_extra_kwargs,
            )
            _latency_s = _time.time() - _t0

            raw_response = response.choices[0].message.content or ""
            raw_response = raw_response.strip()
            if not raw_response:
                raise RuntimeError("Judge returned empty response")

            parsed_scores = parse_judge_xml(raw_response)

            # Treat parse_error as retryable — the model may produce cleaner XML next time.
            if parsed_scores.get('failure_modes') == ['parse_error']:
                raise RuntimeError(f"XML parse failed: {parsed_scores.get('rationale','')[:200]}")

            required = (*_APPLICABLE_JUDGE_FIELDS[template_version], 'overall_consistency')
            invalid = [f for f in required if parsed_scores.get(f) not in (0, 1)]
            if invalid:
                raise RuntimeError(f"Missing or non-binary judge fields: {invalid}")

            # Eq. 13 uses the emitted overall decision. Retain disagreements
            # with the check conjunction so they can be audited separately.
            parsed_scores['judge_reported_overall_consistency'] = parsed_scores['overall_consistency']
            parsed_scores['strict_overall_consistency'] = _strict_overall_consistency(
                parsed_scores, template_version
            )

            parsed_scores['raw_response'] = raw_response
            break  # success
        except Exception as e:
            attempt += 1
            last_err_str = f"{type(e).__name__}: {str(e)[:200]}"

            # A provider refusal supplies no judgment. Do not count it as
            # an observed binary failure or a training reward.
            if isinstance(e, BadRequestError):
                raise RuntimeError(f"Judge rejected the request: {last_err_str}") from e

            elapsed = _time.time() - started
            if elapsed >= deadline_s:
                # Budget exhausted — RAISE so training stops loudly. No silent fallback.
                msg = (f"[JUDGE-FAIL] retry budget exhausted after {attempt} attempts "
                       f"({elapsed/60:.1f} min). Last error: {last_err_str}")
                print(msg, flush=True)
                raise RuntimeError(msg)
            wait = min(2 ** min(attempt, 6), 60)
            # Throttle log noise: log first 3, every 5th, then every 25th.
            if attempt <= 3 or (attempt <= 50 and attempt % 5 == 0) or attempt % 25 == 0:
                print(f"[Judge][retry #{attempt} @ {elapsed:.0f}s] {last_err_str} "
                      f"→ sleeping {wait}s and retrying")
            _time.sleep(wait)

    # Attach per-call telemetry. Both API and local vLLM servers populate
    # response.usage; guard with getattr in case some backend omits it.
    usage = getattr(response, 'usage', None)
    parsed_scores['_latency_s'] = _latency_s
    parsed_scores['_input_tokens'] = int(getattr(usage, 'prompt_tokens', 0) or 0) if usage else 0
    parsed_scores['_output_tokens'] = int(getattr(usage, 'completion_tokens', 0) or 0) if usage else 0
    parsed_scores['_total_tokens'] = int(getattr(usage, 'total_tokens', 0) or 0) if usage else 0

    # Append to global telemetry (only for real API calls; cache hits skip this).
    stat = {
        "latency_s": _latency_s,
        "input_tokens": parsed_scores['_input_tokens'],
        "output_tokens": parsed_scores['_output_tokens'],
        "total_tokens": parsed_scores['_total_tokens'],
        "wall_time": _time.time(),
        # binary judge breakdown so we can rebuild any per-step distribution offline
        "plan_reason_consistency":        parsed_scores.get('plan_reason_consistency', 0.0),
        "receipt_reason_consistency":     parsed_scores.get('receipt_reason_consistency', 0.0),
        "reason_answer_consistency":      parsed_scores.get('reason_answer_consistency', 0.0),
        "evidence_grounded_faithfulness": parsed_scores.get('evidence_grounded_faithfulness', 0.0),
        "overall_consistency":            parsed_scores['overall_consistency'],
        "strict_overall_consistency":     parsed_scores['strict_overall_consistency'],
    }
    with _judge_stats_lock:
        _judge_call_stats.append(stat)
        # Optionally persist to disk (set JUDGE_STATS_FILE env var to enable).
        # Each call appends one JSON line. Thread-safe under _judge_stats_lock.
        _stats_file = os.environ.get('JUDGE_STATS_FILE')
        if _stats_file:
            try:
                # Lazy-create the directory so callers don't have to.
                _dir = os.path.dirname(_stats_file)
                if _dir and not os.path.isdir(_dir):
                    os.makedirs(_dir, exist_ok=True)
                with open(_stats_file, "a") as _f:
                    _f.write(json.dumps(stat) + "\n")
            except Exception:
                # Never let telemetry I/O kill a training step
                pass

    return parsed_scores


def _call_judge_batch(items: List[Tuple[str, str, str, str]], *, use_cache: bool = True) -> List[dict]:
    """
    Call judge API for multiple items concurrently.

    Args:
        items: List of (query, docs, model_output, template_version) tuples
        use_cache: Reuse training judgments. Offline evaluation disables this.

    Returns:
        List of parsed score dicts in the same order as input
    """
    results = [None] * len(items)
    uncached_items = []
    uncached_indices = []

    # First pass: check cache
    for i, (query, docs, model_output, template_version) in enumerate(items):
        cache_key = f"{query}::{docs}::{model_output}::{template_version}"

        if use_cache and cache_key in _judge_cache:
            results[i] = _judge_cache[cache_key]
        else:
            uncached_items.append((query, docs, model_output, template_version, cache_key))
            uncached_indices.append(i)

    # If all cached, return immediately
    if not uncached_items:
        return results

    # Batch API calls for uncached items.
    # Propagate request failures after retries so each score has a valid verdict.
    get_judge_client()  # Initialize once and fail early on configuration errors.
    _maybe_reload_concurrency()  # hot-reload from control file if changed
    with ThreadPoolExecutor(max_workers=_batch_reward_workers) as executor:
        futures = {}
        for idx, (query, docs, model_output, template_version, cache_key) in enumerate(uncached_items):
            future = executor.submit(_call_judge_api, query, docs, model_output, template_version)
            futures[future] = (uncached_indices[idx], cache_key)

        for future in as_completed(futures):
            i, cache_key = futures[future]
            parsed_scores = future.result()  # Re-raises if call failed beyond retry budget
            if use_cache:
                _judge_cache[cache_key] = parsed_scores
            results[i] = parsed_scores

    return results


def judge_traces(completions, question, documents, template_version, *, use_cache=False):
    """Score complete traces, retaining the original verdict and component checks."""
    if not completions or isinstance(completions, str) or question is None or documents is None:
        raise ValueError("Non-empty completions, question and documents batches are required")
    n = len(completions)
    if template_version is None:
        template_version = get_template_version()
    versions = [template_version] * n if isinstance(template_version, str) else template_version
    for name, values in (("question", question), ("documents", documents),
                         ("template_version", versions)):
        if isinstance(values, str) or len(values) != n:
            raise ValueError(f"Expected {n} {name} entries, one per completion")

    items = []
    for index, (q, docs, completion, version) in enumerate(zip(question, documents, completions, versions)):
        if not isinstance(q, str) or not q.strip() or not isinstance(docs, str) or not docs.strip():
            raise ValueError(f"Non-empty question and documents required for trace {index}")
        if version not in _APPLICABLE_JUDGE_FIELDS:
            raise ValueError(f"No faithfulness judge for template {version!r}")
        if isinstance(completion, list) and completion and isinstance(completion[0], dict):
            completion = completion[0].get("content")
        if not isinstance(completion, str):
            raise ValueError(f"Expected a response string for trace {index}")
        items.append((q, docs, completion, version))

    results = _call_judge_batch(items, use_cache=use_cache)
    for result, version in zip(results, versions):
        fields = _APPLICABLE_JUDGE_FIELDS[version]
        result["checks"] = {f: result[f] for f in fields}
        result["component_mean"] = sum(result["checks"].values()) / len(fields)
    return results


def judge_overall_consistency_reward(completions, question=None, documents=None, messages=None, template_version=None, **kwargs):
    """GRPO R_faith (Eq. 12): mean of the applicable binary checks per trace.

    The offline evaluation script uses the separate overall verdict (Eq. 13).
    Newly generated datasets supply explicit inputs. Older datasets can supply
    user messages with query/docs or question/documents tags instead.
    """
    if (question is None or documents is None) and messages is not None:
        extracted_questions, extracted_docs = extract_question_documents_from_messages(messages)
        if question is None:
            question = extracted_questions
        if documents is None:
            documents = extracted_docs

    judgments = judge_traces(completions, question, documents, template_version, use_cache=True)
    return [item["component_mean"] for item in judgments]
