"""Read a single CRAFT evaluation pass without searching other runs for scores."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


@dataclass
class Run:
    path: Path
    rows: list[dict]
    summary: dict
    judge: tuple
    version: str

    @property
    def model(self):
        return self.summary.get("model", "unrecorded")

    @property
    def dataset(self):
        return self.summary.get("dataset", "unrecorded")


def score(value, field, location, *, binary=False):
    if (type(value) not in (int, float) or not 0 <= value <= 1
            or (binary and value not in (0, 1))):
        raise ValueError(f"{location}: missing or invalid {field}")
    return value


def metric(row, name, alias, location):
    if name in row and alias in row and row[name] != row[alias]:
        raise ValueError(f"{location}: conflicting {name} and {alias}")
    return score(row.get(name, row.get(alias)), name, location, binary=name == "em_score")


def read_object(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return obj


def check_summary(summary, path, rows, digest):
    run_dir = path.parent.name
    if run_dir.startswith("run_") and run_dir[4:].isdigit() and "run_index" in summary:
        if int(run_dir[4:]) != summary["run_index"]:
            raise ValueError(f"{path}: run index mismatch")
    if summary.get("num_samples") != len(rows):
        raise ValueError(f"{path}: sample count mismatch")
    if "predictions_sha256" in summary and summary["predictions_sha256"] != digest:
        raise ValueError(f"{path}: prediction digest mismatch")
    for key in ("model", "dataset", "template_version"):
        if not isinstance(summary.get(key), str) or not summary[key].strip():
            raise ValueError(f"{path}: missing {key}")
    if "dataset_sha256" in summary:
        dataset = Path(summary["dataset"])
        if not dataset.is_absolute():
            dataset = Path(__file__).resolve().parents[2] / dataset
        if not dataset.is_file():
            raise ValueError(f"{path}: cannot verify dataset digest without {dataset}")
        dataset_digest = hashlib.sha256()
        with dataset.open("rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                dataset_digest.update(block)
        if dataset_digest.hexdigest() != summary["dataset_sha256"]:
            raise ValueError(f"{path}: dataset digest mismatch")
    if "stop_words" in summary and (not isinstance(summary["stop_words"], list)
                                    or not all(isinstance(x, str) for x in summary["stop_words"])):
        raise ValueError(f"{path}: invalid stop_words")
    for key, column in (("em_score", "em"), ("f1_score", "f1"), ("format_score", "format_score")):
        if key in summary and not math.isclose(score(summary[key], key, path),
                                               fmean(score(r.get(column), column, path) for r in rows)):
            raise ValueError(f"{path}: inconsistent {key}")


def attach_verdicts(rows, path, digest, version):
    audit = read_object(path)
    if audit.get("predictions_sha256") != digest:
        raise ValueError(f"{path}: prediction digest mismatch")
    values = audit.get("verdicts")
    if (audit.get("template_version") != version or audit.get("num_samples") != len(rows)
            or not isinstance(values, list) or len(values) != len(rows)):
        raise ValueError(f"{path}: template or verdict count mismatch")
    for i, row in enumerate(rows):
        if type(row.get("idx")) is not int or row["idx"] != i:
            raise ValueError(f"{path}: expected prediction index {i}")
        row["faithfulness"] = score(values[i], "verdict", f"{path}[{i}]", binary=True)
    if score(audit.get("pass_rate"), "pass_rate", path) != fmean(values):
        raise ValueError(f"{path}: inconsistent pass_rate")
    if "disagreements" in audit or "disagreement_count" in audit:
        disagreements = audit.get("disagreements")
        if not isinstance(disagreements, list) or len(disagreements) != audit.get("disagreement_count"):
            raise ValueError(f"{path}: invalid disagreement count")
        seen = set()
        for item in disagreements:
            i = item.get("index") if isinstance(item, dict) else None
            if (type(i) is not int or i in seen or not 0 <= i < len(rows)
                    or item.get("id") != rows[i]["id"] or item.get("overall_consistency") != values[i]
                    or item.get("strict_overall_consistency") != 1 - values[i]):
                raise ValueError(f"{path}: inconsistent disagreement at index {i}")
            seen.add(i)
    if "judge_temperature" in audit and audit["judge_temperature"] != 0.0:
        raise ValueError(f"{path}: expected offline judge temperature 0")
    judge = (audit.get("judge_model"), audit.get("judge_mode"))
    if not all(isinstance(v, str) and v.strip() for v in judge):
        raise ValueError(f"{path}: missing judge identity")
    return judge


def load_run(path, *, version=None, allow_v5=False):
    """Use the exact file's verdict array, or explicitly reported inline legacy verdicts."""
    path = Path(path)
    if path.is_dir():
        path = path / "results.jsonl"
    summary_path = path.with_name("summary.json")
    audit_path = path.with_name("faithfulness.json")
    digest = hashlib.sha256()
    rows = []
    seen = set()
    with path.open("rb") as src:
        for line_no, line in enumerate(src, 1):
            digest.update(line)
            if not line.strip():
                continue
            location = f"{path}:{line_no}"
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            uid = row.get("id")
            if type(uid) not in (str, int) or not str(uid).strip() or uid in seen:
                raise ValueError(f"{location}: missing or duplicate sample ID")
            seen.add(uid)
            row["em"] = metric(row, "em_score", "exact_match", location)
            row["f1"] = metric(row, "f1_score", "f1", location)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty predictions")
    digest = digest.hexdigest()
    summary = {}
    if summary_path.exists():
        summary = read_object(summary_path)
        check_summary(summary, summary_path, rows, digest)
    for key in ("template_version", "model", "dataset", "judge_model", "judge_mode"):
        for row in rows:
            if key in row:
                if (not isinstance(row[key], str) or not row[key].strip()
                        or summary.setdefault(key, row[key]) != row[key]):
                    raise ValueError(f"{path}: inconsistent {key}")
    variant = summary.get("template_version", version)
    supported = ("v1", "v2", "v3", "v4", "v5") if allow_v5 else ("v1", "v2", "v3", "v4")
    if variant not in supported or (version is not None and variant != version):
        raise ValueError(f"{path}: expected template {version or supported}, found {variant!r}")
    inline = any(r.get("judge_scores") is not None for r in rows)
    if variant == "v5":
        if inline or audit_path.exists():
            raise ValueError(f"{path}: answer-only v5 cannot have faithfulness scores")
        judge = ()
    elif audit_path.exists():
        if inline:
            raise ValueError(f"{path}: ambiguous inline scores and faithfulness.json")
        judge = attach_verdicts(rows, audit_path, digest, variant)
        for key, value in zip(("judge_model", "judge_mode"), judge):
            if key in summary and summary[key] != value:
                raise ValueError(f"{path}: inconsistent {key}")
    elif inline:
        # Earlier code could replace overall_consistency with a strict conjunction.
        # Only the explicitly preserved raw judge decision is safe to compare.
        for i, row in enumerate(rows):
            attached = row.get("judge_scores")
            if not isinstance(attached, dict):
                raise ValueError(f"{path}[{i}]: missing inline judge scores")
            row["faithfulness"] = score(attached.get("judge_reported_overall_consistency"),
                                        "judge_reported_overall_consistency", f"{path}[{i}]", binary=True)
        judge = (summary.get("judge_model"), summary.get("judge_mode"))
    else:
        raise ValueError(f"{path}: missing faithfulness.json or verifiable inline verdicts")
    return Run(path, rows, summary, judge, variant)


def paired_runs(paths, version=None):
    """Require the same template, inputs, decoding settings and judge for paired reports."""
    runs = {label: load_run(path, version=version) for label, path in paths.items()}
    first = next(iter(runs.values()))
    seen_models = set()
    reference = None
    for run in runs.values():
        if run.model == "unrecorded" or run.model in seen_models or not all(run.judge):
            raise ValueError(f"{run.path}: need distinct recorded model IDs and a known judge")
        seen_models.add(run.model)
        if run.version != first.version or run.judge != first.judge:
            raise ValueError(f"{run.path}: different template or judge")
        for key in ("dataset_sha256", "temperature", "top_p", "max_new_tokens", "stop_words"):
            if run.summary.get(key) != first.summary.get(key):
                raise ValueError(f"{run.path}: different {key}")
        inputs = {}
        for row in run.rows:
            if (not all(isinstance(row.get(k), str) and row[k].strip() for k in ("question", "documents"))
                    or not row.get("ground_truth") or "supporting_ids" not in row):
                raise ValueError(f"{run.path}: missing sample inputs for {row['id']}")
            inputs[row["id"]] = tuple(row[k] for k in ("question", "documents", "ground_truth", "supporting_ids"))
        if reference is None:
            reference = inputs
        elif inputs != reference:
            raise ValueError(f"{run.path}: different sample IDs or inputs")
    return runs


def output_path(path, runs):
    path = Path(path)
    for run in runs:
        sources = [run.path, run.path.with_name("faithfulness.json"), run.path.with_name("summary.json")]
        if "dataset" in run.summary:
            sources.append(Path(__file__).resolve().parents[2] / run.dataset)
        for src in sources:
            if src.resolve() == path.resolve() or (src.exists() and path.exists() and src.samefile(path)):
                raise ValueError(f"{path}: cannot overwrite evaluation data")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
