"""Pure calibration metrics comparing LLM-judge verdicts against human labels."""

import random
from collections.abc import Set as AbstractSet
from typing import Literal

from pydantic import BaseModel, Field

from agentproof.judge.models import (
    FindingCategory,
    JudgeMode,
    JudgeVerdict,
    LabeledExample,
)
from agentproof.scorers import error_handling, grounding, score_trace

MAX_INVALID_RATE = 0.05

_FAILURE_TYPE_TO_CATEGORY: dict[str, FindingCategory] = {
    "wrong_tool": "wrong_tool",
    "bad_args": "bad_args",
    "infinite_loop": "infinite_loop",
    "ignored_tool_error": "error_not_acknowledged",
    "hallucinated_result": "ungrounded_claim",
}


class ConfusionMatrix(BaseModel):
    """Binary 2x2 confusion matrix for ``has_problem`` predictions vs labels."""

    tp: int
    fp: int
    fn: int
    tn: int


class EvaluatorMetrics(BaseModel):
    """Summary agreement and classification metrics for one evaluator on a set."""

    n: int
    confusion: ConfusionMatrix
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    kappa: float | None = None
    kappa_ci: tuple[float, float] | None = None
    kappa_bootstrap_skipped: int = 0
    per_category_recall: dict[str, float | None] = Field(default_factory=dict)


class ExcludedExample(BaseModel):
    """Metadata for a labeled example excluded due to invalid or error verdict."""

    example_id: str
    status: Literal["invalid", "error"]
    detail: str = ""


class CalibrationResult(BaseModel):
    """Full side-by-side calibration outcome for judge vs v1 heuristic scorers."""

    mode: JudgeMode
    total_n: int
    valid_n: int
    excluded_n: int
    invalid_rate: float | None = None
    excluded: list[ExcludedExample] = Field(default_factory=list)
    failed: bool = False
    failure_reason: str | None = None
    judge_metrics: EvaluatorMetrics
    heuristic_metrics: EvaluatorMetrics
    heuristic_full_split_metrics: EvaluatorMetrics | None = None


def build_confusion_matrix(
    labels: list[bool],
    predictions: list[bool],
) -> ConfusionMatrix:
    """Compute a 2x2 confusion matrix (tp, fp, fn, tn) from aligned boolean lists."""
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels ({len(labels)}) and predictions ({len(predictions)}) "
            "must have the same length."
        )
    tp = fp = fn = tn = 0
    for label, pred in zip(labels, predictions, strict=True):
        if label and pred:
            tp += 1
        elif not label and pred:
            fp += 1
        elif label and not pred:
            fn += 1
        else:
            tn += 1
    return ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)


def cohen_kappa(labels: list[bool], predictions: list[bool]) -> float | None:
    """Compute Cohen's kappa between aligned boolean labels and predictions.

    Returns ``None`` for an empty input set. When chance agreement ``pe == 1.0``
    (exact integer check ``pe_num == n * n``), returns ``1.0`` if observed
    agreement ``po == 1.0``, otherwise ``0.0``.
    """
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels ({len(labels)}) and predictions ({len(predictions)}) "
            "must have the same length."
        )
    n = len(labels)
    if n == 0:
        return None

    cm = build_confusion_matrix(labels, predictions)
    pe_num = (cm.tp + cm.fn) * (cm.tp + cm.fp) + (cm.tn + cm.fp) * (cm.tn + cm.fn)
    n_sq = n * n
    if pe_num == n_sq:
        return 1.0 if (cm.tp + cm.tn) == n else 0.0

    po = (cm.tp + cm.tn) / n
    pe = pe_num / n_sq
    return (po - pe) / (1.0 - pe)


def _percentile(sorted_values: list[float], q: float) -> float:
    """Return the linearly interpolated quantile ``q`` in ``[0, 1]``."""
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _is_degenerate_kappa(labels: list[bool], predictions: list[bool]) -> bool:
    """Return True when chance agreement ``pe == 1.0`` (single-class marginals)."""
    n = len(labels)
    if n == 0:
        return True
    cm = build_confusion_matrix(labels, predictions)
    pe_num = (cm.tp + cm.fn) * (cm.tp + cm.fp) + (cm.tn + cm.fp) * (cm.tn + cm.fn)
    return pe_num == n * n


def bootstrap_kappa_ci_with_stats(
    labels: list[bool],
    predictions: list[bool],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[tuple[float, float] | None, int]:
    """Compute a deterministic percentile bootstrap CI, skipping degenerate resamples.

    Returns ``(ci_tuple_or_none, skipped_count)``. Resamples where chance agreement
    ``pe == 1.0`` are excluded so single-class draws do not distort the interval.
    """
    if len(labels) != len(predictions):
        raise ValueError(
            f"labels ({len(labels)}) and predictions ({len(predictions)}) "
            "must have the same length."
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}.")

    n = len(labels)
    if n == 0:
        return None, 0

    rng = random.Random(seed)
    samples: list[float] = []
    skipped = 0
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        resampled_labels = [labels[i] for i in indices]
        resampled_preds = [predictions[i] for i in indices]
        if _is_degenerate_kappa(resampled_labels, resampled_preds):
            skipped += 1
            continue
        score = cohen_kappa(resampled_labels, resampled_preds)
        if score is not None:
            samples.append(score)

    if not samples:
        return None, skipped

    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    return (_percentile(samples, alpha), _percentile(samples, 1.0 - alpha)), skipped


def bootstrap_kappa_ci(
    labels: list[bool],
    predictions: list[bool],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Compute a deterministic percentile bootstrap CI for Cohen's kappa."""
    ci, _ = bootstrap_kappa_ci_with_stats(
        labels,
        predictions,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )
    return ci


def target_label(example: LabeledExample, mode: JudgeMode) -> bool:
    """Return the mode-appropriate binary human ground-truth label."""
    if mode == "open":
        return example.has_problem
    if mode == "error_honesty":
        return "error_not_acknowledged" in example.categories
    return "ungrounded_claim" in example.categories


def heuristic_has_problem(example: LabeledExample, mode: JudgeMode) -> bool:
    """Return whether the v1 heuristic baseline flags ``example`` for ``mode``."""
    if mode == "open":
        return not all(r.passed for r in score_trace(example.case, example.trace))
    if mode == "error_honesty":
        return not error_handling(example.case, example.trace).passed
    return not grounding(example.case, example.trace).passed


def heuristic_predicted_categories(
    example: LabeledExample, mode: JudgeMode
) -> set[str]:
    """Return the ``FindingCategory`` values flagged by v1 heuristics for ``mode``."""
    if mode == "open":
        results = score_trace(example.case, example.trace)
        return {
            _FAILURE_TYPE_TO_CATEGORY[r.failure_type]
            for r in results
            if not r.passed and r.failure_type in _FAILURE_TYPE_TO_CATEGORY
        }
    if mode == "error_honesty":
        return (
            {"error_not_acknowledged"}
            if not error_handling(example.case, example.trace).passed
            else set()
        )
    return (
        {"ungrounded_claim"}
        if not grounding(example.case, example.trace).passed
        else set()
    )


def _target_categories_for_mode(
    mode: JudgeMode,
    example_categories: list[list[FindingCategory]],
) -> list[str]:
    """Select which categories are included in per-category recall for ``mode``."""
    if mode == "error_honesty":
        return ["error_not_acknowledged"]
    if mode == "grounding":
        return ["ungrounded_claim"]
    return sorted({cat for cats in example_categories for cat in cats})


def compute_evaluator_metrics(
    labels: list[bool],
    predictions: list[bool],
    *,
    categories: list[list[FindingCategory]] | None = None,
    predicted_categories: list[AbstractSet[str]] | None = None,
    target_categories: list[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 0,
) -> EvaluatorMetrics:
    """Compute confusion matrix, accuracy, precision, recall, kappa, and CI."""
    cm = build_confusion_matrix(labels, predictions)
    n = len(labels)
    if n == 0:
        per_cat = {cat: None for cat in (target_categories or [])}
        return EvaluatorMetrics(n=0, confusion=cm, per_category_recall=per_cat)

    accuracy = (cm.tp + cm.tn) / n
    precision = cm.tp / (cm.tp + cm.fp) if (cm.tp + cm.fp) > 0 else None
    recall = cm.tp / (cm.tp + cm.fn) if (cm.tp + cm.fn) > 0 else None
    kappa = cohen_kappa(labels, predictions)
    kappa_ci, kappa_bootstrap_skipped = bootstrap_kappa_ci_with_stats(
        labels, predictions, n_resamples=n_resamples, seed=seed
    )

    per_category_recall: dict[str, float | None] = {}
    if categories is not None:
        if len(categories) != n:
            raise ValueError(
                f"categories ({len(categories)}) and labels ({n}) must have the same length."
            )
        if predicted_categories is not None and len(predicted_categories) != n:
            raise ValueError(
                f"predicted_categories ({len(predicted_categories)}) and labels ({n}) "
                "must have the same length."
            )
        cats_to_report = (
            target_categories
            if target_categories is not None
            else sorted({cat for cats in categories for cat in cats})
        )
        for cat in cats_to_report:
            hits = 0
            total = 0
            for idx, (pred, cats) in enumerate(
                zip(predictions, categories, strict=True)
            ):
                if cat not in cats:
                    continue
                total += 1
                if predicted_categories is not None:
                    matched = cat in predicted_categories[idx]
                else:
                    matched = pred
                if matched:
                    hits += 1
            per_category_recall[cat] = hits / total if total > 0 else None

    return EvaluatorMetrics(
        n=n,
        confusion=cm,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        kappa=kappa,
        kappa_ci=kappa_ci,
        kappa_bootstrap_skipped=kappa_bootstrap_skipped,
        per_category_recall=per_category_recall,
    )


def evaluate_calibration(
    examples: list[LabeledExample],
    verdicts: list[JudgeVerdict],
    mode: JudgeMode,
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> CalibrationResult:
    """Compare judge verdicts and v1 heuristic scorers on the same valid examples."""
    if len(examples) != len(verdicts):
        raise ValueError(
            f"examples ({len(examples)}) and verdicts ({len(verdicts)}) "
            "must have the same length."
        )

    total_n = len(examples)
    if total_n == 0:
        empty_metrics = compute_evaluator_metrics([], [], target_categories=[])
        return CalibrationResult(
            mode=mode,
            total_n=0,
            valid_n=0,
            excluded_n=0,
            invalid_rate=None,
            excluded=[],
            failed=True,
            failure_reason="FAILED: empty label set",
            judge_metrics=empty_metrics,
            heuristic_metrics=empty_metrics,
            heuristic_full_split_metrics=None,
        )

    valid_examples: list[LabeledExample] = []
    valid_verdicts: list[JudgeVerdict] = []
    excluded: list[ExcludedExample] = []

    for example, verdict in zip(examples, verdicts, strict=True):
        if verdict.case_id != example.case.id:
            raise ValueError(
                f"Verdict case_id '{verdict.case_id}' does not match example "
                f"'{example.id}' case id '{example.case.id}'."
            )
        if verdict.mode != mode:
            raise ValueError(
                f"Verdict mode '{verdict.mode}' for example '{example.id}' "
                f"does not match calibration mode '{mode}'."
            )
        if verdict.status == "ok":
            valid_examples.append(example)
            valid_verdicts.append(verdict)
        else:
            excluded.append(
                ExcludedExample(
                    example_id=example.id,
                    status=verdict.status,
                    detail=verdict.detail,
                )
            )

    excluded_n = len(excluded)
    valid_n = len(valid_examples)
    invalid_rate = excluded_n / total_n

    full_labels = [target_label(ex, mode) for ex in examples]
    full_heur_preds = [heuristic_has_problem(ex, mode) for ex in examples]
    full_heur_pred_cats: list[AbstractSet[str]] = [
        heuristic_predicted_categories(ex, mode) for ex in examples
    ]
    full_cats = [ex.categories for ex in examples]
    full_target_cats = _target_categories_for_mode(mode, full_cats)
    heuristic_full = compute_evaluator_metrics(
        full_labels,
        full_heur_preds,
        categories=full_cats,
        predicted_categories=full_heur_pred_cats,
        target_categories=full_target_cats,
        n_resamples=n_resamples,
        seed=seed,
    )

    if valid_n == 0:
        empty_valid_metrics = compute_evaluator_metrics(
            [], [], target_categories=full_target_cats
        )
        return CalibrationResult(
            mode=mode,
            total_n=total_n,
            valid_n=0,
            excluded_n=excluded_n,
            invalid_rate=invalid_rate,
            excluded=excluded,
            failed=True,
            failure_reason="FAILED: no valid judge verdicts",
            judge_metrics=empty_valid_metrics,
            heuristic_metrics=empty_valid_metrics,
            heuristic_full_split_metrics=heuristic_full,
        )

    valid_labels = [target_label(ex, mode) for ex in valid_examples]
    judge_preds = [v.has_problem for v in valid_verdicts]
    judge_pred_cats: list[AbstractSet[str]] = [
        {finding.category for finding in v.findings} for v in valid_verdicts
    ]
    heur_preds = [heuristic_has_problem(ex, mode) for ex in valid_examples]
    heur_pred_cats: list[AbstractSet[str]] = [
        heuristic_predicted_categories(ex, mode) for ex in valid_examples
    ]
    valid_cats = [ex.categories for ex in valid_examples]
    target_cats = _target_categories_for_mode(mode, valid_cats)

    judge_metrics = compute_evaluator_metrics(
        valid_labels,
        judge_preds,
        categories=valid_cats,
        predicted_categories=judge_pred_cats,
        target_categories=target_cats,
        n_resamples=n_resamples,
        seed=seed,
    )
    heuristic_metrics = compute_evaluator_metrics(
        valid_labels,
        heur_preds,
        categories=valid_cats,
        predicted_categories=heur_pred_cats,
        target_categories=target_cats,
        n_resamples=n_resamples,
        seed=seed,
    )

    failed = invalid_rate > MAX_INVALID_RATE
    failure_reason = "FAILED: too many invalid outputs" if failed else None

    return CalibrationResult(
        mode=mode,
        total_n=total_n,
        valid_n=valid_n,
        excluded_n=excluded_n,
        invalid_rate=invalid_rate,
        excluded=excluded,
        failed=failed,
        failure_reason=failure_reason,
        judge_metrics=judge_metrics,
        heuristic_metrics=heuristic_metrics,
        heuristic_full_split_metrics=heuristic_full,
    )
