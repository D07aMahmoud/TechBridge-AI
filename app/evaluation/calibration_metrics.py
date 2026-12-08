"""Statistical agreement, retrieval, and threshold-calibration metrics for AI-M5."""

import math
from typing import Any

from app.evaluation.benchmark_runner import compute_qwk, compute_weighted_f1
from app.services.performance_metrics import (
    AVERAGE_MIN_SCORE,
    EXCELLENT_MIN_SCORE,
    GOOD_MIN_SCORE,
    classify_performance_band,
)

MIN_CALIBRATION_SAMPLES = 30
MIN_RETRIEVAL_CALIBRATION_SAMPLES = 20


def compute_mae(y_true: list[float], y_pred: list[float]) -> float | None:
    if not y_true or len(y_true) != len(y_pred):
        return None
    return round(sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true), 4)


def compute_rmse(y_true: list[float], y_pred: list[float]) -> float | None:
    if not y_true or len(y_true) != len(y_pred):
        return None
    mse = sum((t - p) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true)
    return round(math.sqrt(mse), 4)


def compute_pearson_r(y_true: list[float], y_pred: list[float]) -> float | None:
    n = len(y_true)
    if n < 2 or len(y_pred) != n:
        return None
    mean_t = sum(y_true) / n
    mean_p = sum(y_pred) / n
    cov = sum((t - mean_t) * (p - mean_p) for t, p in zip(y_true, y_pred))
    var_t = sum((t - mean_t) ** 2 for t in y_true)
    var_p = sum((p - mean_p) ** 2 for p in y_pred)
    denom = math.sqrt(var_t * var_p)
    if denom == 0.0:
        return None
    return round(cov / denom, 4)


def compute_adjacent_agreement(
    y_true: list[float],
    y_pred: list[float],
    *,
    tolerance: float = 10.0,
) -> float | None:
    if not y_true or len(y_true) != len(y_pred):
        return None
    hits = sum(1 for t, p in zip(y_true, y_pred) if abs(t - p) <= tolerance)
    return round(hits / len(y_true), 4)


def calibrate_exam_score_bands(
    human_scores: list[float],
    human_labels: list[str],
    *,
    is_real_data: bool,
) -> dict[str, Any]:
    """
    Evaluate provisional (35, 85) score-band alignment and suggest candidate cuts
    ONLY when real labeled data meets MIN_CALIBRATION_SAMPLES.
    """
    n = len(human_scores)
    if n == 0 or n != len(human_labels):
        return {
            "calibrated": False,
            "status": "insufficient_real_data",
            "sample_count": n,
            "current_thresholds": {"incorrect_lt": 35, "correct_ge": 85},
            "current_human_label_agreement": None,
            "recommended_thresholds": None,
        }

    def band_for(score: float, partial_min: int, correct_min: int) -> str:
        if score >= correct_min:
            return "Correct"
        if score >= partial_min:
            return "Partially Correct"
        return "Incorrect"

    current_hits = sum(
        1
        for s, lbl in zip(human_scores, human_labels)
        if band_for(s, 35, 85) == lbl
    )
    current_agreement = round(current_hits / n, 4)

    if not is_real_data or n < MIN_CALIBRATION_SAMPLES:
        return {
            "calibrated": False,
            "status": "insufficient_real_data",
            "sample_count": n,
            "min_required_samples": MIN_CALIBRATION_SAMPLES,
            "current_thresholds": {"incorrect_lt": 35, "correct_ge": 85},
            "current_human_label_agreement": current_agreement,
            "recommended_thresholds": None,
        }

    best_pair = (35, 85)
    best_acc = current_agreement
    for p_min in range(25, 56, 5):
        for c_min in range(75, 96, 5):
            if p_min >= c_min:
                continue
            acc = sum(
                1
                for s, lbl in zip(human_scores, human_labels)
                if band_for(s, p_min, c_min) == lbl
            ) / n
            if acc > best_acc:
                best_acc = round(acc, 4)
                best_pair = (p_min, c_min)

    return {
        "calibrated": True,
        "status": "calibrated_on_real_data",
        "sample_count": n,
        "current_thresholds": {"incorrect_lt": 35, "correct_ge": 85},
        "current_human_label_agreement": current_agreement,
        "recommended_thresholds": {
            "incorrect_lt": best_pair[0],
            "correct_ge": best_pair[1],
            "agreement": best_acc,
        },
    }


def calibrate_retrieval_distances(
    relevant_distances: list[float],
    irrelevant_distances: list[float],
    *,
    is_real_data: bool,
) -> dict[str, Any]:
    """Recommend cosine-distance cutoff only when real labeled distributions exist."""
    n_rel = len(relevant_distances)
    n_irrel = len(irrelevant_distances)
    total = n_rel + n_irrel

    rel_mean = round(sum(relevant_distances) / n_rel, 4) if n_rel else None
    irrel_mean = round(sum(irrelevant_distances) / n_irrel, 4) if n_irrel else None

    if not is_real_data or n_rel < MIN_RETRIEVAL_CALIBRATION_SAMPLES or n_irrel < MIN_RETRIEVAL_CALIBRATION_SAMPLES:
        return {
            "calibrated": False,
            "status": "insufficient_real_data",
            "relevant_count": n_rel,
            "irrelevant_count": n_irrel,
            "min_required_per_class": MIN_RETRIEVAL_CALIBRATION_SAMPLES,
            "relevant_mean_distance": rel_mean,
            "irrelevant_mean_distance": irrel_mean,
            "recommended_max_distance": None,
        }

    candidates = sorted(set(relevant_distances + irrelevant_distances))
    best_thresh = candidates[0]
    best_youden = -2.0
    for thresh in candidates:
        tpr = sum(1 for d in relevant_distances if d <= thresh) / n_rel
        fpr = sum(1 for d in irrelevant_distances if d <= thresh) / n_irrel
        youden = tpr - fpr
        if youden > best_youden:
            best_youden = youden
            best_thresh = thresh

    return {
        "calibrated": True,
        "status": "calibrated_on_real_data",
        "total_pairs": total,
        "relevant_mean_distance": rel_mean,
        "irrelevant_mean_distance": irrel_mean,
        "recommended_max_distance": round(best_thresh, 4),
        "youden_j": round(best_youden, 4),
    }


def compute_threshold_stability(
    scores: list[float],
    *,
    perturbation: float = 1.0,
) -> dict[str, Any]:
    """Measure sensitivity of performance band classification to +-perturbation score jitter."""
    valid_scores = [s for s in scores if s is not None]
    if not valid_scores:
        return {
            "evaluated_count": 0,
            "perturbation_points": perturbation,
            "band_flip_rate": None,
            "stability_rate": None,
            "thresholds": {
                "excellent_min": EXCELLENT_MIN_SCORE,
                "good_min": GOOD_MIN_SCORE,
                "average_min": AVERAGE_MIN_SCORE,
            },
        }

    flips = 0
    for s in valid_scores:
        base_band = classify_performance_band(s)
        up_band = classify_performance_band(min(100.0, s + perturbation))
        down_band = classify_performance_band(max(0.0, s - perturbation))
        if up_band != base_band or down_band != base_band:
            flips += 1

    flip_rate = round(flips / len(valid_scores), 4)
    return {
        "evaluated_count": len(valid_scores),
        "perturbation_points": perturbation,
        "band_flip_rate": flip_rate,
        "stability_rate": round(1.0 - flip_rate, 4),
        "thresholds": {
            "excellent_min": EXCELLENT_MIN_SCORE,
            "good_min": GOOD_MIN_SCORE,
            "average_min": AVERAGE_MIN_SCORE,
        },
    }
