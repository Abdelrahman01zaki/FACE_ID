"""Read-only, privacy-safe summary of verification threshold availability."""

import math
from typing import Any

from visionid.metrics import MEASURES


def verification_threshold_overview(measure: object, threshold: object) -> dict[str, Any]:
    """Describe the active deployment setting without inventing evaluation evidence.

    This endpoint intentionally accepts no scores or evaluation records. The app only has the
    active runtime configuration; provenance and validation/test summaries are not loaded here.
    """
    if not isinstance(measure, str) or measure not in MEASURES:
        raise ValueError("deployment distance measure is missing or invalid")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("deployment threshold is missing or invalid")
    try:
        threshold_value = float(threshold)
    except (OverflowError, ValueError):
        raise ValueError("deployment threshold is missing or invalid") from None
    if not math.isfinite(threshold_value):
        raise ValueError("deployment threshold is missing or invalid")

    unavailable_metrics = {
        "status": "unavailable",
        "far": None,
        "frr": None,
        "genuine_count": None,
        "impostor_count": None,
    }
    return {
        "status": "no_evaluation_record_loaded",
        "dataset": {"status": "unavailable", "label": None},
        "distance_measure": {"status": "available", "value": measure},
        "selected_threshold": {
            "status": "unavailable",
            "value": None,
            "source_split": "not recorded",
            "selection_method": "not recorded",
        },
        "active_deployment_threshold": {
            "status": "available",
            "value": threshold_value,
            "source": "active deployment configuration",
            "source_split": "not recorded",
            "selection_method": "not recorded",
            "provenance_status": "unavailable",
        },
        "validation": {"split": "validation", **unavailable_metrics},
        "test": {
            "split": "test",
            **unavailable_metrics,
            "calculation_status": "not_computed_by_this_read_only_endpoint",
        },
        "score_distribution": {
            "status": "unavailable",
            "genuine": None,
            "impostor": None,
        },
        "roc_det": {
            "status": "not_computed",
            "roc": None,
            "det": None,
        },
        "limitations": [
            "No validated evaluation record is loaded; FAR, FRR, counts, and score distributions are unavailable.",
            "The active threshold is shown from deployment configuration only; its selection split and method are not recorded here.",
            "The repository webcam deployment calibration uses s2+s3 and ORL unknown_val+unknown_test; it includes held-out data and is not presented as validation-only threshold selection.",
            "This read-only endpoint does not calculate metrics, select thresholds, or access evaluation artifacts.",
            "The existing one-person webcam threshold is not evidence of multi-person verification accuracy.",
        ],
    }
