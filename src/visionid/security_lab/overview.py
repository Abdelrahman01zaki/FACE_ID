"""Read-only aggregate status for the Security Lab web overview."""

from typing import Any


def security_lab_overview() -> dict[str, Any]:
    """Return public, aggregate implementation status without filesystem inspection."""
    return {
        "research_purpose": "Study score-based reconstruction and response quantization for the classical VisionID pipeline.",
        "hill_climbing_attack": {
            "status": "configured_in_code",
            "implementation": "protocol and synthetic attack harness are configured on the branch",
            "executed": False,
        },
        "quantization_defense": {
            "status": "configured_in_code",
            "quantize_step": 0.05,
            "raw_decision_unchanged": True,
        },
        "protocol": {
            "protocol_id": "visionid-security-lab",
            "protocol_revision": "v1.2-amendment-2a",
            "frozen": True,
            "historical_results_verified": False,
        },
        "experiment": {
            "status": "not_run_by_web_app",
            "max_queries": 5000,
            "seeds": [0, 1, 2, 3, 4],
            "dataset": "ORL",
            "subject_split": "Defined by the approved protocol; not displayed by this overview",
        },
        "artifacts": {
            "availability": "not_verified",
            "integrity": "not_verified",
            "baseline_exists": None,
            "quantized_exists": None,
        },
        "limitations": [
            "This is a research demonstration, not a security claim.",
            "No real biometric data or protected artifact directories are used by this page.",
            "A synthetic ORL study does not establish real-world resistance.",
        ],
    }
