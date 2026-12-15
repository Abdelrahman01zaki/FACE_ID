"""Read-only, privacy-safe status for the Security Lab web overview."""

from typing import Any

from visionid.security_lab.config import LabConfig


def security_lab_overview(lab_config: LabConfig) -> dict[str, Any]:
    """Report source/runtime state without inspecting execution or artifact files."""
    quantization: dict[str, Any] = {
        "implementation_status": "present_in_source",
        "runtime_status": "enabled" if lab_config.enabled else "disabled",
        "raw_decision_unchanged": True,
    }
    if lab_config.enabled:
        effective_step = lab_config.quantize_step()
        if effective_step is None:
            raise ValueError("enabled quantization has no effective step")
        quantization["effective_step"] = effective_step

    return {
        "research_purpose": "Study score-based reconstruction and response quantization for the classical VisionID pipeline.",
        "hill_climbing_attack": {
            "implementation_status": "present_in_source",
        },
        "quantization_defense": quantization,
        "protocol": {
            "protocol_id": "visionid-security-lab",
            "protocol_revision": "v1.2-amendment-2a",
            "frozen": True,
        },
        "experiment": {
            "configuration_status": "declared_in_source",
            "execution_status": "not_tracked",
            "max_queries": 5000,
            "seeds": [0, 1, 2, 3, 4],
            "dataset": "ORL",
            "subject_split": "Defined by the approved protocol; not displayed by this overview",
        },
        "artifacts": {
            "availability": "not_checked",
            "integrity": "not_verified",
        },
        "historical_results": {"status": "not_verified"},
        "limitations": [
            "This page reports source configuration and effective runtime quantization only.",
            "Experiment execution is not tracked, and artifact availability is not checked by this page.",
            "Historical results have not been independently verified by this page.",
            "This is a research demonstration, not a security claim.",
            "No real biometric data or protected artifact directories are used by this page.",
            "A synthetic ORL study does not establish real-world resistance.",
        ],
    }
