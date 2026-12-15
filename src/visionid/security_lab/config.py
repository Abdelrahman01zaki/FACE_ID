"""Typed, isolated configuration for Security Lab response policies.

This module is deliberately separate from recognition deployment settings. A lab
configuration changes only an HTTP response policy; it does not alter PCA,
thresholding, matching, or gallery behavior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_PROTOCOL_ID = "visionid-security-lab"
DEFAULT_PROTOCOL_REVISION = "v1.2-amendment-2a"


def validate_quantization_step(value: object) -> float:
    """Return a positive finite quantization step, rejecting ambiguous types."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("quantize_step must be a positive finite number")
    try:
        step = float(value)
    except (OverflowError, ValueError):
        raise ValueError("quantize_step must be a positive finite number") from None
    if not math.isfinite(step) or step <= 0:
        raise ValueError("quantize_step must be a positive finite number")
    return step


@dataclass(frozen=True, slots=True)
class QuantizationConfig:
    """HTTP-distance quantization policy for a Security Lab run."""

    step: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "step", validate_quantization_step(self.step))


@dataclass(frozen=True, slots=True)
class LabConfig:
    """Application-level lab policy. Quantization is disabled unless requested."""

    enabled: bool = False
    protocol_id: str = DEFAULT_PROTOCOL_ID
    protocol_revision: str = DEFAULT_PROTOCOL_REVISION
    quantization: QuantizationConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if not isinstance(self.protocol_id, str) or not self.protocol_id.strip():
            raise ValueError("protocol_id must be a non-empty string")
        if not isinstance(self.protocol_revision, str) or not self.protocol_revision.strip():
            raise ValueError("protocol_revision must be a non-empty string")
        if self.quantization is not None and not isinstance(self.quantization, QuantizationConfig):
            raise ValueError("quantization must be a QuantizationConfig or None")
        if not self.enabled and self.quantization is not None:
            raise ValueError("quantization requires lab mode to be enabled")
        if self.enabled and self.quantization is None:
            raise ValueError("enabled lab mode requires quantization configuration")

    @classmethod
    def disabled(cls) -> "LabConfig":
        return cls()

    @classmethod
    def quantized(cls, step: object, *, protocol_revision: str = DEFAULT_PROTOCOL_REVISION) -> "LabConfig":
        quantization = QuantizationConfig(step=validate_quantization_step(step))
        return cls(
            enabled=True,
            protocol_revision=protocol_revision,
            quantization=quantization,
        )

    @classmethod
    def from_deployment(cls, deployment: dict[str, object]) -> "LabConfig":
        """Preserve compatibility with existing deployment dictionaries.

        A missing or null quantize_step means disabled. The key is accepted for
        compatibility and does not enable lab mode unless it is valid and present.
        """
        step = deployment.get("quantize_step")
        if step is None:
            return cls.disabled()
        return cls.quantized(step)

    def quantize_step(self) -> float | None:
        if not self.enabled or self.quantization is None:
            return None
        return self.quantization.step
