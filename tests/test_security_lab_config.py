import math
from dataclasses import FrozenInstanceError

import pytest

from visionid.security_lab import LabConfig, QuantizationConfig


@pytest.mark.parametrize("bad", [0, -0.05, float("nan"), float("inf"), float("-inf"), True, "0.05", 10**400])
def test_quantization_step_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        LabConfig.quantized(bad)


def test_disabled_config_is_explicit_by_default():
    config = LabConfig.disabled()
    assert config.enabled is False
    assert config.quantization is None
    assert config.quantize_step() is None


def test_valid_quantization_config():
    config = LabConfig.quantized(0.05)
    assert config.enabled is True
    assert config.protocol_id == "visionid-security-lab"
    assert config.protocol_revision == "v1.2-amendment-2a"
    assert config.quantization == QuantizationConfig(step=0.05)
    assert config.quantize_step() == 0.05


def test_quantization_config_is_frozen():
    quantization = QuantizationConfig(step=0.05)
    lab = LabConfig(enabled=True, quantization=quantization)
    with pytest.raises((AttributeError, FrozenInstanceError)):
        quantization.step = 0.1
    with pytest.raises((AttributeError, FrozenInstanceError)):
        lab.enabled = False


def test_copy_does_not_mutate_original():
    original = LabConfig.quantized(0.05)
    copied = LabConfig(
        enabled=original.enabled,
        protocol_id=original.protocol_id,
        protocol_revision=original.protocol_revision,
        quantization=QuantizationConfig(step=original.quantization.step),
    )
    assert copied is not original
    assert copied == original


def test_deployment_compatibility_is_disabled_when_key_missing_or_none():
    assert LabConfig.from_deployment({}).quantize_step() is None
    assert LabConfig.from_deployment({"quantize_step": None}).quantize_step() is None


def test_deployment_compatibility_accepts_quantization():
    config = LabConfig.from_deployment({"quantize_step": 0.05})
    assert config.quantize_step() == 0.05


def test_lab_config_rejects_disabled_with_quantization():
    with pytest.raises(ValueError):
        LabConfig(enabled=False, quantization=QuantizationConfig(step=0.05))


def test_lab_config_rejects_enabled_without_quantization():
    with pytest.raises(ValueError, match="enabled lab mode requires quantization configuration"):
        LabConfig(enabled=True)


def test_quantization_step_rejects_negative_zero():
    with pytest.raises(ValueError):
        LabConfig.quantized(-0.0)


def test_quantization_step_is_finite():
    step = LabConfig.quantized(0.25).quantize_step()
    assert step is not None
    assert math.isfinite(step)
