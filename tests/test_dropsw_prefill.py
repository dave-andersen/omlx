# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.model_settings import ModelSettings, dropsw_prefill_on
from omlx.patches import dropsw_prefill as patch
from omlx.patches import qwen35_q4_mlp


def _qlinear(input_dim=2048, output_dim=2048):
    lin = nn.Linear(input_dim, output_dim, bias=False)
    lin.weight = mx.random.normal((output_dim, input_dim)).astype(mx.bfloat16) * 0.02
    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4, mode="affine")


class _DummyMLP(nn.Module):
    def __init__(self, dim=2048, hidden=4096):
        super().__init__()
        self.gate_proj = _qlinear(dim, hidden)
        self.up_proj = _qlinear(dim, hidden)
        self.down_proj = _qlinear(hidden, dim)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyBlock(nn.Module):
    def __init__(self, dim=2048, hidden=4096):
        super().__init__()
        self.mlp = _DummyMLP(dim, hidden)

    def __call__(self, x):
        return x + self.mlp(x)


class _DummyTextModel(nn.Module):
    def __init__(self, dim=2048, hidden=4096):
        super().__init__()
        self.layers = [_DummyBlock(dim, hidden)]

    def __call__(self, x, cache=None):
        for layer in self.layers:
            x = layer(x)
        return x


class _DummyLanguageModel(nn.Module):
    def __init__(self, dim=2048, hidden=4096):
        super().__init__()
        self.model = _DummyTextModel(dim, hidden)
        self.lm_head = _qlinear(dim, 2048)


def _vlm_model():
    return SimpleNamespace(
        language_model=_DummyLanguageModel(),
        vision_tower=_qlinear(),
    )


def test_model_settings_exclusivity():
    assert dropsw_prefill_on(ModelSettings(dropsw_prefill_enabled=True)) is True
    assert dropsw_prefill_on(ModelSettings()) is False

    with pytest.raises(ValueError, match="dropsw_prefill_enabled"):
        ModelSettings(dropsw_prefill_enabled=True, a8_prefill_enabled=True)

    with pytest.raises(ValueError, match="dropsw_prefill_enabled"):
        ModelSettings(dropsw_prefill_enabled=True, qwen35_ane_prefill_enabled=True)


def test_declines_on_nax_hardware(monkeypatch):
    monkeypatch.setattr(patch, "is_nax_available", lambda: True)
    assert patch.dropsw_prefill_supported() is False
    assert patch.apply_dropsw_prefill_patch(_vlm_model()) == 0


def test_declines_when_dropsw_missing(monkeypatch):
    monkeypatch.setattr(patch, "dropsw", None)
    assert patch.dropsw_prefill_supported() is False
    assert patch.apply_dropsw_prefill_patch(_vlm_model()) == 0


def test_instance_scoped_and_preserves_quantized_linear_hooks(monkeypatch):
    if patch.dropsw is None or not mx.metal.is_available():
        pytest.skip("dropsw or Metal not available")
    monkeypatch.setattr(patch, "is_nax_available", lambda: False)

    model = _vlm_model()
    other = _vlm_model()
    weight = model.language_model.model.layers[0].mlp.gate_proj.weight

    patched = patch.apply_dropsw_prefill_patch(model, coexec=False)
    assert patched == 3
    gate = model.language_model.model.layers[0].mlp.gate_proj
    assert isinstance(gate, nn.QuantizedLinear)
    assert gate.weight is weight
    assert getattr(gate, "_omlx_dropsw", False) is True
    assert type(model.language_model.lm_head) is nn.QuantizedLinear
    assert type(model.vision_tower) is nn.QuantizedLinear
    assert (
        type(other.language_model.model.layers[0].mlp.gate_proj) is nn.QuantizedLinear
    )
    assert model.language_model._omlx_prefill_scratch_bytes > 0
    assert (
        qwen35_q4_mlp._is_supported_affine_linear_shape(
            gate, mx.bfloat16, 3, 2048, 2048
        )
        is False
    )

    # Verify small-M decode still routes through class-level QuantizedLinear.__call__
    # (used by oMLX verify/decode kernels such as qwen35_verify_qmm).
    hits = []
    orig_call = nn.QuantizedLinear.__call__

    def _spy(self, x):
        hits.append(x.shape)
        return orig_call(self, x)

    nn.QuantizedLinear.__call__ = _spy
    try:
        x_dec = mx.zeros((1, 4, 2048), dtype=mx.bfloat16)
        out = gate(x_dec)
        mx.eval(out)
    finally:
        nn.QuantizedLinear.__call__ = orig_call
    assert hits == [(1, 4, 2048)]
