# SPDX-License-Identifier: Apache-2.0
"""Opt-in DropSW Strassen-Winograd prefill acceleration for pre-NAX Macs.

Routes eligible long-prefill affine quantized and dense projections through
DropSW while preserving ``nn.QuantizedLinear`` / ``nn.Linear`` subclasses so
decode and speculative-verify patches continue to run unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

from ..custom_kernels.nax import is_nax_available

try:
    import dropsw
except ImportError:
    dropsw = None

logger = logging.getLogger(__name__)


def dropsw_prefill_supported() -> bool:
    """Return True when DropSW is installed and this GPU benefits from it."""
    if dropsw is None:
        return False
    if not mx.metal.is_available():
        return False
    return not is_nax_available()


def _estimate_scratch_bytes(target: Any) -> int:
    """Estimate peak transient scratch bytes for Flat k=2 weight transforms."""
    peak_bytes = 0
    for _, module in target.named_modules():
        if not getattr(module, "_omlx_dropsw", False):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            continue
        output_dim = int(weight.shape[0])
        bits = getattr(module, "bits", None)
        if bits is not None:
            input_dim = int(weight.shape[1]) * 32 // int(bits)
        else:
            input_dim = int(weight.shape[1])
        # Flat k=2 weight transform stores 49/16 of the N*K matrix in FP16.
        transform_bytes = (49 * input_dim * output_dim * 2) // 16
        if transform_bytes > peak_bytes:
            peak_bytes = transform_bytes
    return peak_bytes


def _tag_dropsw_modules(target: Any) -> None:
    for _, module in target.named_modules():
        if isinstance(module, (dropsw.SWQuantizedLinear, dropsw.SWLinear)):
            module._omlx_dropsw = True


def apply_dropsw_prefill_patch(
    model: Any,
    *,
    min_tokens: int | None = None,
    coexec: bool = True,
) -> int:
    """Patch eligible text projections on one loaded model with DropSW."""
    if not dropsw_prefill_supported():
        return 0

    language_model = getattr(model, "language_model", None)
    target = language_model if language_model is not None else model

    cfg_kwargs: dict[str, Any] = {
        "apply_to_lm_head": False,
        "banded_swa": False,
        "coexec_leaf_split": coexec,
    }
    if min_tokens is not None:
        cfg_kwargs["min_M"] = int(min_tokens)
        cfg_kwargs["min_M_quantized"] = int(min_tokens)

    cfg = dropsw.SWConfig(**cfg_kwargs)
    patched = dropsw.patch_model(target, cfg)
    if patched <= 0:
        return 0

    _tag_dropsw_modules(target)
    scratch_bytes = _estimate_scratch_bytes(target)
    if scratch_bytes > 0:
        target._omlx_prefill_scratch_bytes = max(
            getattr(target, "_omlx_prefill_scratch_bytes", 0),
            scratch_bytes,
        )
        target._omlx_prefill_scratch_min_tokens = min(
            getattr(target, "_omlx_prefill_scratch_min_tokens", cfg.min_M_quantized),
            cfg.min_M_quantized,
        )
    logger.info(
        "DropSW prefill enabled for %d projections (coexec=%s, min_M=%d)",
        patched,
        coexec,
        cfg.min_M_quantized,
    )
    return patched
