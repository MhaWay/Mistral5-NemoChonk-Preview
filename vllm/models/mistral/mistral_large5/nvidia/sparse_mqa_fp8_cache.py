# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental hybrid K/V writer. FP8 function names retained for the vLLM ABI."""

import math

import torch

from vllm.triton_utils import tl, triton

FP8_ROW_BYTES = 288  # internal API name retained, physical storage E2M1 + E4M3
_HEAD_SIZE = 256
_GROUP = 128


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    # 32 programs per token. Payload first, then 32 positive FP8 scales.
    group = tl.program_id(1)
    pos = (group % 16) * 16 + tl.arange(0, 16)
    if group < 16:
        x = tl.load(key_ptr + token * key_stride + pos).to(tl.float32)
    else:
        x = tl.load(value_ptr + token * value_stride + pos).to(tl.float32)
    peak = tl.max(tl.abs(x), axis=0)
    scale = tl.clamp(peak / 6.0, 0.001953125, 448.0).to(tl.float8e4nv)
    tl.store(row + 256 + group, scale.to(tl.uint8, bitcast=True))
    a = tl.abs(x)
    # Compare in input units to avoid approximate division at E2M1 midpoints.
    step = scale.to(tl.float32)
    # E2M1 round to nearest, ties to even.
    mag = ((a > 0.25 * step).to(tl.int32) + (a >= 0.75 * step).to(tl.int32)
           + (a > 1.25 * step).to(tl.int32) + (a >= 1.75 * step).to(tl.int32)
           + (a > 2.5 * step).to(tl.int32) + (a >= 3.5 * step).to(tl.int32)
           + (a > 5.0 * step).to(tl.int32))
    code = mag | tl.where(x < 0, 8, 0)
    lo, hi = tl.split(tl.reshape(code, (8, 2)))
    tl.store(row + group * 8 + tl.arange(0, 8), (lo | (hi << 4)).to(tl.uint8))


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize `key` and `value` ([tokens, 256], 16-bit) into 288-byte rows."""
    if not torch.compiler.is_compiling():
        assert math.isfinite(scale_floor) and scale_floor >= 0.0, (
            f"Expected finite non-negative scale_floor, got {scale_floor!r}"
        )
    assert cache.dtype == torch.uint8 and cache.shape[-1] == FP8_ROW_BYTES, (
        f"Expected uint8 rows of {FP8_ROW_BYTES} bytes, got {cache.dtype} "
        f"{list(cache.shape)}"
    )
    assert cache.stride(1) == FP8_ROW_BYTES and cache.stride(2) == 1, (
        f"Rows of a block must be contiguous, got strides {cache.stride()}"
    )
    assert key.shape[-1] == value.shape[-1] == _HEAD_SIZE, (
        f"Expected K and V of {_HEAD_SIZE} values, got {key.shape} and {value.shape}"
    )
    key, value = key.reshape(-1, _HEAD_SIZE), value.reshape(-1, _HEAD_SIZE)
    assert key.stride(-1) == 1 and value.stride(-1) == 1, (
        "K and V rows must be contiguous"
    )
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    _write_fp8_rows_kernel[(num_tokens, 32)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )
