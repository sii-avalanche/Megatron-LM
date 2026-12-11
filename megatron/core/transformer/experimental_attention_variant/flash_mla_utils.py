# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared FlashMLA sparse-forward import, SM capability caching, and query-head padding helpers."""

from __future__ import annotations

import functools
import inspect
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor


@functools.lru_cache(maxsize=None)
def _device_sm_cached(device_index: int) -> Tuple[int, int]:
    """Memoized ``(major, minor)`` SM capability keyed by concrete CUDA device index."""
    return torch.cuda.get_device_capability(int(device_index))


def get_device_sm(device_index: Optional[int] = None) -> Tuple[int, int]:
    """Return ``(major, minor)`` SM capability for ``device_index`` (or current CUDA device)."""
    resolved = int(torch.cuda.current_device() if device_index is None else device_index)
    return _device_sm_cached(resolved)


get_device_sm.cache_clear = _device_sm_cached.cache_clear  # type: ignore[attr-defined]


def flash_mla_head_padding(
    num_heads: int, device_index: Optional[int] = None
) -> Optional[int]:
    """Padded query-head count FlashMLA supports for ``num_heads``, or None if unsupported."""
    sm = get_device_sm(device_index)
    if sm[0] >= 10:
        for padded_heads in (64, 128):
            if num_heads == padded_heads:
                return num_heads
            if num_heads < padded_heads and padded_heads % num_heads == 0:
                return padded_heads
        head_align = 128
    elif sm[0] >= 9:
        head_align = 64
    else:
        return None

    if num_heads % head_align == 0:
        return num_heads
    if num_heads < head_align and head_align % num_heads == 0:
        return head_align
    return None


def get_flash_mla_head_padding(num_heads: int, device_index: Optional[int] = None) -> int:
    """Return the query-head count required by the FlashMLA sparse prefill kernel."""
    sm = get_device_sm(device_index)
    if sm[0] < 9:
        raise RuntimeError(
            f"cudnn fused DSA requires SM90+ (Hopper or later), got SM{sm[0]}{sm[1]}."
        )
    padded = flash_mla_head_padding(num_heads, device_index)
    if padded is None:
        head_align = 128 if sm[0] >= 10 else 64
        raise RuntimeError(
            "FlashMLA sparse prefill requires the local query-head count to divide "
            f"{head_align}, got h_q={num_heads}."
        )
    return padded


def pad_flash_mla_query_and_sink(
    q: Tensor,
    attn_sink: Optional[Tensor],
    *,
    force_check: bool = False,
) -> Tuple[Tensor, Optional[Tensor], int, int]:
    """Pad ``q`` (``[rows, h_q, d]``) and ``attn_sink`` (``[h_q]``) when ``h_q < 64`` (e.g. TP >= 2).

    Non-CUDA tensors skip SM capability lookup unless ``force_check=True`` so CPU-mocked
    unit tests run without initializing a CUDA device.
    """
    actual_num_heads = int(q.size(1))
    if not q.is_cuda and not force_check:
        return q, attn_sink, actual_num_heads, actual_num_heads

    device_index = q.device.index if q.is_cuda else None
    padded_num_heads = get_flash_mla_head_padding(actual_num_heads, device_index)
    if padded_num_heads != actual_num_heads:
        q_padded = q.new_zeros((q.size(0), padded_num_heads, q.size(2)))
        q_padded[:, :actual_num_heads, :] = q
        q = q_padded
        if attn_sink is not None:
            attn_sink_padded = attn_sink.new_full((padded_num_heads,), float("-inf"))
            attn_sink_padded[:actual_num_heads] = attn_sink
            attn_sink = attn_sink_padded
    return q, attn_sink, actual_num_heads, padded_num_heads


def unpad_flash_mla_outputs(
    out: Tensor,
    lse: Tensor,
    actual_num_heads: int,
    padded_num_heads: int,
    lse_indexer: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Slice padded FlashMLA query-head outputs back to ``actual_num_heads``."""
    if padded_num_heads != actual_num_heads:
        out = out[:, :actual_num_heads, :]
        lse = lse[:, :actual_num_heads]
        if lse_indexer is not None:
            lse_indexer = lse_indexer[:, :actual_num_heads]
    return out, lse, lse_indexer


def load_flash_mla_sparse_fwd() -> Callable[..., tuple]:
    """Import ``flash_mla_sparse_fwd`` and adapt ``sgl-flash-mla`` signature on SM90."""
    try:
        from flash_mla import flash_mla_sparse_fwd as _fwd
    except ImportError as e:
        raise ImportError(
            "FlashMLA is required for DSA sparse attention forward. "
            "Install from https://github.com/deepseek-ai/FlashMLA/tree/nv_dev "
            "so that `from flash_mla import flash_mla_sparse_fwd` succeeds."
        ) from e

    sig_params = inspect.signature(_fwd).parameters
    if "use_legacy" in sig_params and "indexer_topk" not in sig_params:

        def _adapted_flash_mla_sparse_fwd(
            q: Tensor,
            kv: Tensor,
            indices: Tensor,
            softmax_scale: float,
            d_v: int = 512,
            attn_sink: Optional[Tensor] = None,
            topk_length: Optional[Tensor] = None,
            indexer_topk: int = 0,
        ):
            if indexer_topk > 0:
                raise NotImplementedError(
                    "Installed sgl-flash-mla flash_mla_sparse_fwd does not support indexer_topk > 0"
                )
            use_legacy = q.is_cuda and get_device_sm(q.device.index)[0] < 10
            return _fwd(
                q,
                kv,
                indices,
                softmax_scale,
                d_v=d_v,
                attn_sink=attn_sink,
                topk_length=topk_length,
                use_legacy=use_legacy,
            )

        return _adapted_flash_mla_sparse_fwd
    return _fwd
