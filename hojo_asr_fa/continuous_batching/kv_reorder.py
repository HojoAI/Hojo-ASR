"""beam 重排时的 KV 拷贝：每行把父 beam 已生成的那段 KV 拷过来。

一行要拷的是 ``[row_len, row_len + count)`` 这段连续内存，长度因槽位而异。
用 PyTorch 高级索引做只有约 200 GB/s，这里用两个 Triton kernel：
先把需要换的行读到临时区，再写回（同一步里 beam 可能互换父节点，不能原地拷）。
父 beam 就是自己的行 ``count`` 为 0，直接跳过，不产生任何读写，也不需要同步 CPU。
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - 没有 triton 时走 PyTorch 实现
    triton = None

BLOCK = 4096

if triton is not None:

    @triton.jit
    def _gather_kernel(
        kv_ptr, tmp_ptr, src_ptr, row_len_ptr, count_ptr,
        stride_layer, stride_row, tmp_stride_layer, tmp_stride_row, token_elems,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        layer = tl.program_id(1).to(tl.int64)
        start = tl.program_id(2) * BLOCK
        n = tl.load(count_ptr + row) * token_elems
        if start >= n:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        src = tl.load(src_ptr + row).to(tl.int64)
        base = tl.load(row_len_ptr + row).to(tl.int64) * token_elems
        x = tl.load(kv_ptr + layer * stride_layer + src * stride_row + base + offs, mask=mask)
        tl.store(tmp_ptr + layer * tmp_stride_layer + row.to(tl.int64) * tmp_stride_row + offs, x, mask=mask)

    @triton.jit
    def _scatter_kernel(
        kv_ptr, tmp_ptr, row_len_ptr, count_ptr,
        stride_layer, stride_row, tmp_stride_layer, tmp_stride_row, token_elems,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        layer = tl.program_id(1).to(tl.int64)
        start = tl.program_id(2) * BLOCK
        n = tl.load(count_ptr + row) * token_elems
        if start >= n:
            return
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        base = tl.load(row_len_ptr + row).to(tl.int64) * token_elems
        x = tl.load(tmp_ptr + layer * tmp_stride_layer + row.to(tl.int64) * tmp_stride_row + offs, mask=mask)
        tl.store(kv_ptr + layer * stride_layer + row.to(tl.int64) * stride_row + base + offs, x, mask=mask)


def reorder_kv(
    kv: torch.Tensor,
    src: torch.Tensor,
    row_len: torch.Tensor,
    count: torch.Tensor,
    hist: int,
) -> None:
    """``kv[:, r, row_len[r] : row_len[r] + count[r]] = kv[:, src[r], 同一段]``。

    ``kv`` 形状 ``[层数, 行, max_cache_len, kv_heads, head_dim]``（K、V 可以叠在层数维上），
    需要连续。``count[r] <= hist``；``count[r] == 0`` 的行不动。
    """
    layers, rows, cache_len = kv.shape[:3]
    token_elems = kv[0, 0, 0].numel()
    if triton is None or not kv.is_cuda:
        _reorder_torch(kv, src, row_len, count, hist)
        return
    flat = kv.view(layers, rows, cache_len * token_elems)
    tmp = torch.empty(layers, rows, hist * token_elems, dtype=kv.dtype, device=kv.device)
    count = count.to(torch.int32)
    grid = (rows, layers, triton.cdiv(hist * token_elems, BLOCK))
    _gather_kernel[grid](
        flat, tmp, src, row_len, count,
        flat.stride(0), flat.stride(1), tmp.stride(0), tmp.stride(1), token_elems,
        BLOCK=BLOCK,
    )
    _scatter_kernel[grid](
        flat, tmp, row_len, count,
        flat.stride(0), flat.stride(1), tmp.stride(0), tmp.stride(1), token_elems,
        BLOCK=BLOCK,
    )


def _reorder_torch(kv, src, row_len, count, hist):
    layers, rows, cache_len = kv.shape[:3]
    j = torch.arange(hist, device=kv.device)
    valid = j < count.unsqueeze(1)
    row_index = torch.arange(rows, device=kv.device)
    cols = (row_len.unsqueeze(1) + j).clamp(max=cache_len - 1)
    src_rows = torch.where(valid, src.unsqueeze(1), row_index.unsqueeze(1))
    src_flat = (src_rows * cache_len + cols).reshape(-1)
    dst_flat = (row_index.unsqueeze(1) * cache_len + cols).reshape(-1)
    for layer in range(layers):
        flat = kv[layer].view(rows * cache_len, -1)
        flat.index_copy_(0, dst_flat, flat.index_select(0, src_flat))
