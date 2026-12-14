"""Fused relocation kernel for sliding chunk KV: one Triton launch per layer copies every token's KV from its source
slot to its destination slot, keys rotated by a per-token (cos, sin) (NeoX pairs (i, i + D/2) over the full head
dim, fp32 math), values copied unchanged. Same semantics as sliding_kv.relocate_torch, which runs about 10 small
indexing kernels per layer and tile; this is one memory-bound pass (a 15.5K-token window of the 2B moves ~1.7 GB).

The cache is the attention backend's logical view (blocks, kv heads, tokens per block, 2 * head_size) with any
strides; slots are block_id * tokens_per_block + offset. Sources and destinations must not overlap.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _reloc_kernel(kv_ptr, src_ptr, dst_ptr, cos_ptr, sin_ptr, s_blk, s_head, s_tok, s_dim,
                  BS: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.load(src_ptr + t)                      # int64 slots: block * stride can exceed 2^31
    d = tl.load(dst_ptr + t)
    src = kv_ptr + (s // BS) * s_blk + h * s_head + (s % BS) * s_tok
    dst = kv_ptr + (d // BS) * s_blk + h * s_head + (d % BS) * s_tok
    i = tl.arange(0, HALF)
    k1 = tl.load(src + i * s_dim).to(tl.float32)
    k2 = tl.load(src + (i + HALF) * s_dim).to(tl.float32)
    c = tl.load(cos_ptr + t * HALF + i)
    sn = tl.load(sin_ptr + t * HALF + i)
    tl.store(dst + i * s_dim, (k1 * c - k2 * sn).to(kv_ptr.dtype.element_ty))
    tl.store(dst + (i + HALF) * s_dim, (k2 * c + k1 * sn).to(kv_ptr.dtype.element_ty))
    j = tl.arange(0, D)
    tl.store(dst + (D + j) * s_dim, tl.load(src + (D + j) * s_dim))


def relocate_fused(kv_caches, src_slots: torch.Tensor, dst_slots: torch.Tensor, cos: torch.Tensor,
                   sin: torch.Tensor, head_size: int) -> None:
    """src_slots, dst_slots: int64 (T,) on the caches' device; cos, sin: fp32 (T, head_size / 2), same device."""
    T = len(src_slots)
    if T == 0:
        return
    half = head_size // 2
    assert head_size & (head_size - 1) == 0, "relocate_fused needs a power-of-two head size"
    src, dst = src_slots.contiguous(), dst_slots.contiguous()
    cos, sin = cos.contiguous().float(), sin.contiguous().float()
    assert cos.shape == (T, half) and sin.shape == (T, half)
    for kv in kv_caches:
        n_heads, bs = kv.shape[1], kv.shape[2]
        sb, sh, st, sd = kv.stride()
        _reloc_kernel[(T, n_heads)](kv, src, dst, cos, sin, sb, sh, st, sd, BS=bs, D=head_size, HALF=half)
