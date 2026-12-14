"""GPU check of the fused relocation kernel (reloc_triton.py) against relocate_torch: values bitwise equal, keys
within bf16 rounding of the fp32 reference, and the time of each for one 2B window (28 layers, 8 KV heads, D 128).
usage: CUDA_VISIBLE_DEVICES=0 .venv/bin/python common/vllm_ext/tests/gpu_check_reloc.py"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sliding_kv as sk                                         # noqa: E402
from reloc_triton import relocate_fused                         # noqa: E402

L, H, D, BS, NB, T = 28, 8, 128, 16, 2400, 15500
dev = torch.device("cuda")
g = torch.Generator().manual_seed(0)


def caches(layout):
    out = []
    for _ in range(L):
        if layout == "nhd":     # physical (blocks, tokens, heads, 2D), logical view (blocks, heads, tokens, 2D)
            x = torch.randn(NB, BS, H, 2 * D, generator=g).to(torch.bfloat16).to(dev).permute(0, 2, 1, 3)
        else:
            x = torch.randn(NB, H, BS, 2 * D, generator=g).to(torch.bfloat16).to(dev)
        out.append(x)
    return out


def case(layout, runs_len):
    """Runs of runs_len tokens from the first half of the slots to the second half, shuffled, delta per run."""
    n_slots = NB * BS
    n_runs = T // runs_len
    src_starts = torch.randperm(n_slots // 2 // runs_len, generator=g)[:n_runs] * runs_len
    dst_starts = n_slots // 2 + torch.randperm(n_slots // 2 // runs_len, generator=g)[:n_runs] * runs_len
    lens = [runs_len] * n_runs
    deltas = torch.randint(-20000, 20000, (n_runs,), generator=g).tolist()
    ld = sk.RequestLoad("x", src_starts.tolist(), dst_starts.tolist(), lens, deltas)
    src, dst, cos, sin = sk.expand_load(ld, sk.rope_inv_freq(5e6, D))
    a, b = caches(layout), None
    b = [x.clone() for x in a]
    args = [sk.to_device(t, dev) for t in (src, dst, cos, sin)]
    sk.relocate_torch(a, *args, D)
    relocate_fused(b, *args, D)
    torch.cuda.synchronize()
    k_mismatch, k_maxdiff, v_equal = 0, 0.0, True
    for x, y in zip(a, b):
        kx, vx = x.transpose(1, 2).split(D, dim=-1)
        ky, vy = y.transpose(1, 2).split(D, dim=-1)
        k_mismatch += int((kx != ky).sum())
        k_maxdiff = max(k_maxdiff, float((kx.float() - ky.float()).abs().max()))
        v_equal &= bool(torch.equal(vx, vy))
    k_total = L * NB * BS * H * D
    times = {}
    for name, fn in (("torch", sk.relocate_torch), ("fused", relocate_fused)):
        for _ in range(2):
            fn(b, *args, D)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            fn(b, *args, D)
        torch.cuda.synchronize()
        times[name] = (time.perf_counter() - t0) / 10 * 1e3
    print(f"{layout} runs of {runs_len}: values equal {v_equal}; keys differing {k_mismatch} of {k_total} "
          f"(max abs diff {k_maxdiff:.3g}); torch {times['torch']:.2f} ms, fused {times['fused']:.2f} ms")
    return v_equal and k_maxdiff <= 0.0625 and k_mismatch <= 1e-4 * k_total


ok = all([case("nhd", 551), case("nhd", 7), case("hnd", 551)])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
