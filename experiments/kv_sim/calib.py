"""Calibration for the KV simulator (Qwen3-VL-2B, one GPU). Three measurements:

  pcie     CPU<->GPU copy speed for KV: one large copy, vLLM-sized blocks (16 tokens x one layer = 64 KB) one by one,
           and blocks gathered into a contiguous staging buffer first.
  prefill  GPU time per request, at saturation, for (a) a fresh prefill of L tokens and (b) appending one frame pair
           (86 tokens) plus a 50-token question to a cached context of L tokens (prefix cache hit).
  apc      stock vLLM prefix caching with N cameras queried round-robin, each prompt = the camera's own growing context
           (anchor + append, exact reuse), with the KV pool capped; reports the share of prompt tokens served from cache.

Text token IDs stand in for visual tokens: per-token KV size and language-model cost are the same; the vision encoder
is not run here (its cost comes from earlier measurements).

usage: CUDA_VISIBLE_DEVICES=0 python calib.py {pcie|prefill|apc} > results/calib_<mode>.txt
"""
import json, sys, time
import numpy as np

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
CHUNK, QUERY = 86, 50          # tokens per frame pair (80 visual + 6 timestamp); question suffix
rng = np.random.default_rng(0)


def toks(n):
    return rng.integers(1000, 100000, n).tolist()


def pcie():
    import torch
    layers, heads, dim, blk = 28, 8, 128, 16
    blk_bytes = blk * 2 * heads * dim * 2                       # K and V, bf16: 64 KB per layer-block
    total = 2 << 30                                              # 2 GB
    n_blk = total // blk_bytes
    host = torch.empty(total, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(total, dtype=torch.uint8, device="cuda")

    def timed(fn, reps=5):
        fn(); torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps): fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps

    print(f"KV per token {layers * 2 * heads * dim * 2 / 1024:.0f} KB; block (16 tokens, one layer) {blk_bytes // 1024} KB")
    t = timed(lambda: dev.copy_(host, non_blocking=True)); print(f"one 2 GB copy  H2D {total / t / 1e9:6.1f} GB/s")
    t = timed(lambda: host.copy_(dev, non_blocking=True)); print(f"one 2 GB copy  D2H {total / t / 1e9:6.1f} GB/s")
    hb, db = host.view(n_blk, blk_bytes), dev.view(n_blk, blk_bytes)
    m = 4096                                                     # 4096 blocks = 256 MB, about one camera's 32 s context
    perm = torch.randperm(n_blk)[:m]
    def per_block():
        for i in range(m): db[perm[i]].copy_(hb[i], non_blocking=True)
    t = timed(per_block, 2); print(f"64 KB blocks one by one H2D {m * blk_bytes / t / 1e9:6.1f} GB/s ({t / m * 1e6:.1f} us/block)")
    stage = torch.empty(m, blk_bytes, dtype=torch.uint8, device="cuda")
    idx = perm.cuda()
    def staged():
        stage.copy_(hb[:m], non_blocking=True); db.index_copy_(0, idx, stage)
    t = timed(staged); print(f"contiguous copy + scatter on GPU H2D {m * blk_bytes / t / 1e9:6.1f} GB/s")


def engine(**kw):
    from vllm import LLM
    return LLM(MODEL, gpu_memory_utilization=0.85, enable_prefix_caching=True, max_model_len=16384,
               max_num_batched_tokens=16384, max_num_seqs=256, limit_mm_per_prompt={"image": 0, "video": 0},
               disable_log_stats=True, **kw)


def run(llm, prompts):
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=1, temperature=0)
    t = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    return time.perf_counter() - t, outs


def prefill():
    llm = engine()
    run(llm, [toks(500) for _ in range(64)])                    # warmup
    print("L tokens | fresh prefill ms/request | append 136 tokens to cached L, ms/request | cache hit share")
    for L in (738, 1400, 2800, 5600):
        n = min(512, int(0.6 * 1.06e6 / (L + CHUNK + QUERY)))   # all contexts fit in the pool (else LRU evicts them all)
        ctx = [toks(L) for _ in range(n)]
        t_fresh, _ = run(llm, ctx)                               # fresh: nothing cached yet; also caches ctx
        t_app, outs = run(llm, [c + toks(CHUNK + QUERY) for c in ctx])
        hit = np.mean([o.num_cached_tokens / len(o.prompt_token_ids) for o in outs])
        print(f"{L:6d} n={n:3d} | {t_fresh / n * 1e3:7.3f} | {t_app / n * 1e3:7.3f} | {hit:.2f}", flush=True)
        llm.reset_prefix_cache()


def apc():
    W, rounds = 32, 12                                           # context grows from W s; re-anchor when it reaches 2W
    blocks = int(sys.argv[2]) if len(sys.argv) > 2 else 20000    # KV pool cap in 16-token blocks (20,000 = 320K tokens)
    llm = engine(num_gpu_blocks_override=blocks)
    cap = blocks * 16
    print(f"KV pool {cap} tokens; context per camera {W}-{2 * W} s ({W * CHUNK}-{2 * W * CHUNK} tokens), one frame pair/s, "
          f"query every 8 s; {rounds} rounds, first 2 dropped")
    print("cameras | mean resident KV needed / pool | cached share of prompt tokens | wall ms per query")
    for n_cam in (40, 60, 80, 100, 120, 160, 200):
        llm.reset_prefix_cache()
        hist = [toks(W * CHUNK) for _ in range(n_cam)]
        q = toks(QUERY)
        hits, times, need = [], [], []
        for r in range(rounds):
            for c in range(n_cam):
                hist[c] = hist[c] + toks(8 * CHUNK)              # 8 s of new frames since the last query
                if len(hist[c]) > 2 * W * CHUNK:                 # re-anchor: keep the last W s, new prefix
                    hist[c] = hist[c][-W * CHUNK:]
            t, outs = run(llm, [h + q for h in hist])
            if r >= 2:
                hits.append(sum(o.num_cached_tokens for o in outs) / sum(len(o.prompt_token_ids) for o in outs))
                times.append(t / n_cam)
                need.append(sum(len(h) for h in hist) / cap)
        print(f"{n_cam:7d} | {np.mean(need):5.2f} | {np.mean(hits):.2f} | {np.mean(times) * 1e3:6.2f}", flush=True)


if __name__ == "__main__":
    {"pcie": pcie, "prefill": prefill, "apc": apc}[sys.argv[1]]()
