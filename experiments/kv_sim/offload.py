"""Cost of a question over a long per-session memory when its KV is on the GPU, loaded back from CPU memory, or
recomputed, on real vLLM (Qwen3-VL-2B, text tokens standing in for visual tokens). Runs unchanged on any GPU.

Each of N sessions holds a context of M tokens. Every round, each session gets 8 s of new frames (688 tokens) and one
question (50 tokens), and all N questions are sent together; each answer decodes ANS tokens (default 1). Settings:
  fit       N small enough that every session stays on the GPU (prefix-cache hits: append only the new tokens);
  cycle     N large enough that LRU evicts every session before its next question, no CPU tier (every question
            recomputes its whole context: stock vLLM's cliff);
  offload   the same N with vLLM's CPU offloading (OffloadingConnector, LRU), so every question loads its context
            back over PCIe.
Reported per setting: wall ms per question at steady state (rounds after the first two), share of prompt tokens
served from cache, and for offload the implied CPU->GPU rate (reused bytes / wall time; a lower bound on the link).

usage: CUDA_VISIBLE_DEVICES=0 python offload.py {gpu|offload} [M ...]   (one engine per process; default M = 6000 16000)
"""
import os, sys, time
import numpy as np

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
NEW, QUERY = 688, 50               # 8 s of frames at 86 tokens/s; question
ANS = int(os.environ.get("ANS", 1))  # answer tokens (decode cost comes from the step model, not from here)
KB = 112 * 1024                    # bf16 KV bytes per token (2B)
ROUNDS = int(os.environ.get("ROUNDS", 6))
rng = np.random.default_rng(0)


def toks(n): return rng.integers(1000, 100000, n).tolist()


def engine(max_len, offload_gb=None):
    from vllm import LLM
    kw = dict(kv_offloading_size=offload_gb, kv_offloading_backend="native") if offload_gb else {}
    llm = LLM(MODEL, gpu_memory_utilization=float(os.environ.get("GPU_MEM", 0.85)), enable_prefix_caching=True,
              max_model_len=max_len, max_num_batched_tokens=16384, max_num_seqs=128,
              limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=True, **kw)
    blocks = llm.llm_engine.vllm_config.cache_config.num_gpu_blocks
    return llm, blocks * 16


def rounds(llm, n, M):
    """n sessions, contexts start at M - ROUNDS*NEW tokens and grow; returns ms/question, cached share."""
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=ANS, min_tokens=ANS, temperature=0, ignore_eos=True)
    hist = [toks(max(NEW, M - ROUNDS * NEW)) for _ in range(n)]
    ms, hit = [], []
    for r in range(ROUNDS):
        hist = [h + toks(NEW) for h in hist]
        prompts = [{"prompt_token_ids": h + toks(QUERY)} for h in hist]
        t = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t
        if r >= 2:
            ms.append(dt / n * 1e3)
            hit.append(sum(o.num_cached_tokens for o in outs) / sum(len(o.prompt_token_ids) for o in outs))
    return float(np.mean(ms)), float(np.mean(hit))


def main():
    import torch
    mode = sys.argv[1]
    Ms = [int(x) for x in sys.argv[2:]] or [6000, 16000]
    cpu_gb = float(os.environ.get("CPU_GB", 40))
    llm, pool = engine(max(Ms) + 2048, cpu_gb if mode == "offload" else None)
    print(f"{torch.cuda.get_device_name(0)}; Qwen3-VL-2B; [{mode}] KV pool {pool} tokens"
          + (f", CPU tier {cpu_gb:.0f} GB" if mode == "offload" else "")
          + f"; per round {NEW} new + {QUERY} question tokens, answer {ANS}; {ROUNDS} rounds, first 2 dropped", flush=True)
    for M in Ms:
        n_fit = max(1, int(0.5 * pool / M))
        n_cyc = max(n_fit + 1, int(np.ceil(float(os.environ.get("CYC", 1.5)) * pool / M)))
        if mode == "offload" and n_cyc * M * KB > cpu_gb * 0.8 * (1 << 30):
            print(f"M={M}: {n_cyc} sessions do not fit the CPU tier; skipped"); continue
        for name, n in ([("fit", n_fit), ("cycle", n_cyc)] if mode == "gpu" else [("offload", n_cyc)]):
            llm.reset_prefix_cache()
            q_ms, share = rounds(llm, n, M)
            extra = ""
            if name == "offload":
                extra = f" | implied load >= {share * (M + QUERY) * KB / (q_ms / 1e3) / 1e9:5.1f} GB/s"
            print(f"M={M:6d} {name:8s} sessions {n:4d} | {q_ms:8.1f} ms/question | from cache {share:.2f}{extra}",
                  flush=True)


if __name__ == "__main__":
    main()
