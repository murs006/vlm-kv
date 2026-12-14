"""KV-management simulator: many cameras share one H200's KV memory (Qwen3-VL-2B, alerts, 2 fps).

Each camera asks a question every h s over its last W s of video (86 tokens per second of video). Between queries a
camera's KV can stay on the GPU (append only the new frames), sit in CPU memory (copy back, then append), or be gone
(re-prefill the whole window). We count GPU time and CPU-GPU copy traffic and report the most cameras one GPU serves.

Assumptions are chosen in favour of keeping KV:
- sliding reuse is exact and free (no re-anchoring, no position-fix cost; CodecSight-style), except in the
  "anchor" mode used to check the simulator against stock vLLM;
- vision-encoder outputs of old frames are always cached, so a miss only re-runs the language model;
- copies overlap fully with compute; CPU-GPU copy is limited only by bandwidth (measured 50 GB/s gathered);
- host work per token of context (hashing, request handling) is not counted (it grows with context; see calib_prefill).

Costs (ms of GPU time; results/calib_*.txt and earlier runs):
- vision encoder 0.524 ms per frame pair (48% of 8.73 ms per 8 s window, measured on the H200);
- language model: fresh prefill of L tokens  c0*L + c1*L^2/2 + o;  append n tokens to L cached  c0*n + c1*n*(L+n/2) + o;
  c0, c1 fitted to calib_prefill (fresh 738 / 5600 tokens: 4.20 / 36.6 ms), o set so that recomputing every 8 s
  window gives the measured 916 cameras.
KV pool 1.06M tokens (bf16; 2.13M with FP8 KV), minus room for 32 queries in flight. CPU memory 250 GB per GPU.

usage: python sim.py validate | grid | uneven   (writes to stdout)
"""
import heapq, os, sys
from collections import OrderedDict
import numpy as np

TOK_S, QUERY = 86, 50                   # tokens per second of video at 2 fps; question suffix
KB_TOK = 112 * 1024                     # bytes of KV per token (bf16)
INFLIGHT = 32
# Per-GPU costs (GPU=H200 | L4 in the environment; DRAM=<GB> overrides CPU memory for the KV tier):
#   ENC  ms per frame pair (= per second of video); C0 ms per token; C1 ms per token pair (attention); O ms per request
#   POOL KV pool, tokens; PCIE CPU->GPU bytes/s (gathered 64 KB blocks, calib.py pcie); DRAM CPU bytes for the tier
PROFILES = {
    "H200": dict(ENC=0.524, C0=5.56e-3, C1=3.47e-7, O=0.34, POOL=1.06e6, PCIE=50e9, DRAM=250e9),
    # L4 (GCP g2-standard-16): C0, C1 fitted to fresh prefill of 16K / 40K tokens (results/NVIDIA_L4/offload_gpu.txt);
    # O scaled from the H200 by C0's ratio (8.7x); ENC set so that recomputing every 8 s window gives the measured 75
    # cameras (106 ms per window, measured); pool measured; link 11.1 GB/s gathered (pcie.txt); CPU tier 40 GB of
    # the VM's 62 GB (DRAM=100 for a g2-standard-32's 128 GB).
    "L4": dict(ENC=7.9, C0=4.86e-2, C1=4.646e-6, O=3.0, POOL=1.315e5, PCIE=11.1e9, DRAM=40e9),
}
GPU = os.environ.get("GPU", "H200")
globals().update(PROFILES[GPU])
if "DRAM" in os.environ: DRAM = float(os.environ["DRAM"]) * 1e9
if "PCIE" in os.environ: PCIE = float(os.environ["PCIE"]) * 1e9   # e.g. vLLM offload's effective rate (offload_cpu.txt)


def fresh(L): return C0 * L + C1 * L * L / 2 + O
def append(n, L): return C0 * n + C1 * n * (L + n / 2) + O


def arrivals(periods, T, jitter, rng):
    """(time, camera) for every query, cameras with random phases; optional jitter (s) per query."""
    ev = []
    for c, h in enumerate(periods):
        t = rng.uniform(0, h) + np.arange(0, T, h)
        if jitter: t = t + rng.uniform(-jitter, jitter, t.size)
        ev += [(x, c) for x in t if 0 <= x < T]
    ev.sort()
    return ev


def simulate(periods, W, policy, tier, pool=POOL, kb=KB_TOK, keep=1.0, T=None, jitter=0.5, anchor=False,
             reserve=INFLIGHT, order=None, seed=0, enc_cache=False):
    """Returns per-query outcome counts, GPU ms per second, CPU->GPU bytes per second, share of prompt tokens reused.
    policy: stateless | stateless_noenc | lru | belady.  tier: False (GPU only) | True (+CPU memory).
    keep: share of each window's tokens kept in KV (token selection)."""
    rng = np.random.default_rng(seed)
    T = T or 9 * max(periods) + 2 * W
    ev = order if order is not None else arrivals(periods, T, jitter, rng)
    warm = 2 * max(periods) if order is not None else 3 * max(periods) + (2 * W if anchor else 0)
    ctx_full = W * TOK_S
    cap = pool - reserve * (ctx_full * keep + TOK_S * max(periods) + QUERY)
    dram_cap = DRAM / kb
    nxt = [0.0] * len(ev); last = {}
    for i in range(len(ev) - 1, -1, -1):                     # each query's camera's next query time (oracle)
        t, c = ev[i]; nxt[i] = last.get(c, np.inf); last[c] = t
    hbm = OrderedDict(); used = 0.0                          # camera -> tokens on the GPU, in LRU order
    heap, nexttime = [], {}                                  # oracle: max-heap on next query time (lazy)
    dram = {}; dram_used = 0.0                               # camera -> tokens in CPU memory
    alen = {}
    gpu = copy = reused = prompt = 0.0
    outc = {"hit": 0, "load": 0, "miss": 0}

    def to_dram(v, tok):
        nonlocal dram_used
        if tier and dram_used + tok <= dram_cap:
            dram[v] = tok; dram_used += tok

    for i, (t, c) in enumerate(ev):
        h = periods[c]
        if anchor:                                           # context grows from W to 2W, then restarts at W
            a = alen.get(c, W) + h
            reanchor = a > 2 * W
            if reanchor: a = W
            alen[c] = a
            ctx = a * TOK_S * keep
        else:
            reanchor, ctx = False, ctx_full * keep
        prev = ctx - h * TOK_S * keep                        # tokens that could be reused
        new = h * TOK_S * keep + QUERY
        if policy.startswith("stateless") or reanchor:
            out = "miss"
        elif c in hbm:
            out = "hit"
        elif c in dram:
            out = "load"
        else:
            out = "miss"
        if policy == "stateless_noenc":
            cost = ENC * W + fresh(ctx + QUERY)
        elif out == "miss":   # re-prefill the window; re-encode it too unless old frames' encoder outputs are kept
            cost = (ENC * h if enc_cache else ENC * ctx / (TOK_S * keep)) + fresh(ctx + QUERY)
        else:
            cost = ENC * h + append(new, prev)
        if t >= warm:
            outc[out] += 1; gpu += cost; prompt += ctx + QUERY
            if out != "miss": reused += prev
            if out == "load": copy += prev * kb
        if policy.startswith("stateless"):
            continue
        if c in hbm: used -= hbm.pop(c)                      # the camera's updated context goes back on the GPU
        if c in dram: dram_used -= dram.pop(c)
        nexttime[c] = nxt[i]
        if ctx > cap:
            to_dram(c, ctx); continue
        admit = True
        while used + ctx > cap:
            if policy == "lru":
                v, tok = hbm.popitem(last=False)
            else:                                            # oracle: evict the camera needed furthest ahead
                while True:
                    negt, v = heapq.heappop(heap)
                    if v in hbm and nexttime[v] == -negt: break
                if -negt <= nxt[i]:                          # this camera is needed later than all others: bypass
                    heapq.heappush(heap, (negt, v)); admit = False; break
                tok = hbm.pop(v)
            used -= tok; to_dram(v, tok)
        if admit:
            hbm[c] = ctx; used += ctx
            if policy == "belady": heapq.heappush(heap, (-nxt[i], c))
        else:
            to_dram(c, ctx)
    span = T - warm
    return outc, gpu / span, copy / span, reused / max(prompt, 1)


def capacity(W, h, policy, tier=False, hot=None, **kw):
    enc_cache = kw.get("enc_cache", False)
    """Most cameras with GPU busy <= 100%. Copies beyond PCIE bandwidth become recomputes (charged to the GPU)."""
    keep = kw.get("keep", 1.0)
    def run(n):
        periods = [h] * n if hot is None else [hot[1] if i < int(hot[0] * n) else h for i in range(n)]
        outc, gpu, copy, _ = simulate(periods, W, policy, tier, **kw)
        if copy > PCIE:                                      # loads the link cannot carry are recomputed
            ctx = W * TOK_S * keep
            prev = ctx - h * TOK_S * keep
            excess = (copy - PCIE) / (prev * kw.get("kb", KB_TOK))          # loads per second over the limit
            gpu += excess * (fresh(ctx + QUERY) + (0 if enc_cache else ENC * (W - h))
                             - append(h * TOK_S * keep + QUERY, prev))
            copy = PCIE
        return gpu <= 1000.0, outc, copy
    lo, hi = 1, 6000
    while hi - lo > max(2, lo // 100):
        mid = (lo + hi) // 2
        if run(mid)[0]: lo = mid
        else: hi = mid
    _, outc, copy = run(lo)
    tot = sum(outc.values())
    return lo, {k: v / tot for k, v in outc.items()}, copy / 1e9


def validate():
    """Stock vLLM check: pool 320K tokens, anchor mode W=32 s, a query every 8 s, all cameras in a fixed cyclic
    order (as in calib.py apc). Compare with results/calib_apc.txt."""
    print("cameras | needed/pool | simulated LRU: cached share of prompt tokens")
    W, h, pool, rounds = 32, 8, 320000, 12
    for n in (40, 60, 80, 100, 120, 160, 200):
        order = [(r * h + c * 1e-4, c) for r in range(rounds) for c in range(n)]
        _, _, _, share = simulate([h] * n, W, "lru", False, pool=pool, anchor=True, reserve=0, order=order,
                                  T=rounds * h)
        need = n * np.mean([W + h * k for k in range(W // h + 1)]) * TOK_S / pool
        print(f"{n:7d} | {need:5.2f} | {share:.2f}")


def grid(enc_cache=False):
    print(f"Cameras per {GPU} (2B, alerts, 2 fps). keep = share of tokens kept in KV. GPU-only unless '+CPU'. "
          + ("Old frames' encoder outputs kept (a miss re-runs only the language model)." if enc_cache else
             "No encoder-output cache (a miss re-encodes the window, as in stock vLLM)."))
    rows = [("recompute every window", dict(policy="stateless_noenc")),
            ("recompute, encoder outputs cached", dict(policy="stateless", enc_cache=True)),
            ("keep KV, LRU (stock vLLM)", dict(policy="lru")),
            ("keep KV, LRU + CPU memory (LMCache-like)", dict(policy="lru", tier=True)),
            ("keep KV, oracle evict", dict(policy="belady")),
            ("keep KV, oracle evict + CPU memory + prefetch", dict(policy="belady", tier=True)),
            ("keep KV, LRU, FP8 KV", dict(policy="lru", pool=2 * POOL, kb=KB_TOK / 2)),
            ("keep KV, LRU, FP8 KV + keep 50% of tokens", dict(policy="lru", pool=2 * POOL, kb=KB_TOK / 2, keep=0.5)),
            ("keep KV, oracle + CPU, FP8 + 50%", dict(policy="belady", tier=True, pool=2 * POOL, kb=KB_TOK / 2, keep=0.5)),
            ("compute bound (unlimited KV memory)", dict(policy="lru", pool=1e12)),
            ("compute bound, keep 50% of tokens", dict(policy="lru", pool=1e12, keep=0.5))]
    for h in (8, 2):
        Ws = [8, 16, 32, 64]
        print(f"\n== a query every {h} s; columns W = " + ", ".join(f"{w} s" for w in Ws))
        for name, kw in rows:
            cells = []
            for W in Ws:
                if W < h: cells.append("-"); continue
                n, outc, gbs = capacity(W, h, **{"enc_cache": enc_cache, **kw})
                tag = "" if kw["policy"].startswith("stateless") else f" ({outc['hit']:.0%} hit, {outc['load']:.0%} load)"
                cells.append(f"{n:5d}{tag}")
            print(f"{name:48s} | " + " | ".join(cells), flush=True)


def uneven():
    """10% of cameras ask every 2 s (escalated, 'hot'), the rest every 8 s."""
    print("10% of cameras query every 2 s, the rest every 8 s; W = 32 s")
    for name, kw in [("recompute, encoder outputs cached", dict(policy="stateless", enc_cache=True)),
                     ("keep KV, LRU", dict(policy="lru")),
                     ("keep KV, LRU + CPU memory", dict(policy="lru", tier=True)),
                     ("keep KV, oracle + CPU memory", dict(policy="belady", tier=True)),
                     ("keep KV, LRU, FP8 + 50%", dict(policy="lru", pool=2 * POOL, kb=KB_TOK / 2, keep=0.5)),
                     ("compute bound", dict(policy="lru", pool=1e12))]:
        n, outc, gbs = capacity(32, 8, hot=(0.1, 2), **kw)
        print(f"{name:40s} | {n:5d} cameras | hit {outc['hit']:.0%} load {outc['load']:.0%} | copy {gbs:.0f} GB/s")


def sessions():
    """K5: many long-memory sessions (live assistants, or interactive questions on camera feeds). Each session keeps
    the last M tokens of its video (86 per second; M = 6K is about 70 s, 16K about 3 min, the budgets streaming-memory
    methods use) and gets questions at random (Poisson) times. A question needs the session's whole memory: if its KV
    is kept, only the frames since the last question are encoded and appended; otherwise the memory is re-encoded and
    re-prefilled (no encoder-output cache, as in stock vLLM). Each answer decodes 50 tokens. The oracle knows each
    session's next question time; LRU does not. Output: most sessions per GPU (2B) with the GPU busy <= 100% and
    CPU->GPU copies <= the link's rate (excess loads are recomputed)."""
    import random
    ANS = 50

    def run(n, M, rate, policy, tier=False, pool=POOL, kb=KB_TOK, T=900.0, seed=0):
        rng = random.Random(seed)
        span = M / TOK_S
        ev = []
        for c in range(n):
            t = rng.expovariate(rate)
            while t < T:
                ev.append((t, c)); t += rng.expovariate(rate)
        ev.sort()
        nxt = [0.0] * len(ev); last = {}
        for i in range(len(ev) - 1, -1, -1):
            t, c = ev[i]; nxt[i] = last.get(c, float("inf")); last[c] = t
        cap = pool - INFLIGHT * (M + QUERY + ANS)
        slots = max(0, int(cap // M))
        res = OrderedDict(); heap = []; when = {}; dram = set(); prevq = {}
        dram_slots = int(DRAM / (M * kb))
        gpu = copy = save = 0.0; warm = T * 0.2; outc = {"hit": 0, "load": 0, "miss": 0}
        for i, (t, c) in enumerate(ev):
            gap = t - prevq.get(c, -1e9); prevq[c] = t
            new_s = min(gap, span)
            reuse = M - new_s * TOK_S if gap < span else 0
            if policy == "recompute" or reuse <= 0: out = "miss"
            elif c in res: out = "hit"
            elif tier and c in dram: out = "load"
            else: out = "miss"
            dec = ANS * (C0 + C1 * M)
            if out == "miss":
                cost = ENC * span + fresh(M + QUERY) + dec
            else:
                cost = ENC * new_s + append(new_s * TOK_S + QUERY, reuse) + dec
            if t >= warm:
                outc[out] += 1; gpu += cost
                if out == "load":
                    copy += reuse * kb
                    save += ENC * span + fresh(M + QUERY) + dec - cost   # what recomputing instead would add
            if policy == "recompute": continue
            if c in res: del res[c]
            dram.discard(c); when[c] = nxt[i]
            if policy == "lru":
                res[c] = 1
                while len(res) > slots:
                    v, _ = res.popitem(last=False)
                    if tier and len(dram) < dram_slots: dram.add(v)
            else:                                   # oracle: keep the sessions asked soonest
                res[c] = 1; heapq.heappush(heap, (-nxt[i], c))
                while len(res) > slots:
                    while True:
                        negt, v = heapq.heappop(heap)
                        if v in res and when[v] == -negt: break
                    del res[v]
                    if tier and len(dram) < dram_slots: dram.add(v)
        span_t = T - warm
        gpu /= span_t; copy /= span_t; save /= span_t
        if copy > PCIE:                             # loads the link cannot carry are recomputed instead
            gpu += save * (copy - PCIE) / copy
        return gpu, outc

    def capacity_s(M, rate, **kw):
        lo, hi = 1, 20000
        while hi - lo > max(2, lo // 100):
            mid = (lo + hi) // 2
            if run(mid, M, rate, **kw)[0] <= 1000: lo = mid
            else: hi = mid
        _, outc = run(lo, M, rate, **kw); tot = max(1, sum(outc.values()))
        return lo, {k: v / tot for k, v in outc.items()}

    rows = [("recompute every question", dict(policy="recompute")),
            ("keep KV, LRU (stock vLLM)", dict(policy="lru")),
            ("keep KV, LRU + CPU memory", dict(policy="lru", tier=True)),
            ("keep KV, oracle", dict(policy="oracle")),
            ("keep KV, oracle + CPU memory", dict(policy="oracle", tier=True)),
            ("keep KV, LRU, FP8 KV", dict(policy="lru", pool=2 * POOL, kb=KB_TOK / 2)),
            ("keep KV, LRU + CPU memory, FP8 KV", dict(policy="lru", tier=True, pool=2 * POOL, kb=KB_TOK / 2)),
            ("keep KV, oracle + CPU memory, FP8 KV", dict(policy="oracle", tier=True, pool=2 * POOL, kb=KB_TOK / 2)),
            ("unlimited memory", dict(policy="lru", pool=1e12))]
    print(sessions.__doc__.split("Output:")[0].strip().replace("    ", " "))
    for M in (6000, 16000):
        for per_min in (1, 6):
            print(f"\n== memory {M} tokens ({M / TOK_S:.0f} s of video), {per_min} question(s) per session per minute")
            for name, kw in rows:
                n, oc = capacity_s(M, per_min / 60, **kw)
                tag = "" if kw["policy"] == "recompute" else f"  ({oc['hit']:.0%} hit, {oc['load']:.0%} load)"
                print(f"  {name:36s} {n:6d} sessions{tag}", flush=True)


if __name__ == "__main__":
    {"validate": validate, "grid": grid, "grid_enc": lambda: grid(True), "uneven": uneven,
     "sessions": sessions}[sys.argv[1]]()
