"""What closes the gap to unlimited memory when KV memory is fixed? Replays the RVS-Ego schedule (cachesim.rvs_schedule)
through a model of vLLM's two KV tiers with H200 or L4 capacities, changing one thing at a time:
  excl       GPU and CPU tiers hold different blocks (stock vLLM's CPU tier also stores what the GPU holds), modeled
             as one LRU of GPU + CPU capacity (an exclusive cache that promotes on hit and demotes on evict)
  slide      each 32 s chunk's KV is reused after the window slides (position-shifted keys), so there is no anchor
             overhead (21K vs. 15.5K tokens) and no restart
  shrink k   k times less KV per token or per chunk (FP8 = 2; FP8 + 4x fewer tokens = 8)
  policy     "lru" (vLLM) or "belady" (oracle: evicts the chunk needed furthest in the future; ties: the chunk
             latest in its window first. A heuristic best case, not a strict bound, because a chunk is useless once
             an earlier chunk of its prefix is gone)
  unlimited  no eviction
  aware      stock write-through CPU tier, but on overflow it first evicts a chunk the GPU also holds (a plug-in
             approximation of an exclusive tier)
Eviction order follows vLLM 0.29: the GPU prefix cache frees a finished request's blocks in reverse (the window's
tail is evicted first; v1/core/single_type_kv_cache_manager.py free); the CPU tier (OffloadingConnector, LRU) touches
a request's stored chunks in reverse at lookup (cpu/policies/lru.py touch) and appends newly stored chunks in order.
(Until 2026-11-23 this file evicted a window's head first, which cut whole prefixes and made the oracle look worse.)

run() returns the share of questions that need a full recompute (more than 3 chunks not served from cache; almost
all of these are whole windows), the share of prompt chunks served from cache, and the GPU tier's share. Anchored
setups recompute about 4% of questions even with unlimited memory (re-anchoring restarts the window, plus each
session's first question), so compare a setup with the same setup at unlimited memory (`excess`).

Estimated sessions per L4 (`capacity`): the most sessions whose memory-caused recompute share (above, mean of 10
schedule draws, steady state) stays within d = 1, 2 or 3 points. d = 2 gives 14 for stock vLLM with the CPU tier and 6
for the GPU prefix cache alone, against 14 and 5 measured (5 passed, 7 failed); same with the replay's own 180 s
window. GPU time is not modeled (it limits unlimited memory, and possibly setups beyond ~30 sessions).

usage: python whatif.py [h200|l4]                 table at fixed session counts (10 schedule draws, steady state)
       python whatif.py validate                  vs. the measured runs (results/NVIDIA_*/rvs.jsonl)
       python whatif.py capacity [warmup dur]     L4 grid -> results/whatif_l4_grid.jsonl, estimated sessions
"""
import heapq, json, sys
from collections import OrderedDict
import numpy as np
import cachesim as c

CAP = {"h200": (c.GPU_TOK, c.CPU_TOK), "l4": (115_904, 24 * 2**30 / 114_688)}   # tokens; L4: server log, 24 GiB tier
NS = {"h200": [150, 175, 200, 225, 300], "l4": [10, 14, 20, 30, 45, 60]}
CHUNK = 550                                                                      # tokens per 32 s chunk


class LRU:
    def __init__(self, cap): self.cap, self.d = int(cap), OrderedDict()
    def __contains__(self, k): return k in self.d
    def touch(self, k):
        if k in self.d: self.d.move_to_end(k)
    def evict_one(self, protect):
        v = next((x for x in self.d if x not in protect), None)
        if v is None: return False
        del self.d[v]; return True
    def put(self, k, nu=None, protect=()):
        self.d[k] = None; self.d.move_to_end(k)
        while len(self.d) > self.cap and self.evict_one(protect): pass


class Aware(LRU):
    def __init__(self, cap, gpu): super().__init__(cap); self.gpu = gpu
    def evict_one(self, protect):
        v = next((x for x in self.d if x not in protect and x in self.gpu), None)
        if v is None: return super().evict_one(protect)
        del self.d[v]; return True


class Belady:
    def __init__(self, cap): self.cap, self.nxt, self.heap = int(cap), {}, []
    def __contains__(self, k): return k in self.nxt
    def touch(self, k): pass
    def put(self, k, nu, protect=()):
        self.nxt[k] = nu
        heapq.heappush(self.heap, (-nu, -k[2], k))
        while len(self.nxt) > self.cap:
            nnu, _, v = heapq.heappop(self.heap)
            if self.nxt.get(v) == -nnu: del self.nxt[v]


def run(n, gpu, cpu, shrink=1.0, slide=False, excl=False, policy="lru", unlimited=False, aware=False, gpu_only=False,
        reanchor=1.5, seed=0, warmup=300, duration=180, thresh=3):
    ev, warm, T = c.rvs_schedule(n, sliding=slide, reanchor=reanchor, seed=seed, warmup=warmup, duration=duration)
    reqs = [(t, cl, [(cl, 0 if slide else a, k) for k in range(a, e)]) for t, cl, a, e in ev]
    nxt, last = [None] * len(reqs), {}
    for i in range(len(reqs) - 1, -1, -1):
        nxt[i] = [last.get(k, np.inf) for k in reqs[i][2]]
        for k in reqs[i][2]: last[k] = reqs[i][0]
    big = 1e12 if unlimited else 1
    caps = [gpu] if gpu_only else [gpu + cpu] if excl else [gpu, cpu]
    tiers = [(Belady if policy == "belady" else LRU)(x * shrink / CHUNK * big) for x in caps]
    if aware: tiers[1] = Aware(cpu * shrink / CHUNK, tiers[0])
    q = hit = ghit = nq = recompute = 0
    for i, (t, cl, keys) in enumerate(reqs):
        j = gj = 0
        for ti, tr in enumerate(tiers):                  # longest prefix on the GPU, continued in the CPU tier
            while j < len(keys) and keys[j] in tr: j += 1
            if ti == 0: gj = j
        if warm <= t < T:
            q += len(keys); hit += j; ghit += gj; nq += 1; recompute += (len(keys) - j) > thresh
        nus, prot = dict(zip(keys, nxt[i])), set(keys)
        for ti, tr in enumerate(tiers):
            if ti == 1 and policy == "lru":              # CPU tier: touch stored chunks in reverse, store new ones in order
                for k in reversed([k for k in keys if k in tr]): tr.touch(k)
                for k in keys:
                    if k not in tr: tr.put(k, nus[k], prot)
            else:                                        # GPU (and the exclusive tier): freed in reverse
                for k in reversed(keys): tr.put(k, nus[k], prot)
    return dict(recompute=recompute / max(1, nq), cached=hit / max(1, q), gpu=ghit / max(1, q), questions=nq)


CASES = [("stock vLLM (anchored, duplicate tiers)", {}), ("oracle eviction", dict(policy="belady")),
         ("no duplicate copies (exclusive tiers)", dict(excl=True)),
         ("no duplicates + oracle", dict(excl=True, policy="belady")),
         ("CPU tier evicts GPU-held chunks first", dict(aware=True)),
         ("no duplicates + sliding chunk KV", dict(slide=True, excl=True)),
         ("FP8 KV", dict(shrink=2)), ("unlimited memory (anchored)", dict(unlimited=True)),
         ("unlimited memory (sliding)", dict(unlimited=True, slide=True))]


def validate():
    """Simulated vs. measured GPU-tier and total cached shares, same schedule (seed 0, 300 s warmup, 180 s)."""
    for g in ("L4", "H200"):
        gpu, cpu = CAP[g.lower()]
        for line in open(f"results/NVIDIA_{g}/rvs.jsonl"):
            d = json.loads(line)
            pol = d["tag"].split(".")[1]
            if pol == "recompute": continue
            s = d["server"]; qg = s["vllm:prefix_cache_queries_total"]
            r = run(d["clients"], gpu, cpu, gpu_only=pol == "lru")
            print(f"{g:5s} {pol:8s} n={d['clients']:4d} finished {d['finished']:.3f} p95 {d['lat_p95']:6.2f} s | GPU tier "
                  f"measured {s['vllm:prefix_cache_hits_total'] / qg:.3f} sim {r['gpu']:.3f} | total measured "
                  f"{d['cached_share']:.3f} sim {r['cached']:.3f} | sim full recomputes {r['recompute']:.3f}")


GRID = {"gpu_only": dict(gpu_only=True), "stock": {}, "oracle": dict(policy="belady"), "nodup": dict(excl=True),
        "nodup_oracle": dict(excl=True, policy="belady"), "slide_nodup": dict(slide=True, excl=True),
        "unlimited": dict(unlimited=True), "unlimited_slide": dict(unlimited=True, slide=True)}
FLOOR = {"slide_nodup": "unlimited_slide"}                # each setup vs. itself at unlimited memory


def _grid_one(a):
    name, n, seed, warm, dur = a
    return dict(case=name, n=n, seed=seed, warmup=warm, duration=dur,
                **run(n, *CAP["l4"], seed=seed, warmup=warm, duration=dur, **GRID[name]))


def excess(R, case, n, seeds=range(10)):
    f = R[FLOOR.get(case, "unlimited")]
    return float(np.mean([R[case][(n, s)] - f[(n, s)] for s in seeds]))


def capacity(warm=900, dur=900, out="results/whatif_l4_grid.jsonl"):
    from multiprocessing import Pool
    ns = lambda c: list(range(4, 13)) if c == "gpu_only" else list(range(4, 41)) + [44, 48, 52, 56, 60, 70, 80, 90]
    jobs = sorted([(c, n, s, warm, dur) for c in GRID for n in ns(c) for s in range(10)], key=lambda j: -j[1])
    with Pool(min(64, len(jobs))) as p: rows = p.map(_grid_one, jobs)
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    R = {c: {(r["n"], r["seed"]): r["recompute"] for r in rows if r["case"] == c} for c in GRID}
    print(f"L4, {dur} s after {warm} s warmup, 10 schedule draws. Memory-caused full recomputes (setup minus unlimited):")
    for c in GRID:
        if c.startswith("unlimited"):
            print(f"  {c:16s} floor {np.mean(list(R[c].values())):.3f}"); continue
        nn = sorted({n for n, s in R[c]})
        caps = []
        for d in (0.01, 0.02, 0.03):
            best = None
            for n in nn:
                if excess(R, c, n) <= d: best = n
                else: break
            caps.append(best)
        print(f"  {c:16s} sessions at d = 1/2/3 points: {caps}  | " +
              " ".join(f"{n}:{excess(R, c, n):.3f}" for n in nn if n % 4 == 0 and n <= 48))


if __name__ == "__main__":
    arg = (sys.argv[1:] or ["l4"])[0]
    if arg == "validate":
        validate(); sys.exit()
    if arg == "capacity":
        capacity(*[int(x) for x in sys.argv[2:4]]); sys.exit()
    gpu, cpu = CAP[arg]
    print(f"{arg}: share of questions needing a full recompute, mean of 10 schedule draws, 900 s after a 900 s warmup")
    print(f"{'':42s}" + "".join(f"{n:>7d}" for n in NS[arg]))
    for name, kw in CASES:
        row = [np.mean([run(n, gpu, cpu, seed=s, warmup=900, duration=900, **kw)["recompute"] for s in range(10)])
               for n in NS[arg]]
        print(f"{name:42s}" + "".join(f"{r:7.3f}" for r in row), flush=True)
