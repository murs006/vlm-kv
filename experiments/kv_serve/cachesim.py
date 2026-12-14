"""Replays the exact request schedule of a replay.py session run through a model of vLLM's two KV tiers, to check
the measured cache counters and to ask how much a different eviction policy would keep.

Units are video chunks (8 s, ~700 tokens; vLLM uses 16-token blocks). A chunk's KV depends on everything before it,
so its key is (client, anchor, index). A request first matches the longest prefix on the GPU, then continues the
match in the CPU tier (vLLM's OffloadingConnector), then computes the rest. Every chunk a request uses is stored in
both tiers (the native CPU tier stores each computed block; the GPU keeps freed blocks until evicted), in vLLM's
eviction order (a window's tail is evicted first; until 2026-11-23 this file evicted the head first).

policies (applied to both tiers):
  lru     vLLM's (GPU prefix cache and CPU tier)
  belady  evict the chunk needed furthest in the future (offline optimum for unit-size items)
  pin     sessions in a fixed resident set are evicted only after every other session's chunks (LRU within each)
  rate    evict from the session with the fewest recent questions (count decayed with time constant tau), oldest
          chunk first: an online per-session policy
GPU capacity is the whole KV pool (a running request's blocks are the ones that stay cached after it; inflight_s
reserves room for requests in flight, which made the match worse).

usage: python cachesim.py [rvs] [n ...]   (H200; default: 16K-token sessions, 1 question per minute, re-anchor at
       1.5x; rvs: RVS-Ego sessions, the last 15 min as 32 s chunks, re-anchor at 1.5x)
"""
import heapq, os, sys
from collections import OrderedDict
import numpy as np

CHUNK_TOK = 700
GPU_TOK, CPU_TOK = 1_049_744, 204.01e9 / 114_688       # server log; 190 GiB tier / bytes per token (bf16, 2B)


def session_schedule(n, memory=16000, rate=1.0, chunk=8, reanchor=1.5, warmup=None, duration=90, seed=0,
                     ntiles=4504, sliding=False, tail=900):
    """Same draws as replay.py (the version used for the session grid): start tiles first, then the schedule."""
    rng = np.random.default_rng(seed)
    for c in range(n): rng.integers(ntiles)
    warmup = warmup or reanchor * memory / 86 + 30
    T = warmup + duration
    mem = int(round(memory / 86 / chunk))
    # the trace continues `tail` s past the measured window (from a separate generator, so the replay's own draws
    # are unchanged) so that the oracle does not see a false end of demand
    ev, more = [], np.random.default_rng(seed + 1)
    for c in range(n):
        t, anchor = rng.exponential(60 / rate), 0
        while t < T + tail:
            end = mem + int(t / chunk)
            if sliding: anchor = end - mem
            elif end - anchor > reanchor * mem: anchor = end - mem
            ev.append((t, c, anchor, end)); t += (rng if t < T else more).exponential(60 / rate)
    ev.sort()
    return ev, warmup, T


def rvs_schedule(n, warmup=300, duration=180, reanchor=1.5, seed=0, sliding=False, tail=900, nfiles=18016,
                 data_dir=os.path.expanduser("~/vlm-kv-data/data")):
    """Same draws as replay.py --mode rvs; the questions continue `tail` s past the window (same session offsets)."""
    import json
    rvs = json.load(open(f"{data_dir}/windows/rvs_sessions.json"))
    rng = np.random.default_rng(seed)
    for c in range(n): rng.integers(nfiles)
    T = warmup + duration
    origs, m, ev = sorted(rvs), 28, []
    for c in range(n):
        o = origs[c % len(origs)]
        s0 = rng.uniform(900, max(901, rvs[o]["chunks"] * 32 - T - 64))
        anchor = None
        for tq, _ in rvs[o]["questions"]:
            t = tq - s0
            if not 0 <= t < T + tail: continue
            end = int((s0 + t) // 32)
            if end > rvs[o]["chunks"]: break
            if sliding or anchor is None: anchor = end - m
            elif end - anchor > reanchor * m: anchor = end - m
            ev.append((t, c, anchor, end))
    ev.sort()
    return ev, warmup, T


class Tier:
    def __init__(self, cap, policy, resident=None):
        self.cap, self.policy, self.res = int(cap), policy, resident
        self.lru = OrderedDict(); self.low = OrderedDict()    # pin: low = non-resident chunks
        self.heap, self.nxt = [], {}

        self.sess, self.count = {}, 0                        # rate: session -> its chunks, oldest first
        self.score = self.cur = None                          # rate: set by run(): session -> score(now), current session

    def __contains__(self, k):
        if self.policy == "rate": return k in self.sess.get(k[0], ())
        return k in self.lru or k in self.low or (self.policy == "belady" and k in self.nxt)

    def size(self): return len(self.lru) + len(self.low) if self.policy != "belady" else len(self.nxt)

    def drop(self, keys):
        for k in keys:
            self.lru.pop(k, None); self.low.pop(k, None); self.nxt.pop(k, None)
            if k in self.sess.get(k[0], ()): del self.sess[k[0]][k]; self.count -= 1

    def put(self, k, next_use=None):
        if self.policy == "rate":                            # evict from the session asked least often lately
            d = self.sess.setdefault(k[0], OrderedDict())
            if k not in d: self.count += 1
            d[k] = None; d.move_to_end(k)
            while self.count > self.cap:
                v = min((c for c in self.sess if self.sess[c] and c != self.cur), key=self.score, default=self.cur)
                dv = self.sess[v]
                while self.count > self.cap and dv:
                    dv.popitem(last=False); self.count -= 1
            return
        if self.policy == "belady":
            self.nxt[k] = next_use; heapq.heappush(self.heap, (-next_use, -k[2], k))   # ties: window's tail first
            while len(self.nxt) > self.cap:
                nu, _, v = heapq.heappop(self.heap)
                if self.nxt.get(v) == -nu: del self.nxt[v]
            return
        d = self.lru if (self.res is None or k[0] in self.res) else self.low
        d[k] = None; d.move_to_end(k)
        while self.size() > self.cap:
            (self.low if self.low else self.lru).popitem(last=False)


def run(n, policy="lru", tiers=("gpu", "cpu"), inflight_s=0.0, pin_share=None, ev=None, drop=(), tau=300.0, **kw):
    """drop: tiers ("gpu", "cpu") that free a session's old context as soon as it re-anchors (the client knows it
    will never be asked for again); the rest of the policy is unchanged. tau: decay (s) of the question counts that
    the "rate" policy ranks sessions by."""
    global CHUNK_TOK
    if ev == "rvs":
        CHUNK_TOK = 550                                     # 16 frames at 320x192 (15.46K prompt tokens / 28 chunks)
        ev, warm, T = rvs_schedule(n, **kw)
    else:
        CHUNK_TOK = 700
        ev, warm, T = session_schedule(n, **kw)
    reqs = [(t, c, [(c, a, k) for k in range(a, e)]) for t, c, a, e in ev]
    # next use of each chunk (for belady)
    nxt_use = [None] * len(reqs); last = {}
    for i in range(len(reqs) - 1, -1, -1):
        nxt_use[i] = [last.get(k, np.inf) for k in reqs[i][2]]
        for k in reqs[i][2]: last[k] = reqs[i][0]
    inwin = [r for r in reqs if r[0] < T]
    ctx = np.mean([len(r[2]) for r in inwin]) * CHUNK_TOK
    rate = len(inwin) / T
    gcap = (GPU_TOK - rate * inflight_s * ctx) / CHUNK_TOK
    ccap = CPU_TOK / CHUNK_TOK
    res = None
    if policy == "pin":
        share = pin_share if pin_share is not None else min(1.0, (ccap if "cpu" in tiers else gcap) / (n * ctx / CHUNK_TOK * 1.1))
        res = set(range(int(share * n)))
    g = Tier(gcap, policy, res) if "gpu" in tiers else None
    cpu = Tier(ccap, policy, res) if "cpu" in tiers else None
    q = gh = ch = 0; cur = {}
    sc = {}                                                   # rate: per session (decayed question count, time)
    for tier in (g, cpu):
        if tier is not None:
            tier.score = lambda v: sc[v][0] * np.exp(-(now - sc[v][1]) / tau) if v in sc else 0.0
    for i, (t, c, keys) in enumerate(reqs):
        now = t
        s0, t0 = sc.get(c, (0.0, t)); sc[c] = (s0 * np.exp(-(t - t0) / tau) + 1, t)
        for tier in (g, cpu):
            if tier is not None: tier.cur = c
        if keys and cur.get(c, keys[0][1]) != keys[0][1]:
            old = [(c, cur[c], k) for k in range(cur[c], keys[0][1] + 64)]
            if "gpu" in drop and g is not None: g.drop(old)
            if "cpu" in drop and cpu is not None: cpu.drop(old)
        if keys: cur[c] = keys[0][1]
        j = 0
        while g is not None and j < len(keys) and keys[j] in g: j += 1
        gj = j
        while cpu is not None and j < len(keys) and keys[j] in cpu: j += 1
        if warm <= t < T:
            q += len(keys); gh += gj; ch += j - gj
        # vLLM's order: the GPU frees a request's blocks in reverse (tail evicted first); the CPU tier touches the
        # request's stored chunks in reverse at lookup and appends newly stored chunks in order
        nus = dict(zip(keys, nxt_use[i]))
        if g is not None:
            for k in reversed(keys): g.put(k, nus[k])
        if cpu is not None:
            for k in reversed([k for k in keys if k in cpu]): cpu.put(k, nus[k])
            for k in keys:
                if k not in cpu: cpu.put(k, nus[k])
    return dict(n=n, gpu_hit=gh / q, cpu_hit=ch / q, cached=(gh + ch) / q, ext_hit=ch / max(1, q - gh),
                ctx=ctx, need_tok=n * ctx)


if __name__ == "__main__":
    wl = "rvs" if sys.argv[1:2] == ["rvs"] else None
    ns = [int(x) for x in sys.argv[1 + bool(wl):]] or [110, 124, 138, 166, 155, 194, 213, 233]
    for n in ns:
        out = [f"n={n:4d}"]
        for name, kw in [("gpu lru", dict(tiers=("gpu",))), ("gpu+cpu lru", {}), ("gpu+cpu belady", dict(policy="belady")),
                         ("+drop on CPU", dict(drop=("cpu",))), ("gpu+cpu rate", dict(policy="rate")), ("unlimited", dict(tiers=("gpu",), inflight_s=-1e9))]:
            r = run(n, ev=wl, **kw)
            out.append(f"{name}: {r['cached']:.2f} (gpu {r['gpu_hit']:.2f})")
        print(" | ".join(out), flush=True)
