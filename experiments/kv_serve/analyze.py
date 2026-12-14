"""Tables from the serving replays (results/<GPU>/*.jsonl).

kv       per workload and setup: the most clients sustained (>= 99% finished, p95 within the SLO), with the prompt
         tokens, share served from cache, GPU busy and p95 latency at that point. Rows are grouped by the full tag
         prefix: "rvs.<setup>" rows are vLLM 0.29, "rvs034.<setup>" rows vLLM 0.34.
profile  per configuration alone and per mix: measured capacity, and the capacity predicted for each mix from the
         configurations alone, (a) from their measured capacities, (b) from GPU time only (clients / GPU busy share).

usage: python analyze.py kv results/NVIDIA_H200 [results/NVIDIA_L4] [session=10 ...]   (override a workload's SLO, s)
       python analyze.py profile results/NVIDIA_H200 [results/NVIDIA_L4]
"""
import json, os, sys
from collections import defaultdict

SLO = {"camera8": 8, "camera2": 2, "session": 5, "rvs": 5}


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def best(rows, slo):
    ok = [r for r in rows if r["finished"] >= 0.99 and r["lat_p95"] <= slo]
    return max(ok, key=lambda r: r["clients"]) if ok else None


SETUPS = ("recompute", "lru", "offload", "lazy", "excl", "excl_ss", "slide", "slide_ec", "slide_excl", "slide_excl_ec")


def setup_order(prefix):
    """Sort key for a tag prefix "<workload><version>.<setup>": version first, then the setup order above."""
    head, _, setup = prefix.partition(".")
    return (head, SETUPS.index(setup) if setup in SETUPS else len(SETUPS), setup)


def kv(args):
    dirs = [x for x in args if "=" not in x]
    SLO.update({k: float(v) for k, v in (x.split("=") for x in args if "=" in x)})
    for d in dirs:
        print(f"\n== {os.path.basename(d)}")
        print(f"{'workload':9s} {'setup':18s} | {'clients':>7s} | {'prompt tok':>10s} | {'cached':>6s} | {'GPU busy':>8s} | "
              f"{'p95 s':>6s} | first failing point")
        for w in ("camera8", "camera2", "session", "rvs"):
            rows = load(f"{d}/{w}.jsonl")
            by = defaultdict(list)
            # key on the full tag prefix ("rvs.offload" = vLLM 0.29, "rvs034.offload" = 0.34) so versions never mix
            for r in rows: by[r["tag"].rsplit(".n", 1)[0]].append(r)
            for p in sorted(by, key=setup_order):
                rs = by[p]
                b = best(rs, SLO[w])
                fails = sorted((r for r in rs if not (r["finished"] >= 0.99 and r["lat_p95"] <= SLO[w])
                                and (b is None or r["clients"] > b["clients"])), key=lambda r: r["clients"])
                f = fails[0] if fails else None
                ftxt = f"n={f['clients']}: finished {f['finished']:.2f}, p95 {f['lat_p95']:.1f} s, cached {f['cached_share']:.2f}, GPU {f['gpu_busy']:.0f}%" if f else "-"
                if b:
                    print(f"{w:9s} {p:18s} | {b['clients']:7d} | {b['prompt_tok']:10.0f} | {b['cached_share']:6.2f} | "
                          f"{b['gpu_busy']:7.0f}% | {b['lat_p95']:6.2f} | {ftxt}")
                else:
                    print(f"{w:9s} {p:18s} | {'none':>7s} | {'':10s} | {'':6s} | {'':8s} | {'':6s} | {ftxt}")


def profile(dirs):
    for d in dirs:
        rows = load(f"{d}/profile.jsonl")
        by = defaultdict(list)
        for r in rows: by[r["mix"]].append(r)
        cap, gcap = {}, {}
        for mix, rs in by.items():
            b = best(rs, 30)
            if b:
                cap[mix] = b["clients"]; gcap[mix] = b["clients"] / max(b["gpu_busy"], 1) * 100
        print(f"\n== {os.path.basename(d)}: cameras sustained (>= 99% finished within 30 s), one question per 8 s each")
        alone = {m.split(":")[0] + ":" + m.split(":")[1]: m for m in cap if m.count(":") == 2}
        for m in cap:
            parts = [(p.rsplit(":", 1)[0], float(p.rsplit(":", 1)[1])) for p in m.split(",")]
            if len(parts) == 1:
                print(f"  alone {parts[0][0]:16s} measured {cap[m]:6d} | GPU-time capacity {gcap[m]:6.0f}")
                continue
            tot = sum(f for _, f in parts)
            try:
                pred = 1 / sum(f / tot / cap[alone[c]] for c, f in parts)
                gpred = 1 / sum(f / tot / gcap[alone[c]] for c, f in parts)
            except KeyError:
                continue
            print(f"  mix   {m:38s} measured {cap[m]:6d} | predicted from capacities {pred:6.0f} "
                  f"({pred / cap[m] - 1:+.0%}) | from GPU time {gpred:6.0f} ({gpred / cap[m] - 1:+.0%})")


if __name__ == "__main__":
    {"kv": kv, "profile": profile}[sys.argv[1]](sys.argv[2:])
