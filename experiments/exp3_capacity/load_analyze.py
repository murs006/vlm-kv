"""Plan step C3: where GPU time goes under multi-camera load, and what makes decode steps long.

usage: python load_analyze.py RESULTS_DIR      (reads RESULTS_DIR/cells.jsonl and the Nsight reports it names)

Needs traces from servers started with NVTX_STEPS=1 (common/vllm_patches): every engine step, vision-encoder
call and sampling call is an NVTX range. Each GPU kernel is mapped to the innermost range that launched it
(CUDA API call -> correlation id -> kernel; kernels inside CUDA graphs share the graph launch's id).

Per engine step:
  wall       GPU time from this step's first kernel to the next step's first kernel: what every decoding
             request waits for one token
  encoder    kernel time of vision-encoder calls in this step (other cameras' new windows)
  forward    kernel time of the language-model forward (decode tokens plus any prefill chunk)
  sample     kernel time of sampling;  idle = wall - kernel time
  kind       decode-only (every scheduled request generates 1 token) or mixed (carries prefill tokens)
IMPORTANT: Nsight capture slows the engine (every kernel launch is traced; the vision encoder runs uncaptured
launches), so the system backs up *during* the traced window. Kernel durations and the encoder / prefill / decode
split of GPU work are still valid; idle share and latency inside the window are not. Latency and inter-token gaps
are therefore taken from the client log *before* profiling started (first profile_at seconds): "clean_*" fields.

Printed per cell: GPU-time shares (encoder / prefill-carrying forward / decode-only forward / sampling / idle),
and the inflation of the mean step over a decode-only step, split into encoder and prefill parts.
"""
import argparse
import bisect
import json
import os
import re
import sqlite3
import subprocess

import numpy as np

STEP = re.compile(r"step tok=(\d+) reqs=(\d+) dec=(\d+) mm=(\d+)")


def load(rep):
    db = rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep],
                       check=True, capture_output=True)
    c = sqlite3.connect(db)
    nv = c.execute("select start, end, coalesce(text, (select value from StringIds where id = textId)), globalTid "
                   "from NVTX_EVENTS where end is not null").fetchall()
    rt = dict((cid, (s, tid)) for cid, s, tid in
              c.execute("select correlationId, start, globalTid from CUPTI_ACTIVITY_KIND_RUNTIME"))
    ks = c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    return nv, rt, ks


def attribute(nv, rt, ks):
    """For each kernel: (start, end, label of innermost NVTX range around its launch, step range id)."""
    by_tid = {}
    for s, e, txt, tid in nv:
        by_tid.setdefault(tid, []).append((s, e, txt or ""))
    for v in by_tid.values():
        v.sort()
    starts = {tid: [r[0] for r in v] for tid, v in by_tid.items()}
    out = []
    for s, e, cid in ks:
        launch = rt.get(cid)
        if launch is None:
            out.append((s, e, "unattributed", None)); continue
        t, tid = launch
        rs = by_tid.get(tid, [])
        i = bisect.bisect_right(starts.get(tid, []), t) - 1
        label, step = "outside", None
        # walk back over ranges that started before t; innermost = latest-starting one that still covers t
        j = i
        while j >= 0 and j > i - 64:
            rs_, re_, txt = rs[j]
            if rs_ <= t <= re_:
                if txt.startswith("step") and step is None:
                    step = (rs_, txt)
                if label == "outside":
                    label = "encoder" if txt.startswith("encoder") else "sample" if txt == "sample" else \
                        "forward" if txt.startswith("step") else label
            j -= 1
        out.append((s, e, label, step))
    return out


def analyze(rep):
    nv, rt, ks = load(rep)
    kk = attribute(nv, rt, ks)
    steps = {}
    for s, e, label, step in kk:
        key = step or ("none", "none")
        d = steps.setdefault(key, {"first": s, "encoder": 0.0, "forward": 0.0, "sample": 0.0, "other": 0.0})
        d["first"] = min(d["first"], s)
        d[label if label in ("encoder", "forward", "sample") else "other"] += (e - s) / 1e6
    rows = []
    keys = sorted((k for k in steps if k[0] != "none"), key=lambda k: steps[k]["first"])
    for k0, k1 in zip(keys, keys[1:]):
        d = steps[k0]
        m = STEP.search(k0[1])
        tok, reqs, dec, mm = map(int, m.groups()) if m else (0, 0, 0, 0)
        wall = (steps[k1]["first"] - d["first"]) / 1e6
        busy = d["encoder"] + d["forward"] + d["sample"] + d["other"]
        rows.append({"wall": wall, "encoder": d["encoder"], "forward": d["forward"], "sample": d["sample"],
                     "other": d["other"], "idle": max(0.0, wall - busy), "tok": tok, "reqs": reqs, "dec": dec,
                     "prefill_tok": tok - dec, "mm": mm, "kind": "decode" if tok == dec else "mixed"})
    unattr = sum((e - s) for s, e, l, _ in kk if l in ("unattributed", "outside")) / max(1, sum(e - s for s, e, _, _ in kk))
    return rows, unattr


def summarize(rows):
    W = sum(r["wall"] for r in rows)
    dec = [r for r in rows if r["kind"] == "decode" and r["dec"] > 0]
    mix = [r for r in rows if r["kind"] == "mixed"]
    s = {"steps": len(rows), "decode_steps": len(dec), "mixed_steps": len(mix), "window_ms": W,
         "share_encoder": sum(r["encoder"] for r in rows) / W,
         "share_forward_mixed": sum(r["forward"] for r in mix) / W,
         "share_forward_decode_only": sum(r["forward"] for r in dec) / W,
         "share_sample": sum(r["sample"] for r in rows) / W,
         "share_idle": sum(r["idle"] for r in rows) / W,
         "decode_only_step_ms_p50": float(np.median([r["wall"] for r in dec])) if dec else None,
         "mean_step_ms": W / len(rows) if rows else None,
         "mean_decode_batch": float(np.mean([r["dec"] for r in rows])) if rows else None}
    # Inflation of the token time for a decoding request: steps with decoders, weighted by #decoders
    with_dec = [r for r in rows if r["dec"] > 0]
    if with_dec and s["decode_only_step_ms_p50"]:
        wts = np.array([r["dec"] for r in with_dec], float)
        base = s["decode_only_step_ms_p50"]
        enc = np.array([r["encoder"] for r in with_dec]); wall = np.array([r["wall"] for r in with_dec])
        s["token_time_ms_weighted"] = float((wall * wts).sum() / wts.sum())
        s["inflation_x"] = s["token_time_ms_weighted"] / base
        s["excess_from_encoder"] = float((enc * wts).sum() / ((wall - base).clip(min=0) * wts).sum()) \
            if ((wall - base).clip(min=0) * wts).sum() > 0 else 0.0
    return s


def clean_client_stats(dirname, c, margin=4.0):
    """Latency and inter-token gaps of requests that finished before the profiler started (cells without a recorded
    trace start used 30 s)."""
    profile_at = c.get("profile_at", 30.0)
    f = os.path.join(dirname, f"{c['model']}.{c['ptype']}.{c['load']}.jsonl")
    if not os.path.exists(f):
        return {}
    rs = [json.loads(l) for l in open(f)]
    if not rs:
        return {}
    t0 = min(r["t_submit"] for r in rs)
    pre = [r for r in rs if not r["error"] and r["stamps"] and r["t_submit"] + r["e2e"] < t0 + profile_at - margin]
    if not pre:
        return {}
    e2e = np.array(sorted(r["e2e"] for r in pre))
    gaps = np.array([y - x for r in pre for x, y in zip(r["stamps"], r["stamps"][1:])]) * 1e3
    return {"clean_n": len(pre), "clean_window_s": profile_at - margin, "clean_late": float(np.mean(e2e > c["window_s"])),
            "clean_e2e_p50": float(np.median(e2e)), "clean_e2e_p95": float(np.percentile(e2e, 95)),
            "clean_gap_ms_p50": float(np.median(gaps)) if gaps.size else None,
            "clean_gap_ms_mean": float(gaps.mean()) if gaps.size else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    out = open(os.path.join(a.dir, "load_anatomy.jsonl"), "w")
    for line in open(os.path.join(a.dir, "cells.jsonl")):
        c = json.loads(line)
        rep = os.path.join(a.dir, c["report"])
        if not os.path.exists(rep):   # with a single capture, Nsight writes the report without the ".1" suffix
            rep = re.sub(r"\.1\.nsys-rep$", ".nsys-rep", rep)
        if not os.path.exists(rep):
            print("missing", rep); continue
        rows, unattr = analyze(rep)
        s = {**c, **summarize(rows), "unattributed_kernel_time": unattr, **clean_client_stats(a.dir, c)}
        out.write(json.dumps(s) + "\n")
        print(f"{c['model']:12s} {c['ptype']:8s} W={c['window_s']:2d} N={c['N']:5d} ({c['load']:.0%} of capacity): "
              f"GPU time  encoder {s['share_encoder']:.0%}  fwd+prefill {s['share_forward_mixed']:.0%}  "
              f"fwd decode-only {s['share_forward_decode_only']:.0%}  sample {s['share_sample']:.0%}  "
              f"(idle {s['share_idle']:.0%}, inflated by profiling) | clean: e2e p95 {s.get('clean_e2e_p95', float('nan')):.2f} s, "
              f"token gap mean {s.get('clean_gap_ms_mean') or float('nan'):.1f} ms | traced decode-only step {s['decode_only_step_ms_p50'] or float('nan'):.2f} ms, "
              f"token time {s.get('token_time_ms_weighted', float('nan')):.2f} ms "
              f"({s.get('inflation_x', float('nan')):.1f}x; encoder = {s.get('excess_from_encoder', float('nan')):.0%} "
              f"of the excess) | decode batch {s['mean_decode_batch']:.1f} | unattributed {unattr:.1%}")


if __name__ == "__main__":
    main()
