"""Does the decode step model, fitted on isolated steps (decode_anatomy), predict decode-only steps under real
multi-camera load (the run_under_load.sh traces)?

Fits step = k x bytes/bandwidth + u x layers per GPU on the bf16 anatomy cells, then for every decode-only step in each
under-load trace predicts the step from its decode batch and a typical context (prompt + mean output so far), and
reports wall / prediction and kernel time / prediction. Traces are read from $ROOT/raw_results (see README).

usage: python step_check.py [--out results/step_check.txt]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../decode_anatomy"))
from analyze import model_bytes  # noqa: E402
from predict_fp8 import BW, ideal_ms  # noqa: E402
from load_analyze import analyze  # noqa: E402

RAW = os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "raw_results/exp3_capacity/results")
CTX = {("alert", 8): 738 + 5, ("detailed", 32): 2868 + 180}   # prompt tokens (2 fps) + mean output so far


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    lines = []
    for g in ("NVIDIA_H200", "NVIDIA_L4"):
        rs = [json.loads(l) for l in open(os.path.join(HERE, f"../decode_anatomy/results/{g}/anatomy/anatomy.jsonl"))]
        rs = [r for r in rs if r["B"] < 256 and not r["mixed"]]
        x = np.array([r["ideal_step_ms"] for r in rs]); y = np.array([r["wall_ms"] for r in rs])
        nl = np.array([model_bytes(r["model"])["layers"] for r in rs])
        (k, u), *_ = np.linalg.lstsq(np.vstack([x, nl]).T, y, rcond=None)
        for c in map(json.loads, open(os.path.join(HERE, f"results/{g}/under_load/cells.jsonl"))):
            rep = os.path.join(RAW, g, "under_load", c["report"])
            if not os.path.exists(rep.replace(".nsys-rep", ".sqlite")):
                lines.append(f"missing {rep}"); continue
            rows, _ = analyze(rep)
            dec = [r for r in rows if r["kind"] == "decode" and r["dec"] > 0]
            if len(dec) < 5:
                lines.append(f"{g} {c['model']} {c['ptype']} load {c['load']}: {len(dec)} decode-only steps"); continue
            mb = model_bytes(c["model"]); ctx = CTX[(c["ptype"], c["window_s"])]
            pred = np.array([k * ideal_ms(mb, r["dec"], ctx - 128, BW[g]) + u * mb["layers"] for r in dec])
            wall = np.array([r["wall"] for r in dec]); busy = np.array([r["wall"] - r["idle"] for r in dec])
            ratio = wall / pred
            lines.append(f"{g:11s} {c['model']:12s} {c['ptype']:8s} load {c['load']:.2f}: n={len(dec):4d} "
                         f"batch p50 {np.median([r['dec'] for r in dec]):5.0f} | wall/pred p50 {np.median(ratio):.2f} "
                         f"[p25 {np.percentile(ratio, 25):.2f}, p75 {np.percentile(ratio, 75):.2f}] | kernel time/pred p50 "
                         f"{np.median(busy / pred):.2f} | pred p50 {np.median(pred):.2f} ms")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
