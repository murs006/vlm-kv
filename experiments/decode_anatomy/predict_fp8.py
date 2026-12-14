"""Step-model predictions for the FP8 cells, written before the FP8 runs.

Fits step = k x (bytes / peak bandwidth) + u x layers per GPU on the bf16 anatomy cells (as in figures.py),
then predicts the decode step for bf16, FP8 weights, and FP8 weights + FP8 KV on the cells run_ablation.sh measures.
FP8 weights halve the linear layers' bytes (lm_head stays bf16); FP8 KV halves the KV read. The fixed term is assumed
unchanged; FP8 adds an activation-quantization kernel per linear layer, so a measured step above the prediction at small
batch points at the fixed term, not the bytes.

With --measured, also prints the measured FP8 steps from results/<gpu>/ablation/<config>/anatomy.jsonl next to the
predictions (fp8w_marlin: the same checkpoint on the weight-only Marlin kernel).

usage: python predict_fp8.py [--measured] [--out results/fp8_predictions.txt]
"""
import argparse
import glob
import json
import os

import numpy as np

from analyze import model_bytes

HERE = os.path.dirname(os.path.abspath(__file__))
BW = {"NVIDIA_H200": 4.8e12, "NVIDIA_L4": 0.3e12}
CELLS = {"NVIDIA_H200": (["Qwen3-VL-2B", "Qwen3-VL-8B"], [(1, 1024), (1, 16384), (16, 1024), (16, 16384), (64, 1024),
                                                         (64, 16384)]),
         "NVIDIA_L4": (["Qwen3-VL-2B", "Qwen3-VL-4B"], [(1, 1024), (1, 16384), (16, 1024), (16, 4096), (64, 1024)])}


def ideal_ms(mb, B, L, bw):
    w = sum(mb[k] for k in ("qkv", "o_proj", "mlp_up", "mlp_down", "lm_head"))
    return (w + B * (L + 128) * mb["kv_per_token"]) / bw * 1e3


CONFIGS = ("bf16", "fp8w", "fp8w_kv", "fp8w_marlin")


def cells():
    """Per GPU: the fit (k, u, n_cells) and one dict per cell with the predicted steps (bf16, fp8w, fp8w_kv; Marlin is
    predicted like fp8w) and the measured same-session steps from results/<gpu>/ablation/<config>/ (NaN if absent)."""
    out = {}
    for g, (models, cs) in CELLS.items():
        rs = [json.loads(l) for f in glob.glob(os.path.join(HERE, f"results/{g}/anatomy/anatomy.jsonl")) for l in open(f)]
        rs = [r for r in rs if r["B"] < 256 and not r["mixed"]]
        x = np.array([r["ideal_step_ms"] for r in rs]); y = np.array([r["wall_ms"] for r in rs])
        nl = np.array([model_bytes(r["model"])["layers"] for r in rs])
        (k, u), *_ = np.linalg.lstsq(np.vstack([x, nl]).T, y, rcond=None)
        c1 = {(r["model"], r["B"], r["L"]): r["wall_ms"] for r in rs}
        abl = {}
        for cfg in CONFIGS:
            for f in glob.glob(os.path.join(HERE, f"results/{g}/ablation/{cfg}/anatomy.jsonl")):
                for l in open(f):
                    r = json.loads(l)
                    abl[(cfg, r["model"].replace("-FP8", ""), r["B"], r["L"])] = r["wall_ms"]
        rows = []
        for m in models:
            n = model_bytes(m)["layers"]
            for B, L in cs:
                p = [k * ideal_ms(model_bytes(name, kv), B, L, BW[g]) + u * n
                     for name, kv in ((m, "bf16"), (m + "-FP8", "bf16"), (m + "-FP8", "fp8"))]
                rows.append({"model": m, "B": B, "L": L, "c1": c1.get((m, B, L), float("nan")),
                             "pred": dict(zip(("bf16", "fp8w", "fp8w_kv", "fp8w_marlin"), p + [p[1]])),
                             "meas": {c: abl.get((c, m, B, L), float("nan")) for c in CONFIGS}})
        out[g] = (k, u, len(rs), rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--measured", action="store_true")
    a = ap.parse_args()
    lines = []
    for g, (k, u, n, rows) in cells().items():
        lines.append(f"{g}: step = {k:.3f} x bytes/bandwidth + {u * 1e3:.1f} us x layers (fit on {n} bf16 cells)")
        lines.append(f"  {'model':12s} {'B':>3s} {'L':>6s} {'bf16 meas':>9s} {'bf16 pred':>9s} {'FP8 w':>7s} {'FP8 w+kv':>8s}"
                     f" {'change w':>8s} {'change w+kv':>11s}"
                     + ("  measured: bf16 / FP8 w / FP8 w+kv / FP8 w Marlin (same session)" if a.measured else ""))
        for r in rows:
            p = r["pred"]
            line = (f"  {r['model']:12s} {r['B']:3d} {r['L']:6d} {r['c1']:9.2f} {p['bf16']:9.2f} {p['fp8w']:7.2f}"
                    f" {p['fp8w_kv']:8.2f} {p['fp8w'] / p['bf16'] - 1:+8.0%} {p['fp8w_kv'] / p['bf16'] - 1:+11.0%}")
            if a.measured:
                line += "  measured:" + "".join(f" {r['meas'][c]:7.2f}" for c in CONFIGS)
            lines.append(line)
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
