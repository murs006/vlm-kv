"""Turn decode-anatomy traces (run_anatomy.sh) into a per-step breakdown.

usage: python analyze.py RESULTS_DIR --gpu NVIDIA_H200 [--bw 4.8e12]   (--bw needed for GPUs not in the table below)

For every profiled cell (cells.jsonl -> Nsight report) the trace is cut into decode steps at the first
sampling kernel of each step. For each step:
  wall          start of one step to the start of the next (what a decoding request waits per token)
  busy          time at least one kernel runs (union of kernel intervals); idle = wall - busy
  per class     summed kernel time: qkv, o_proj, mlp_up (gate+up), mlp_down, lm_head, attention, kv_write,
                norm/rope/act (elementwise), sampling, other
Linear layers are told apart by their order in the step (4 GEMMs per layer, then lm_head before sampling).
Ideal times are bytes / bandwidth: weights for each linear class, and KV read for attention (batch x mean
context x KV bytes per token). "x ideal" = measured / ideal, i.e. how far a class is from the memory roofline.
Prints medians over steps and writes RESULTS_DIR/anatomy.jsonl.
"""
import argparse
import glob
import json
import os
import re
import sqlite3
import subprocess

import numpy as np

CLASSES = ["qkv", "o_proj", "mlp_up", "mlp_down", "lm_head", "attention", "kv_write", "elementwise", "quant", "sampling",
           "other"]
HF_HOME = os.environ.get("HF_HOME", os.path.expanduser("~/vlm-kv-data/hf_cache"))


def model_bytes(name, kv_dtype="bf16"):
    """Per-class weight bytes and KV bytes/token for a Qwen-VL text decoder: bf16, or "<model>-FP8" (the official
    checkpoint: linear layers 1 byte per weight, block scales ignored; lm_head stays bf16). FP8 KV: 1 byte per entry."""
    fp8 = name.endswith("-FP8")
    base = name[:-4] if fp8 else name
    cfg = json.load(open(glob.glob(f"{HF_HOME}/hub/models--Qwen--{base}-Instruct/snapshots/*/config.json")[0]))
    t = cfg.get("text_config", cfg)
    H, I, L, nh, kv = (t["hidden_size"], t["intermediate_size"], t["num_hidden_layers"],
                       t["num_attention_heads"], t["num_key_value_heads"])
    hd = t.get("head_dim", H // nh); V = t.get("vocab_size", cfg.get("vocab_size"))
    w = 1 if fp8 else 2
    return {"qkv": w * L * H * hd * (nh + 2 * kv), "o_proj": w * L * nh * hd * H, "mlp_up": w * L * H * 2 * I,
            "mlp_down": w * L * I * H, "lm_head": 2 * H * V, "kv_per_token": (1 if kv_dtype == "fp8" else 2) * 2 * L * kv * hd,
            "layers": L}


def kind(short, full):
    s = short.lower(); f = full.lower()
    if "reshape_and_cache" in s:
        return "kv_write"
    if "quant" in s and "gemm" not in s and "mm" not in s:   # FP8 activation quantization before each linear layer
        return "quant"
    if "flash" in f and ("attn" in f or "fwd" in f) or "batchdecode" in f or "batchprefill" in f or "unified_attention" in s \
            or "paged_attention" in s:
        return "attention"
    if s.startswith("triton_") and "marlin" in s:   # torch.compile kernels fused around the FP8 Marlin op (norm, act)
        return "elementwise"
    if any(k in s for k in ("nvjet", "gemm", "splitkreduce", "cublas", "sm90_xmma", "marlin")) or ("cutlass" in f and "flash" not in f) \
            or "gemv" in f:   # cuBLAS matrix-vector kernels (short name "kernel"), used at batch 1 on Ada GPUs
        return "gemm"
    if any(k in s for k in ("sample", "argmax", "topk", "top_k", "top_p", "softmax", "gumbel", "logits", "penalt")):
        return "sampling"
    if s.startswith("triton_") or any(k in s for k in ("rms", "rotary", "silu", "act_and_mul", "norm")):
        return "elementwise"
    return "other"


def load(rep):
    db = rep.replace(".nsys-rep", ".sqlite")
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", db, rep],
                       check=True, capture_output=True)
    c = sqlite3.connect(db)
    rows = c.execute("select k.start, k.end, s.value, d.value from CUPTI_ACTIVITY_KIND_KERNEL k "
                     "join StringIds s on k.shortName = s.id join StringIds d on k.demangledName = d.id "
                     "order by k.start").fetchall()
    return [(a, b, kind(s, d), s) for a, b, s, d in rows]


def union(iv):
    tot, cur = 0, None
    for a, b in sorted(iv):
        if cur is None or a > cur[1]:
            tot += cur[1] - cur[0] if cur else 0
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return tot + (cur[1] - cur[0] if cur else 0)


STEP_MARK = re.compile(r"_prepare_pos_seq_lens|prepare_inputs|_prepare_input_ids")   # once per step (input prep)


def steps(kernels, n_layers):
    """Split the trace into engine steps at the input-preparation kernel that starts every step.

    Within a step: kernels before the first layer kernel are input preparation ("other"); linear layers are
    attributed by order (4 GEMMs per layer: qkv, o_proj, mlp_up, mlp_down; split-K reduce kernels go to the
    GEMM before them); the last GEMM is lm_head; everything after it is sampling.
    """
    marks = [i for i, k in enumerate(kernels) if STEP_MARK.search(k[3])]
    if len(marks) < 3:   # fallback: the main sampling kernel
        marks = [i for i, k in enumerate(kernels) if "_gumbel_sample" in k[3] or "sampling_from" in k[3].lower()]
    out = []
    for i0, i1 in zip(marks, marks[1:]):
        ks = kernels[i0:i1]
        gemm_pos = [j for j, k in enumerate(ks) if k[2] == "gemm" and "splitkreduce" not in k[3].lower()]
        if not gemm_pos:
            continue
        first_layer = next(j for j, k in enumerate(ks) if k[2] in ("gemm", "elementwise", "attention", "kv_write"))
        lm = gemm_pos[-1]
        ok = len(gemm_pos) - 1 == 4 * n_layers
        names = {p: ("lm_head" if p == lm else ["qkv", "o_proj", "mlp_up", "mlp_down"][n % 4] if ok else "other")
                 for n, p in enumerate(gemm_pos)}
        t = dict.fromkeys(CLASSES, 0.0)
        cur = "other"
        for j, k in enumerate(ks):
            d = (k[1] - k[0]) / 1e6
            if j > lm:
                t["sampling"] += d
            elif j < first_layer:
                t["other"] += d
            elif k[2] == "gemm":
                cur = names.get(j, cur)
                t[cur] += d
            else:
                t[k[2] if k[2] != "sampling" else "other"] += d
        wall = (kernels[i1][0] - kernels[i0][0]) / 1e6
        busy = union([(k[0], k[1]) for k in ks]) / 1e6
        out.append({**t, "wall": wall, "busy": busy, "idle": wall - busy, "n_kernels": len(ks), "gemm_ok": ok})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--gpu", default="NVIDIA_H200")
    ap.add_argument("--bw", type=float, default=None, help="HBM bytes/s (default from --gpu)")
    a = ap.parse_args()
    known = {"NVIDIA_H200": 4.8e12, "NVIDIA_L40S": 0.864e12, "NVIDIA_H100_80GB_HBM3": 3.35e12, "NVIDIA_L4": 0.3e12}
    bw = a.bw or known.get(a.gpu) or ap.error(f"unknown GPU {a.gpu}: pass --bw (memory bytes/s)")
    cells = [json.loads(l) for l in open(os.path.join(a.dir, "cells.jsonl"))]
    bench = [json.loads(l) for l in open(os.path.join(a.dir, "bench.jsonl"))]
    out = open(os.path.join(a.dir, "anatomy.jsonl"), "w")
    hdr = (f"{'model':13s} {'B':>4s} {'L':>6s} {'mix':>3s} {'client':>7s} {'wall':>6s} {'idle':>5s} " +
           " ".join(f"{c[:8]:>8s}" for c in CLASSES) + f" {'attn x':>6s} {'lin x':>6s} {'kern/st':>7s}")
    print(f"ms per decode step (median over traced steps); GPU {a.gpu}, roofline at {bw / 1e12:.2f} TB/s\n{hdr}")
    for c in cells:
        rep = os.path.join(a.dir, c["report"])
        if not os.path.exists(rep):   # with a single capture, Nsight writes the report without the ".1" suffix
            rep = re.sub(r"\.1\.nsys-rep$", ".nsys-rep", rep)
        if not os.path.exists(rep):
            print(f"missing {rep}"); continue
        mb = model_bytes(c["model"], c.get("kv_dtype", "bf16"))
        st = steps(load(rep), mb["layers"])
        st = st[1:-1] if len(st) > 4 else st          # drop steps cut by the profiler window
        med = {k: float(np.median([s[k] for s in st])) for k in CLASSES + ["wall", "busy", "idle", "n_kernels"]}
        ctx = c["L"] * (5 / 8 if c["mixed"] else 1) + 128     # mean context during the traced window
        ideal = {k: mb[k] / bw * 1e3 for k in ("qkv", "o_proj", "mlp_up", "mlp_down", "lm_head")}
        ideal["attention"] = c["B"] * ctx * mb["kv_per_token"] / bw * 1e3
        lin = ["qkv", "o_proj", "mlp_up", "mlp_down", "lm_head"]
        cl = [b["step_ms_p50"] for b in bench if b["model"].split("/")[-1].replace("-Instruct", "") == c["model"] and b["B"] == c["B"]
              and b["L"] == c["L"] and b["mixed"] == c["mixed"] and not b["profiled"]]
        row = {**c, "gpu": a.gpu, "n_steps": len(st), "client_step_ms": float(np.median(cl)) if cl else None,
               **{f"{k}_ms": v for k, v in med.items()}, **{f"ideal_{k}_ms": v for k, v in ideal.items()},
               "ideal_step_ms": sum(ideal.values()), "gemm_attribution_ok": all(s["gemm_ok"] for s in st)}
        out.write(json.dumps(row) + "\n")
        attn_x = med["attention"] / ideal["attention"] if ideal["attention"] else float("nan")
        lin_x = sum(med[k] for k in lin) / sum(ideal[k] for k in lin)
        print(f"{c['model']:13s} {c['B']:4d} {c['L']:6d} {'y' if c['mixed'] else 'n':>3s} "
              f"{row['client_step_ms'] or float('nan'):7.2f} {med['wall']:6.2f} {med['idle']:5.2f} " +
              " ".join(f"{med[k]:8.3f}" for k in CLASSES) + f" {attn_x:6.1f} {lin_x:6.1f} {med['n_kernels']:7.0f}"
              + ("" if row["gemm_attribution_ok"] else "  (GEMM order not 4/layer: linear split approximate)"))


if __name__ == "__main__":
    main()
