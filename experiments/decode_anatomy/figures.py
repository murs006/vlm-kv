"""Figures for the decode anatomy (docs/figures/d1_decode_anatomy.png, d1_step_model.png, d4_fp8.png).

Reads results/<GPU>/anatomy/, results/<GPU>/ablation/ and ../exp3_capacity/results/<GPU>/profile.jsonl; a missing
input skips its figure. Needs HF_HOME with the model configs (analyze.model_bytes).

usage: python figures.py [--out ../../docs/figures]
"""
import argparse
import collections
import glob
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from analyze import model_bytes  # noqa: E402
import predict_fp8  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODELS = ["Qwen3-VL-2B", "Qwen3-VL-4B", "Qwen3-VL-8B", "Qwen2.5-VL-3B", "Qwen2.5-VL-7B"]
COLOR = dict(zip(MODELS, SLOTS))
MARKER = dict(zip(MODELS, ["o", "s", "D", "^", "v"]))

plt.rcParams.update({"axes.unicode_minus": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})


def short(m):
    return m.split("/")[-1].replace("-Instruct", "")


def jl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def save(fig, out, name, note=None):
    for ax in fig.axes:
        dodge_labels(ax)
    if note:
        fig.text(0.01, -0.02 if not fig.legends else -0.12, note, fontsize=8, color=INK2, ha="left", va="top", wrap=True)
    fig.savefig(os.path.join(out, name), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def label_end(ax, x, y, text, color):
    a = ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    a._end_label = True


def dodge_labels(ax, min_gap_pts=11):
    """Spread direct end labels vertically so they never overlap (keeps their order)."""
    labs = [c for c in ax.texts if getattr(c, "_end_label", False)]
    if len(labs) < 2:
        return
    fig = ax.figure
    fig.canvas.draw()
    ypix = [ax.transData.transform(l.xy)[1] for l in labs]
    order = sorted(range(len(labs)), key=lambda i: ypix[i])
    placed = []
    gap = min_gap_pts * fig.dpi / 72
    for i in order:
        y = ypix[i]
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        labs[i].set_position((6, (y - ypix[i]) * 72 / fig.dpi))


def plain_log_ticks(ax, axis="x"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def profiles():
    """Capacity rows; a configuration measured more than once keeps its latest row."""
    last = {}
    for f in glob.glob(os.path.join(EXP, "exp3_capacity/results/*/profile.jsonl")):
        for r in jl(f):
            last[(r["model"], r["ptype"], r["window_s"], r["variant"], r["tag"], r["gpu_name"])] = r
    return list(last.values())


STACK = [("linear (qkv, o, mlp)", ["qkv_ms", "o_proj_ms", "mlp_up_ms", "mlp_down_ms"]), ("lm_head", ["lm_head_ms"]),
         ("attention", ["attention_ms"]), ("norm / rope / act / kv write", ["elementwise_ms", "kv_write_ms"]),
         ("sampling", ["sampling_ms"]), ("other kernels", ["other_ms"]), ("GPU idle", ["idle_ms"])]


GPU_LABEL = {"NVIDIA_H200": "H200", "NVIDIA_L4": "L4"}
GPU_BW = {"NVIDIA_H200": "4.8 TB/s", "NVIDIA_L4": "0.3 TB/s"}


def gpu_of(path):
    return next(g for g in GPU_LABEL if f"/{g}/" in path)


def fig_d1(out):
    """Share of one decode step per component, H200 vs L4, on the cells measured on both GPUs."""
    rows = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(EXP, "decode_anatomy/results/*/anatomy/anatomy.jsonl")):
        g = gpu_of(f)
        for r in jl(f):
            # B=256 cells are invalid (the first requests finish before the last ones finish prefill)
            if not r["mixed"] and r["B"] < 256:
                rows[g][(r["model"], r["B"], r["L"])] = r
    gpus = [g for g in GPU_LABEL if rows[g]]
    if not gpus:
        return print("skip d1")
    models = ["Qwen3-VL-2B", "Qwen3-VL-4B"]
    cells = [(1, 1024), (1, 16384), (16, 1024), (16, 4096), (64, 1024)]
    fig, axes = plt.subplots(len(models), len(gpus), figsize=(7.4 * len(gpus), 2.5 * len(models) + 1.0),
                             sharex=True, squeeze=False, gridspec_kw={"wspace": 0.42, "hspace": 0.35})
    for i, m in enumerate(models):
        for j, g in enumerate(gpus):
            ax = axes[i, j]
            y = np.arange(len(cells)); left = np.zeros(len(cells))
            by = [rows[g].get((m,) + c) for c in cells]
            for k, (name, keys) in enumerate(STACK):
                w = np.array([sum(r[x] for x in keys) / r["wall_ms"] if r else 0 for r in by])
                ax.barh(y, w, left=left, color=SLOTS[k] if name != "GPU idle" else "#c3c2b7", height=0.72,
                        edgecolor=SURFACE, linewidth=1.5, label=name)
                left += w
            for n, r in enumerate(by):
                if r:
                    ax.text(1.02, n, f"{r['wall_ms']:.1f} ms  ({r['wall_ms'] / r['ideal_step_ms']:.1f}× floor)",
                            va="center", fontsize=8, color=INK)
                    ax.plot([r["ideal_step_ms"] / r["wall_ms"]] * 2, [n - 0.42, n + 0.42], color=INK, linewidth=2,
                            zorder=5, label="bandwidth floor" if n == 0 else None)
                else:
                    ax.text(0.01, n, "KV cache does not fit", va="center", fontsize=8, color=INK2)
            ax.set_yticks(y)
            ax.set_yticklabels([f"B={b}, L={l // 1024}K" for b, l in cells] if j == 0 else [], fontsize=9)
            ax.invert_yaxis(); ax.set_xlim(0, 1)
            ax.set_title(f"{m} on {GPU_LABEL[g]} ({GPU_BW[g]})", loc="left")
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in axes[-1]:
        ax.set_xlabel("share of the decode step")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Where a decode step's time goes: bytes moved + a fixed cost per layer", x=0.01, ha="left", fontweight="bold",
                 color=INK)
    save(fig, out, "d1_decode_anatomy.png",
         "Nsight traces of vLLM 0.29 with CUDA graphs, median over steady decode steps. B = requests in the batch, "
         "L = context tokens per request. Black tick: bytes moved (weights + KV) / peak memory bandwidth.")


def fig_d1_model(out):
    """One fit per GPU: step = k x (bytes / peak bandwidth) + u x layers, against every measured decode step."""
    fits = []
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for j, g in enumerate(GPU_LABEL):
        rs = [r for f in glob.glob(os.path.join(EXP, f"decode_anatomy/results/{g}/anatomy/anatomy.jsonl")) for r in jl(f)
              if r["B"] < 256 and not r["mixed"]]
        if not rs:
            continue
        x = np.array([r["ideal_step_ms"] for r in rs]); y = np.array([r["wall_ms"] for r in rs])
        nl = np.array([model_bytes(r["model"])["layers"] for r in rs])
        (k, u), *_ = np.linalg.lstsq(np.vstack([x, nl]).T, y, rcond=None)
        pred = k * x + u * nl; err = np.abs(pred / y - 1)
        fits.append((g, k, u, np.median(err), err.max(), len(rs)))
        for m in MODELS:
            sel = [i for i, r in enumerate(rs) if r["model"] == m]
            if sel:
                ax.scatter(pred[sel], y[sel], color=COLOR[m], marker=MARKER[m], s=34, zorder=3,
                           facecolors=COLOR[m] if g == "NVIDIA_H200" else "none", linewidths=1.4,
                           label=m if g == "NVIDIA_H200" else None)
    lim = [1.5, 70]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
    ax.set_xscale("log"); ax.set_yscale("log"); plain_log_ticks(ax); plain_log_ticks(ax, "y")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("predicted decode step (ms)"); ax.set_ylabel("measured decode step (ms)")
    txt = "\n".join(f"{GPU_LABEL[g]}: {k:.2f} × bytes/bandwidth + {u * 1000:.0f} µs × layers "
                     f"(median error {me * 100:.1f}%, n = {n})" for g, k, u, me, mx, n in fits)
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=8, va="top", color=INK)
    ax.text(3.0, 2.0, "H200 (filled)", fontsize=8, color=INK2); ax.text(25, 16, "L4 (hollow)", fontsize=8, color=INK2)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("One fit per GPU predicts every decode step", loc="left")
    save(fig, out, "d1_step_model.png", "Uniform batches B = 1–64, contexts 1K–16K, Qwen3-VL 2B/4B/8B and Qwen2.5-VL-3B. "
         "Bytes: weights + KV read per step.")
    return fits


FP8_KERNEL = {("NVIDIA_H200", "fp8w"): ("H200, W8A8 block FP8 (CUTLASS)", SLOTS[0]),
              ("NVIDIA_H200", "fp8w_marlin"): ("H200, weight-only FP8 (Marlin)", SLOTS[1]),
              ("NVIDIA_L4", "fp8w"): ("L4, weight-only FP8 (Marlin, vLLM's default)", SLOTS[2])}


def fig_d4(prof, out):
    """FP8 as a test of the step model: predicted vs measured decode step (left) and capacity vs bf16 (right)."""
    cells = predict_fp8.cells()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"wspace": 0.25, "width_ratios": [1, 1.25]})
    ax = axes[0]
    for g, (_, _, _, rows) in cells.items():
        for cfg, kv in (("fp8w", False), ("fp8w", True), ("fp8w_marlin", False)):
            if (g, cfg) not in FP8_KERNEL:
                continue
            lab, col = FP8_KERNEL[(g, cfg)]
            c = "fp8w_kv" if kv else cfg
            pts = [(r["pred"][c] / r["pred"]["bf16"] - 1, r["meas"][c] / r["meas"]["bf16"] - 1) for r in rows
                   if np.isfinite(r["meas"][c]) and np.isfinite(r["meas"]["bf16"])]
            if pts:
                ax.scatter(*zip(*np.array(pts) * 100), color=col, marker="s" if kv else "o", s=44, zorder=3,
                           facecolors="none" if kv else col, linewidths=1.6,
                           label=lab + (", + FP8 KV" if kv else ""))
    lim = (-55, 30)
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
    ax.text(8, 13, "measured = predicted", fontsize=8, color=INK2, rotation=38, ha="center", va="center")
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("predicted change in decode step vs. bf16 (%)")
    ax.set_ylabel("measured change vs. bf16, same session (%)")
    ax.set_title("Decode step (B = 1–64, L = 1K–16K)", loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axes[1]
    ctl = {(p["gpu_name"], short(p["model"]), p["ptype"]): p["cameras_max"] for p in prof if p["tag"] == "ctlfp8"}
    groups = sorted(ctl, key=lambda k: (list(GPU_LABEL).index(k[0]), MODELS.index(k[1]), k[2]))
    bars = [("fp8w", "FP8 weights, vLLM's default kernel", SLOTS[0]), ("fp8w_kv", "+ FP8 KV cache", SLOTS[3]),
            ("fp8w_marlin", "FP8 weights, Marlin (H200)", SLOTS[1])]
    for j, (tag, lab, col) in enumerate(bars):
        xs, ys = [], []
        for i, k in enumerate(groups):
            v = next((p["cameras_max"] for p in prof if p["tag"] == tag and (p["gpu_name"], short(p["model"]),
                      p["ptype"]) == k), None)
            if v:
                xs.append(i + (j - 1) * 0.26); ys.append(v / ctl[k])
        ax.bar(xs, ys, width=0.24, color=col, label=lab)
    ax.axhline(1, color=INK2, linewidth=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{GPU_LABEL[g]}\n{m.split('-')[-1]} {'alerts' if t == 'alert' else 'descr.'}\n{ctl[(g, m, t)]:.0f} cams"
                        for g, m, t in groups], fontsize=8)
    ax.set_ylabel("cameras vs. bf16 (same session)")
    ax.set_title("Capacity at 2 fps (bf16 cameras under each group)", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("FP8 weights and KV cache: decode step against the step model, and capacity", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    save(fig, out, "d4_fp8.png",
         "Official Qwen3-VL FP8 checkpoints: LM linear layers in FP8 (128×128 blocks), vision encoder and lm_head in "
         "bf16. Predictions from the bf16 step model with the FP8 byte counts, written before the runs. On the H200, "
         "vLLM's first choice (DeepGEMM) does not build with the host CUDA toolkit, so the default is CUTLASS. "
         "Alerts W = 8 s, descriptions W = 32 s.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EXP, "..", "docs", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_d1(a.out); fig_d1_model(a.out); fig_d4(profiles(), a.out)


if __name__ == "__main__":
    main()
