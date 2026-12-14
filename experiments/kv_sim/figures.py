"""Figures for the KV simulator (slides size): cameras per H200 vs. window, and stock vLLM's cliff vs. the simulator.
usage: python figures.py   (reads results/*.txt, writes results/fig_*.png/pdf)
"""
import re
import numpy as np
import plotkit as pk

pk.use("slides")
R = "results/"


def grid():
    out, h = {}, None
    for line in open(R + "grid.txt"):
        m = re.match(r"== a query every (\d+) s", line)
        if m: h = int(m.group(1)); continue
        if "|" in line and h:
            name, *cells = [c.strip() for c in line.split("|")]
            out[(h, name)] = [int(c.split()[0]) if c != "-" else np.nan for c in cells]
    return out


def capacity_fig():
    g = grid(); Ws = [8, 16, 32, 64]
    rows = [("compute bound (unlimited KV memory)", "unlimited memory", pk.gray, "dotted"),
            ("keep KV, oracle evict + CPU memory + prefetch", "oracle + CPU memory", pk.purple, "-"),
            ("keep KV, LRU + CPU memory (LMCache-like)", "LRU + CPU memory", pk.blue, "-"),
            ("keep KV, LRU, FP8 KV", "LRU, FP8 KV", pk.green, "-"),
            ("keep KV, LRU (stock vLLM)", "LRU, GPU only (vLLM)", pk.coral, "-"),
            ("recompute every window", "recompute each window", pk.amber, "-")]
    fig, axs = pk.subplots(1, 2, width="slides", height=4.2, sharey=True, gridspec_kw=dict(wspace=0.42))
    for ax, h in zip(axs, (8, 2)):
        for key, lab, col, ls in rows:
            y = g[(h, key)]
            pk.line(ax, Ws, y, color=col, label=lab, linestyle=(0, (1, 2)) if ls == "dotted" else ls)
        pk.log_axis(ax, "x", base=2, subs=(1,)); ax.set_xticks(Ws); ax.set_xticklabels([f"{w} s" for w in Ws])
        ax.set_ylim(0, 1000); ax.set_xlim(7, 72); ax.set_xlabel("seconds of video kept per camera")
        ax.set_ylabel("cameras per H200 (2B)"); ax.tick_params(labelleft=True)
        pk.panel_title(ax, f"one question per camera every {h} s")
    pk.label_lines(axs[0]); pk.label_lines(axs[1])
    pk.save(axs[0].figure, R + "fig_capacity", formats=("pdf", "png"))


def cliff_fig():
    def read(path, col):
        xs, ys = [], []
        for line in open(path):
            p = [c.strip() for c in line.split("|")]
            if len(p) >= 3 and p[0].isdigit(): xs.append(float(p[1])); ys.append(float(p[col]))
        return np.array(xs), np.array(ys)
    xm, ym = read(R + "calib_apc.txt", 2); xs, ys = read(R + "validate.txt", 2)
    fig, ax = pk.figure("slides.half", height=3.9)
    pk.line(ax, xm, ym, color=pk.coral, label="vLLM, measured")
    pk.line(ax, xs, ys, color=pk.gray, label="simulator", hollow=True, linestyle=(0, (3, 2)))
    pk.ref_line(ax, 1.0, "needed = available", axis="x")
    pk.percent_axis(ax, "y"); ax.set_ylim(0, 0.8)
    ax.set_xlabel("KV needed by all cameras / KV memory")
    ax.set_ylabel("prompt tokens from cache")
    pk.label_lines(ax)
    pk.save(fig, R + "fig_cliff", formats=("pdf", "png"))


capacity_fig(); cliff_fig()
