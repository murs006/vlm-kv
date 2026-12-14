"""Figures for the RVS-Ego results: sessions sustained per policy, and the share of prompt tokens served from cache.

Rows are selected by their full tag prefix, "<version>.<policy>": "rvs" is vLLM 0.29 (both GPUs, the default),
"rvs034" is vLLM 0.34 (H200 only so far), so the two versions never mix.

usage: python figures.py [--version rvs|rvs034]   (writes results/fig_rvs_capacity.png, results/fig_rvs_cached.png)
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
GPUS = [("NVIDIA_H200", "H200"), ("NVIDIA_L4", "L4")]
POL = [("recompute", "Recompute\n(no KV kept)", "#8a8984"),
       ("lru", "Prefix cache,\nGPU only", "#2a78d6"),
       ("offload", "Prefix cache\n+ CPU tier", "#eb6834")]
SLO = 5.0
ap = argparse.ArgumentParser()
ap.add_argument("--version", default="rvs", help='tag prefix before the policy: "rvs" (vLLM 0.29) or "rvs034" (0.34)')
VER = ap.parse_args().version
plt.rcParams.update({"font.size": 19, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.titleweight": "bold"})


def load(gpu):
    """Rows of one vLLM version, keyed by policy."""
    rows = [json.loads(l) for l in open(f"{HERE}/results/{gpu}/rvs.jsonl")]
    return [dict(r, policy=r["tag"].rsplit(".n", 1)[0].split(".", 1)[1]) for r in rows
            if r["tag"].rsplit(".n", 1)[0].split(".", 1)[0] == VER]


def capacity(rows, pol):
    ok = [r["clients"] for r in rows if r["policy"] == pol and r["finished"] >= 0.99 and r["lat_p95"] <= SLO]
    return max(ok, default=0)


fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, (gpu, name) in zip(axes, GPUS):
    rows = load(gpu)
    caps = [capacity(rows, p) for p, _, _ in POL]
    xs = range(len(POL))
    ax.bar(xs, caps, width=0.6, color=[c for _, _, c in POL])
    for x, v in zip(xs, caps):
        ax.text(x, v, f"{v}", ha="center", va="bottom", fontsize=21, fontweight="bold")
    ax.set_xticks(list(xs), [l for _, l, _ in POL], fontsize=17)
    ax.set_title(name)
    ax.set_ylabel("Sessions sustained")
    ax.set_ylim(0, max(caps) * 1.18); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e4e3df"); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{HERE}/results/fig_rvs_capacity.png", dpi=150)

plt.rcParams["font.size"] = 21
fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.4), sharey=True)
for ax, (gpu, name) in zip(axes, GPUS):
    rows = load(gpu)
    for (p, label, c), m in zip(POL[1:], ["s", "o"]):
        pts = sorted((r["clients"], 100 * r["cached_share"]) for r in rows if r["policy"] == p)
        ax.plot(*zip(*pts), color=c, lw=2.5, marker=m, ms=10, label=label.replace("\n", " "))
    ax.set_title(name)
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, None)
    ax.grid(color="#e4e3df"); ax.set_axisbelow(True)
axes[0].set_ylabel("Prompt tokens served\nfrom KV cache (%)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", fontsize=20)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{HERE}/results/fig_rvs_cached.png", dpi=150)
