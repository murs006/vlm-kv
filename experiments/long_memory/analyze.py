"""Summarise accuracy.py output: accuracy (P(yes) > 0.5) and AUROC per model and frame set, the paired change against
recent16, with 95% CIs from a bootstrap over the 10 source videos (questions on one video are not independent).

usage: python analyze.py results/2B.jsonl results/8B.jsonl > results/summary.txt
"""
import json, sys
from collections import defaultdict
import numpy as np

ORDER = ["recent16", "recent64", "uniform64", "retrieve64", "long0.5", "long1"]


def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return (np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def metrics(rows):
    y = [r["label"] for r in rows]; s = [r["p_yes"] for r in rows]
    return np.mean([(p > 0.5) == bool(l) for l, p in zip(y, s)]), auroc(y, s)


def main():
    rows = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if r["p_yes"] is not None]
    by = defaultdict(dict)                                     # (model, policy) -> qid -> row
    for r in rows: by[(r["model"].split("/")[-1], r["policy"])][r["qid"]] = r
    rng = np.random.default_rng(0)
    for model in sorted({m for m, _ in by}):
        pols = [p for p in ORDER if (model, p) in by]
        common = set.intersection(*(set(by[(model, p)]) for p in pols))
        vids = sorted({by[(model, pols[0])][q]["orig"] for q in common})
        qv = defaultdict(list)
        for q in common: qv[by[(model, pols[0])][q]["orig"]].append(q)
        print(f"\n== {model}: {len(common)} yes/no questions on {len(vids)} videos "
              f"({np.mean([by[(model, pols[0])][q]['label'] for q in common]):.0%} yes)")
        print(f"{'frames':11s} | {'tokens':>6s} | {'acc':>5s} | {'AUROC':>5s} | acc vs recent16 [95% CI]  | AUROC vs recent16 [95% CI]")
        base = [by[(model, "recent16")][q] for q in common]
        for p in pols:
            cur = [by[(model, p)][q] for q in common]
            acc, au = metrics(cur)
            tok = np.mean([r["prompt_tok"] for r in cur])
            boots = []
            for _ in range(1000):
                qs = [q for v in rng.choice(vids, len(vids)) for q in qv[v]]
                a1, u1 = metrics([by[(model, p)][q] for q in qs]); a0, u0 = metrics([by[(model, "recent16")][q] for q in qs])
                boots.append((a1 - a0, u1 - u0))
            b = np.array(boots); a0, u0 = metrics(base)
            lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
            print(f"{p:11s} | {tok:6.0f} | {acc:.3f} | {au:.3f} | {acc - a0:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | "
                  f"{au - u0:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]")
        for t in sorted({by[(model, pols[0])][q]["type"] for q in common}):
            qs = [q for q in common if by[(model, pols[0])][q]["type"] == t]
            print(f"  {t:32s} n={len(qs):3d} | acc " +
                  " ".join(f"{p}={metrics([by[(model, p)][q] for q in qs])[0]:.2f}" for p in pols))


if __name__ == "__main__":
    main()
