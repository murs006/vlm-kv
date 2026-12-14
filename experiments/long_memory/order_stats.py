"""Key numbers of order_parts.py with 95% CIs from a bootstrap over the 10 source videos (questions on one video are
not independent). Per format (separate prompts, chained, same-style wording, text only):
  pairs right       share of questions where both q and q_rev are answered right (always "yes" 0, coin flips 0.25)
  committed         share of questions with opposite answers to q and q_rev (the model commits to an order)
  right if commit   of those, the share with the right order (no order information: 0.5)
Subsets: all order questions; without state events; where the model said yes to both "did A" and "did B".

usage: python order_stats.py results/order_8B.jsonl [results/order_2B.jsonl ...]
"""
import json, os, sys
import numpy as np

NOT_ORDER = {597, 600, 651, 822, 861}
FORMATS = [("separate", "sep_fwd", "sep_rev"), ("chained", "chain_fwd", "chain_rev"),
           ("same-style q", "fwd2_vid", "sep_rev"), ("text only", "txt_fwd", "txt_rev"),
           ("text, same-style", "txt_fwd2", "txt_rev")]


def load(path):
    rows = {d["qid"]: d for d in map(json.loads, open(path)) if d["qid"] not in NOT_ORDER}
    ex = path.replace(".jsonl", "_extra.jsonl")
    if os.path.exists(ex):
        for d in map(json.loads, open(ex)):
            if d["qid"] in rows: rows[d["qid"]].update(d)
    return list(rows.values())


def metrics(rs, kf, kr):
    y = np.array([r["label"] for r in rs], bool)
    f = np.array([r[kf] > 0.5 for r in rs]); b = np.array([r[kr] > 0.5 for r in rs])
    pair = (f == y) & (b == ~y)
    com = f != b
    return pair.mean(), com.mean(), (pair[com].mean() if com.any() else np.nan)


def ci(rs, kf, kr, rng, n=2000):
    vids = sorted({r["orig"] for r in rs}); by = {v: [r for r in rs if r["orig"] == v] for v in vids}
    bs = np.array([metrics([r for v in rng.choice(vids, len(vids)) for r in by[v]], kf, kr) for _ in range(n)])
    return np.nanpercentile(bs, [2.5, 97.5], axis=0)


def main():
    rng = np.random.default_rng(0)
    for path in sys.argv[1:]:
        rows = load(path)
        print(f"\n== {rows[0]['model'].split('/')[-1]}")
        subsets = [("all", rows), ("no state events", [r for r in rows if r["issue"] != "state"]),
                   ("said yes to A and B", [r for r in rows if r["sep_a"] > 0.5 and r["sep_b"] > 0.5])]
        for name, rs in subsets:
            print(f"  {name} (n={len(rs)}, {len({r['orig'] for r in rs})} videos)")
            for fmt, kf, kr in FORMATS:
                if kf not in rs[0]: continue
                m = metrics(rs, kf, kr); lo, hi = ci(rs, kf, kr, rng)
                print(f"    {fmt:16s} pairs right {m[0]:.2f} [{lo[0]:.2f}, {hi[0]:.2f}] | committed {m[1]:.2f} | "
                      f"right if committed {m[2]:.2f} [{lo[2]:.2f}, {hi[2]:.2f}]")


if __name__ == "__main__":
    main()
