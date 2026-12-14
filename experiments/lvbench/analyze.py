"""Pilot tables: accuracy per condition and paired differences (95% CI, bootstrap over videos, 2,000 draws).

usage: python analyze.py results/pilot_2b.jsonl results/pilot_8b.jsonl
"""
import collections, json, sys
import numpy as np

PAIRS = [("long15", "recent1"), ("long15", "text"), ("recent1", "text"), ("ceil1", "recent1"), ("ceil1", "long15")]


def boot(by_video, rng, n=2000):
    keys = list(by_video)
    draws = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        v = np.concatenate([by_video[keys[i]] for i in pick])
        draws.append(v.mean())
    return np.percentile(draws, [2.5, 97.5])


def report(path):
    rows = [json.loads(l) for l in open(path)]
    model = rows[0]["model"]
    res = collections.defaultdict(dict)                      # uid -> cond -> row
    for r in rows:
        res[r["uid"]][r["cond"]] = r
    conds = sorted({r["cond"] for r in rows})
    rng = np.random.default_rng(0)
    print(f"\n== {model}  ({len(res)} questions, {len({r['key'] for r in rows})} videos)")
    print("mass on A-D, median: " + ", ".join(f"{c} {np.median([r['mass'] for r in rows if r['cond'] == c]):.2f}"
                                              for c in conds))
    for c in conds:
        ok = [r["pred"] == r["answer"] for r in rows if r["cond"] == c]
        print(f"  {c:8s} accuracy {np.mean(ok):.3f}  (n {len(ok)})")
    full = [u for u in res if all(c in res[u] for c in conds)]
    sub = {"all": full,
           "evidence inside the 15-min window": [u for u in full if res[u].get("long15", {}).get("in_window")]}
    for name, uids in sub.items():
        print(f"  paired differences, {name} (n {len(uids)}):")
        for a, b in PAIRS:
            if a not in conds or b not in conds:
                continue
            byv = collections.defaultdict(list)
            for u in uids:
                byv[res[u][a]["key"]].append(float(res[u][a]["pred"] == res[u][a]["answer"])
                                             - float(res[u][b]["pred"] == res[u][b]["answer"]))
            byv = {k: np.array(v) for k, v in byv.items()}
            d = np.concatenate(list(byv.values())).mean()
            lo, hi = boot(byv, rng)
            print(f"    {a} - {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("  by question type (long15 / recent1 / text / ceil1 accuracy, n):")
    types = collections.Counter(t for u in full for t in res[u][conds[0]]["qtype"])
    for t, n in types.most_common():
        accs = []
        for c in ("long15", "recent1", "text", "ceil1"):
            v = [res[u][c]["pred"] == res[u][c]["answer"] for u in full if c in res[u] and t in res[u][c]["qtype"]]
            accs.append(f"{np.mean(v):.2f}" if v else "-")
        print(f"    {t:32s} {' / '.join(accs)}  ({n})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
