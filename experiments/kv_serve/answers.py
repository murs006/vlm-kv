"""Accuracy of the answers recorded during capacity runs (replay.py --answers), per setup, paired by question.

RVS-Ego (rvs_answers.jsonl): only "did X happen" questions (answer type "Whether Something Happened(Y/N)") are scored;
the answer is yes if the first token's probability mass on yes-tokens exceeds that on no-tokens. LVBench
(lvb_answers.jsonl): the letter whose first-token tokens ("A", " A", "(A") carry the most probability.
Clients in runs with different session counts start at different points, so setups are compared by question: each
question's accuracy is averaged within a setup, then two setups are compared on the questions both answered
(95% CI: bootstrap over videos). Only requests that finished are scored.

usage: python answers.py results/NVIDIA_H200/rvs_answers.jsonl [--ref offload]
"""
import argparse, collections, json, math, os
import numpy as np

DATA = os.environ.get("DATA_DIR", os.path.expanduser("~/vlm-kv-data/data"))


def rvs_labels():
    qa = json.load(open(f"{DATA}/rvs/test_qa_ego4d.json"))
    lab = {}
    for q in qa:
        if q["answer_type"].startswith("Whether Something Happened"):
            a = q["answer"].strip().lower()
            if a.startswith(("yes", "no")):
                lab[(q["video_name"], q["question"].strip())] = a.startswith("yes")
    return lab


def yes_no(top):
    p = {"yes": 0.0, "no": 0.0}
    for t, lp in top:
        k = t.strip().lower()
        if k in p:
            p[k] += math.exp(lp)
    return None if p["yes"] + p["no"] == 0 else p["yes"] > p["no"]


def letter(top):
    p = collections.Counter()
    for t, lp in top:
        k = t.strip().strip("()").upper()
        if k in ("A", "B", "C", "D"):
            p[k] += math.exp(lp)
    return max(p, key=p.get) if p else None


def setup_of(tag):
    return tag.split(".")[1]                       # rvs034.<setup>.n<clients>


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ref", default="offload", help="setup the others are compared with")
    a = ap.parse_args()
    lvb = os.path.basename(a.path).startswith("lvb")
    lab = None if lvb else rvs_labels()
    per = collections.defaultdict(lambda: collections.defaultdict(list))   # setup -> (video, q) -> [correct]
    for line in open(a.path):
        r = json.loads(line)
        if r.get("lat") is None or not r.get("top"):
            continue
        if lvb:
            pred, gold = letter(r["top"]), r.get("label")
        else:
            gold = lab.get((r["video"], r["q"].replace(" Answer briefly.", "").strip()))
            pred = yes_no(r["top"])
        if gold is None or pred is None:
            continue
        per[setup_of(r["tag"])][(r["video"], r["q"])].append(float(pred == gold))
    rng = np.random.default_rng(0)
    print(f"{a.path}: accuracy per setup (questions, answers), and vs {a.ref} on shared questions")
    ref = per.get(a.ref, {})
    for s in sorted(per):
        qs = per[s]
        acc = np.mean([np.mean(v) for v in qs.values()])
        line = f"  {s:14s} {acc:.3f}  ({len(qs)} questions, {sum(len(v) for v in qs.values())} answers)"
        shared = [k for k in qs if k in ref]
        if s != a.ref and shared:
            byv = collections.defaultdict(list)
            for k in shared:
                byv[k[0]].append(np.mean(qs[k]) - np.mean(ref[k]))
            vids = list(byv)
            d = np.mean([x for v in vids for x in byv[v]])
            boots = [np.mean([x for i in rng.choice(len(vids), len(vids)) for x in byv[vids[i]]]) for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            line += f" | vs {a.ref}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] on {len(shared)} questions"
        print(line)


if __name__ == "__main__":
    main()
