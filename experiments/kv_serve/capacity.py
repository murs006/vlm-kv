"""Capacity ranges from the capacity runs' summary rows (replay.py rows in results/**/<task>.jsonl).

For each tag prefix (the tag without ".n<clients>", e.g. rvs034.slide_excl_ec_async_v2): "a-b" where a is the most
clients sustained (>= 99% finished and p95 <= SLO) and b + 1 the fewest clients above a that failed ("a+" if none
failed); with p95, share of prompt tokens from cache and GPU busy at a. --slo re-judges every row at another SLO
(sensitivity), from the same measurements.

usage: python capacity.py results/NVIDIA_H200/cap96/rvs.jsonl [more.jsonl ...] [--slo 4] [--match slide]
"""
import argparse
import collections
import json
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--slo", type=float, default=5.0)
    ap.add_argument("--match", default="", help="only tag prefixes containing this")
    a = ap.parse_args()
    rows = collections.defaultdict(dict)
    for p in a.paths:
        for line in open(p):
            r = json.loads(line)
            m = re.match(r"(.*)\.n(\d+)$", r.get("tag", ""))
            if m and a.match in m.group(1):
                rows[m.group(1)][int(m.group(2))] = r        # a later row for the same point replaces an earlier one
    print(f"{'setup':44s} {'capacity':>9s}   p95@a  cached  gpu   (SLO {a.slo:g} s)")
    for prefix in sorted(rows):
        pts = rows[prefix]
        ok = {n: r["finished"] >= 0.99 and r["lat_p95"] <= a.slo for n, r in pts.items()}
        first_fail = min([n for n in pts if not ok[n]], default=None)
        passed = [n for n in pts if ok[n] and (first_fail is None or n < first_fail)]
        if not passed:
            print(f"{prefix:44s} {'< ' + str(min(pts)):>9s}")
            continue
        hi = max(passed)
        rng = f"{hi}-{first_fail - 1}" if first_fail else f"{hi}+"
        odd = " (passes above the first failure)" if any(ok[n] for n in pts if first_fail and n > first_fail) else ""
        r = pts[hi]
        gpu = r["gpu_busy"] if r.get("gpu_busy") is not None else float("nan")
        print(f"{prefix:44s} {rng:>9s}   {r['lat_p95']:5.2f}  {r['cached_share']:5.2f}  {gpu:4.0f}{odd}")


if __name__ == "__main__":
    main()
