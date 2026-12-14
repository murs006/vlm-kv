"""Largest number of clients a running server sustains for one workload (calls replay.py once per point).

Sustained: at least 99% of the window's requests finish and their p95 latency is within the SLO (cameras: one period,
i.e. an answer before the camera's next question; sessions: 5 s; or --slo s for all). Search: from --guess, x1.5 up until a point fails
(or /1.5 down until one passes), then bisect, at most --points runs. Every run is appended to --out.

usage: python search.py --guess 300 --points 5 --out results/H200/grid.jsonl -- <replay.py args without --clients>
"""
import argparse, json, subprocess, sys, os

ap = argparse.ArgumentParser()
ap.add_argument("--guess", type=int, required=True)
ap.add_argument("--points", type=int, default=5)
ap.add_argument("--slo", type=float, default=None, help="default: one period (camera), 5 s (session, rvs)")
ap.add_argument("--out", required=True)
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
mode = rest[rest.index("--mode") + 1] if "--mode" in rest else "camera"
mode_session = mode in ("session", "rvs")
period = int(rest[rest.index("--period") + 1]) if "--period" in rest else 8
slo = a.slo if a.slo is not None else (5.0 if mode_session else period)
here = os.path.dirname(os.path.abspath(__file__))


def run(n):
    args = list(rest)
    if "--tag" in args: args[args.index("--tag") + 1] += f".n{n}"   # fresh clients: no KV left from earlier points
    p = subprocess.run([sys.executable, f"{here}/replay.py", "--clients", str(n), "--out", a.out] + args,
                       capture_output=True, text=True, timeout=3600)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    ok = r["finished"] >= 0.99 and r["lat_p95"] <= slo
    print(f"  n={n:5d} ok={ok} finished={r['finished']:.3f} p95={r['lat_p95']:.2f}s cached={r['cached_share']:.2f} "
          f"gpu={r['gpu_busy']}", flush=True)
    return ok


good, bad, n = 0, None, a.guess
for _ in range(a.points):
    if run(n): good = max(good, n)
    else: bad = n if bad is None else min(bad, n)
    if bad is None: n = int(n * 1.5)
    elif good == 0: n = max(1, int(n / 1.5))
    else:
        if bad - good <= max(2, good // 20): break
        n = (good + bad) // 2
print(json.dumps({"capacity": good, "first_fail": bad, "slo_s": slo}), flush=True)
