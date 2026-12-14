"""Rewrite answer-record tags so answers.py compares named groups of runs (default / tuned / tuned_ec stock, the full
system on the final code, sliding + encoder tier). usage: answer_groups.py OUT IN... (OUT must start with rvs or lvb),
then answers.py OUT --ref tuned (or tuned_ec for LVBench). Groups: see MAP."""
import json, sys, re
MAP = [  # (regex on "<task tag>.<setup>", e.g. "lvb034.offload", group)
    (r"\.offload$", "default"),
    (r"\.offload_ra(125|125_m220|125_rep|11)$", "tuned"),
    (r"\.(offload_ec|lru_ec)_ra125(_long|_rep\d)?$", "tuned_ec"),   # lru_ec: LVBench on the H200 (all CPU memory as encoder outputs)
    (r"\.slide_excl_ec_async_(h2ha|h2hb|v4a|v4b|v4c)$", "full"),
    (r"^lvb034\.slide_excl_ec_async$", "full"),              # H200 LVBench, 12-09 (plain rvs034 rows are older code)
    (r"\.slide_excl_ec_v2(rep|long|hi)?$", "full"),
    (r"\.slide_ec(_.*)?$", "slenc"),
]
out = open(sys.argv[1], "w")
for p in sys.argv[2:]:
    for line in open(p):
        r = json.loads(line)
        task, setup, n = r["tag"].split(".", 2)
        for rx, g in MAP:
            if re.search(rx, f"{task}.{setup}"):
                r["tag"] = f"{task}.{g}.{n}"
                out.write(json.dumps(r) + "\n")
                break
