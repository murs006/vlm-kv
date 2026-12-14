"""Order questions asked in parts: does the model order two events once it has seen both, or does it say "yes"?

For each RVS-Ego order question ("did A happen before B?", label y) split_order.py gives q_a ("did A happen?"), q_b
("did B happen?") and q_rev (B and A swapped; label 1 - y when each event happens once). All prompts get the last 15
min at 0.5 fps, as long0.5 in accuracy.py, with the same prompt format and first-token P(yes).
  separate   q_a, q_b, q, q_rev, each its own prompt (q alone repeats accuracy.py: a check of this script)
  chained    one conversation: q_a, the model's answer, q_b, its answer, then q (or, in a second branch, q_rev);
             the assistant turns are "Yes" or "No" by the model's own P(yes) > 0.5
A pair (q, q_rev) counts as right only if both answers are right; always "yes" scores 0 on pairs, coin flips 0.25.
Output: one JSON line per question with all P(yes) values; summary with --summary.

usage: CUDA_VISIBLE_DEVICES=0 python order_parts.py --model Qwen/Qwen3-VL-8B-Instruct --out results/order_8B.jsonl [--n 60]
       python order_parts.py --summary results/order_8B.jsonl
"""
import argparse, json, os, random
import numpy as np
from accuracy import RVS, PROMPT, questions, frames_for, p_yes

HERE = os.path.dirname(os.path.abspath(__file__))
TURN = "<|im_end|>\n<|im_start|>user\n{q} Answer yes or no.<|im_end|>\n<|im_start|>assistant\n"


def items(n):
    split = {d["qid"]: d for d in map(json.loads, open(f"{HERE}/results/order_split.jsonl"))}
    review = f"{HERE}/results/order_split_review.jsonl"     # independent review: fixed splits and issue flags
    if os.path.exists(review):
        for d in map(json.loads, open(review)):
            s = split[d["qid"]]
            s["issue"], s["fixed"] = d["issue"], not (d["parts_ok"] and d["rev_ok"])
            if s["fixed"]: s.update({k: d[k] for k in ("q_a", "q_b", "q_rev")})
    qs = [dict(q, **{k: split[q["qid"]][k] for k in ("q_a", "q_b", "q_rev", "issue")})
          for q in questions() if q["type"].startswith("Order") and q["qid"] in split]
    if n: qs = sorted(random.Random(0).sample(qs, min(n, len(qs))), key=lambda q: q["qid"])
    return qs


def run(a):
    qs = items(a.n)
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=0.85, max_model_len=40960, max_num_batched_tokens=32768,
              max_num_seqs=64, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": {"count": 1, "num_frames": 900, "width": 320, "height": 192}},
              mm_processor_kwargs={"size": {"longest_edge": 64 << 20, "shortest_edge": 4096}},
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    store = {o: np.load(f"{RVS}/frames/{o}.npy", mmap_mode="r") for o in {q["orig"] for q in qs}}
    videos = {}
    for q in qs:
        if q["seg"] not in videos:
            idx = frames_for("long0.5", q, None)
            videos[q["seg"]] = (np.ascontiguousarray(store[q["orig"]][idx]),
                                {"fps": 1.0, "duration": float(q["T"]), "total_num_frames": int(q["T"]),
                                 "frames_indices": [int(i) for i in idx], "video_backend": "opencv",
                                 "do_sample_frames": False})

    def ask(prompts):                                       # [(question, prompt text)] -> [(P(yes), prompt tokens)]
        outs = llm.generate([{"prompt": p, "multi_modal_data": {"video": videos[q["seg"]]}} for q, p in prompts],
                            sp, use_tqdm=False)
        return [(p_yes(o), len(o.prompt_token_ids)) for o in outs]

    yn = lambda p: "Yes" if p is not None and p > 0.5 else "No"
    r = {q["qid"]: dict(qid=q["qid"], seg=q["seg"], orig=q["orig"], model=a.model, label=q["label"], issue=q["issue"],
                        q=q["q"], q_a=q["q_a"], q_b=q["q_b"], q_rev=q["q_rev"]) for q in qs}
    base = {(q["qid"], k): PROMPT.format(q=q[k]) for q in qs for k in ("q_a", "q_b", "q", "q_rev")}
    sep = [(q, k) for q in qs for k in ("q_a", "q_b", "q", "q_rev")]
    for (q, k), (p, n) in zip(sep, ask([(q, base[(q["qid"], k)]) for q, k in sep])):
        r[q["qid"]]["sep_" + {"q_a": "a", "q_b": "b", "q": "fwd", "q_rev": "rev"}[k]] = p
        if k == "q": r[q["qid"]]["prompt_tok"] = n
    # chained: q_a (same prompt as separate) -> q_b -> q or q_rev
    second = {q["qid"]: base[(q["qid"], "q_a")] + yn(r[q["qid"]]["sep_a"]) + TURN.format(q=q["q_b"]) for q in qs}
    for q, (p, _) in zip(qs, ask([(q, second[q["qid"]]) for q in qs])):
        r[q["qid"]]["chain_b"] = p
    third = [(q, k, second[q["qid"]] + yn(r[q["qid"]]["chain_b"]) + TURN.format(q=q[k])) for q in qs for k in ("q", "q_rev")]
    for (q, k, _), (p, _) in zip(third, ask([(q, t) for q, _, t in third])):
        r[q["qid"]]["chain_" + ("fwd" if k == "q" else "rev")] = p
    # check against accuracy.py: q alone must give the same P(yes) as the long0.5 run of the same model
    old = {}
    tag = a.model.split("-")[-2]
    path = f"{HERE}/results/{tag}.jsonl"
    if os.path.exists(path):
        old = {d["qid"]: d["p_yes"] for d in map(json.loads, open(path)) if d["policy"] == "long0.5"}
    for d in r.values(): d["accuracy_py_fwd"] = old.get(d["qid"])
    with open(a.out, "w") as f:
        for d in r.values(): f.write(json.dumps(d) + "\n")
    both = [d for d in r.values() if d["accuracy_py_fwd"] is not None and d["sep_fwd"] is not None]
    if both:
        print(f"check vs accuracy.py ({len(both)} questions): max |dP(yes)| = "
              f"{max(abs(d['sep_fwd'] - d['accuracy_py_fwd']) for d in both):.4f}, answer flips = "
              f"{sum((d['sep_fwd'] > .5) != (d['accuracy_py_fwd'] > .5) for d in both)}")
    print("missing P(yes):", sum(v is None for d in r.values() for k, v in d.items() if k.startswith(("sep_", "chain_"))))


TEXT = "<|im_start|>user\n{q} Answer yes or no.<|im_end|>\n<|im_start|>assistant\n"


def extra(a):
    """Two controls, written to <out> (merged by --summary):
      fwd2_vid   q_fwd (results/order_split_fwd.jsonl: q reworded in the same style as q_rev) with the video, so
                 q_fwd vs q_rev differ only in the order of the events
      txt_*      q, q_rev and q_fwd with no video: how much of the order signal comes from the text alone
"""
    qs = items(a.n)
    fwd = {d["qid"]: d for d in map(json.loads, open(f"{HERE}/results/order_split_fwd.jsonl"))}
    for q in qs:
        assert fwd[q["qid"]]["q_rev"] == q["q_rev"], q["qid"]
        q["q_fwd"] = fwd[q["qid"]]["q_fwd"]
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=0.85, max_model_len=40960, max_num_batched_tokens=32768,
              max_num_seqs=64, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": {"count": 1, "num_frames": 900, "width": 320, "height": 192}},
              mm_processor_kwargs={"size": {"longest_edge": 64 << 20, "shortest_edge": 4096}},
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    store = {o: np.load(f"{RVS}/frames/{o}.npy", mmap_mode="r") for o in {q["orig"] for q in qs}}
    reqs, keys = [], []
    for q in qs:
        idx = frames_for("long0.5", q, None)
        video = (np.ascontiguousarray(store[q["orig"]][idx]),
                 {"fps": 1.0, "duration": float(q["T"]), "total_num_frames": int(q["T"]),
                  "frames_indices": [int(i) for i in idx], "video_backend": "opencv", "do_sample_frames": False})
        reqs.append({"prompt": PROMPT.format(q=q["q_fwd"]), "multi_modal_data": {"video": video}})
        keys.append((q["qid"], "fwd2_vid"))
        for k, name in (("q", "txt_fwd"), ("q_rev", "txt_rev"), ("q_fwd", "txt_fwd2")):
            reqs.append({"prompt": TEXT.format(q=q[k])}); keys.append((q["qid"], name))
    outs = llm.generate(reqs, sp, use_tqdm=False)
    r = {q["qid"]: dict(qid=q["qid"], q_fwd=q["q_fwd"]) for q in qs}
    for (qid, name), o in zip(keys, outs):
        r[qid][name] = p_yes(o)
    with open(a.out, "w") as f:
        for d in r.values(): f.write(json.dumps(d) + "\n")
    print("missing P(yes):", sum(v is None for d in r.values() for k, v in d.items() if k.startswith(("fwd2", "txt"))))


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    ex = path.replace(".jsonl", "_extra.jsonl")
    if os.path.exists(ex):
        e = {d["qid"]: d for d in map(json.loads, open(ex))}
        for r in rows: r.update(e.get(r["qid"], {}))
    for r in rows:
        for k, v in r.items():
            if k.startswith(("sep_", "chain_", "txt_", "fwd2")): assert v is not None, (r["qid"], k)
    Y = lambda p: p is not None and p > 0.5
    def block(name, rs):
        n = len(rs)
        if not n: print(f"  {name}: none"); return
        out = [f"  {name} (n={n}, {sum(r['label'] for r in rs)} labeled yes)"]
        out.append(f"    said yes to A: {np.mean([Y(r['sep_a']) for r in rs]):.2f}, to B: "
                   f"{np.mean([Y(r['sep_b']) for r in rs]):.2f} (separate); to B chained: {np.mean([Y(r['chain_b']) for r in rs]):.2f}")
        fmts = [("sep", "sep_fwd", "sep_rev"), ("chain", "chain_fwd", "chain_rev")]
        if "fwd2_vid" in rs[0]:
            fmts += [("same-style", "fwd2_vid", "sep_rev"), ("text only", "txt_fwd", "txt_rev"),
                     ("text, same-style", "txt_fwd2", "txt_rev")]
        for fmt, kf, kr in fmts:
            f_ok = [Y(r[kf]) == bool(r["label"]) for r in rs]
            r_ok = [Y(r[kr]) == (not r["label"]) for r in rs]
            yes = np.mean([Y(r[kf]) for r in rs] + [Y(r[kr]) for r in rs])
            opp = [Y(r[kf]) != Y(r[kr]) for r in rs]
            pair = [a and b for a, b in zip(f_ok, r_ok)]
            # balanced accuracy over q and q_rev together (labels y and 1 - y)
            lab = [r["label"] for r in rs] + [1 - r["label"] for r in rs]
            ans = [Y(r[kf]) for r in rs] + [Y(r[kr]) for r in rs]
            tpr = np.mean([a for a, l in zip(ans, lab) if l]); tnr = np.mean([not a for a, l in zip(ans, lab) if not l])
            out.append(f"    {fmt:16s}: acc q {np.mean(f_ok):.2f}, q_rev {np.mean(r_ok):.2f}, balanced {(tpr + tnr) / 2:.2f}; "
                       f"'yes' share {yes:.2f}; opposite answers {sum(opp)}/{n}; pair right {sum(pair)}/{n} "
                       f"({np.mean(pair):.2f}); of opposite pairs right {sum(pair)}/{sum(opp)}")
        print("\n".join(out))
    NOT_ORDER = {597, 600, 651, 822, 861}                  # "while"/"when"/"outdoors" questions (review)
    rows = [r for r in rows if r["qid"] not in NOT_ORDER]
    print(f"== {rows[0]['model'].split('/')[-1]}: {len(rows)} order questions ({len(NOT_ORDER)} non-order items dropped)")
    block("all", rows)
    block("no state events", [r for r in rows if r["issue"] != "state"])
    block("split flags no issue", [r for r in rows if r["issue"] == "none"])
    block("said yes to A and B (separate)", [r for r in rows if Y(r["sep_a"]) and Y(r["sep_b"])])
    block("said yes to A and B, no issue", [r for r in rows if Y(r["sep_a"]) and Y(r["sep_b"]) and r["issue"] == "none"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--summary")
    ap.add_argument("--extra", action="store_true", help="the same-style and text-only controls")
    a = ap.parse_args()
    summary(a.summary) if a.summary else (extra(a) if a.extra else run(a))
