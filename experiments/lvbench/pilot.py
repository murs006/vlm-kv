"""Go/no-go pilot: does LVBench as a streaming task need long memory at our serving resolution?

Each question (prep.py questions) is asked at T = evidence end + d (d in [1, 14] min). The model sees the video as
our serving harness sends it: consecutive 32 s chunks at 0.5 fps, 320x192, each a separate video item with its own
timestamps (0-30 s), chunk j = [32j, 32j + 32) s, only chunks complete at the ask time. Conditions:
  text     the question alone (how much the options give away)
  recent1  the last 2 chunks (~1 min) at T: the evidence is outside the window for almost every question
  long15   the last 28 chunks (~15 min) at T: what a session keeps in memory
  ceil1    the last 2 chunks right after the evidence ends: can the model answer at this resolution when the
           evidence is fresh (a ceiling for perception, no memory needed)
Score: the first answer token's probabilities over A-D; prediction = the most likely letter.
Long memory matters if long15 beats both recent1 and text by more than the bootstrap CI (over videos).

usage: CUDA_VISIBLE_DEVICES=0 python pilot.py --model Qwen/Qwen3-VL-2B-Instruct --out results/pilot_2b.jsonl
       [--conds text,recent1,long15,ceil1] [--limit N]      (resumable)
"""
import argparse, json, math, os
import numpy as np

LVB = os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "data", "lvbench")
CONDS = ["text", "recent1", "long15", "ceil1"]
CH, PER = 32, 16                                   # chunk length (s), stored frames per chunk (0.5 fps)
ITEM = "<|vision_start|><|video_pad|><|vision_end|>"
TAIL = "\nAnswer with the option's letter from the given choices directly."
META = {"fps": 0.5, "duration": float(CH), "total_num_frames": PER, "frames_indices": list(range(PER)),
        "video_backend": "opencv", "do_sample_frames": False}


def window(cond, q, nchunks):
    """Chunk range [lo, hi) the model sees, or None for text only."""
    if cond == "text":
        return None
    if cond == "ceil1":
        hi = min(nchunks, math.ceil(q["ev"][1] / CH))
        return max(0, hi - 2), hi
    hi = min(nchunks, int(q["T"] // CH))
    return max(0, hi - (2 if cond == "recent1" else 28)), hi


def letter_probs(out):
    p = dict.fromkeys("ABCD", 0.0)
    for v in out.outputs[0].logprobs[0].values():
        k = (v.decoded_token or "").strip().strip("()")         # "A", " A", "(A"
        if k in p:
            p[k] += math.exp(v.logprob)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qs = json.load(open(f"{LVB}/questions.json"))[: a.limit or None]
    done = set()
    if os.path.exists(a.out):
        done = {(r["uid"], r["cond"]) for r in map(json.loads, open(a.out))}
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=0.85, max_model_len=20480, max_num_batched_tokens=32768,
              max_num_seqs=64, enable_prefix_caching=True, block_size=16,
              limit_mm_per_prompt={"image": 0, "video": {"count": 28, "num_frames": PER, "width": 320, "height": 192}},
              mm_processor_kwargs={"size": {"longest_edge": 64 << 20, "shortest_edge": 4096}},
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    store = {}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for cond in a.conds.split(","):
            todo = sorted((q for q in qs if (q["uid"], cond) not in done), key=lambda q: (q["key"], q["T"]))
            batch, meta = [], []
            for q in todo:
                if q["key"] not in store:
                    store[q["key"]] = np.load(f"{LVB}/frames/{q['key']}.npy", mmap_mode="r")
                arr = store[q["key"]]
                w = window(cond, q, len(arr) // PER)
                vids = [] if w is None else [(np.ascontiguousarray(arr[j * PER:(j + 1) * PER]), META)
                                             for j in range(*w)]
                prompt = "<|im_start|>user\n" + ITEM * len(vids) + q["question"] + TAIL + \
                         "<|im_end|>\n<|im_start|>assistant\n"
                batch.append({"prompt": prompt, **({"multi_modal_data": {"video": vids}} if vids else {})})
                meta.append((q, w))
            for i in range(0, len(batch), 64):
                outs = llm.generate(batch[i:i + 64], sp, use_tqdm=False)
                for (q, w), o in zip(meta[i:i + 64], outs):
                    p = letter_probs(o)
                    s = sum(p.values())
                    in_win = w is not None and q["ev"][0] >= w[0] * CH and q["ev"][1] <= w[1] * CH
                    f.write(json.dumps(dict(uid=q["uid"], key=q["key"], qtype=q["qtype"], cond=cond, model=a.model,
                                            answer=q["answer"], pred=max(p, key=p.get) if s > 0 else None,
                                            p={k: v / s for k, v in p.items()} if s > 0 else None, mass=s,
                                            chunks=None if w is None else list(w), in_window=in_win, d=q["d"],
                                            prompt_tok=len(o.prompt_token_ids))) + "\n")
                f.flush()
            print(cond, "done", len(todo), flush=True)


if __name__ == "__main__":
    main()
