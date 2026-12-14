"""Do the yes/no answers follow from what the model says it saw? A stratified sample of RVS-Ego yes/no questions,
asked with the last 15 min at 0.5 fps (as long0.5 in accuracy.py), but the model first describes and reasons, then
ends with "Answer: yes" or "Answer: no". Compared with the first-token P(yes) of accuracy.py on the same questions.

usage: CUDA_VISIBLE_DEVICES=0 python reasoning.py --model Qwen/Qwen3-VL-2B-Instruct --out results/reason_2B.jsonl [--n 60]
"""
import argparse, json, os, random, re
import numpy as np
from accuracy import RVS, questions, frames_for

PROMPT = ("<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>{q}\n"
          "First describe what you see in the video that is relevant to the question, then reason step by step. "
          "End with a final line that is exactly \"Answer: yes\" or \"Answer: no\".<|im_end|>\n<|im_start|>assistant\n")


def sample(n):
    """n order + n whether-happened questions, spread over the 10 videos, fixed seed."""
    qs = questions(); rnd = random.Random(0); out = []
    for t in ("Order", "Whether"):
        pool = [q for q in qs if q["type"].startswith(t)]
        rnd.shuffle(pool)
        by = {}
        for q in pool: by.setdefault(q["orig"], []).append(q)
        while len([q for q in out if q["type"].startswith(t)]) < n and any(by.values()):
            for v in sorted(by):
                if by[v] and len([q for q in out if q["type"].startswith(t)]) < n: out.append(by[v].pop())
    return out


def parse(text):
    m = re.findall(r"answer\s*:\s*\**\s*(yes|no)", text, re.I)
    return None if not m else int(m[-1].lower() == "yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    qs = sample(a.n)
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=0.85, max_model_len=20480, max_num_batched_tokens=32768, max_num_seqs=64,
              enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": {"count": 1, "num_frames": 450, "width": 320, "height": 192}},
              mm_processor_kwargs={"size": {"longest_edge": 64 << 20, "shortest_edge": 4096}}, disable_log_stats=True)
    sp = SamplingParams(max_tokens=400, temperature=0)
    store = {o: np.load(f"{RVS}/frames/{o}.npy", mmap_mode="r") for o in {q["orig"] for q in qs}}
    batch = []
    for q in qs:
        idx = frames_for("long0.5", q, None)
        video = (np.ascontiguousarray(store[q["orig"]][idx]),
                 {"fps": 1.0, "duration": float(q["T"]), "total_num_frames": int(q["T"]),
                  "frames_indices": [int(i) for i in idx], "video_backend": "opencv", "do_sample_frames": False})
        batch.append({"prompt": PROMPT.format(q=q["q"]), "multi_modal_data": {"video": video}})
    outs = llm.generate(batch, sp)
    with open(a.out, "w") as f:
        for q, o in zip(qs, outs):
            text = o.outputs[0].text
            f.write(json.dumps(dict(qid=q["qid"], orig=q["orig"], type=q["type"], q=q["q"], label=q["label"],
                                    ev=q["ev"], model=a.model, text=text, answer=parse(text))) + "\n")


if __name__ == "__main__":
    main()
