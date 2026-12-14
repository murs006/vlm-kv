"""Does a small VLM answer questions about the last minutes of an egocentric stream better with long visual history?

RVS-Ego yes/no questions (742; "did X happen", "did I do X before Y"), each asked at the end of its session prefix
(time T) about the last 5-15 min. At question time the model gets one of these frame sets (1 fps source, 320x192,
60 tokens per frame pair, true timestamps):
  recent16     the last 16 s                         (what our alerts use)
  recent64     the last 64 s
  uniform64    64 frames spread over the whole session [0, T)
  retrieve64   the 64 frames most similar to the question (CLIP ViT-B/16), in time order: a stand-in for keeping
               all KV and loading only the part a question needs
  long0.5      the last 15 min at 0.5 fps (450 frames, ~14K tokens)
  long1        the last 15 min at 1 fps (900 frames, ~28K tokens)
Score: P(yes) from the first answer token. Output: one JSON line per (question, policy).

usage: CUDA_VISIBLE_DEVICES=0 python accuracy.py --model Qwen/Qwen3-VL-2B-Instruct --out results/2b.jsonl
       [--policies recent16,uniform64,...] [--limit N]      (resumable)
"""
import argparse, json, math, os
import numpy as np

RVS = os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "data", "rvs")
POLICIES = ["recent16", "recent64", "uniform64", "retrieve64", "long0.5", "long1"]
PROMPT = "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>{q} Answer yes or no.<|im_end|>\n<|im_start|>assistant\n"


def questions():
    qa = json.load(open(f"{RVS}/test_qa_ego4d.json"))
    ses = json.load(open(f"{RVS}/sessions.json"))
    out = []
    for i, q in enumerate(qa):
        if "Y/N" not in q["answer_type"]:
            continue
        a = q["answer"].strip().lower()
        if not (a.startswith("yes") or a.startswith("no")):
            continue
        s = ses[q["video_id"]]
        out.append(dict(qid=i, seg=q["video_id"], orig=s["orig"], T=int(s["end"]), q=q["question"],
                        label=int(a.startswith("yes")), type=q["answer_type"], ev=(q["start_time"], q["end_time"])))
    return out


class Retriever:
    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPTokenizer
        name = "openai/clip-vit-base-patch16"
        self.m = CLIPModel.from_pretrained(name).eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.torch = torch
        self.emb = {}

    def top(self, orig, T, text, k):
        if orig not in self.emb:
            self.emb[orig] = np.load(f"{RVS}/clip/{orig}.npy").astype(np.float32)
        with self.torch.no_grad():
            t = self.m.get_text_features(**self.tok([text], return_tensors="pt", truncation=True))
            t = getattr(t, "pooler_output", t)
        t = self.torch.nn.functional.normalize(t, dim=-1)[0].numpy()
        sim = self.emb[orig][:T] @ t
        return np.sort(np.argsort(-sim)[:k])


def frames_for(policy, q, ret):
    T = min(q["T"], len(np.load(f"{RVS}/frames/{q['orig']}.npy", mmap_mode="r")))
    if policy == "recent16": idx = np.arange(max(0, T - 16), T)
    elif policy == "recent64": idx = np.arange(max(0, T - 64), T)
    elif policy == "uniform64": idx = np.unique(np.linspace(0, T - 1, 64).round().astype(int))
    elif policy == "retrieve64": idx = ret.top(q["orig"], T, q["q"], 64)
    elif policy == "long0.5": idx = np.arange(max(0, T - 900), T, 2)
    elif policy == "long1": idx = np.arange(max(0, T - 900), T)
    if len(idx) % 2: idx = idx[1:]
    return idx


def p_yes(out):
    lp = out.outputs[0].logprobs[0]
    p = {"yes": 0.0, "no": 0.0}
    for v in lp.values():
        k = (v.decoded_token or "").strip().lower()
        if k in p: p[k] += math.exp(v.logprob)
    return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qs = questions()[: a.limit or None]
    done = set()
    if os.path.exists(a.out):
        done = {(r["qid"], r["policy"]) for r in map(json.loads, open(a.out))}
    from vllm import LLM, SamplingParams
    llm = LLM(a.model, gpu_memory_utilization=0.85, max_model_len=40960, max_num_batched_tokens=32768,
              max_num_seqs=64, enable_prefix_caching=True,
              # 900 frames x 320x192 = 55M pixels; the default cap (25M per video) would shrink long videos' frames
              limit_mm_per_prompt={"image": 0, "video": {"count": 1, "num_frames": 900, "width": 320, "height": 192}},
              mm_processor_kwargs={"size": {"longest_edge": 64 << 20, "shortest_edge": 4096}},
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    ret = Retriever() if "retrieve64" in a.policies else None
    store = {o: np.load(f"{RVS}/frames/{o}.npy", mmap_mode="r") for o in {q["orig"] for q in qs}}
    with open(a.out, "a") as f:
        for pol in a.policies.split(","):
            todo = [q for q in qs if (q["qid"], pol) not in done]
            # one request batch per session prefix: questions on the same frames share the cached prefix
            groups = {}
            for q in todo:
                key = (q["seg"], q["qid"]) if pol == "retrieve64" else (q["seg"],)
                groups.setdefault(key, []).append(q)
            batch, meta, cache = [], [], {}
            for key, g in groups.items():
                idx = frames_for(pol, g[0], ret)
                ck = (g[0]["orig"], tuple(idx))
                if ck not in cache:
                    cache[ck] = (np.ascontiguousarray(store[g[0]["orig"]][idx]),
                                 {"fps": 1.0, "duration": float(g[0]["T"]), "total_num_frames": int(g[0]["T"]),
                                  "frames_indices": [int(i) for i in idx], "video_backend": "opencv",
                                  "do_sample_frames": False})
                for q in g:
                    batch.append({"prompt": PROMPT.format(q=q["q"]), "multi_modal_data": {"video": cache[ck]}})
                    meta.append((q, len(idx)))
            for i in range(0, len(batch), 128):
                outs = llm.generate(batch[i:i + 128], sp, use_tqdm=False)
                for (q, nf), o in zip(meta[i:i + 128], outs):
                    f.write(json.dumps(dict(qid=q["qid"], seg=q["seg"], orig=q["orig"], type=q["type"], policy=pol,
                                            model=a.model, label=q["label"], p_yes=p_yes(o), frames=nf,
                                            prompt_tok=len(o.prompt_token_ids))) + "\n")
                f.flush()
            print(pol, "done", len(todo), flush=True)


if __name__ == "__main__":
    main()
