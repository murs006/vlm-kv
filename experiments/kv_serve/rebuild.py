"""Where does a full recompute of an RVS-Ego question go? Splits one cold request (last 15 min = 28 chunks of 32 s at
0.5 fps, 320x192, ~15.5K tokens; Qwen3-VL-2B) into CPU preprocessing, vision encoder and LLM prefill. Decides whether
keeping encoder outputs (instead of KV) for cold sessions makes a cache miss cheap enough (rebuild = prefill only).

  vllm  in-process vLLM, prefix caching and media cache off, the server's batching budget (MNBT, default 2048 as in the
        L4 runs): (a) the video request, cold, each repeat a different window -> preprocessing + encoder + prefill;
        (b) a text-only prompt of the same length -> LLM prefill alone.
  hf    Hugging Face: decode the same 28 chunks (cv2), run the HF processor (CPU), then the vision encoder alone on the
        GPU (model.visual), timed with CUDA syncs.
Prints medians over REPS repeats (after 2 warmups). Run each mode in its own process.

usage: python rebuild.py vllm|hf        env: MNBT, REPS, DATA_DIR
"""
import json, os, statistics, sys, time
import numpy as np

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DATA = os.environ.get("DATA_DIR", os.path.expanduser("~/vlm-kv-data/data"))
REPS, M = int(os.environ.get("REPS", 6)), 28
Q = "Did the person use a knife? Answer briefly."


def windows(n):
    rvs = json.load(open(f"{DATA}/windows/rvs_sessions.json"))
    origs = sorted(rvs)
    out = []
    for i in range(n):
        o = origs[i % len(origs)]
        k0 = 10 + 7 * (i // len(origs))                      # distinct windows, so no media/encoder reuse
        k0 = min(k0, rvs[o]["chunks"] - M - 1)
        out.append([f"{DATA}/windows/rvs32/{o}_{k}.mp4" for k in range(k0, k0 + M)])
    return out


def med(xs): return f"{statistics.median(xs):7.3f} s (min {min(xs):.3f}, max {max(xs):.3f})"


def run_vllm():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    mnbt = int(os.environ.get("MNBT", 2048))
    llm = LLM(MODEL, gpu_memory_utilization=0.85, enable_prefix_caching=False, max_model_len=32768,
              max_num_batched_tokens=mnbt, limit_mm_per_prompt={"video": 48, "image": 0}, mm_processor_cache_gb=0, allowed_local_media_path=DATA,
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0)
    full, text, ntok = [], [], []
    for i, files in enumerate(windows(REPS + 2)):
        msg = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "file://" + f}} for f in files]
                + [{"type": "text", "text": Q}]}]
        t = time.perf_counter()
        out = llm.chat(msg, sp, use_tqdm=False, mm_processor_kwargs={"fps": 0.5})
        dt = time.perf_counter() - t
        n = len(out[0].prompt_token_ids)
        ids = np.random.default_rng(i).integers(1000, 100000, n).tolist()
        t = time.perf_counter()
        llm.generate(TokensPrompt(prompt_token_ids=ids), sp, use_tqdm=False)
        dt2 = time.perf_counter() - t
        print(f"rep {i}: {n} tokens | video request {dt:.3f} s | same-length text {dt2:.3f} s", flush=True)
        if i >= 2: full.append(dt); text.append(dt2); ntok.append(n)
    print(f"== vLLM, MNBT {mnbt}, {int(np.median(ntok))} prompt tokens (median)")
    print(f"full cold video request:           {med(full)}")
    print(f"same-length text (LLM prefill):    {med(text)}")
    print(f"difference (preprocessing+encoder): {statistics.median(f - x for f, x in zip(full, text)):7.3f} s")


def run_hf():
    import cv2, torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    dec, pre, enc, vtok = [], [], [], []
    for i, files in enumerate(windows(REPS + 2)):
        t = time.perf_counter()
        vids = []
        for f in files:
            c = cv2.VideoCapture(f); fr = []
            while True:
                ok, x = c.read()
                if not ok: break
                fr.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
            vids.append(np.stack(fr))
        t1 = time.perf_counter()
        meta = [{"fps": 0.5, "total_num_frames": len(v), "frames_indices": list(range(len(v)))} for v in vids]
        content = [{"type": "video"} for _ in vids] + [{"type": "text", "text": Q}]
        prompt = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        x = proc(text=[prompt], videos=vids, video_metadata=meta, do_sample_frames=False, return_tensors="pt")
        t2 = time.perf_counter()
        pv, thw = x["pixel_values_videos"].to("cuda", torch.bfloat16), x["video_grid_thw"].to("cuda")
        torch.cuda.synchronize(); t3 = time.perf_counter()
        with torch.no_grad():
            model.model.visual(pv, grid_thw=thw)
        torch.cuda.synchronize(); t4 = time.perf_counter()
        n = int((thw.prod(-1) // 4).sum())
        print(f"rep {i}: decode {t1 - t:.3f} s | HF processor {t2 - t1:.3f} s | encoder {t4 - t3:.3f} s | "
              f"{n} visual tokens, {x['input_ids'].shape[1]} prompt tokens", flush=True)
        if i >= 2: dec.append(t1 - t); pre.append(t2 - t1); enc.append(t4 - t3); vtok.append(n)
    print(f"== HF, {int(np.median(vtok))} visual tokens (median)")
    print(f"video decode (cv2):  {med(dec)}")
    print(f"HF processor (CPU):  {med(pre)}")
    print(f"vision encoder:      {med(enc)}")


if __name__ == "__main__":
    {"vllm": run_vllm, "hf": run_hf}[sys.argv[1]]()
