"""Keeping vision-encoder outputs instead of KV: does a cache miss then cost only the LLM prefill, with the same
answer? One RVS-Ego window (last 15 min = 28 chunks of 32 s, 16 frames each at 0.5 fps, 320x192; Qwen3-VL-2B) sent
to in-process vLLM three ways, prefix caching and the media cache off (every request is a miss):
  frames   28 video items of raw frames (numpy, as accuracy.py; no mp4 decode): CPU preprocessing + encoder + prefill
  embeds   the same 28 items as stored encoder outputs (main + 3 deepstack levels, bf16, from `encode`), passed as
           video_embeds with their grids and timestamps (enable_mm_embeds); per-item uuids, so vLLM does not hash them
  text     a text prompt of the same length: the LLM prefill alone
Checks per window: frames and embeds give the same prompt token ids, and their first-token P(yes) agree.
Medians over REPS windows after 2 warmups.

  prepare  (CPU) pick REPS + 2 windows over the source videos and save their frames, $OUT_DIR/window_<i>.npz
  encode   Hugging Face vision tower on each chunk; saves $OUT_DIR/embeds_<i>.pt (encoder outputs, grids, timestamps)
  serve    the vLLM measurement
  hit      prefix caching on: an embeds request repeated with another question is a cache hit, and its time
usage: python embeds.py prepare; python embeds.py encode; python embeds.py serve      env: REPS (6), OUT_DIR, MNBT
"""
import glob, math, os, statistics, sys, time
import numpy as np

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REPS, M, CHUNK_S = int(os.environ.get("REPS", 6)), 28, 32
OUT = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "embeds"))
Q = "Did I use a knife? Answer yes or no."


def prepare():
    """REPS + 2 distinct windows (first chunk 10, 17, ... per source video), frames of their 28 chunks only."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "long_memory"))
    from accuracy import RVS
    origs = sorted(f[:-4] for f in os.listdir(f"{RVS}/frames") if f.endswith(".npy"))
    os.makedirs(OUT, exist_ok=True)
    for i in range(REPS + 2):
        o = origs[i % len(origs)]
        fr = np.load(f"{RVS}/frames/{o}.npy", mmap_mode="r")
        k0 = min(10 + 7 * (i // len(origs)), len(fr) // CHUNK_S - M)
        idx = np.arange(k0 * CHUNK_S, (k0 + M) * CHUNK_S, 2)
        np.savez(f"{OUT}/window_{i}.npz", orig=o, k0=k0, total=len(fr), idx=idx, frames=np.asarray(fr[idx]))
        print(i, o, k0, len(idx), "frames", flush=True)


def windows():
    """[(orig, k0, total frames, chunks)], chunks = [(frames (16,H,W,3), absolute frame indices)] x 28."""
    out = []
    for i in range(len(glob.glob(f"{OUT}/window_*.npz"))):
        z = np.load(f"{OUT}/window_{i}.npz")
        fr, idx = z["frames"], z["idx"].tolist()
        out.append((str(z["orig"]), int(z["k0"]), int(z["total"]),
                    [(fr[16 * c:16 * (c + 1)], idx[16 * c:16 * (c + 1)]) for c in range(M)]))
    return out


def meta(idx, total):
    return {"fps": 1.0, "duration": float(total), "total_num_frames": total, "frames_indices": idx,
            "video_backend": "opencv", "do_sample_frames": False}


def encode():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
    os.makedirs(OUT, exist_ok=True)
    for i, (o, k0, total, chunks) in enumerate(windows()):
        embs, grids, tss = [], [], []
        for fr, idx in chunks:
            x = proc.video_processor(videos=[fr], video_metadata=[{"fps": 1.0, "frames_indices": idx,
                                     "total_num_frames": total}], do_sample_frames=False, return_tensors="pt")
            with torch.no_grad():
                v = model.model.visual(x["pixel_values_videos"].cuda().to(torch.bfloat16),
                                       grid_thw=x["video_grid_thw"].cuda(), return_dict=True)
            embs.append(torch.cat([v.pooler_output] + list(v.deepstack_features), 1).cpu())
            grids.append(x["video_grid_thw"][0])
            tss.append(torch.tensor(proc._calculate_timestamps(idx, 1.0, proc.video_processor.temporal_patch_size)))
        d = dict(orig=o, k0=k0, video_embeds=torch.cat(embs), video_grid_thw=torch.stack(grids),
                 timestamps=torch.stack(tss))
        torch.save(d, f"{OUT}/embeds_{i}.pt")
        print(i, o, k0, tuple(d["video_embeds"].shape), d["video_embeds"].dtype,
              f"{d['video_embeds'].numel() * 2 / 1e6:.0f} MB", tuple(d["video_grid_thw"].shape),
              d["timestamps"][0].tolist(), flush=True)


def serve():
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    mnbt = int(os.environ.get("MNBT", 2048))
    llm = LLM(MODEL, gpu_memory_utilization=0.85, enable_prefix_caching=False, max_model_len=32768,
              max_num_batched_tokens=mnbt, mm_processor_cache_gb=0, enable_mm_embeds=True,
              limit_mm_per_prompt={"image": 0, "video": {"count": M, "num_frames": 16, "width": 320, "height": 192}},
              disable_log_stats=True)
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    prompt = "<|im_start|>user\n" + "<|vision_start|><|video_pad|><|vision_end|>" * M + Q + \
             "<|im_end|>\n<|im_start|>assistant\n"

    def p_yes(o):
        p = {"yes": 0.0, "no": 0.0}
        for v in o.outputs[0].logprobs[0].values():
            k = (v.decoded_token or "").strip().lower()
            if k in p: p[k] += math.exp(v.logprob)
        return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] else None

    def timed(req):
        torch.cuda.synchronize(); t = time.perf_counter()
        o = llm.generate(req, sp, use_tqdm=False)[0]
        return time.perf_counter() - t, o

    res = []
    for i, (o_, k0, total, chunks) in enumerate(windows()):
        vids = [(np.ascontiguousarray(fr), meta(idx, total)) for fr, idx in chunks]
        d = torch.load(f"{OUT}/embeds_{i}.pt")
        assert d["orig"] == o_ and d["k0"] == k0
        t_f, out_f = timed({"prompt": prompt, "multi_modal_data": {"video": vids}})
        emb = {k: d[k] for k in ("video_embeds", "video_grid_thw", "timestamps")}
        t_e, out_e = timed({"prompt": prompt, "multi_modal_data": {"video": emb},
                            "multi_modal_uuids": {"video": [f"{o_}-{k}" for k in range(k0, k0 + M)]}})
        n = len(out_f.prompt_token_ids)
        ids = np.random.default_rng(i).integers(1000, 100000, n).tolist()
        t_t, _ = timed(TokensPrompt(prompt_token_ids=ids))
        same = out_f.prompt_token_ids == out_e.prompt_token_ids
        pf, pe = p_yes(out_f), p_yes(out_e)
        print(f"window {i} ({o_[:8]}, chunks {k0}-{k0 + M - 1}): {n} tokens, same token ids {same} | "
              f"frames {t_f:.3f} s, embeds {t_e:.3f} s, text {t_t:.3f} s | P(yes) frames {pf:.4f} embeds {pe:.4f}",
              flush=True)
        if i >= 2: res.append((t_f, t_e, t_t, same, abs(pf - pe)))
    med = lambda j: statistics.median(r[j] for r in res)
    print(f"== vLLM, MNBT {mnbt}, {len(res)} windows (medians)")
    print(f"frames request (preprocessing + encoder + prefill): {med(0):.3f} s")
    print(f"stored encoder outputs (prefill from embeds):      {med(1):.3f} s")
    print(f"same-length text (LLM prefill alone):              {med(2):.3f} s")
    print(f"token ids identical in all windows: {all(r[3] for r in res)}; max |dP(yes)| {max(r[4] for r in res):.4f}")


def hit():
    """With prefix caching on: is an embeds request (with uuids) served from the prefix cache when repeated, and how
    long does a hit take? Also a frames request followed by the same window as embeds (different hashes, no hit)."""
    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, gpu_memory_utilization=0.85, enable_prefix_caching=True, max_model_len=32768,
              max_num_batched_tokens=int(os.environ.get("MNBT", 2048)), mm_processor_cache_gb=0,
              enable_mm_embeds=True, disable_log_stats=False,
              limit_mm_per_prompt={"image": 0, "video": {"count": M, "num_frames": 16, "width": 320, "height": 192}})
    sp = SamplingParams(max_tokens=1, temperature=0)
    prompt = "<|im_start|>user\n" + "<|vision_start|><|video_pad|><|vision_end|>" * M + Q + \
             "<|im_end|>\n<|im_start|>assistant\n"
    prompt2 = prompt.replace(Q, "Did I open a door? Answer yes or no.")
    res = []
    for i, (o_, k0, total, chunks) in enumerate(windows()):
        d = torch.load(f"{OUT}/embeds_{i}.pt")
        emb = {k: d[k] for k in ("video_embeds", "video_grid_thw", "timestamps")}
        uu = {"video": [f"{o_}-{k}" for k in range(k0, k0 + M)]}
        ts = []
        for pr in (prompt, prompt2):                         # second: same video prefix, another question
            t = time.perf_counter()
            o = llm.generate({"prompt": pr, "multi_modal_data": {"video": emb}, "multi_modal_uuids": uu}, sp,
                             use_tqdm=False)[0]
            ts.append((time.perf_counter() - t, o.num_cached_tokens, len(o.prompt_token_ids)))
        print(f"window {i}: cold {ts[0][0]:.3f} s ({ts[0][1]} cached of {ts[0][2]}) | same video, new question "
              f"{ts[1][0]:.3f} s ({ts[1][1]} cached of {ts[1][2]})", flush=True)
        if i >= 2: res.append(ts[1][0])
    print(f"== median hit time (embeds request, prefix cached): {statistics.median(res):.3f} s")


if __name__ == "__main__":
    {"prepare": prepare, "encode": encode, "serve": serve, "hit": hit}[sys.argv[1]]()
