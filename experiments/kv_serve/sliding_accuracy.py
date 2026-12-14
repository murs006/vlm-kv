"""Does reusing each 32 s chunk's KV after the window slides ("sliding chunk KV") change the answers?

Serving setup (whatif.py "sliding"): a session's KV is kept per 32 s chunk (16 frames at 0.5 fps, 8 frame pairs) and
reused while the chunk stays in the 15-min window (28 chunks). When the window slides, the oldest chunk is dropped
and the others are moved to earlier positions. Two things then differ from computing the window afresh:
  - positions: a chunk's keys were rotated for its old position. Qwen3-VL gives all three MRoPE components of every
    token the same offset (vllm qwen3_vl.py get_mrope_input_positions; time is in the "<t seconds>" text), so moving
    a chunk by d positions is a plain RoPE rotation of its keys by d. This is exact (done in fp32).
  - content: a chunk's KV was computed while older chunks, now outside the window, were in context. This is the
    approximation being tested.
Three arms per question, on the same frames, tokens and vision-encoder outputs:
  base    the prompt (prefix, last 28 chunks, question) computed in one pass
  shift   the same with every position moved by +4096: equal to base in exact arithmetic, so its differences from
          base are the bf16 noise floor (HF rounds the RoPE cos/sin to bf16, and keys at two positions differ by
          2-11% per layer in bf16 vs 1e-6 in fp32; checked 2026-11-23)
  slide   the stream is processed chunk by chunk as it arrives: chunk k is computed with the prefix and the previous
          27 chunks (their stored KV, rotated) in context; the question is then answered from the prefix + the last
          28 stored chunks
The question is asked at the last chunk boundary before its time T (both arms see the same frames). Questions whose
window has not slid yet (K <= 28 chunks) are controls: both arms are mathematically equal there.
Score: first-token P(yes), as accuracy.py. Questions: the 327 "did X happen" yes/no questions of RVS-Ego.

usage: CUDA_VISIBLE_DEVICES=0 python sliding_accuracy.py --check                   (unit checks, one video)
       CUDA_VISIBLE_DEVICES=0 python sliding_accuracy.py --model Qwen/Qwen3-VL-8B-Instruct --out results/sliding_8B.jsonl
       python sliding_accuracy.py --summary results/sliding_8B.jsonl
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "long_memory"))
from accuracy import RVS, questions   # noqa: E402

CHUNK_S, FPS_STEP, W = 32, 2, 28          # 32 s chunks of frames 0, 2, 4, ... (0.5 fps); window of 28 chunks
SHIFT = 4096                              # position offset of the noise-floor arm
PREFIX = "<|im_start|>user\n<|vision_start|>"
SUFFIX = "<|vision_end|>{q} Answer yes or no.<|im_end|>\n<|im_start|>assistant\n"
SIZE = {"longest_edge": 64 << 20, "shortest_edge": 4096}   # as accuracy.py: never resize 320x192 frames


class Runner:
    def __init__(self, name):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from transformers.cache_utils import DynamicCache
        self.torch, self.DynamicCache = torch, DynamicCache
        self.proc = AutoProcessor.from_pretrained(name)
        self.tok = self.proc.tokenizer
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
        self.lm = self.model.model.language_model
        self.cfg = self.model.config
        rot = self.lm.rotary_emb
        assert rot.attention_scaling == 1.0 and rot.rope_type == "default", (rot.rope_type, rot.attention_scaling)
        self.inv_freq = rot.inv_freq.float().cuda()
        self.vid_id = self.cfg.video_token_id
        self.merge = self.model.model.visual.spatial_merge_size
        self.prefix_ids = self.tok(PREFIX, add_special_tokens=False, return_tensors="pt").input_ids[0]
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        dec = [self.tok.convert_tokens_to_string([t]).strip().lower() if t is not None else "" for t in vocab]
        self.yes = torch.tensor([i for i, d in enumerate(dec) if d == "yes"]).cuda()
        self.no = torch.tensor([i for i, d in enumerate(dec) if d == "no"]).cuda()

    # ---- inputs -------------------------------------------------------------------------------------------------
    def chunk(self, frames, k):
        """Token ids, pixel values and grid of chunk k (absolute timestamps), from the HF processor."""
        idx = list(range(k * CHUNK_S, (k + 1) * CHUNK_S, FPS_STEP))
        out = self.proc(text=["<|video_pad|>"], videos=[np.ascontiguousarray(frames[idx])],
                        video_metadata=[{"fps": 1.0, "frames_indices": idx, "total_num_frames": len(frames)}],
                        do_sample_frames=False, size=SIZE, return_tensors="pt")
        return out.input_ids[0], out.pixel_values_videos, out.video_grid_thw

    def visual(self, pv, thw):
        torch = self.torch
        with torch.no_grad():
            o = self.model.model.get_video_features(pv.cuda(), thw.cuda(), return_dict=True)
        return torch.cat(o.pooler_output, 0), [d for d in o.deepstack_features]

    def rel_pos(self, ids, thw):
        """MRoPE positions (3, L) of a token run starting at 0, as vLLM/HF compute them: text tokens advance by 1,
        each frame pair's grid gets (s, s + h, s + w) and the next start is its max + 1."""
        gh, gw = int(thw[0, 1]) // self.merge, int(thw[0, 2]) // self.merge
        grid = np.stack([np.zeros(gh * gw, int), np.repeat(np.arange(gh), gw), np.tile(np.arange(gw), gh)])
        out, s, i, ids = [], 0, 0, ids.tolist()
        while i < len(ids):
            if ids[i] == self.vid_id:
                assert ids[i:i + gh * gw] == [self.vid_id] * gh * gw
                out.append(grid + s); s = int(out[-1].max()) + 1; i += gh * gw
            else:
                out.append(np.full((3, 1), s)); s += 1; i += 1
        return np.concatenate(out, 1), s                     # positions, span (next free position)

    # ---- model --------------------------------------------------------------------------------------------------
    def forward(self, ids, pos, cache, vis=None):
        """One LM pass over ids at positions pos (3, L) on top of cache; vis = (embeds, deepstack) for its video
        tokens. Returns the last token's logits; the cache gets the new KV."""
        torch = self.torch
        ids = ids.cuda()
        with torch.no_grad():
            emb = self.lm.embed_tokens(ids)[None]
            mask = (ids == self.vid_id)[None]
            ds = None
            if vis is not None:
                emb[mask] = vis[0].to(emb.dtype)
                ds = vis[1]
            h = self.lm(inputs_embeds=emb, position_ids=torch.as_tensor(pos).cuda()[:, None, :], past_key_values=cache,
                        use_cache=True, visual_pos_masks=mask if vis is not None else None,
                        deepstack_visual_embeds=ds).last_hidden_state
            return self.model.lm_head(h[0, -1]).float()

    def p_yes(self, logits):
        p = logits.softmax(-1)
        y, n = p[self.yes].sum().item(), p[self.no].sum().item()
        return y / (y + n) if y + n > 0 else None

    def rotate(self, k, d):
        """Keys (1, H, L, D) rotated by d positions in every MRoPE component (= plain RoPE by d), in fp32."""
        if d == 0: return k
        torch = self.torch
        ang = d * self.inv_freq
        cos, sin = torch.cat([ang.cos(), ang.cos()]), torch.cat([ang.sin(), ang.sin()])
        kf = k.float()
        half = kf.shape[-1] // 2
        rot = torch.cat([-kf[..., half:], kf[..., :half]], -1)
        return (kf * cos + rot * sin).to(k.dtype)

    def cache_from(self, parts):
        """parts: list of per-layer (K, V) lists, already at their target positions, concatenated in order."""
        c = self.DynamicCache(config=self.cfg.text_config)
        for l in range(self.cfg.text_config.num_hidden_layers):
            c.update(self.torch.cat([p[l][0] for p in parts], 2), self.torch.cat([p[l][1] for p in parts], 2), l)
        return c

    def kv_tail(self, cache, start):
        return [(cache.layers[l].keys[:, :, start:].clone(), cache.layers[l].values[:, :, start:].clone())
                for l in range(self.cfg.text_config.num_hidden_layers)]


def run_video(R, orig, qs, out):
    """Stream one source video chunk by chunk; answer its questions at their chunk boundaries in both arms."""
    torch = R.torch
    frames = np.load(f"{RVS}/frames/{orig}.npy", mmap_mode="r")
    byK = defaultdict(list)
    for q in qs:
        byK[min(q["T"], len(frames)) // CHUNK_S].append(q)
    Kmax = max(byK)
    p_ids = R.prefix_ids
    p_pos, p_span = R.rel_pos(p_ids, torch.tensor([[2, 2 * R.merge, 2 * R.merge]]))
    pc = R.DynamicCache(config=R.cfg.text_config)
    R.forward(p_ids, p_pos, pc)
    kv_p = R.kv_tail(pc, 0)
    pc = R.DynamicCache(config=R.cfg.text_config)
    R.forward(p_ids, p_pos + SHIFT, pc)
    kv_p_shift = R.kv_tail(pc, 0)
    del pc
    store = {}                                               # k -> dict(ids, vis, pos, span, kv, at)
    for k in range(Kmax):
        ids, pv, thw = R.chunk(frames, k)
        vis = R.visual(pv, thw)
        rel, span = R.rel_pos(ids, thw)
        live = [j for j in range(max(0, k - (W - 1)), k)]    # context: the previous 27 chunks
        for j in list(store):
            if j <= k - W: del store[j]                     # no longer in any window from here on
        off, parts = p_span, [kv_p]
        for j in live:
            s = store[j]
            parts.append([(R.rotate(K, off - s["at"]), V) for K, V in s["kv"]]); off += s["span"]
        cache = R.cache_from(parts)
        n0 = cache.get_seq_length()
        R.forward(ids, rel + off, cache, vis)
        store[k] = dict(ids=ids, vis=vis, rel=rel, span=span, kv=R.kv_tail(cache, n0), at=off)
        del cache
        K = k + 1
        if K not in byK: continue
        win = list(range(max(0, K - W), K))
        # slide: prefix + stored chunks of the window, rotated to contiguous positions
        off, parts = p_span, [kv_p]
        for j in win:
            s = store[j]
            parts.append([(R.rotate(Kt, off - s["at"]), V) for Kt, V in s["kv"]]); off += s["span"]
        c_slide = R.cache_from(parts); n_slide = c_slide.get_seq_length()
        # base: prefix + the window's chunks computed in one pass
        ids_w = torch.cat([store[j]["ids"] for j in win])
        vis_w = (torch.cat([store[j]["vis"][0] for j in win]), [torch.cat([store[j]["vis"][1][i] for j in win])
                                                                 for i in range(len(store[win[0]]["vis"][1]))])
        pos_w = np.concatenate([store[j]["rel"] + p_span + sum(store[i]["span"] for i in win[:n]) for n, j in enumerate(win)], 1)
        c_base = R.DynamicCache(config=R.cfg.text_config)
        for l, (Kt, V) in enumerate(kv_p): c_base.update(Kt.clone(), V.clone(), l)
        R.forward(ids_w, pos_w, c_base, vis_w)
        n_base = c_base.get_seq_length()
        assert n_base == n_slide, (n_base, n_slide)
        assert off == p_span + sum(store[j]["span"] for j in win)
        c_shift = R.DynamicCache(config=R.cfg.text_config)
        for l, (Kt, V) in enumerate(kv_p_shift): c_shift.update(Kt.clone(), V.clone(), l)
        R.forward(ids_w, pos_w + SHIFT, c_shift, vis_w)
        for q in byK[K]:
            s_ids = R.tok(SUFFIX.format(q=q["q"]), add_special_tokens=False, return_tensors="pt").input_ids[0]
            s_pos = np.broadcast_to(np.arange(len(s_ids)), (3, len(s_ids))) + off
            pb = R.p_yes(R.forward(s_ids, s_pos, c_base)); c_base.crop(n_base)
            ps = R.p_yes(R.forward(s_ids, s_pos, c_slide)); c_slide.crop(n_slide)
            ph = R.p_yes(R.forward(s_ids, s_pos + SHIFT, c_shift)); c_shift.crop(n_base)
            out.write(json.dumps(dict(qid=q["qid"], orig=orig, seg=q["seg"], T=q["T"], K=K, slid=K > W,
                                      label=q["label"], p_base=pb, p_slide=ps, p_shift=ph,
                                      prompt_tok=n_base + len(s_ids))) + "\n")
        out.flush()
        del c_slide, c_base, c_shift
        torch.cuda.empty_cache()


def check(R):
    """Unit checks on one video: tokens and pixels match the HF processor on the whole window; positions match HF
    get_rope_index; rotation equals computing at the shifted position; chunk-by-chunk with no slide equals one pass."""
    torch = R.torch
    orig = questions()[0]["orig"]
    frames = np.load(f"{RVS}/frames/{orig}.npy", mmap_mode="r")
    n = 6
    chunks = [R.chunk(frames, k) for k in range(n)]
    idx = list(range(0, n * CHUNK_S, FPS_STEP))
    full = R.proc(text=[PREFIX + "<|video_pad|>" + SUFFIX.format(q="Is there a cup?")],
                  videos=[np.ascontiguousarray(frames[idx])],
                  video_metadata=[{"fps": 1.0, "frames_indices": idx, "total_num_frames": len(frames)}],
                  do_sample_frames=False, size=SIZE, return_tensors="pt")
    s_ids = R.tok(SUFFIX.format(q="Is there a cup?"), add_special_tokens=False, return_tensors="pt").input_ids[0]
    mine = torch.cat([R.prefix_ids] + [c[0] for c in chunks] + [s_ids])
    print("1. token ids equal the processor's on the whole window:", torch.equal(mine, full.input_ids[0]),
          len(mine), "tokens")
    print("   pixel values equal:", torch.equal(torch.cat([c[1] for c in chunks]), full.pixel_values_videos),
          "grid", full.video_grid_thw.tolist())
    pos_hf, _ = R.model.model.get_rope_index(full.input_ids, mm_token_type_ids=full.mm_token_type_ids,
                                             video_grid_thw=full.video_grid_thw)
    p_pos, p_span = R.rel_pos(R.prefix_ids, chunks[0][2])
    parts, off = [p_pos], p_span
    for ids, _, thw in chunks:
        rel, span = R.rel_pos(ids, thw); parts.append(rel + off); off += span
    parts.append(np.broadcast_to(np.arange(len(s_ids)), (3, len(s_ids))) + off)
    mine_pos = np.concatenate(parts, 1)
    print("2. positions equal HF get_rope_index:", np.array_equal(mine_pos, pos_hf[:, 0].cpu().numpy()))
    # vision encoder: per chunk == whole window
    v_all = R.visual(full.pixel_values_videos, full.video_grid_thw)
    v_ch = [R.visual(c[1], c[2]) for c in chunks]
    d = (torch.cat([v[0] for v in v_ch]) - v_all[0]).abs().max().item()
    print(f"3. encoder per chunk vs whole window: max |diff| {d:.4g} (scale {v_all[0].abs().max().item():.3g})")
    # rotation: compute prefix + chunk 0 at offset 0 and at offset 1000; rotate the first by 1000
    ids0 = torch.cat([R.prefix_ids, chunks[0][0]])
    pos0 = np.concatenate([p_pos, R.rel_pos(chunks[0][0], chunks[0][2])[0] + p_span], 1)
    ca, cb = R.DynamicCache(config=R.cfg.text_config), R.DynamicCache(config=R.cfg.text_config)
    la = R.forward(ids0, pos0, ca, v_ch[0]); lb = R.forward(ids0, pos0 + 1000, cb, v_ch[0])
    errs = []
    for l in range(R.cfg.text_config.num_hidden_layers):
        ka, kb = R.rotate(ca.layers[l].keys, 1000).float(), cb.layers[l].keys.float()
        errs.append(((ka - kb).norm() / kb.norm()).item())
    print(f"4. keys rotated by 1000 vs computed at +1000: relative error max {max(errs):.4f}, mean {np.mean(errs):.4f};"
          f" last-token logits max |diff| {(la - lb).abs().max().item():.3f} (logit scale {lb.abs().max().item():.1f})")
    # chunk by chunk with cache (no slide) vs one pass
    c1 = R.DynamicCache(config=R.cfg.text_config)
    vis_all = (torch.cat([v[0] for v in v_ch]), [torch.cat([v[1][i] for v in v_ch]) for i in range(len(v_ch[0][1]))])
    vis_ids = torch.cat([R.prefix_ids] + [c[0] for c in chunks])
    n_vis = len(vis_ids)
    R.forward(vis_ids, mine_pos[:, :n_vis], c1, vis_all)
    l1 = R.forward(s_ids, mine_pos[:, n_vis:], c1)
    c2 = R.DynamicCache(config=R.cfg.text_config)
    R.forward(R.prefix_ids, p_pos, c2)
    o = len(R.prefix_ids)
    for (ids, _, thw), v in zip(chunks, v_ch):
        R.forward(ids, mine_pos[:, o:o + len(ids)], c2, v); o += len(ids)
    l2 = R.forward(s_ids, mine_pos[:, n_vis:], c2)
    print(f"5. chunk by chunk vs one pass: P(yes) {R.p_yes(l1):.4f} vs {R.p_yes(l2):.4f}, logits max |diff| "
          f"{(l1 - l2).abs().max().item():.3f}")
    # the same through HF's own forward (processor inputs, its own positions and deepstack path)
    with torch.no_grad():
        l3 = R.model(**{k: v.cuda() for k, v in full.items() if hasattr(v, "cuda")}).logits[0, -1].float()
    print(f"6. HF model() on processor inputs: P(yes) {R.p_yes(l3):.4f}; logits max |diff| vs one pass "
          f"{(l3 - l1).abs().max().item():.3f}")


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    def stats(rs, key):
        y = np.array([r["label"] for r in rs]); a = np.array([r[key] > 0.5 for r in rs])
        return (a == y).mean(), ((a[y == 1]).mean() + (~a[y == 0]).mean()) / 2
    for name, rs in (("all", rows), ("window slid (K > 28)", [r for r in rows if r["slid"]]),
                     ("controls (K <= 28)", [r for r in rows if not r["slid"]])):
        if not rs: continue
        print(f"{name} (n={len(rs)})")
        for key in ("p_base", "p_shift", "p_slide"):
            acc, bal = stats(rs, key)
            line = f"  {key[2:]:5s}: acc {acc:.3f}, balanced {bal:.3f}"
            if key != "p_base":
                d = np.array([abs(r["p_base"] - r[key]) for r in rs])
                flips = sum((r["p_base"] > .5) != (r[key] > .5) for r in rs)
                line += f" | vs base: answer flips {flips}, |dP(yes)| mean {d.mean():.3f}, max {d.max():.3f}"
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary")
    ap.add_argument("--limit_videos", type=int, default=0)
    a = ap.parse_args()
    if a.summary:
        summary(a.summary); sys.exit()
    R = Runner(a.model)
    if a.check:
        check(R); sys.exit()
    qs = [q for q in questions() if q["type"].startswith("Whether")]
    done = {json.loads(l)["qid"] for l in open(a.out)} if os.path.exists(a.out) else set()
    by = defaultdict(list)
    for q in qs:
        if q["qid"] not in done: by[q["orig"]].append(q)
    with open(a.out, "a") as f:
        for i, (orig, g) in enumerate(sorted(by.items())[: a.limit_videos or None]):
            t = time.time()
            run_video(R, orig, g, f)
            print(f"{orig}: {len(g)} questions, {time.time() - t:.0f} s", flush=True)
