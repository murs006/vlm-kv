"""Cost-only token selection for Qwen3-VL video (vLLM 0.29): run a selection rule and the waits it needs, then pass
every token through unchanged. Output is identical to an unmodified server, so the capacity lost against one is the
overhead of the selection alone, separate from anything it would save.

SELECT_COST=evs | vidcom2   retention masks on the encoder output (rate SELECT_COST_RATE, default 0.75), copied to the
                            CPU once per encoder batch, as vLLM needs them to build the prompt (evs_nosync.py's waits)
SELECT_COST=pixel_gpu       the pixel rule (select() below, adaptive, tau SELECT_COST_TAU, default 0.1)
                            on the GPU before the encoder; the result stays on the GPU (enough for reuse, whose prompt
                            length does not change)
SELECT_COST=pixel_gpu_sync  the same, copied to the CPU once per encoder batch (what removal would need)
SELECT_COST=pixel_cpu       the same rule on the CPU in the front end, on the preprocessed pixels of each request
SELECT_COST=pixel_fused / pixel_fused_sync   the same rule as one Triton kernel per run of same-sized videos in an
                            encoder batch (select_fused), instead of about 30 small kernels per video
"""
import os

import torch
import triton
import triton.language as tl

MODE = os.environ.get("SELECT_COST", "")
RATE = float(os.environ.get("SELECT_COST_RATE", "0.75"))
TAU = float(os.environ.get("SELECT_COST_TAU", "0.1"))


def select(pix, tau):
    """Repeated-token mask (groups, tokens), adaptive rule: a token is repeated if its pixels differ from the last
    computed version of that token by less than tau (mean absolute difference)."""
    t, n, _ = pix.shape
    rep = torch.zeros(t, n, dtype=torch.bool, device=pix.device)
    ref = pix[0].clone()
    for g in range(1, t):
        r = (pix[g] - ref).abs().mean(dim=1) < tau
        rep[g] = r
        ref[~r] = pix[g][~r]
    return rep


@triton.jit
def _pixel_rule(pix_ptr, ref_ptr, out_ptr, T, N, D, tau, BLOCK: tl.constexpr):
    """One program per (video, token place): walk the frame pairs in order, compare with the last computed version
    (kept in ref), mark repeats, and refresh ref where the token is recomputed."""
    pid = tl.program_id(0)
    b, i = pid // N, pid % N
    rbase = (b * N + i) * D
    for g in range(1, T):
        pbase = ((b * T + g) * N + i) * D
        acc = 0.0
        for off in range(0, D, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < D
            p = tl.load(pix_ptr + pbase + idx, mask=m, other=0.0).to(tl.float32)
            r = tl.load(ref_ptr + rbase + idx, mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(tl.abs(p - r), axis=0)
        rep = acc / D < tau
        tl.store(out_ptr + (b * T + g) * N + i, rep.to(tl.int8))
        if not rep:
            for off in range(0, D, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                m = idx < D
                tl.store(ref_ptr + rbase + idx, tl.load(pix_ptr + pbase + idx, mask=m, other=0.0), mask=m)


def select_fused(pix, grid, m2, tau):
    """Repeated-token masks [(t, n) bool] for all videos of an encoder batch; one launch per run of same-sized
    videos. pix: the batch's concatenated patch rows (rows of t*h*w per video)."""
    out, off, k = [], 0, 0
    while k < len(grid):
        j = k
        while j < len(grid) and grid[j] == grid[k]:
            j += 1
        t, h, w = grid[k]
        n, d = h * w // m2, pix.shape[1] * m2
        x = pix[off:off + (j - k) * t * h * w].reshape(j - k, t, n, d)
        ref = x[:, 0].clone()                      # a copy: the kernel writes to ref, never to the input
        mask = torch.zeros(j - k, t, n, dtype=torch.int8, device=pix.device)
        _pixel_rule[((j - k) * n,)](x, ref, mask, t, n, d, tau, BLOCK=1024)
        out += list(mask.bool().unbind(0))
        off += (j - k) * t * h * w
        k = j
    return out


def per_video(pix, grid, m2):
    """Split concatenated patch rows into (groups, tokens, values) per video."""
    out, off = [], 0
    for t, h, w in grid:
        n = t * h * w
        out.append(pix[off:off + n].float().view(t, h * w // m2, -1))
        off += n
    return out


def make_model_hook(mod, orig):
    def process(self, video_input):
        if video_input["type"] != "pixel_values_videos":
            return orig(self, video_input)
        grid = video_input["video_grid_thw"].tolist()
        m = self.visual.spatial_merge_size
        if MODE.startswith("pixel_fused"):
            masks = select_fused(video_input["pixel_values_videos"], grid, m * m, TAU)
            if MODE == "pixel_fused_sync":
                with mod.gpu_sync_allowed():
                    torch.cat([x.flatten() for x in masks]).cpu()
        if MODE.startswith("pixel_gpu"):
            masks = [select(p, TAU) for p in per_video(video_input["pixel_values_videos"], grid, m * m)]
            if MODE == "pixel_gpu_sync":
                with mod.gpu_sync_allowed():
                    torch.cat([x.flatten() for x in masks]).cpu()
        out = orig(self, video_input)
        if MODE in ("evs", "vidcom2"):
            fn = mod.vidcom2_compute_retention_mask if MODE == "vidcom2" else mod.compute_retention_mask
            masks = [fn(e, s, spatial_merge_size=m, q=RATE) for e, s in zip(out, grid)]
            with mod.gpu_sync_allowed():
                torch.cat(masks).cpu()
        return out
    return process


def make_frontend_hook(orig):
    def apply(self, mm_items, hf_processor_mm_kwargs, *a, **kw):
        res = orig(self, mm_items, hf_processor_mm_kwargs, *a, **kw)
        if "pixel_values_videos" in res and "video_grid_thw" in res:
            for p in per_video(res["pixel_values_videos"], res["video_grid_thw"].tolist(), 4):
                select(p, TAU)
        return res
    return apply


def patch(mod):
    cls = getattr(mod, "Qwen3VLForConditionalGeneration", None)
    if cls is None or getattr(cls, "_select_cost", False):
        return
    if MODE == "pixel_cpu":
        proc = mod.Qwen3VLMultiModalProcessor
        proc._apply_hf_processor_main = make_frontend_hook(proc._apply_hf_processor_main)
    elif MODE:
        cls._process_video_input = make_model_hook(mod, cls._process_video_input)
    cls._select_cost = True
