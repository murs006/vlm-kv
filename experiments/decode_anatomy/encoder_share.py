"""How the vision encoder's cost compares with the language model's prefill as camera resolution grows.

For one W-second window at 2 fps (Qwen3-VL: 16 px patches, 2 frames per temporal patch, 2x2 merge), times the
vision encoder and the language model's prefill over the resulting visual tokens, for a batch of windows, with random
inputs of the right shapes (content does not change the cost). Transformers (SDPA attention), bf16, CUDA events; the
kernels differ from vLLM's, so read the shares as a trend: what matters is how the encoder's share moves with
resolution, anchored by the 320x240 split measured under load in vLLM (exp3 C3).

usage: python encoder_share.py --gpu 0 [--models Qwen/Qwen3-VL-2B-Instruct,...] [--batch 4] [--out results/encoder_share.txt]
"""
import argparse
import os

import torch

RES = [(320, 240), (640, 480), (1280, 720), (1920, 1080)]


def timed(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def grid(width, height, frames):
    """Qwen3-VL's resize rounds each side to a multiple of 32 (patch 16 x merge 2)."""
    r = lambda x: max(32, round(x / 32) * 32)
    return frames // 2, r(height) // 16, r(width) // 16


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--models", default="Qwen/Qwen3-VL-2B-Instruct,Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    from transformers import Qwen3VLForConditionalGeneration
    lines = []
    for name in a.models.split(","):
        model = Qwen3VLForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16,
                                                                attn_implementation="sdpa").cuda().eval()
        vis, lm = model.model.visual, model.model.language_model
        hidden = lm.config.hidden_size
        for w, h in RES:
            t, gh, gw = grid(w, h, 2 * a.window)
            thw = torch.tensor([[t, gh, gw]] * a.batch, device="cuda")
            pv = torch.randn(a.batch * t * gh * gw, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16)
            tokens = t * gh * gw // 4 + 60                     # visual tokens + prompt
            emb = torch.randn(a.batch, tokens, hidden, device="cuda", dtype=torch.bfloat16)
            pos = torch.arange(tokens, device="cuda").view(1, 1, -1).expand(3, a.batch, -1)
            try:
                te = timed(lambda: vis(pv, grid_thw=thw))
                tp = timed(lambda: lm(inputs_embeds=emb, position_ids=pos, use_cache=False))
            except torch.OutOfMemoryError:
                lines.append(f"{name.split('/')[-1]:14s} {w}x{h}: out of memory at batch {a.batch}")
                torch.cuda.empty_cache()
                continue
            lines.append(f"{name.split('/')[-1]:14s} {w:4d}x{h:<4d} grid {gh}x{gw}, {tokens - 60:6d} visual tokens/window | "
                         f"encoder {te / a.batch:7.1f} ms  LM prefill {tp / a.batch:7.1f} ms per window | "
                         f"encoder share {te / (te + tp):.0%}")
            print(lines[-1], flush=True)
        del model, vis, lm
        torch.cuda.empty_cache()
    if a.out:
        open(a.out, "w").write(f"W={a.window} s at 2 fps, batch {a.batch}, transformers SDPA, bf16\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
