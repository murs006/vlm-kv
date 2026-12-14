"""Fix for vLLM 0.29 EVS (video token pruning) crashing on Qwen3-VL.

Bug: Qwen3-VL prompts contain an outer <|vision_start|> before the first frame's timestamp tokens, e.g.
  <|im_start|> user \\n <|vision_start|> <0.2 seconds> <|vision_start|> <video> ... (ids 3 and 10)
recompute_mrope_positions anchors the media on the first <|vision_start|> at or after num_computed_tokens (3)
and then steps back over the timestamp tokens (6), giving a negative start (-3) and an empty slice:
  RuntimeError: The expanded size of the tensor (0) must match the existing size (...)
Fix: hide every <|vision_start|> that is not directly followed by a video/image token, so the anchor is the
per-frame marker after the timestamps. Masks are the only use of input_ids in the function, and a hidden
marker still counts as text, so text positions are unchanged. Qwen2.5-VL (marker always followed by video
tokens) is unaffected.
"""
import torch


def make_fixed(orig):
    def fixed(input_ids, multimodal_positions, mrope_positions, num_computed_tokens,
              vision_start_token_id, image_token_id, video_token_id, *args, **kw):
        ids = input_ids
        vs = ids == vision_start_token_id
        if vs.any():
            nxt = torch.zeros_like(vs)
            nxt[:-1] = (ids[1:] == video_token_id) | (ids[1:] == image_token_id)
            outer = vs & ~nxt
            if outer.any():
                ids = ids.clone()
                ids[outer] = -1
        four_channel = bool(multimodal_positions) and multimodal_positions[0].shape[0] == 4   # Qwen2.5-VL layout
        if four_channel and 0 < num_computed_tokens <= ids.numel() \
                and int(ids[num_computed_tokens - 1]) == vision_start_token_id:
            num_computed_tokens -= 1
        return orig(ids, multimodal_positions, mrope_positions, num_computed_tokens,
                    vision_start_token_id, image_token_id, video_token_id, *args, **kw)
    return fixed
