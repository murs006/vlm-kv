"""EVS post-processing for Qwen3-VL with one GPU->CPU sync per encoder batch (vLLM 0.29).

vLLM's _postprocess_video_embeds_evs loops over the videos of an encoder batch and syncs several times per video:
boolean-mask indexing (emb[mask], the mrope position scatter) and pageable host->device copies (torch.tensor(...,
device=...)). Each sync drains the GPU queue, so the GPU idles while the host walks the batch. Here the retention
masks of all videos are computed first and copied to the CPU in one sync; everything that depends on them (token
counts per frame, prompt token ids, mrope positions, embedding indices) is built on the CPU and sent with pinned
non-blocking copies. The output is the same tensor as vLLM's (EVS_NOSYNC_CHECK=1 runs both and compares).
"""
import os

import torch

CHECK = os.environ.get("EVS_NOSYNC_CHECK") == "1"


def _to(x, device):
    return x.pin_memory().to(device, non_blocking=True)


def _final_embeddings(self, mod, emb, counts, timestamps, size, mask):
    """_create_final_video_embeddings and _get_expanded_positions with CPU-side masks and positions."""
    cfg, device = self.config, emb.device
    repl = mod.Qwen3VLMultiModalProcessor.get_video_repl(
        tokens_per_frame=counts, tokenizer=self._tokenizer, timestamps=timestamps,
        vision_start_token_id=cfg.vision_start_token_id, vision_end_token_id=cfg.vision_end_token_id,
        video_token_id=cfg.video_token_id, select_token_id=True)
    ids = torch.tensor(repl.full)
    is_video = ids == cfg.video_token_id
    video_idx = _to(is_video.nonzero().squeeze(1), device)
    text = self.get_language_model().embed_input_ids(_to(ids, device))

    main = emb
    to_concat = []
    if self.use_deepstack:
        main, multiscale = torch.split(emb, [self.visual_dim, self.multiscale_dim], dim=-1)
        deep = text.new_zeros(text.size(0), self.deepstack_num_level * text.size(1))
        deep.index_copy_(0, video_idx, multiscale.to(deep.dtype))   # (seq, levels * dim), as vLLM's after its permutes
    text.index_copy_(0, video_idx, main.to(text.dtype))
    to_concat.append(text)
    if self.use_deepstack:
        to_concat.append(deep)

    t, h, w = size
    ms = self.visual.spatial_merge_size
    full = mod.Qwen3VLMultiModalProcessor.get_video_repl(
        tokens_per_frame=[(h // ms) * (w // ms)] * len(counts), tokenizer=self._tokenizer, timestamps=timestamps,
        vision_start_token_id=cfg.vision_start_token_id, vision_end_token_id=cfg.vision_end_token_id,
        video_token_id=cfg.video_token_id).full
    feat = mod.MultiModalFeatureSpec(
        data=mod.MultiModalKwargsItem({"video_grid_thw": mod.MultiModalFieldElem(data=torch.tensor(size), field=None)}),
        modality="video", identifier="DUMMY", mm_position=mod.PlaceholderRange(offset=0, length=len(full)))
    mrope = self.get_mrope_input_positions(input_tokens=full, mm_features=[feat])[0].permute(1, 0).cpu()
    full_is_video = torch.tensor(full) == cfg.video_token_id
    pos = torch.zeros(len(ids), 5, dtype=torch.long)
    pos[is_video, :3] = mrope[full_is_video][mask]
    pos[~is_video, :3] = mrope[~full_is_video]
    pos[:, 3] = ids == cfg.vision_start_token_id
    pos[:, 4] = is_video
    to_concat.append(_to(pos, device))
    return torch.cat(to_concat, dim=-1)


def make_postprocess(mod, orig):
    def postprocess(self, video_embeds_split, video_input):
        if not self.is_multimodal_pruning_enabled:
            return orig(self, video_embeds_split, video_input)
        sizes = video_input["video_grid_thw"].tolist()
        ms = self.visual.spatial_merge_size
        mask_fn = mod.vidcom2_compute_retention_mask if self.video_pruning_method == "vidcom2" \
            else mod.compute_retention_mask
        masks = [mask_fn(e, s, spatial_merge_size=ms, q=self.video_pruning_rate)
                 for e, s in zip(video_embeds_split, sizes)]
        with mod.gpu_sync_allowed():
            masks = torch.cat(masks).cpu().split([m.numel() for m in masks])   # the one sync
        out = []
        for i, (emb, size, mask) in enumerate(zip(video_embeds_split, sizes, masks)):
            t, h, w = size
            counts = mask.reshape(t, h // ms, w // ms).sum(dim=(1, 2)).tolist()
            kept = emb.index_select(0, _to(mask.nonzero().squeeze(1), emb.device))
            out.append(_final_embeddings(self, mod, kept, counts, video_input.timestamps[i], size, mask))
        out = tuple(out)
        if CHECK:
            ref = orig(self, video_embeds_split, video_input)
            for a, b in zip(out, ref):
                assert a.shape == b.shape and torch.equal(a, b), "EVS_NOSYNC mismatch"
            print(f"EVS_NOSYNC_CHECK ok: {len(out)} videos", flush=True)
        return out
    return postprocess


def patch(mod):
    cls = getattr(mod, "Qwen3VLForConditionalGeneration", None)
    if cls is None or getattr(cls, "_evs_nosync", False):
        return
    cls._postprocess_video_embeds_evs = make_postprocess(mod, cls._postprocess_video_embeds_evs)
    cls._evs_nosync = True
