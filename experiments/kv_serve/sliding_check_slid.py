"""Check of sliding_accuracy.py on a window that has slid (negative rotations, pruning, offsets after a slide).
Layer-0 keys and values depend only on each token and its position, not on context, so the slide arm's stored and
rotated layer-0 KV must equal the base arm's up to bf16 rounding (~0.4%); an offset error would show as O(1).
Deeper layers do depend on context and are expected to differ. Streams one video to K = 34 (window slid 6 chunks).

usage: CUDA_VISIBLE_DEVICES=0 python sliding_check_slid.py [--model Qwen/Qwen3-VL-2B-Instruct]
"""
import argparse
import numpy as np
import sliding_accuracy as S

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
ap.add_argument("--K", type=int, default=34)
a = ap.parse_args()
R = S.Runner(a.model)
torch = R.torch
orig = [q for q in S.questions() if q["type"].startswith("Whether")][0]["orig"]
frames = np.load(f"{S.RVS}/frames/{orig}.npy", mmap_mode="r")
p_ids = R.prefix_ids
p_pos, p_span = R.rel_pos(p_ids, torch.tensor([[2, 2 * R.merge, 2 * R.merge]]))
pc = R.DynamicCache(config=R.cfg.text_config); R.forward(p_ids, p_pos, pc); kv_p = R.kv_tail(pc, 0)
store = {}
for k in range(a.K):                                          # same loop as run_video
    ids, pv, thw = R.chunk(frames, k); vis = R.visual(pv, thw); rel, span = R.rel_pos(ids, thw)
    for j in list(store):
        if j <= k - S.W: del store[j]
    off, parts = p_span, [kv_p]
    for j in range(max(0, k - (S.W - 1)), k):
        s = store[j]; parts.append([(R.rotate(K, off - s["at"]), V) for K, V in s["kv"]]); off += s["span"]
    cache = R.cache_from(parts); n0 = cache.get_seq_length()
    R.forward(ids, rel + off, cache, vis)
    store[k] = dict(ids=ids, vis=vis, rel=rel, span=span, kv=R.kv_tail(cache, n0), at=off)
K = a.K
win = list(range(K - S.W, K))
off, parts = p_span, [kv_p]
for j in win:
    s = store[j]; parts.append([(R.rotate(Kt, off - s["at"]), V) for Kt, V in s["kv"]]); off += s["span"]
c_slide = R.cache_from(parts)
ids_w = torch.cat([store[j]["ids"] for j in win])
vis_w = (torch.cat([store[j]["vis"][0] for j in win]), [torch.cat([store[j]["vis"][1][i] for j in win]) for i in range(3)])
pos_w = np.concatenate([store[j]["rel"] + p_span + sum(store[i]["span"] for i in win[:n]) for n, j in enumerate(win)], 1)
c_base = R.DynamicCache(config=R.cfg.text_config)
for l, (Kt, V) in enumerate(kv_p): c_base.update(Kt.clone(), V.clone(), l)
R.forward(ids_w, pos_w, c_base, vis_w)
print(f"window chunks {win[0]}..{win[-1]}; rotations applied: "
      f"{sorted({off2 for off2 in [store[j]['at'] for j in win]})[:3]}... (stored offsets of the first chunks)")
for l in (0, 1, 5, R.cfg.text_config.num_hidden_layers - 1):
    ks, kb = c_slide.layers[l].keys.float(), c_base.layers[l].keys.float()
    vs, vb = c_slide.layers[l].values.float(), c_base.layers[l].values.float()
    print(f"layer {l:2d}: keys rel err {((ks - kb).norm() / kb.norm()).item():.4f}, "
          f"values rel err {((vs - vb).norm() / vb.norm()).item():.4f}")
