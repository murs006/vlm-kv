"""RVS-Ego (IVGSZ/VStream-QA, vstream-realtime): one frame array per original Ego4D video, and CLIP embeddings.

The 99 RVS-Ego "videos" are growing prefixes (300 s, 570 s, ... up to 1 h) of 10 original Ego4D videos; their frames
(1 fps, 1920x1080) are identical across prefixes. For each original video we take its longest prefix and save
  frames/<orig>.npy   uint8 (T, 192, 320, 3), frame k = second k (the model sees 60 tokens per frame pair)
  clip/<orig>.npy     float16 (T, 512) L2-normalised CLIP ViT-B/16 image embeddings (for top-k frame retrieval)
plus sessions.json: segment id -> original video, end time (s).

usage: python prep.py frames      (CPU)
       python prep.py clip           (GPU if visible, else CPU)
Data in $ROOT/data/rvs (download: see RESULTS.md).
"""
import json, os, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

RVS = os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "data", "rvs")
H, W = 192, 320


def longest():
    segs = json.load(open(f"{RVS}/rvs_ego.json"))
    best = defaultdict(lambda: (0, None))
    for s in segs:
        best[s["original_video"]] = max(best[s["original_video"]], (s["end_time"], s["video_id"]))
    sessions = {s["video_id"]: {"orig": s["original_video"], "end": s["end_time"] - s["start_time"]} for s in segs}
    return best, sessions


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.BICUBIC))


def frames():
    best, sessions = longest()
    os.makedirs(f"{RVS}/frames", exist_ok=True)
    json.dump(sessions, open(f"{RVS}/sessions.json", "w"), indent=0)
    with Pool(64) as pool:
        for orig, (_, seg) in best.items():
            d = f"{RVS}/ego4d_frames/{seg}"
            files = sorted(os.listdir(d))
            arr = np.stack(pool.map(load, [f"{d}/{f}" for f in files], chunksize=16))
            np.save(f"{RVS}/frames/{orig}.npy", arr)
            print(orig, seg, arr.shape, flush=True)


def clip():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch16"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(name, torch_dtype=dt).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(name)
    os.makedirs(f"{RVS}/clip", exist_ok=True)
    best, _ = longest()
    for orig in best:
        arr = np.load(f"{RVS}/frames/{orig}.npy", mmap_mode="r")
        out = []
        for i in range(0, len(arr), 256):
            x = proc(images=list(arr[i:i + 256]), return_tensors="pt")["pixel_values"].to(dev, dt)
            with torch.no_grad():
                e = model.get_image_features(pixel_values=x)
                e = getattr(e, "pooler_output", e)          # transformers 5 returns an output object
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).half().cpu().numpy())
        np.save(f"{RVS}/clip/{orig}.npy", np.concatenate(out))
        print(orig, len(arr), flush=True)


if __name__ == "__main__":
    {"frames": frames, "clip": clip}[sys.argv[1]]()
