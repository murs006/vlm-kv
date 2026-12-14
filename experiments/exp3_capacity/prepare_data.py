"""Capacity data: build labeled camera windows from the UCF-Crime test set, and measure how redundant the video is.

Input:  DATA/test_videos/{abnormal,normal}/*.mp4 (290 videos, 320x240 @ 30 fps) and the official
        frame-level anomaly annotation (DATA/ucf_meta/.../Temporal_Anomaly_Annotation_for_Testing_Videos.txt).
Output: DATA/windows/w{W}/{variant}/{id}.mp4     one file per labeled window and visual variant
        DATA/windows/labels.json                  window list: video, start, label, category, frames kept
        DATA/redundancy.npz                        per-frame change statistics of every video at 2 fps

Labels (per window of W seconds):
  positive  the window contains >= min(2 s, event length) of an annotated anomaly
  negative  the window touches no anomaly: normal videos, and footage before/after the event in anomalous
            videos (hard negatives). Windows with a smaller overlap are dropped.
  Balanced per W, at most 3 positives and 2 negatives per video, half the negatives from normal videos.

Variants (what a camera-side frame sampler sends):
  fps0.5 fps1 fps2 fps4   uniform sampling
  dd50 dd25               from 2 fps, drop a frame if it barely differs from the last kept frame (mean abs
                          pixel difference below a threshold); thresholds are set so about 50% / 25% of all
                          frames survive. At least 4 frames are always kept. Files are labeled 2 fps, so the
                          model sees a shorter clip (like a filter that never sends static frames).

Tiling (--tile W): every test video cut into consecutive W-second windows at 2 fps, for the field-standard
frame-level AUC (each window's score is given to all of its frames). Output: DATA/windows/tile_w{W}/fps2/*.mp4
and DATA/windows/tiles_w{W}.json (same format as labels.json, plus per-video frame counts).

usage: python prepare_data.py --data-dir DIR [--workers 48] [--tile W]
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import random

import cv2
import numpy as np

WINDOWS_S = (4, 8, 16, 32)
SRC_FPS = 30
BASE_FPS = 4                        # everything is sampled from a 4 fps timeline
UNIFORM = {"fps0.5": 8, "fps1": 4, "fps2": 2, "fps4": 1}   # variant: step on the 4 fps timeline
DEDUP_KEEP = {"dd50": 0.5, "dd25": 0.25}
PATCH = 28                          # Qwen-VL token = 28x28 pixels (14 px patches, 2x2 merge)
PATCH_THR = (4, 8, 16)              # a patch "changed" if its mean abs difference exceeds this
MAX_POS, MAX_NEG = 3, 2
MIN_FRAMES = 4


def read_annotations(path):
    ann = {}
    for line in open(path):
        p = line.split()
        if len(p) < 6:
            continue
        iv = [(int(p[i]) / SRC_FPS, int(p[i + 1]) / SRC_FPS) for i in (2, 4) if int(p[i]) >= 0]
        ann[p[0]] = (p[1], iv)
    return ann


def select_windows(videos, ann, rng):
    """Return {W: [window dict]} balanced between positives and negatives."""
    out = {}
    for W in WINDOWS_S:
        pos, neg_ab, neg_norm = [], [], []
        for path, dur in videos:
            name = os.path.basename(path)
            cat, iv = ann[name]
            cand_p, cand_n = [], []
            for k in range(int((dur - W) / (W / 4)) + 1):     # stride W/4
                s = k * W / 4
                overlap = sum(max(0, min(s + W, b) - max(s, a)) for a, b in iv)
                need = min([2.0] + [b - a for a, b in iv]) if iv else 2.0
                if overlap >= need:
                    cand_p.append(s)
                elif not any(s < b and s + W > a for a, b in iv) and k % 4 == 0:   # negatives don't overlap
                    cand_n.append(s)
            rng.shuffle(cand_p); rng.shuffle(cand_n)
            mk = lambda s, lab: {"video": path, "name": name, "category": cat, "start_s": s, "W": W, "label": lab}
            pos += [mk(s, 1) for s in sorted(cand_p[:MAX_POS])]
            (neg_norm if cat == "Normal" else neg_ab).extend(mk(s, 0) for s in sorted(cand_n[:MAX_NEG]))
        rng.shuffle(neg_ab); rng.shuffle(neg_norm)
        n = len(pos)
        neg = neg_ab[: n // 2] + neg_norm[: n - min(n // 2, len(neg_ab))]
        ws = sorted(pos + neg[:n], key=lambda w: (w["name"], w["start_s"]))
        for i, w in enumerate(ws):
            w["id"] = f"{i:04d}_{w['name'][:-4]}_{w['start_s']:g}"
        out[W] = ws
        print(f"W={W:2d}s: {len(pos)} positive, {len(neg[:n])} negative windows")
    return out


def frame_stats(prev, cur):
    """Mean abs difference (grayscale) and share of changed 28x28 patches for each threshold."""
    d = cv2.absdiff(cur, prev).astype(np.float32)
    h, w = (d.shape[0] // PATCH) * PATCH, (d.shape[1] // PATCH) * PATCH
    p = d[:h, :w].reshape(h // PATCH, PATCH, w // PATCH, PATCH).mean(axis=(1, 3))
    return [float(d.mean())] + [float((p > t).mean()) for t in PATCH_THR]


def process_video(job):
    """Decode one video once: per-frame redundancy stats at 2 fps, and the 4 fps frames of its windows."""
    path, windows, win_root = job
    cap = cv2.VideoCapture(path)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {}                                    # source frame index -> 4 fps timeline index
    for k in range(int(n_src / SRC_FPS * BASE_FPS)):
        want.setdefault(int(round(k * SRC_FPS / BASE_FPS)), k)
    frames, stats, prev_gray = {}, [], None
    need_t = set()
    for w in windows:
        need_t.update(range(int(w["start_s"] * BASE_FPS), int((w["start_s"] + w["W"]) * BASE_FPS)))
    for i in range(n_src):
        if i not in want:
            if not cap.grab():
                break
            continue
        ok, f = cap.read()
        if not ok:
            break
        t = want[i]
        if t in need_t:
            frames[t] = f
        if t % 2 == 0:                           # redundancy stats on the 2 fps timeline
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                stats.append(frame_stats(prev_gray, g))
            prev_gray = g
    return path, np.array(stats, dtype=np.float32), frames


def write_clip(path, frames, fps):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def dedup(frames, thr, pad=True):
    """Keep a frame if it differs from the last kept one by more than thr (mean abs grayscale diff)."""
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    keep = [0]
    for i in range(1, len(frames)):
        if cv2.absdiff(gray[i], gray[keep[-1]]).mean() > thr:
            keep.append(i)
    if pad and len(keep) < MIN_FRAMES:           # pad with evenly spaced frames
        keep = sorted(set(keep) | set(np.linspace(0, len(frames) - 1, MIN_FRAMES).round().astype(int).tolist()))
    return keep


def calibrate(windows, frames_by_video, keep_target):
    """Dedup threshold that keeps about keep_target of all 2 fps frames (bisection on a window sample)."""
    sample = [w for ws in windows.values() for w in ws]
    random.Random(0).shuffle(sample)
    clips = [window_frames(w, frames_by_video, 2) for w in sample[:200]]
    total = sum(len(c) for c in clips)
    lo, hi = 0.0, 64.0
    for _ in range(16):
        mid = (lo + hi) / 2
        kept = sum(len(dedup(c, mid, pad=False)) for c in clips) / total
        lo, hi = (mid, hi) if kept > keep_target else (lo, mid)
    return (lo + hi) / 2


def window_frames(w, frames_by_video, step):
    t0 = int(w["start_s"] * BASE_FPS)
    fr = frames_by_video[w["video"]]
    return [fr[t] for t in range(t0, t0 + w["W"] * BASE_FPS, step) if t in fr]


def tile_video(job):
    """Cut one video into consecutive W-second windows at 2 fps."""
    path, name, W, out_dir = job
    cap = cv2.VideoCapture(path)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = SRC_FPS // 2
    frames, tiles = [], []
    for i in range(n_src):
        if i % step:
            if not cap.grab():
                break
            continue
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    per = 2 * W
    for k in range(len(frames) // per):
        tid = f"{name[:-4]}_{k * W}"
        write_clip(os.path.join(out_dir, tid + ".mp4"), frames[k * per:(k + 1) * per], 2)
        tiles.append((tid, k * W))
    return name, n_src, tiles


def tile_all(a, ann, videos):
    W = a.tile
    out_dir = os.path.join(a.data_dir, "windows", f"tile_w{W}", "fps2")
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(p, os.path.basename(p), W, out_dir) for p, _ in videos]
    windows, n_frames = [], {}
    with mp.Pool(a.workers) as pool:
        for name, n_src, tiles in pool.imap_unordered(tile_video, jobs):
            n_frames[name] = n_src
            cat, iv = ann[name]
            for tid, s in tiles:
                lab = int(any(s < b and s + W > a_ for a_, b in iv))
                windows.append({"id": tid, "name": name, "category": cat, "start_s": s, "W": W, "label": lab,
                                "frames": {"fps2": 2 * W}})
    windows.sort(key=lambda w: (w["name"], w["start_s"]))
    json.dump({"windows": {str(W): windows}, "video_frames": n_frames},
              open(os.path.join(a.data_dir, "windows", f"tiles_w{W}.json"), "w"), indent=1)
    print(f"tiled {len(n_frames)} videos into {len(windows)} windows of {W} s "
          f"({sum(w['label'] for w in windows)} touching an anomaly)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--tile", type=int, default=0, help="only tile all videos into W-second windows")
    a = ap.parse_args()
    ann = read_annotations(os.path.join(a.data_dir, "ucf_meta/UCF_Crimes-Train-Test-Split/"
                                        "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"))
    videos = []
    for sub in ("abnormal", "normal"):
        d = os.path.join(a.data_dir, "test_videos", sub)
        for f in sorted(os.listdir(d)):
            if f.endswith(".mp4") and f in ann:
                cap = cv2.VideoCapture(os.path.join(d, f))
                videos.append((os.path.join(d, f), cap.get(cv2.CAP_PROP_FRAME_COUNT) / SRC_FPS))
    print(f"{len(videos)} videos, {sum(d for _, d in videos) / 3600:.1f} h")
    if a.tile:
        return tile_all(a, ann, videos)
    windows = select_windows(videos, ann, random.Random(0))

    by_video = collections.defaultdict(list)
    for ws in windows.values():
        for w in ws:
            by_video[w["video"]].append(w)
    win_root = os.path.join(a.data_dir, "windows")
    jobs = [(p, by_video[p], win_root) for p, _ in videos]
    frames_by_video, red = {}, {}
    with mp.Pool(a.workers) as pool:
        for path, stats, frames in pool.imap_unordered(process_video, jobs):
            frames_by_video[path] = frames
            red[os.path.basename(path)] = stats
    np.savez_compressed(os.path.join(a.data_dir, "redundancy.npz"), **red,
                        __columns__=np.array(["mad"] + [f"patch_changed_gt{t}" for t in PATCH_THR]))

    thr = {v: calibrate(windows, frames_by_video, k) for v, k in DEDUP_KEEP.items()}
    print("dedup thresholds (mean abs grayscale diff):", {k: round(v, 2) for k, v in thr.items()})
    for W, ws in windows.items():
        for v in list(UNIFORM) + list(DEDUP_KEEP):
            os.makedirs(os.path.join(win_root, f"w{W}", v), exist_ok=True)
        for w in ws:
            w["frames"] = {}
            for v, step in UNIFORM.items():
                fr = window_frames(w, frames_by_video, step)
                write_clip(os.path.join(win_root, f"w{W}", v, w["id"] + ".mp4"), fr, BASE_FPS / step)
                w["frames"][v] = len(fr)
            base = window_frames(w, frames_by_video, 2)
            for v in DEDUP_KEEP:
                keep = dedup(base, thr[v])
                write_clip(os.path.join(win_root, f"w{W}", v, w["id"] + ".mp4"), [base[i] for i in keep], 2)
                w["frames"][v] = len(keep)
            w["video"] = os.path.relpath(w["video"], a.data_dir)
        kept = {v: np.mean([w["frames"][v] / w["frames"]["fps2"] for w in ws]) for v in DEDUP_KEEP}
        print(f"W={W:2d}s: wrote {len(ws)} windows x {len(UNIFORM) + len(DEDUP_KEEP)} variants; "
              f"dedup keeps {', '.join(f'{v} {k:.0%}' for v, k in kept.items())} of 2 fps frames")
    json.dump({"thresholds": thr, "windows": {str(W): ws for W, ws in windows.items()}},
              open(os.path.join(win_root, "labels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
