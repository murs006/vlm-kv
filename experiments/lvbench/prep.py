"""LVBench (zai-org/LVBench annotations, AIWinter/LVBench videos) as a streaming long-memory task.

103 videos (median 61 min), 1,549 four-option multiple-choice questions, each with a time reference (the evidence
interval [s, e]). Offline, LVBench asks every question at the end of the video. Here each question is asked during
the stream at T = e + d, with d drawn uniformly from [60, 840] s (seed 0) and T capped at the video's end, so the
evidence lies 1-14 min back: answering needs memory of the last 15 min, not the last few seconds.

  frames/<key>.npy   uint8 (N, 192, 320, 3): frame k is the video at 2k s (0.5 fps), resized like RVS-Ego
  questions.json     one entry per question: key, uid, question (with options), answer letter, type, evidence
                     [s, e] (s), ask time T (s), delay d = T - e, video duration (s)

usage: python prep.py frames       (CPU, parallel)
       python prep.py questions
Data in $ROOT/data/lvbench: videos/<key>.mp4, video_info.meta.jsonl (see RESULTS.md).
"""
import ast, json, os, re, sys
from multiprocessing import Pool
import numpy as np

LVB = os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "data", "lvbench")
H, W = 192, 320
STEP = 2.0                                       # seconds between stored frames (0.5 fps)


def meta():
    rows = [json.loads(l) for l in open(f"{LVB}/video_info.meta.jsonl")]
    for r in rows:                               # some fields are stored as Python literals in strings
        for k in ("qa", "video_info"):
            if isinstance(r[k], str):
                r[k] = ast.literal_eval(r[k])
    return rows


def one(key):
    import cv2
    out = f"{LVB}/frames/{key}.npy"
    if os.path.exists(out):
        return key, None
    cap = cv2.VideoCapture(f"{LVB}/videos/{key}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, i, nxt = [], 0, 0.0
    while cap.grab():                            # decode only the frames we keep
        if i / fps >= nxt:
            ok, f = cap.retrieve()
            if not ok:
                break
            f = cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(f)
            nxt += STEP
        i += 1
    arr = np.stack(frames)
    np.save(out + ".tmp.npy", arr)
    os.replace(out + ".tmp.npy", out)
    return key, (len(arr), round(i / fps / 60, 1))


def frames():
    os.makedirs(f"{LVB}/frames", exist_ok=True)
    keys = [r["key"] for r in meta()]
    with Pool(int(os.environ.get("PROCS", "24"))) as pool:
        for key, info in pool.imap_unordered(one, keys):
            print(key, info, flush=True)


def sec(t):
    s = 0.0
    for x in t.split(":"):
        s = s * 60 + float(x)
    return s


def questions():
    rng = np.random.default_rng(0)
    out, skipped = [], 0
    for r in meta():
        dur = r["video_info"]["duration_minutes"] * 60
        n = len(np.load(f"{LVB}/frames/{r['key']}.npy", mmap_mode="r"))
        dur = min(dur, n * STEP)                 # what we actually have frames for
        for q in r["qa"]:
            ts = [sec(x) for x in re.findall(r"\d+:\d+(?::\d+)?", q.get("time_reference", ""))]
            if not ts:
                skipped += 1
                continue
            s, e = min(ts), max(ts)
            d = float(rng.uniform(60, 840))
            T = min(e + d, dur)
            out.append(dict(key=r["key"], uid=q["uid"], vtype=r["type"], question=q["question"], answer=q["answer"],
                            qtype=q["question_type"], ev=[s, e], T=T, d=T - e, dur=dur))
    json.dump(out, open(f"{LVB}/questions.json", "w"), indent=0)
    d = np.array([q["d"] for q in out])
    print(len(out), "questions;", skipped, "without a time reference; delay d median %.0f s, share d < 60 s %.2f"
          % (np.median(d), (d < 60).mean()))


if __name__ == "__main__":
    {"frames": frames, "questions": questions}[sys.argv[1]]()
