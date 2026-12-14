"""Camera streams for the serving replays: UCF-Crime tiles (back-to-back 8 s clips at 2 fps, 320x240) in stream order,
and the same footage cut into 2 s chunks (4 frames) for cameras that ask every 2 s.

Writes $DATA_DIR/windows/chunk2/fps2/<tile id>_<k>.mp4 (k = 0..3) and streams.json: the tile ids in video order
(a camera plays consecutive tiles from a random start and wraps around).

With "rvs": RVS-Ego (../long_memory/prep.py frames) as 32 s chunks at 0.5 fps (16 frames, 320x192) in
$DATA_DIR/windows/rvs32/<video>_<k>.mp4, and rvs_sessions.json: per video, its chunk count and its questions, each
asked at a uniform random time in the 270 s after its evidence ends (RVS-Ego asks a whole batch at that instant).

With "lvbench": LVBench (../lvbench/prep.py; frames already at 0.5 fps) as the same 32 s chunks in
$DATA_DIR/windows/lvb32/<video>_<k>.mp4, and lvb_sessions.json in the same format; each question is asked at its
prep.py time (evidence end + 1-14 min) with the multiple-choice instruction appended, and carries its uid and answer.

usage: python chunks.py [rvs|lvbench]
"""
import json, os
from multiprocessing import Pool
import cv2

DATA = os.environ.get("DATA_DIR", os.path.join(os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data")), "data"))
SRC, DST = f"{DATA}/windows/tile_w8/fps2", f"{DATA}/windows/chunk2/fps2"


def cut(tid):
    cap = cv2.VideoCapture(f"{SRC}/{tid}.mp4")
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    for k in range(len(frames) // 4):
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(f"{DST}/{tid}_{k}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 2, (w, h))
        for f in frames[4 * k: 4 * k + 4]: vw.write(f)
        vw.release()
    return len(frames)


def main():
    tiles = json.load(open(f"{DATA}/windows/tiles_w8.json"))["windows"]["8"]
    tiles.sort(key=lambda t: (t["name"], t["start_s"]))
    ids = [t["id"] for t in tiles if os.path.exists(f"{SRC}/{t['id']}.mp4")]
    os.makedirs(DST, exist_ok=True)
    with Pool(64) as p:
        n = p.map(cut, ids, chunksize=16)
    json.dump({"tiles": ids}, open(f"{DATA}/windows/streams.json", "w"))
    print(len(ids), "tiles;", sum(x // 4 for x in n), "2 s chunks; frames per tile", min(n), "-", max(n))


def rvs_one(args):
    orig, path, sub, step = args                 # step: stored frames per 2 s (RVS-Ego 1 fps: 2; LVBench 0.5 fps: 1)
    import numpy as np
    arr = np.load(path, mmap_mode="r")
    per = 16 * step
    n = len(arr) // per
    for k in range(n):
        vw = cv2.VideoWriter(f"{DATA}/windows/{sub}/{orig}_{k}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 0.5, (320, 192))
        for f in arr[per * k: per * (k + 1): step]: vw.write(cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2BGR))
        vw.release()
    return orig, n


def rvs():
    import random
    rv = f"{DATA}/rvs"
    os.makedirs(f"{DATA}/windows/rvs32", exist_ok=True)
    origs = sorted(f[:-4] for f in os.listdir(f"{rv}/frames"))
    with Pool(10) as p:
        n = dict(p.map(rvs_one, [(o, f"{rv}/frames/{o}.npy", "rvs32", 2) for o in origs]))
    ses = json.load(open(f"{rv}/sessions.json")); qa = json.load(open(f"{rv}/test_qa_ego4d.json"))
    rng = random.Random(0)
    out = {o: {"chunks": n[o], "questions": []} for o in origs}
    for q in qa:
        o = ses[q["video_id"]]["orig"]
        out[o]["questions"].append((ses[q["video_id"]]["end"] + rng.uniform(0, 270), q["question"]))
    for o in out: out[o]["questions"].sort()
    json.dump(out, open(f"{DATA}/windows/rvs_sessions.json", "w"))
    print({o[:8]: (v["chunks"], len(v["questions"])) for o, v in out.items()})


MC_TAIL = "\nAnswer with the option's letter from the given choices directly."     # as ../lvbench/pilot.py


def lvbench():
    lv = f"{DATA}/lvbench"
    os.makedirs(f"{DATA}/windows/lvb32", exist_ok=True)
    keys = sorted(f[:-4] for f in os.listdir(f"{lv}/frames"))
    with Pool(24) as p:
        n = dict(p.map(rvs_one, [(k, f"{lv}/frames/{k}.npy", "lvb32", 1) for k in keys]))
    out = {k: {"chunks": n[k], "questions": []} for k in keys}
    for q in json.load(open(f"{lv}/questions.json")):
        out[q["key"]]["questions"].append((q["T"], q["question"] + MC_TAIL, q["uid"], q["answer"]))
    for k in out: out[k]["questions"].sort()
    json.dump(out, open(f"{DATA}/windows/lvb_sessions.json", "w"))
    print(len(out), "videos,", sum(n.values()), "chunks,", sum(len(v["questions"]) for v in out.values()), "questions")


if __name__ == "__main__":
    import sys
    {"rvs": rvs, "lvbench": lvbench}.get((sys.argv[1:] or [""])[0], main)()
