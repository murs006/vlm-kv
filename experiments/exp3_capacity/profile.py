"""Plan step C4: saturation throughput of one (model, task, window, frame variant) on a running vLLM server.

A closed loop keeps --concurrency requests in flight (each finished request is immediately replaced by the next
window). Warmup lasts at least --warmup s and one full turnover of the loop (--concurrency completions), so the
first, synchronized wave is over; the measured window lasts at least --duration s and two more turnovers. On a fast
GPU the time minimums decide; on a slow one (or for long answers) the turnovers do. Throughput = completions inside
the measured window / its length. It gives the upper bound on cameras
per GPU: cameras = windows/s x W (each camera sends one window every W seconds). Not a latency SLO; the
streaming validation (capacity.py) checks that later.

While it runs, it samples once per second: CPU use of the server's front-end processes (video decoding and
preprocessing happen there) and of the engine process, and GPU utilization (NVML), to see what binds.

usage: python profile.py --port P --model M --data-dir DATA --window 8 --variant fps2 --ptype alert \
           --server-pid PID --gpu 0 [--tag evs50] --out profile.jsonl
"""
import argparse
import asyncio
import glob
import json
import os
import random
import statistics as st
import threading
import time

import aiohttp
import psutil
import pynvml

ALERT = ("You are monitoring a security camera. Is anything unusual or dangerous happening? "
         "Answer yes or no, then one short sentence.")
DETAILED = ("Describe in detail what happens in this video, including the people, objects, "
            "and actions over time.")
PROMPTS = {"alert": (ALERT, 64), "detailed": (DETAILED, 512)}
FILE_FPS = {"fps0.5": 0.5, "fps1": 1, "fps2": 2, "fps4": 4, "dd50": 2, "dd25": 2, "up640": 2}


def sampler(a, stop, samples):
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(a.gpu)
    root = psutil.Process(a.server_pid)
    procs = {}
    while not stop.is_set():
        try:   # server processes can exit while we scan them
            for p in [root] + root.children(recursive=True):
                procs.setdefault(p.pid, p)
        except psutil.Error:
            pass
        cpu = collections_cpu(procs)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        samples.append({"t": time.time(), "gpu_util": u.gpu, **cpu})
        time.sleep(1.0)


def collections_cpu(procs):
    front, engine, other = 0.0, 0.0, 0.0
    for pid, p in list(procs.items()):
        try:
            c = p.cpu_percent(None)
            name = " ".join(p.cmdline())[:200]
        except psutil.Error:
            procs.pop(pid, None); continue
        if "EngineCore" in p.name() or "EngineCore" in name:
            engine += c
        elif "ApiServer" in p.name() or "APIServer" in p.name() or "vllm serve" in name:
            front += c
        else:
            other += c
    return {"cpu_frontend": front, "cpu_engine": engine, "cpu_other": other}


async def worker(a, session, videos, rng, state, done):
    text, max_tokens = PROMPTS[a.ptype]
    while not state["stop"]:   # requests still running at the end of the window are not counted
        v = videos[rng.randrange(len(videos))]
        body = {"model": a.model, "temperature": 0, "max_tokens": max_tokens,
                "mm_processor_kwargs": {"fps": FILE_FPS[a.variant]},
                "messages": [{"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": "file://" + v}}, {"type": "text", "text": text}]}]}
        t0 = time.time()
        try:
            async with session.post(f"http://localhost:{a.port}/v1/chat/completions", json=body) as r:
                d = await r.json()
            u = d["usage"]
            done.append((t0, time.time(), u["prompt_tokens"], u["completion_tokens"]))
        except Exception as e:
            done.append((t0, time.time(), None, repr(e)[:100]))


async def control(a, state, done, t_start):
    """Set the measured window: warmup until --warmup s and one turnover, then --duration s and two turnovers."""
    n_ok = lambda t: sum(1 for d in done if d[2] is not None and d[1] >= t)
    while True:
        await asyncio.sleep(0.5)
        now = time.time()
        dead = n_ok(t_start) == 0 and sum(1 for d in done if d[2] is None) >= 2 * a.concurrency   # server down
        if now - t_start > a.max_s or dead:   # safety cap; flagged in the output
            state.update(t_meas=state.get("t_meas", now), t_end=now, stop=True, capped=True); return
        if "t_meas" not in state:
            if now - t_start >= a.warmup and n_ok(t_start) >= a.concurrency:
                state["t_meas"] = now
        elif now - state["t_meas"] >= a.duration and n_ok(state["t_meas"]) >= 2 * a.concurrency:
            state.update(t_end=now, stop=True); return


async def main(a):
    videos = sorted(glob.glob(os.path.join(a.data_dir, "windows", a.subdir.format(W=a.window), a.variant, "*.mp4")))
    stop, samples = threading.Event(), []
    th = threading.Thread(target=sampler, args=(a, stop, samples), daemon=True)
    t_start = time.time()
    th.start()
    done, state = [], {"stop": False, "capped": False}
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await asyncio.gather(control(a, state, done, t_start),
                             *[worker(a, s, videos, random.Random(i), state, done) for i in range(a.concurrency)])
    stop.set(); th.join()
    t_meas, t_end = state["t_meas"], state["t_end"]
    if t_end <= t_meas:
        raise SystemExit(f"no measured window (server down?); {len(done)} requests, all failed")
    ok = [d for d in done if d[2] is not None and t_meas <= d[1] <= t_end]
    meas = [x for x in samples if t_meas <= x["t"] <= t_end]
    mean = lambda k: st.mean(x[k] for x in meas) if meas else float("nan")
    res = {"model": a.model, "ptype": a.ptype, "window_s": a.window, "variant": a.variant, "tag": a.tag,
           "gpu_name": a.gpu_name, "concurrency": a.concurrency, "warmup_s": t_meas - t_start, "duration_s": t_end - t_meas,
           "capped": state["capped"],
           "windows_per_s": len(ok) / (t_end - t_meas), "cameras_max": len(ok) / (t_end - t_meas) * a.window,
           "prompt_tok": st.median(d[2] for d in ok) if ok else None,
           "out_tok": st.median(d[3] for d in ok) if ok else None,
           "visual_tok_per_s": sum(d[2] for d in ok) / (t_end - t_meas),
           "latency_p50_s": st.median(d[1] - d[0] for d in ok) if ok else None,
           "errors": sum(1 for d in done if d[2] is None), "gpu_util": mean("gpu_util"),
           "cpu_frontend_pct": mean("cpu_frontend"), "cpu_engine_pct": mean("cpu_engine")}
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--variant", default="fps2", choices=list(FILE_FPS))
    p.add_argument("--subdir", default="w{W}", help="window directory under DATA/windows/, e.g. nest_w{W}")
    p.add_argument("--ptype", choices=list(PROMPTS), default="alert")
    p.add_argument("--concurrency", type=int, default=256)
    p.add_argument("--warmup", type=float, default=15, help="minimum warmup, s (also one turnover)")
    p.add_argument("--duration", type=float, default=60, help="minimum measured window, s (also two turnovers)")
    p.add_argument("--max-s", type=float, default=3600, help="safety cap on warmup + window; flagged as capped")
    p.add_argument("--server-pid", type=int, required=True)
    p.add_argument("--gpu", type=int, required=True, help="physical GPU index (for NVML)")
    p.add_argument("--gpu-name", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
