"""Replay many cameras or long-memory sessions in real time against a running vLLM server (stock API).

Each client plays its own stream of UCF-Crime footage (consecutive 8 s tiles from a random start, 2 fps, 320x240,
86 tokens per second). A request carries the client's context as consecutive video chunks since its anchor, plus a
question, so stock vLLM can reuse KV through its prefix cache when the chunks are unchanged. A per-client text prefix
keeps clients that replay the same footage from sharing KV.

  camera   a question every --period s that must see at least the last --window W s. Chunks are as long as the
           period (2 or 8 s).
  session  questions at random (Poisson, --rate per minute) that must see at least the last --memory tokens (86 per
           second of video), in 8 s chunks.
  rvs      long-memory sessions (chunks.py rvs / lvbench): client c replays video c mod N from a random point at
           least 15 min in, 0.5 fps, 320x192, 32 s chunks (551 tokens); it asks that video's real questions at their
           times and must see at least the last 15 min (28 chunks, about 15.5K tokens). --sessions picks the task:
           rvs_sessions.json (RVS-Ego, yes/no, answered briefly) or lvb_sessions.json (LVBench, multiple choice:
           the question carries its options and uid and is answered with one letter).
  With KV reuse the context grows from an anchor (a sliding window would change the prefix every time): it starts
  at the minimum, grows by the new chunks, and re-anchors to the minimum when it would exceed --reanchor times it.

  --sliding  no reuse: every question carries exactly the minimum (the last W s, or the last --memory tokens).
  --mix      clients split across configurations, e.g. "fps2:alert:0.5,fps0.5:alert:0.25,fps2:detailed:0.25"
             (frame variant of the 8 s clips : alert or detailed description : share of clients); for testing
             whether profiles of each configuration alone predict a mixed server.

--answers PATH  also write one JSON line per request in the window: client, video, question, chunk range, latency,
           cached tokens, the answer and the top-5 first-token logprobs (accuracy under load, joined with the labels
           later).

Open loop: requests go out at their scheduled times whether or not earlier ones finished. Reported over the window
[warmup, warmup + duration): offered rate, share finished within --deadline s of the window's end, latency
percentiles (from the scheduled time), prompt and cached tokens, GPU busy (NVML), and the server's prefix-cache
counters over the window; with --server-pid, CPU cores used by the server's processes.

usage: python replay.py --port 8200 --model Qwen/Qwen3-VL-2B-Instruct --mode camera --clients 300 --period 8 \
           --window 32 --gpu 0 --tag lru --out results/H200/camera.jsonl
"""
import argparse, asyncio, json, os, random, re, threading, time
import aiohttp
import numpy as np

QUESTION = ("You are monitoring a security camera. Is anything unusual or dangerous happening? "
            "Answer yes or no, then one short sentence.")
SESSION_Q = "What has happened in this video so far? Answer briefly."
DETAILED = "Describe in detail what happens in this video, including the people, objects, and actions over time."
FPS = {"fps2": 2, "fps0.5": 0.5}


def chunk_files(a, variant="fps2"):
    data = a.data_dir
    tiles = json.load(open(f"{data}/windows/streams.json"))["tiles"]
    if a.chunk == 8:
        return [f"{data}/windows/tile_w8/{variant}/{t}.mp4" for t in tiles]
    return [f"{data}/windows/chunk2/fps2/{t}_{k}.mp4" for t in tiles for k in range(4)]


def schedule(a, rng, rvs=None):
    """(time, client, first chunk, end chunk[, question]) for every request in [0, T)."""
    T = a.warmup + a.duration
    ev = []
    if a.mode == "rvs":
        origs = sorted(rvs)
        m = 28                                                      # at least the last 15 min (28 x 32 s)
        for c in range(a.clients):
            o = origs[c % len(origs)]
            hi = rvs[o]["chunks"] * 32 - T - 64
            s0 = rng.uniform(900, max(901, hi))
            anchor = None
            for qq in rvs[o]["questions"]:
                tq = qq[0]
                t = tq - s0
                if not 0 <= t < T: continue
                end = int((s0 + t) // 32)
                if a.sliding or anchor is None: anchor = end - m
                elif end - anchor > a.reanchor * m: anchor = end - m
                ev.append((t, c, anchor, end, tuple(qq)))
        ev.sort(key=lambda e: e[0])
        return ev
    if a.mode == "camera":
        per, w = a.period // a.chunk, a.window // a.chunk           # in chunks
        for c in range(a.clients):
            t, end, anchor = rng.uniform(0, a.period), w, 0
            while t < T:
                if a.sliding: anchor = end - w
                elif end - anchor > a.reanchor * w: anchor = end - w
                ev.append((t, c, anchor, end)); t += a.period; end += per
    else:
        mem = int(round(a.memory / 86 / a.chunk))                   # minimum memory in chunks
        for c in range(a.clients):
            t, anchor = rng.exponential(60 / a.rate), 0
            while t < T:
                end = mem + int(t / a.chunk)
                if a.sliding: anchor = end - mem
                elif end - anchor > a.reanchor * mem: anchor = end - mem
                ev.append((t, c, anchor, end)); t += rng.exponential(60 / a.rate)
    ev.sort()
    return ev


def nvml_sampler(gpu, stop, out, server_pid=0):
    """GPU busy (%) and, if server_pid is given, CPU cores used by the server's process tree, every 0.5 s."""
    import pynvml, psutil
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
    procs, last = {}, 0
    while not stop.is_set():
        cores = None
        if server_pid:
            if time.time() - last > 10:                        # refresh the process list now and then
                try:
                    root = psutil.Process(server_pid)
                    for p in [root] + root.children(recursive=True):
                        if p.pid not in procs: procs[p.pid] = p; p.cpu_percent(None)
                except psutil.Error: pass
                last = time.time()
            cores = 0.0
            for pid, p in list(procs.items()):
                try: cores += p.cpu_percent(None) / 100
                except psutil.Error: procs.pop(pid)
        out.append((time.time(), pynvml.nvmlDeviceGetUtilizationRates(h).gpu, cores)); time.sleep(0.5)


async def counters(session, port):
    try:
        async with session.get(f"http://localhost:{port}/metrics") as r:
            txt = await r.text()
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not re.search(r"prefix_cache|offload|preempt|kv_cache_usage", line): continue
        name, _, val = line.rpartition(" ")
        name = re.sub(r'\{.*\}', '', name)
        try: out[name] = out.get(name, 0.0) + float(val)
        except ValueError: pass
    return out


async def main(a):
    rng = np.random.default_rng(a.seed)
    mix = [(v, t, float(f)) for v, t, f in (g.split(":") for g in a.mix.split(","))] if a.mix else \
          [("fps2", "alert" if a.mode == "camera" else "session", 1.0)]
    bounds = np.cumsum([f for _, _, f in mix]) / sum(f for _, _, f in mix) * a.clients
    group = {c: int(np.searchsorted(bounds, c, side="right")) for c in range(a.clients)}
    files = {v: chunk_files(a, v) for v in {v for v, _, _ in mix}}
    start = {c: int(rng.integers(len(files[mix[0][0]]))) for c in range(a.clients)}
    rvs = json.load(open(f"{a.data_dir}/windows/{a.sessions}")) if a.mode == "rvs" else None
    cdir = "lvb32" if a.sessions.startswith("lvb") else "rvs32"
    if rvs:
        origs = sorted(rvs)
        mix = [("rvs", "rvs", 1.0)]; group = {c: 0 for c in range(a.clients)}
        files = {"rvs": None}
    ev = schedule(a, rng, rvs)
    res = []
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=a.warmup + a.duration + a.deadline + 120)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        async def one(t_sched, c, lo, hi, qq=None):
            text = qq[1] if qq else None
            mc = qq is not None and len(qq) == 4                    # LVBench: (time, question + options, uid, answer)
            v, task, _ = mix[group[c]]
            if task == "rvs":
                o = origs[c % len(origs)]
                # Per-client media ids: several clients replay the same video (RVS-Ego has 10), and vLLM keys its
                # media, encoder and EC caches by content, which would share work real users could not share
                vids = [{"type": "video_url", "video_url": {"url": f"file://{a.data_dir}/windows/{cdir}/{o}_{k}.mp4"},
                         "uuid": f"{a.tag}-{c}-{o}-{k}"} for k in range(lo, hi)]
            else:
                fl = files[v]
                vids = [{"type": "video_url", "video_url": {"url": "file://" + fl[(start[c] + k) % len(fl)]}}
                        for k in range(lo, hi)]
            q, mt = {"alert": (QUESTION, a.max_tokens), "session": (SESSION_Q, a.max_tokens),
                     "detailed": (DETAILED, 512), "rvs": (text, 1) if mc else (f"{text} Answer briefly.", 16)}[task]
            body = {"model": a.model, "temperature": 0, "max_tokens": mt,
                    **({"logprobs": True, "top_logprobs": 5} if a.answers else {}),
                    "mm_processor_kwargs": {"fps": 0.5 if task == "rvs" else FPS[v]},
                    "messages": [{"role": "user", "content": [{"type": "text", "text": f"Camera {a.tag}-{c}."}]
                                  + vids + [{"type": "text", "text": q}]}]}
            if task == "session": body.update(min_tokens=mt, ignore_eos=True)
            if a.cache_salt: body["cache_salt"] = a.cache_salt          # opts in to sliding chunk KV
            t_send = time.time()
            try:
                async with s.post(f"http://localhost:{a.port}/v1/chat/completions", json=body) as r:
                    j = await r.json()
                u = j["usage"]
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                row = dict(t=t_sched, g=group[c], lag=t_send - (t0 + t_sched), lat=time.time() - (t0 + t_sched),
                           ptok=u["prompt_tokens"], cached=cached, n=hi - lo, otok=u["completion_tokens"])
                if a.answers:
                    ch = j["choices"][0]
                    lp = (ch.get("logprobs") or {}).get("content") or [{}]
                    row.update(c=c, video=origs[c % len(origs)] if task == "rvs" else None, q=text, lo=lo, hi=hi,
                               uid=qq[2] if mc else None, label=qq[3] if mc else None,
                               answer=ch["message"]["content"],
                               top=[(x["token"], x["logprob"]) for x in lp[0].get("top_logprobs", [])])
                res.append(row)
            except Exception as e:
                res.append(dict(t=t_sched, g=group[c], lat=None, err=str(e)[:200]))

        samples, stop = [], threading.Event()
        threading.Thread(target=nvml_sampler, args=(a.gpu, stop, samples, a.server_pid), daemon=True).start()
        t0 = time.time(); tasks = []; c0 = c1 = None
        for e in ev:
            t_sched = e[0]
            now = time.time() - t0
            if c0 is None and t_sched >= a.warmup: c0 = await counters(s, a.port)
            if t_sched > now: await asyncio.sleep(t_sched - now)
            tasks.append(asyncio.create_task(one(*e)))
        c1 = await counters(s, a.port)
        end_win = t0 + a.warmup + a.duration
        pending = [x for x in tasks if not x.done()]
        if pending: await asyncio.wait(pending, timeout=max(1, end_win + a.deadline - time.time()))
        stop.set()
    win = [r for r in res if a.warmup <= r["t"] < a.warmup + a.duration]
    n_off = sum(1 for e in ev if a.warmup <= e[0] < a.warmup + a.duration)
    ok = [r for r in win if r.get("lat") is not None]
    lat = np.array([r["lat"] for r in ok]) if ok else np.array([np.nan])
    gpu = [u for t, u, _ in samples if t0 + a.warmup <= t < end_win]
    cpu = [x for t, _, x in samples if t0 + a.warmup <= t < end_win and x is not None]
    ptok = sum(r["ptok"] for r in ok); cached = sum(r["cached"] or 0 for r in ok)
    out = dict(tag=a.tag, mode=a.mode, clients=a.clients, period=a.period, window=a.window, memory=a.memory,
               rate=a.rate, chunk=a.chunk, reanchor=a.reanchor, offered_per_s=n_off / a.duration, finished=len(ok) / max(1, n_off),
               errors=sum(1 for r in win if r.get("lat") is None),
               lat_p50=float(np.percentile(lat, 50)), lat_p95=float(np.percentile(lat, 95)),
               lat_p99=float(np.percentile(lat, 99)),
               lag_p95=float(np.percentile([r["lag"] for r in ok], 95)) if ok else None,
               prompt_tok=ptok / max(1, len(ok)), cached_share=cached / max(1, ptok),
               gpu_busy=float(np.mean(gpu)) if gpu else None, server_cores=float(np.mean(cpu)) if cpu else None,
               mix=a.mix, sliding=a.sliding,
               groups=[dict(cfg=":".join(map(str, mix[g])), clients=sum(1 for c in group if group[c] == g),
                            finished=sum(1 for r in ok if r["g"] == g) / max(1, sum(1 for e in ev if group[e[1]] == g
                                     and a.warmup <= e[0] < a.warmup + a.duration)),
                            lat_p95=float(np.percentile([r["lat"] for r in ok if r["g"] == g] or [np.nan], 95)),
                            out_tok=float(np.mean([r["otok"] for r in ok if r["g"] == g] or [np.nan])))
                       for g in range(len(mix))],
               server={k: c1.get(k, 0) - c0.get(k, 0) for k in c1} if c0 else {})
    print(json.dumps(out), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "a").write(json.dumps(out) + "\n")
    if a.answers:
        os.makedirs(os.path.dirname(a.answers) or ".", exist_ok=True)
        with open(a.answers, "a") as f:
            for r in win:
                f.write(json.dumps(dict(r, tag=a.tag, clients=a.clients, seed=a.seed)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR", os.path.expanduser("~/vlm-kv-data/data")))
    ap.add_argument("--mode", choices=["camera", "session", "rvs"], default="camera")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--clients", type=int, required=True)
    ap.add_argument("--period", type=int, default=8)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--memory", type=int, default=16000)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=0, help="chunk length, s (default: the period; 8 for sessions)")
    ap.add_argument("--max-tokens", type=int, default=0, help="default: 8 (camera), 50 (session); rvs mode: 16 (yes/no), 1 (multiple choice)")
    ap.add_argument("--warmup", type=float, default=0, help="default: 2W + 30 s (camera), memory/86 + 30 s (session), 300 s (rvs)")
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--deadline", type=float, default=20)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--sliding", action="store_true")
    ap.add_argument("--sessions", default="rvs_sessions.json", help="rvs mode: rvs_sessions.json or lvb_sessions.json")
    ap.add_argument("--cache-salt", default="", help="e.g. sliding_kv: opt in to common/vllm_ext/sliding_kv.py")
    ap.add_argument("--reanchor", type=float, default=0, help="default: 2 (camera), 1.5 (session)")
    ap.add_argument("--mix", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--answers", default="", help="per-request answers (JSON lines), appended")
    a = ap.parse_args()
    a.chunk = a.chunk or (a.period if a.mode == "camera" else 32 if a.mode == "rvs" else 8)
    a.max_tokens = a.max_tokens or (8 if a.mode == "camera" else 50)
    a.reanchor = a.reanchor or (2.0 if a.mode == "camera" else 1.5)
    a.warmup = a.warmup or (300 if a.mode == "rvs" else
                            a.reanchor * (a.window if a.mode == "camera" else a.memory / 86) + 30)
    asyncio.run(main(a))
