"""Decode microbenchmark against a running vLLM server (plan step C1; also used by the A2 tooling check).

B requests, each with a context of L random text tokens (dense decode cost depends only on shapes; an earlier real-video
run gave the same step, 2.12 ms for Qwen3-VL-2B at one stream), all generating exactly T tokens. Requests are submitted together, so
after prefill the engine runs ~T decode-only steps with batch B. Every streamed token is timestamped.

With --profile, the server's profiler (vLLM --profiler-config) is started once every request has produced its
first token (prefill is over) and stopped before the first request finishes, so the trace holds only steady
decode steps at batch B.

--mixed gives each request a length drawn uniformly from [L/4, L] (same mean context ≈ 5L/8), to test
heterogeneous batches.

usage: python bench.py --port P --model M --B 16 --L 4096 [--T 256] [--reps 5] [--profile] [--out res.jsonl]
Output: one JSON line per rep with the median inter-token gap (= decode step as the client sees it).
"""
import argparse
import asyncio
import json
import random
import statistics as st
import time

import aiohttp


async def one(session, a, ids, stamps, first_evt, n_first):
    body = {"model": a.model, "prompt": ids, "max_tokens": a.T, "min_tokens": a.T, "ignore_eos": True,
            "temperature": a.temperature, "top_p": a.top_p, "stream": True}
    t0 = time.perf_counter()
    async with session.post(f"http://localhost:{a.port}/v1/completions", json=body) as r:
        async for raw in r.content:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                if json.loads(line[5:])["choices"][0].get("text") is not None:
                    stamps.append(time.perf_counter())
                    if len(stamps) == 1:
                        n_first[0] += 1
                        if n_first[0] == a.B:
                            first_evt.set()
    return t0


async def rep(a, session, rng, profile):
    lens = [rng.randint(a.L // 4, a.L) if a.mixed else a.L for _ in range(a.B)]
    prompts = [[rng.randint(1000, 30000) for _ in range(n)] for n in lens]
    stamps = [[] for _ in range(a.B)]
    first_evt, n_first = asyncio.Event(), [0]
    tasks = [asyncio.create_task(one(session, a, p, s, first_evt, n_first)) for p, s in zip(prompts, stamps)]
    if profile:
        await first_evt.wait()
        await asyncio.sleep(0.05)
        await session.post(f"http://localhost:{a.port}/start_profile")
        t_prof = time.perf_counter()
        await asyncio.sleep(a.profile_s)
        await session.post(f"http://localhost:{a.port}/stop_profile")
    await asyncio.gather(*tasks)
    # steady decode: drop the first and last 10% of each stream (ramp-up / requests finishing)
    gaps = []
    for s in stamps:
        k = len(s) // 10
        gaps += [y - x for x, y in zip(s[k:-k - 1], s[k + 1:-k])]
    res = {"model": a.model, "B": a.B, "L": a.L, "mixed": a.mixed, "T": a.T, "tag": a.tag,
           "step_ms_p50": st.median(gaps) * 1e3, "step_ms_mean": st.mean(gaps) * 1e3,
           "step_ms_p95": sorted(gaps)[int(.95 * len(gaps))] * 1e3, "profiled": profile}
    if profile:
        res["profile_window_s"] = a.profile_s
    return res


async def main(a):
    rng = random.Random(0)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await rep(a, s, rng, False)  # warmup
        out = open(a.out, "a") if a.out else None
        for i in range(a.reps):
            r = await rep(a, s, rng, a.profile and i == a.reps - 1)
            r["rep"] = i
            print(json.dumps(r), flush=True)
            if out:
                out.write(json.dumps(r) + "\n"); out.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--B", type=int, required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--profile", action="store_true", help="profile the last rep's steady decode")
    p.add_argument("--profile-s", type=float, default=0.25, help="profiling window, seconds")
    p.add_argument("--tag", default="default")
    p.add_argument("--out")
    asyncio.run(main(p.parse_args()))
