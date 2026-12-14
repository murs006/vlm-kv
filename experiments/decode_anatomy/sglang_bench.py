"""SGLang spot check for the decode anatomy: is the small-model decode step vLLM-specific?

Same cell definition as bench.py (B requests, L random context tokens, T generated tokens, greedy, ignore EOS),
sent to SGLang's native /generate endpoint. SGLang may stream several tokens per chunk, so the decode step is
measured from its token counter: (time of last chunk - time of first chunk) / (tokens between them), over the
middle 80% of each stream, median over requests.

usage: python sglang_bench.py --port P --B 16 --L 4096 [--T 256] [--reps 5] --out sglang.jsonl
"""
import argparse
import asyncio
import json
import random
import statistics as st
import time

import aiohttp


async def one(session, a, ids):
    body = {"input_ids": ids, "stream": True,
            "sampling_params": {"max_new_tokens": a.T, "min_new_tokens": a.T, "ignore_eos": True, "temperature": 0}}
    pts = []
    async with session.post(f"http://localhost:{a.port}/generate", json=body) as r:
        async for raw in r.content:
            line = raw.decode().strip()
            if line.startswith("data:") and line != "data: [DONE]":
                d = json.loads(line[5:])
                pts.append((time.perf_counter(), d["meta_info"]["completion_tokens"]))
    lo = [p for p in pts if p[1] >= a.T * 0.1]
    lo = [p for p in lo if p[1] <= a.T * 0.9]
    if len(lo) < 2 or lo[-1][1] == lo[0][1]:
        return None
    return (lo[-1][0] - lo[0][0]) / (lo[-1][1] - lo[0][1])


async def main(a):
    rng = random.Random(0)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        for i in range(a.reps + 1):
            prompts = [[rng.randint(1000, 30000) for _ in range(a.L)] for _ in range(a.B)]
            steps = [x for x in await asyncio.gather(*[one(s, a, p) for p in prompts]) if x]
            if i == 0:
                continue   # warmup
            r = {"engine": "sglang", "model": a.model, "B": a.B, "L": a.L, "T": a.T, "rep": i - 1,
                 "step_ms_p50": st.median(steps) * 1e3 if steps else None}
            print(json.dumps(r), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--B", type=int, required=True)
    p.add_argument("--L", type=int, required=True)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
