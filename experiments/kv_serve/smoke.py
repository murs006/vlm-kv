"""Smoke test of one vLLM server for the KV setups: a fixed sequence of RVS-Ego requests that exercises a cold
request, a GPU prefix hit, eviction by other sessions, a return (CPU-tier or encoder-tier hit) and a slid window.
Prints, per request: latency, prompt and cached tokens, the answer and the top first-token logprobs, plus the server's
cache counters after it. Exact setups must give the same answers as recompute.

usage: python smoke.py --port 8301 --tag stock --out results/smoke.jsonl
"""
import argparse, json, os, re, time, urllib.request

DATA = os.environ.get("DATA_DIR", os.path.expanduser("~/vlm-kv-data/data"))


def post(port, body):
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def counters(port):
    txt = urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=30).read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not re.search(r"prefix_cache|offload|mm_cache|prompt_tokens_cached|ec_", line):
            continue
        name, val = line.rsplit(" ", 1)
        name = re.sub(r"\{.*\}", "", name)
        if name.endswith(("_bucket", "_created")):
            continue
        out[name] = out.get(name, 0) + float(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8301)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    a = ap.parse_args()
    ses = json.load(open(f"{DATA}/windows/rvs_sessions.json"))
    vids = sorted(ses)[:4]
    q = ["Does the video show the subject at home?", "Is the subject holding a tool?"]
    # (video index, first chunk, question index, what it exercises)
    seq = [(0, 0, 0, "cold"), (0, 0, 1, "gpu hit"), (1, 0, 0, "cold, other session"), (2, 0, 0, "cold, other"),
           (3, 0, 0, "cold, other"), (0, 0, 0, "return to session 0"), (0, 1, 0, "session 0, window slid by 1")]
    rows = []
    for v, lo, qi, what in seq:
        o = vids[v]
        content = [{"type": "text", "text": f"Camera smoke-{v}."}]
        content += [{"type": "video_url", "video_url": {"url": f"file://{DATA}/windows/rvs32/{o}_{k}.mp4"}}
                    for k in range(lo, lo + 28)]
        content += [{"type": "text", "text": f"{q[qi]} Answer briefly."}]
        body = {"model": a.model, "temperature": 0, "max_tokens": 16, "logprobs": True, "top_logprobs": 5,
                "mm_processor_kwargs": {"fps": 0.5}, "messages": [{"role": "user", "content": content}]}
        t = time.time()
        j = post(a.port, body)
        lat = time.time() - t
        u = j["usage"]
        first = j["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        row = dict(tag=a.tag, what=what, video=v, lo=lo, q=qi, lat=round(lat, 3), ptok=u["prompt_tokens"],
                   cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   answer=j["choices"][0]["message"]["content"],
                   top=[(x["token"], round(x["logprob"], 4)) for x in first], counters=counters(a.port))
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "counters"}), flush=True)
    print(json.dumps(rows[-1]["counters"], indent=0))
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
