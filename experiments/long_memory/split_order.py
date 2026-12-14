"""Split each RVS-Ego order question ("did A happen before B?") into its two events with a text-only LLM, for
order_parts.py: DeepSeek-V4-Flash on an OpenAI-compatible endpoint (JUDGE_URL, JUDGE_API_KEY), or (--local, used on 2026-11-23)
Qwen3-VL-8B-Instruct in vLLM with text input only. For each question it returns
  q_a, q_b   "did A happen?" and "did B happen?" in the question's own wording and point of view
  q_rev      the same question with the two events swapped, so that its answer is the opposite one when A and B each
             happen once
  issue      "none" | "state" (an event is a state that may hold throughout, e.g. "is the pan on the stove")
             | "repeated" (an event is likely to happen many times, e.g. "stir the mixture")
             | "vague" | "other"; judged from the text only
The LLM never sees the label or the video. Output: results/order_split.jsonl (one line per question, resumable).

usage: JUDGE_URL=... JUDGE_API_KEY=... python split_order.py [--limit N]
       CUDA_VISIBLE_DEVICES=0 python split_order.py --local [--limit N]
"""
import argparse, json, os, re, time, urllib.request
from accuracy import questions

URL = os.environ.get("JUDGE_URL", "https://api.example.com/v1/chat/completions")    # any OpenAI-compatible endpoint
MODEL = os.environ.get("JUDGE_MODEL", "deepseek-v4-flash")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "order_split.jsonl")
PROMPT = """Below is a yes/no question about the temporal order of two events in a first-person video ("I" is the camera wearer).

Question: {q}

Do four things:
1. Write "q_a": a yes/no question asking only whether the FIRST-mentioned event happened in the video.
2. Write "q_b": a yes/no question asking only whether the SECOND-mentioned event happened in the video.
3. Write "q_rev": the same order question with the two events swapped and the same order word kept, so that if each
   event happens exactly once, q_rev has the opposite answer to the original. Example: "Did I wash the cup before
   drying my hands?" -> "Did I dry my hands before washing the cup?"; "Was X done after Y?" -> "Was Y done after X?".
4. Write "issue": "state" if either event is a state or condition that may hold for a long time rather than a single
   action (e.g. "the pan is on the stove", "I am wearing gloves"); otherwise "repeated" if either event is an action
   likely to be done many times in such a video (e.g. "stir the mixture", "take a block"); otherwise "vague" if an
   event is too vague to locate in time; otherwise "none".

Keep the question's wording, point of view ("I", "the woman") and tense. Start q_a and q_b with "In the video, did",
"Did", "Was" or "Is" as fits. Reply with JSON only:
{{"q_a": "...", "q_b": "...", "q_rev": "...", "issue": "none" | "state" | "repeated" | "vague" | "other"}}"""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except json.JSONDecodeError: return None
    if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("q_a", "q_b", "q_rev", "issue")): return None
    d["issue"] = d["issue"].strip().lower()
    return d


def local(qs):
    from vllm import LLM, SamplingParams
    llm = LLM("Qwen/Qwen3-VL-8B-Instruct", gpu_memory_utilization=0.5, max_model_len=4096,
              limit_mm_per_prompt={"image": 0, "video": 0}, disable_log_stats=True)
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(q=q["q"])}] for q in qs],
                    SamplingParams(max_tokens=400, temperature=0), use_tqdm=False)
    return [parse(o.outputs[0].text) for o in outs]


def call(key, q):
    body = {"model": MODEL, "temperature": 0, "max_tokens": 3000, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": PROMPT.format(q=q)}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "curl/8.5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                text = json.load(f)["choices"][0]["message"]["content"] or ""
            d = parse(text)
            if d: return d
        except Exception as e:
            print("retry", attempt, type(e).__name__, str(e)[:100], flush=True)
            time.sleep(3)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    qs = [q for q in questions() if q["type"].startswith("Order")][: a.limit or None]
    done = {json.loads(l)["qid"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [q for q in qs if q["qid"] not in done]
    if a.local:
        res = local(todo)
    else:
        key = os.environ["JUDGE_API_KEY"]
        res = (call(key, q["q"]) for q in todo)
    with open(OUT, "a") as f:
        for q, d in zip(todo, res):
            if d is None:
                print("failed", q["qid"], flush=True); continue
            f.write(json.dumps(dict(qid=q["qid"], q=q["q"], splitter="qwen3-vl-8b" if a.local else MODEL,
                                    **{k: d[k] for k in ("q_a", "q_b", "q_rev", "issue")})) + "\n")
            f.flush()
    print("done", len(qs), "questions;", sum(1 for _ in open(OUT)), "in", OUT)


if __name__ == "__main__":
    main()
