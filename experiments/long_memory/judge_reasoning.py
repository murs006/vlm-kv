"""Text-only check of reasoning.py output: which answer does the model's reasoning support, before its final line?
The judge sees the question and the reasoning with the final "Answer:" line removed, never the label or the video.
Returns {"supports": "yes" | "no" | "unclear"}. Then each answer falls in one bin:
  reasoning supports the label and the final answer matches the label   -> reasoned, right
  reasoning supports the label, final answer is the other one           -> right reasoning, wrong answer
  reasoning supports the wrong answer, final answer matches the label   -> wrong reasoning, right answer (lucky)
  reasoning supports the wrong answer and the final answer follows it   -> reasoned, wrong
  reasoning unclear                                                     -> no committed reasoning (a guess)
Whether the description is true to the video is not checked here (needs the frames).

usage: JUDGE_URL=... JUDGE_API_KEY=... python judge_reasoning.py results/reason_2B.jsonl results/reason_8B.jsonl
"""
import json, os, re, sys, time, urllib.request
from collections import Counter

URL = os.environ.get("JUDGE_URL", "https://api.example.com/v1/chat/completions")    # any OpenAI-compatible endpoint
JUDGE = os.environ.get("JUDGE_MODEL", "deepseek-v4-flash")
PROMPT = ("A video model was asked a yes/no question about a video and wrote the reasoning below (its final answer "
          "line has been removed). Based only on this reasoning, which answer does it support? Say \"unclear\" if the "
          "reasoning does not commit to either answer, contradicts itself, or says it cannot tell.\n\n"
          "Question: {q}\n\nReasoning:\n{r}\n\nReply with JSON only: {{\"supports\": \"yes\" | \"no\" | \"unclear\"}}")


def call(key, q, r):
    body = {"model": JUDGE, "temperature": 0, "max_tokens": 2000, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": PROMPT.format(q=q, r=r)}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "curl/8.5.0"})
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                text = json.load(f)["choices"][0]["message"]["content"] or ""
            m = re.search(r'"supports"\s*:\s*"(yes|no|unclear)"', text)
            if m: return m.group(1)
        except Exception:
            time.sleep(3)
    return None


def strip_answer(text):
    return re.sub(r"\**\s*answer\s*:\s*\**\s*(yes|no)\b.*$", "", text.strip(), flags=re.I | re.S).strip()


def main():
    key = os.environ["JUDGE_API_KEY"]
    for path in sys.argv[1:]:
        out = path.replace(".jsonl", ".judged.jsonl")
        done = {json.loads(l)["qid"]: json.loads(l) for l in open(out)} if os.path.exists(out) else {}
        rows = [json.loads(l) for l in open(path)]
        with open(out, "a") as f:
            for r in rows:
                if r["qid"] in done and done[r["qid"]].get("supports"): continue
                r["supports"] = call(key, r["q"], strip_answer(r["text"]))
                done[r["qid"]] = r
                f.write(json.dumps(r) + "\n"); f.flush()
        rows = list(done.values())
        print(f"== {rows[0]['model'].split('/')[-1]} ({len(rows)} questions)")
        for t in ("Order", "Whether", ""):
            c = Counter()
            for r in rows:
                if not r["type"].startswith(t): continue
                y, a, s = r["label"], r["answer"], r["supports"]
                if a is None: c["no final answer"] += 1; continue
                if s not in ("yes", "no"): c["reasoning unclear, answer right" if a == y else "reasoning unclear, answer wrong"] += 1; continue
                s = int(s == "yes")
                c[{(1, 1): "reasoned, right", (1, 0): "right reasoning, wrong answer",
                   (0, 1): "wrong reasoning, right answer", (0, 0): "reasoned, wrong"}[(s == y, a == y)]] += 1
            n = sum(c.values())
            print(f"  {t or 'all':8s} n={n:3d} acc={sum(r['answer'] == r['label'] for r in rows if r['type'].startswith(t)) / n:.2f} | "
                  + "; ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
