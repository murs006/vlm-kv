# Long visual memory: does a small VLM answer better with more history, and are its yes/no answers real?

**Questions.** (1) On a long-memory workload (egocentric assistant, RVS-Ego), how much does keeping the last 15 min of
video help Qwen3-VL-2B/8B over the last few seconds? This decides how much KV a session is worth keeping
(`../kv_serve`). (2) Are the yes/no accuracies real, or do the models guess?

**Data.** RVS-Ego from Hugging Face `IVGSZ/VStream-QA` (vstream-realtime: `rvs_ego.json`, `test_qa_ego4d.json`,
`ego4d_frames/`), in `$ROOT/data/rvs`; `prep.py` builds one 320×192 frame array per Ego4D video and CLIP embeddings.
The raw `ego4d_frames/` were deleted after that (2026-11-16); re-download them only to rebuild at another resolution.
10 videos of 50–60 min; 736 yes/no questions (409 "order": "did A happen before B?", 59% yes; 327 "did X happen",
44% yes). Each question is asked at the end of its evidence interval; 395/409 order questions have all their evidence
in the last 15 min.

## 1. Accuracy vs. history (`accuracy.py`, first-token P(yes), threshold 0.5; CIs: bootstrap over the 10 videos)

| Frames | Tokens | 2B acc | 8B acc | 8B vs. last 16 s [95% CI] |
|---|---|---|---|---|
| last 16 s | 593 | 0.636 | 0.674 | |
| last 64 s | 2.3K | 0.659 | 0.685 | +0.011 [−0.017, +0.041] |
| 64 spread over the session | 2.3K | 0.655 | 0.702 | +0.029 [+0.005, +0.060] |
| last 15 min, 0.5 fps | 15.2K | 0.660 | 0.720 | +0.046 [+0.013, +0.083] |
| last 15 min, 1 fps | 30.3K | 0.667 | 0.701 | +0.027 [−0.014, +0.063] |

On "did X happen" questions alone, 591 vs. 14.6K tokens is a tie: 2B +0.021 [−0.015, +0.049], 8B +0.028 [−0.031,
+0.088]. The overall gain comes mostly from order questions, which are largely guessed (below).

## 2. Guessing and label checks (2026-11-16)

- **Order questions sit at the always-yes rate:** 15 min gives the 2B 0.56 and the 8B 0.62 vs. 0.59 for always "yes";
  the 2B says yes to 72% of them and 42% of its P(yes) are between 0.3 and 0.7.
- **About a third of answers change with the frames shown** (same question, six frame sets): 32–39% flip, and the
  15-min answer of those is right 49–68% of the time. Stable answers: "did X happen" 89% (2B) / 93% (8B) right; order
  60% / 66% right, i.e. a consistent lean to "yes".
- **Labels are noisy.** Both models confidently contradict the label on 32 questions (4%). Of 10 checked against the
  frames: 3 labels clearly wrong (e.g. "any cooking appliances being used?" = No while the stove is in use), 6
  ambiguous or not visible (e.g. "use of a woodworking planer?" where only sanding blocks and scrapers appear), 1 model
  error.

## 3. Answers with reasoning (`reasoning.py`, 120 questions: 60 order + 60 "did X happen", last 15 min at 0.5 fps)

The model describes what it sees and reasons, then ends with "Answer: yes/no".

| | 2B order | 2B did-X | 8B order | 8B did-X |
|---|---|---|---|---|
| First-token accuracy (same questions) | 0.55 | 0.80 | 0.62 | 0.90 |
| With reasoning (no answer counts wrong) | 0.42 | 0.72 | 0.62 | 0.85 |
| No final answer (looped to 400 tokens) | 20 | 8 | 4 | 0 |
| Accuracy where it answered | 0.62 | 0.83 | 0.66 | 0.85 |

Reading of all 120 8B traces (by hand; the automatic judge `judge_reasoning.py` was not run, endpoint down):
- **Did X happen:** the final answer follows the stated observation in all 60; the 9 errors are misperceptions or a
  hedge ("not clearly identifiable as a watch… so no"). The answers follow the question's framing: it says the person
  climbs a ladder in one order question and "no ladder" when asked directly.
- **Order, ill-posed (21 of 56 answered):** one "event" is a state from the start or not shown ("was the tablet in my
  hand before I used it?"). The reasoning says "already there" or "not shown" and the yes/no follows a convention:
  16/21 right without establishing an order; two contradict their own reasoning.
- **Order, real "A then B" claims (35):** 21 right (60%; always-yes on this sample 62%). Some are grounded (two checked
  against frames: onions cut 5:50–7:35 then oil poured ~8:25; magazine, then coffee maker), some invented (timestamps
  like "00:00:03" in a 15-min clip; one trace says no planer is ever used, another on the same video says the planer
  comes after scraping).

**So:** "did X happen" accuracy measures perception (with noisy labels); order-question accuracy mostly measures a yes
bias and ill-posed items, and cannot show whether history helps. 2B reasoning often loops (23% no answer).

## 4. Balanced accuracy and a judge sample (2026-11-18)

Balanced accuracy (mean of the hit rates on yes- and no-labeled questions; always "yes" scores 0.50):

| | 2B, last 16 s | 2B, 15 min | 8B, last 16 s | 8B, 15 min |
|---|---|---|---|---|
| Order (409) | 0.52 | 0.52 | 0.56 | 0.59 |
| Did X happen (327) | 0.75 | 0.79 | 0.80 | 0.85 |

`judge_reasoning.py` (DeepSeek-V4-Flash, text only) on 30 order + 30 "did X happen" traces per model
(`results/judged_sample_*.jsonl`, seed 0). The judge sees the reasoning without its final line and says which answer
it supports; it cannot check the reasoning against the video.

| | 8B order | 8B did-X | 2B order | 2B did-X |
|---|---|---|---|---|
| Accuracy (no answer = wrong) | 0.67 | 0.90 | 0.50 | 0.70 |
| Always "yes" on the same questions | 0.67 | | 0.67 | |
| Answer follows the reasoning: right / wrong | 17 / 6 | 27 / 3 | 15 / 6 | 21 / 3 |
| Reasoning unclear or against the answer | 4 | 0 | 1 | 0 |
| No final answer | 3 | 0 | 8 | 6 |

Answers follow the reasoning in both types. On order questions the reasoning is consistent but often not grounded
(hand reading, section 3), and accuracy equals always "yes" (the 8B says yes to 23 of 27). Use "did X happen" as the
metric.

## 5. Order questions asked in parts (`order_parts.py`, `order_stats.py`, 2026-11-23)

Each order question ("did A happen before B?", label y) is split into "did A happen?", "did B happen?" and the
reverse question (B and A swapped, label 1 − y), all asked with the last 15 min at 0.5 fps, first-token P(yes):
separately, or as one conversation (A, the model's answer, B, its answer, then the order question). A pair (the
question and its reverse) counts as right only if both answers are right: always "yes" scores 0, coin flips 0.25.

Splits: the API judge was unavailable, so Qwen3-VL-8B wrote them from the text alone
(`split_order.py --local`); an independent reviewer (Claude Opus) checked all 409, fixed 104 (in 42 of 86 "after"
questions the 8B's reverse had the same meaning as the original) and flagged each question from its text: 97 have a
state as an event ("was I sitting on the couch before…"), 281 an action likely repeated in the video ("take a block
from the tower"), 8 are vague, only 23 have two one-off events. Five are not order questions ("does the scraping
happen outdoors?") and are dropped. For repeated events and states the reverse label 1 − y may be wrong (both orders
can be true), and for y = 0 one event may never have happened; the subset where the model says both events happened
(by its own answers, not ground truth) is the most meaningful. Controls: the original question reworded in the reverse's style ("In the video, did I …",
from the same reviewer), and every question asked with no video. The plain original asked alone reproduces
`accuracy.py` (409 questions: no answer flips for the 8B, 2 for the 2B, max |dP(yes)| 0.06).

Pairs right [95% CI, bootstrap over videos]; in brackets the share of questions where the model commits to an order
(opposite answers to the question and its reverse) and, of those, the share in the right order (chance 0.5):

| 404 order questions | 8B | 2B |
|---|---|---|
| Separate prompts | 0.34 [0.25, 0.43] (0.49; 0.68) | 0.25 [0.16, 0.31] (0.43; 0.57) |
| One conversation (A, B, then the order) | 0.39 [0.33, 0.44] (0.61; 0.64) | 0.28 [0.21, 0.36] (0.48; 0.57) |
| Text only, no video | 0.21 [0.18, 0.25] (0.38; 0.56) | 0.23 [0.18, 0.30] (0.41; 0.57) |
| **Said yes to both "did A" and "did B"** | n = 280 | n = 194 |
| Separate prompts | 0.32 [0.25, 0.41] (0.42; 0.75 [0.64, 0.85]) | 0.16 [0.08, 0.23] (0.21; 0.80) |
| One conversation | 0.41 [0.38, 0.46] (0.60; 0.69 [0.63, 0.76]) | 0.23 [0.16, 0.28] (0.29; 0.79) |
| Text only, no video | 0.19 [0.17, 0.22] (0.36; 0.53 [0.43, 0.66]) | 0.23 [0.18, 0.28] (0.36; 0.63) |

- **The 8B orders events partly from the video.** Where it said both events happened and commits to an order, it is
  right 75% of the time with the video and 53% without (paired difference +0.22 [+0.09, +0.32]). On all questions
  the 2B with video is no better than without (pairs 0.25 vs. 0.23). Where it said both events happened it rarely
  commits (21% of those questions), but when it does it is right 80% [71, 87] vs. 63% without video (+0.17 [+0.01,
  +0.27], 32 of 40 committed answers).
- **Asking about the events first helps both models a little:** pairs +0.05 [0.00, +0.10] for the 8B and +0.03
  [+0.01, +0.07] for the 2B on all questions; +0.10 [+0.05, +0.15] and +0.06 [+0.03, +0.12] where both events were
  said to happen. It works by making the models commit more often (8B, that subset: 42% → 60%).
- **The 8B's signal is clear only on state questions.** Committed answers right, separate prompts, with video vs.
  text only: state questions (94) 0.89 vs. 0.62 (+0.27 [+0.11, +0.50]); the other 310 questions 0.60 vs. 0.54
  (+0.06 [−0.05, +0.22], not distinguishable from zero). State questions are also where the reverse label is least
  reliable.
- With video, wording does not matter: the original reworded in the reverse's style gives the same numbers (8B pairs
  0.34 both ways). Text only, the reworded version lowers pairs (8B 0.21 → 0.18).
So asking in parts and in both directions makes order questions measurable (a pair score that guessing cannot pass)
and shows the 8B orders events only partly; it does not turn them into a reliable metric, because most of the
benchmark's order questions involve repeated actions or states, where the reverse label is uncertain.

## Limits

One reading by one person of 120 traces; 10 + 2 frame checks; 10 source videos, so questions are correlated within a
video (the planer/scraper question appears five times).

## Files

| File | What |
|---|---|
| `prep.py` | frames and CLIP embeddings from the RVS-Ego download |
| `accuracy.py`, `run.sh`, `analyze.py` | first-token P(yes) per frame set; summary `results/summary.txt` |
| `reasoning.py` | answers with reasoning, `results/reason_{2B,8B}.jsonl` |
| `judge_reasoning.py` | text-only judge: which answer the reasoning supports, `results/judged_sample_*.jsonl` |
| `split_order.py` | order questions split into "did A", "did B" and the reverse, `results/order_split.jsonl`; review fixes and flags `results/order_split_review.jsonl`, same-style rewording `results/order_split_fwd.jsonl` |
| `order_parts.py`, `order_stats.py` | order questions asked in parts and both directions, controls; `results/order_{8B,2B}{,_extra}.jsonl` |
