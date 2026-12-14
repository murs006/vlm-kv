# LVBench as a streaming long-memory task: does it need the last 15 minutes?

**Question.** The KV-serving comparison (`../kv_serve`) assumes each question needs the last 15 min of video. On
RVS-Ego that is not shown: on "did X happen" questions the last 16 s tie the last 15 min (`../long_memory`). Is there a
real task where 15 min of history clearly beats a short window at our serving resolution, so that keeping (and
approximating) long KV is worth measuring?

**Data.** LVBench (annotations: Hugging Face `zai-org/LVBench`, `video_info.meta.jsonl`, CC-BY-NC-SA-4.0; videos:
`AIWinter/LVBench`, 103 mp4, 62 GB, in `$ROOT/data/lvbench`). Median video 61 min (10th-90th percentile 34-113 min);
1,549 four-option questions, 1,548 with a time reference (the evidence interval; median span 17 s). OVO-Bench was
considered and dropped: its backward-tracing questions are asked a median 3 min into the video (2% after 15 min),
so a 15-min window never fills.

**Streaming version** (`prep.py`). Frames at 0.5 fps, 320x192 (as served). Each question is asked at T = evidence end
+ d, d uniform in [1, 14] min (seed 0), capped at the video's end (median d 6.6 min; 8% under 1 min), so the evidence
lies back in the window rather than at its end. The model sees what the server sends: consecutive 32 s chunks, each
a separate video item with its own timestamps.

## Pilot (`pilot.py`, `analyze.py`; vLLM 0.34, 2026-12-01)

Conditions: the question alone; the last 2 chunks (~1 min) at T; the last 28 chunks (~15 min) at T; and the last 2
chunks right after the evidence ends (a ceiling: fresh evidence, no memory needed). First-token probabilities over
A-D. 95% CIs: bootstrap over the 103 videos.

| Accuracy (1,548 questions) | 2B | 8B |
|---|---|---|
| question only | 0.267 | 0.251 |
| last 1 min | 0.331 | 0.365 |
| last 15 min | 0.512 | 0.559 |
| last 1 min right after the evidence | 0.523 | 0.541 |
| 15 min - 1 min | +0.181 [+0.153, +0.211] | +0.194 [+0.165, +0.224] |
| 15 min - question only | +0.244 [+0.210, +0.281] | +0.307 [+0.276, +0.341] |
| right after the evidence - 15 min | +0.012 [-0.010, +0.035] | -0.017 [-0.038, +0.004] |

- The options give little away: the question alone is at chance (answers are balanced, 24-27% per letter; always
  the most common letter scores 0.266), although the 2B prefers "C" (48% of its text-only answers).
- The gain is memory: the 1-min window falls as the evidence gets older (2B: 0.43 at d < 2 min, 0.27 at 10-14 min)
  while the 15-min window stays at 0.47-0.55. The 2B is right with 15 min and wrong with 1 min on 372 questions, the
  reverse on 92.
- The 15-min window keeps what fresh evidence gives: within 2 points of the ceiling for both models. Resolution
  (320x192) does not cap the task below that; summarization questions (58) are near chance in every condition.
- 87% of questions (1,331) have all their evidence inside the 15-min window; the differences are the same on them.

So LVBench, asked this way, is a task where long memory is worth 18-19 points for both models, with 4.7x the
questions of RVS-Ego's "did X happen" set. It is used for the accuracy of approximate KV setups (sliding chunk KV)
and as a second serving workload (`../kv_serve/chunks.py lvbench`, `replay.py --sessions lvb_sessions.json`).

Caveats: one ask time per question (one draw of d); the pilot uses stored frames, the server decodes mp4 chunks
(mean absolute difference under 3/255).
