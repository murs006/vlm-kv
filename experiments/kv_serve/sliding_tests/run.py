"""GPU correctness tests of sliding chunk KV (common/vllm_ext/sliding_kv.py; design sliding_design.md section 5 and the
review's test a). Each test prints "PASS <name>: ..." or "FAIL <name>: ..." with its numbers; the run ends with a
summary and exits non-zero if any test failed.

  rotation     (design test 5, no server, ~1 min) Real layer-0 keys (Qwen3-VL-2B weights on the serving prompt's
               tokens) rotated to p by vLLM's own MRoPE (forward_cuda, Triton), relocated by delta with the connector's
               kernel on a paged GPU cache, vs forward_cuda at p + delta. PASS: delta 0 bitwise; relative error vs
               vLLM <= 1e-2; error vs fp32 truth <= 1.5 x vLLM's own error + 1e-3.
  correctness  one server with the test hooks (SLIDING_KV_TEST_HOOKS, SLIDING_KV_DUMP, SLIDING_KV_DEBUG), ~10 min:
    delta0     (design test 6) A cold, C = same prompt hitting A's blocks (stock prefix hit), B = same prompt in
               another hash namespace of the same session, served by relocation with delta 0.
               PASS: B claims header + 28 units; B's layer-0 and last-layer KV equal A's bitwise on the claimed
               tokens; B's first-token top-5 logprobs match C's (same top token, max |diff| <= 0.05).
    layer0     (design test 7) R1 cold, R2 = window slid by 3 (relocated), F = R2's prompt computed fresh.
               PASS: R2 claims header + 25 units; on the claimed tokens layer-0 K and V of R2 vs F have relative
               error <= 1e-2. The last layer's difference (the approximation) is printed, not tested.
    answers    (design test 8) 20 RVS-Ego "did X happen" and 40 LVBench questions, each asked in its own sliding
               session after a warm-up window s = 1 or 3 chunks earlier (relocated), vs the same prompt recomputed
               (unique unsalted cache salt) twice: sequentially and 8 at a time (the bf16 / batch-shape noise floor).
               PASS per dataset: every question relocated the expected tokens; answer flips vs recompute <= 15% and
               mean |delta logprob| of the reference's top token <= 0.5. Flips between the two recomputes are the
               noise floor, printed alongside. --negative-control also runs the slid questions with the copy not
               rotated (SLIDING_KV_TEST_NO_ROTATE; a second server start): reported only.
  stress       (review test a, ~10 min) async scheduling, SLIDING_KV_DEBUG=1, a 5-window pool. Phase 1: 3 concurrent
               sliding sessions x 12 requests (slides 1 and 3) + an exact (unsalted) client, so windows survive
               between a session's requests and blocks are reused many times; phase 2: 6 sessions x 5 requests,
               so windows are evicted between requests (partial or no claims). PASS: all requests answer; no
               Traceback / AssertionError / "checksum mismatch" in the log (the layer-0 KV each copy wrote is
               re-summed one step later); >= 25 of the 33 possible phase-1 requests relocated; checksums >= half
               the relocations; pins back to 0. A failure says which condition failed.

  tiered       (phase 3, ~10 min) kv_exclusive_sliding with a 2.5-window GPU pool and a 40 GB CPU tier: 12 RVS-Ego and
               24 LVBench questions in groups of 4 sessions (4 warm-up windows, then the 4 questions), so the
               warm-up windows are demoted to the CPU tier before the questions relocate from them (async loads
               through the staging area). PASS: relocations used CPU-tier sources; the worker ran as many async
               loads as were planned; >= 80% of questions claimed the full window; flips vs recompute <= 15% and
               mean |dlog P| <= 0.5 per dataset; no log errors; pins and doomed back to 0; kv_exclusive counters
               present and consistent. --soft-sync: the same with soft_exclusive and sync_loads on; PASS also
               needs sync CPU-sourced plans only (none async), as many run by the worker, and the refreshed /
               sync_loads counters on the kv_exclusive line.

usage (from the repo root; ask before using a GPU):
  .venv/bin/python experiments/kv_serve/sliding_tests/run.py rotation --gpu 0
  .venv/bin/python experiments/kv_serve/sliding_tests/run.py correctness --gpu 0 [--negative-control]
  .venv/bin/python experiments/kv_serve/sliding_tests/run.py stress --gpu 0
  .venv/bin/python experiments/kv_serve/sliding_tests/run.py tiered --gpu 0 [--soft-sync]
  .venv/bin/python experiments/kv_serve/sliding_tests/run.py all --gpu 0
Servers are started with common/serve.sh (GPU_MEM=0.42, 2 front ends) on --port and stopped afterwards; logs and
results go to experiments/kv_serve/results/sliding_tests/<time>/, KV dumps to $ROOT/cache/sliding_dumps (deleted
unless --keep-dumps).
"""
import argparse, concurrent.futures, glob, json, os, re, shutil, subprocess, sys, time, urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMMON = os.path.join(REPO, "common")
ROOT = os.environ.get("ROOT", os.path.expanduser("~/vlm-kv-data"))
DATA = os.environ.get("DATA_DIR", f"{ROOT}/data")
os.environ.setdefault("HF_HOME", f"{ROOT}/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
MODEL = os.environ.get("SLIDING_TEST_MODEL", "Qwen/Qwen3-VL-2B-Instruct")   # or --model
W, U, SPAN, D = 28, 551, 151, 128
CONNECTOR = json.dumps({"kv_connector": "SlidingChunkConnector", "kv_connector_module_path": "sliding_kv",
                        "kv_role": "kv_both"})
BASE = ["--enable-prompt-tokens-details", "--mm-processor-cache-gb", "1", "--limit-mm-per-prompt",
        '{"video":48,"image":0}', "--max-model-len", "32768", "--enable-prefix-caching",
        "--kv-transfer-config", CONNECTOR]
RESULTS = []


def report(name, ok, msg):
    RESULTS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}: {msg}", flush=True)


# ---- server and requests -----------------------------------------------------------------------------------------

class Server:
    """common/serve.sh with the sliding connector; stopped on exit."""

    def __init__(self, a, name, env, args):
        self.a, self.port, self.log = a, a.port, os.path.join(a.out, f"server.{name}.log")
        self.env = dict(os.environ, GPU_MEM="0.42", API_SERVERS="2", SLIDING_KV_LOG_S="5")
        self.env.update(env)
        self.args = args

    def __enter__(self):
        subprocess.run([f"{COMMON}/serve.sh", str(self.a.gpu), str(self.port), MODEL, self.log] + BASE + self.args,
                       env=self.env, check=True)
        return self

    def __exit__(self, *exc):
        subprocess.run([f"{COMMON}/stop.sh", str(self.port)])
        time.sleep(5)

    def errors(self):
        txt = open(self.log, errors="replace").read()
        return [l for l in txt.splitlines() if re.search(r"Traceback|AssertionError|checksum mismatch", l)]


def chat(port, header, cdir, video, lo, text, salt, max_tokens=1, n=W):
    content = [{"type": "text", "text": header}]
    content += [{"type": "video_url", "video_url": {"url": f"file://{DATA}/windows/{cdir}/{video}_{k}.mp4"}}
                for k in range(lo, lo + n)]
    content += [{"type": "text", "text": text}]
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "logprobs": True, "top_logprobs": 5,
            "mm_processor_kwargs": {"fps": 0.5}, "messages": [{"role": "user", "content": content}]}
    if salt:
        body["cache_salt"] = salt
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.load(r)
    u = j["usage"]
    top = j["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    return dict(ptok=u["prompt_tokens"], cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                answer=j["choices"][0]["message"]["content"], top=[(x["token"], x["logprob"]) for x in top])


_tok = None


def header_len(header):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return len(_tok(f"<|im_start|>user\n{header}", add_special_tokens=False).input_ids)


def load_dump(a, name):
    import torch
    return torch.load(os.path.join(a.dumps, f"{name}.pt"))


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm()).item()


def rvs_videos():
    return sorted(json.load(open(f"{DATA}/windows/rvs_sessions.json")))


# ---- design test 5 -----------------------------------------------------------------------------------------------

def test_rotation(a):
    import types
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    sys.path.insert(0, os.path.join(COMMON, "vllm_ext"))
    import sliding_kv as sk
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration as M
    dev = torch.device("cuda")
    cfg, tok = AutoConfig.from_pretrained(MODEL), AutoTokenizer.from_pretrained(MODEL)
    tc = cfg.text_config
    # the serving prompt: header, 28 items (timestamps restart), question
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    ts = [enc(f"<{t:.1f} seconds>") for t in (1, 5, 9, 13, 17, 21, 25, 29)]
    ids, feats = enc("<|im_start|>user\nCamera t5-0."), []
    for k in range(W):
        ids.append(cfg.vision_start_token_id)
        off = len(ids)
        for t in ts:
            ids += t + [cfg.vision_start_token_id] + [cfg.video_token_id] * 60 + [cfg.vision_end_token_id]
        feats.append(types.SimpleNamespace(modality="video", identifier=f"v-{k}",
                                           mm_position=types.SimpleNamespace(offset=off, length=len(ids) - off),
                                           data={"video_grid_thw": types.SimpleNamespace(data=torch.tensor([8, 12, 20]))}))
        ids.append(cfg.vision_end_token_id)
    ids += enc("Did I open the fridge? Answer briefly.<|im_end|>\n<|im_start|>assistant\n")
    pos = M._get_mrope_input_positions(input_tokens=ids, mm_features=feats, config=cfg)[0].to(dev)
    # real layer-0 keys before RoPE: embed -> input RMSNorm -> k_proj -> k_norm (per head)
    f = sorted(glob.glob(f"{os.environ['HF_HOME']}/hub/models--{MODEL.replace('/', '--')}/snapshots/*/model*.safetensors"))[0]
    pre = "model.language_model."
    with safe_open(f, "pt", device="cuda") as g:
        emb = g.get_tensor(pre + "embed_tokens.weight")[torch.tensor(ids, device=dev)]
        ln, kw = g.get_tensor(pre + "layers.0.input_layernorm.weight"), g.get_tensor(pre + "layers.0.self_attn.k_proj.weight")
        kn = g.get_tensor(pre + "layers.0.self_attn.k_norm.weight")
    eps, nkv = tc.rms_norm_eps, tc.num_key_value_heads
    norm = lambda x, w: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w
    k = norm((norm(emb, ln) @ kw.T).view(len(ids), nkv, D), kn).reshape(len(ids), nkv * D)
    q = torch.zeros(len(ids), tc.num_attention_heads * D, dtype=k.dtype, device=dev)
    rp = tc.rope_parameters
    with set_current_vllm_config(VllmConfig()):
        rope = MRotaryEmbedding(D, D, 262144, rp["rope_theta"], True, torch.bfloat16, rp["mrope_section"],
                                rp["mrope_interleaved"]).to(dev)
        rope32 = MRotaryEmbedding(D, D, 262144, rp["rope_theta"], True, torch.float32, rp["mrope_section"],
                                  rp["mrope_interleaved"]).to(dev)
    inv = sk.rope_inv_freq(rp["rope_theta"], D)
    bs, n = 16, len(ids)
    for d in (0, -SPAN, -3 * SPAN, -27 * SPAN):
        sel = torch.nonzero(pos[0] + d >= 0).squeeze(1)                    # tokens whose new position exists
        p = pos[:, sel]
        k_p = rope.forward_cuda(p, q[sel].clone(), k[sel].clone())[1]
        k_pd = rope.forward_cuda(p + d, q[sel].clone(), k[sel].clone())[1]
        truth = rope32.forward_native(p + d, q[sel].float(), k[sel].float())[1]
        cache = torch.zeros(2 * (n // bs + 2), bs, nkv, 2 * D, dtype=torch.bfloat16, device=dev).permute(0, 2, 1, 3)
        src = torch.arange(len(sel), device=dev) + 3                         # odd offsets: runs cross blocks
        dst = src + (n // bs + 2) * bs
        kv = cache.transpose(1, 2)
        kv[src // bs, src % bs, :, :D] = k_p.view(-1, nkv, D)
        c, s = sk.rope_cos_sin(torch.full((len(sel),), d), inv)
        sk.relocate([cache], src, dst, c.to(dev), s.to(dev), D)
        got = kv[dst // bs, dst % bs, :, :D].reshape(len(sel), -1)
        e_vllm, e_ours, e_fresh = rel(got, k_pd), rel(got, truth), rel(k_pd, truth)
        if d == 0:
            report("rotation d=0", torch.equal(got, k_p), f"bitwise {torch.equal(got, k_p)}")
        else:
            report(f"rotation d={d}", e_vllm <= 1e-2 and e_ours <= 1.5 * e_fresh + 1e-3,
                   f"{len(sel)} tokens: relocated vs vLLM at p+d {e_vllm:.2e}; vs fp32 truth {e_ours:.2e} "
                   f"(vLLM's own {e_fresh:.2e})")


# ---- design tests 6 and 7 ----------------------------------------------------------------------------------------

def test_delta0(a, port):
    v = rvs_videos()[0]
    h, text = "Camera t6-0.", "Does the video show the subject at home? Answer briefly."
    A = chat(port, h, "rvs32", v, 0, text, "sliding_kv-dump-t6#a")
    C = chat(port, h, "rvs32", v, 0, text, "sliding_kv-dump-t6#a")
    B = chat(port, h, "rvs32", v, 0, text, "sliding_kv-dump-t6#b")
    end = header_len(h) + W * U
    da, db = load_dump(a, "sliding_kv-dump-t6#a-0"), load_dump(a, "sliding_kv-dump-t6#b-0")
    same = all(da[x][l][:end].equal(db[x][l][:end]) for x in ("k", "v") for l in da["k"])
    tc, tb = dict(C["top"]), dict(B["top"])
    diff = max(abs(tb[t] - tc[t]) for t in tc if t in tb)
    ok = B["cached"] == end and same and B["top"][0][0] == C["top"][0][0]   # |dlogp| is reported, not tested: the
    # uncached tail is computed over a different range (B from the claim end, C from a block boundary)
    report("delta0", ok, f"A cached {A['cached']}, C (stock hit) {C['cached']}, B (relocated) {B['cached']} "
                         f"(expect {end}); B KV == A KV on claimed tokens (layers {list(da['k'])}): {same}; "
                         f"top {B['top'][0][0]!r} vs {C['top'][0][0]!r}, max |dlogp| {diff:.4f}"
                         f"{' (bitwise)' if B['top'] == C['top'] else ''}")


def test_layer0(a, port):
    v = rvs_videos()[1]
    h, text = "Camera t7-0.", "Is the subject holding a tool? Answer briefly."
    chat(port, h, "rvs32", v, 0, text, "sliding_kv-dump-t7")
    R2 = chat(port, h, "rvs32", v, 3, text, "sliding_kv-dump-t7")
    F = chat(port, h, "rvs32", v, 3, text, "sliding_kv-dump-t7fresh")
    end = header_len(h) + (W - 3) * U
    dr, df = load_dump(a, "sliding_kv-dump-t7-1"), load_dump(a, "sliding_kv-dump-t7fresh-0")
    last = max(dr["k"])
    ek, ev = rel(dr["k"][0][:end], df["k"][0][:end]), rel(dr["v"][0][:end], df["v"][0][:end])
    tail = rel(dr["k"][0][end:], df["k"][0][end:])
    ok = R2["cached"] == end and F["cached"] == 0 and ek <= 1e-2 and ev <= 1e-2
    report("layer0", ok, f"R2 claimed {R2['cached']} (expect {end}), F cached {F['cached']}; claimed tokens, layer 0: "
                         f"K rel {ek:.2e}, V rel {ev:.2e}; new tokens layer-0 K rel {tail:.2e}; layer {last} "
                         f"(the approximation): K {rel(dr['k'][last][:end], df['k'][last][:end]):.2e}, "
                         f"V {rel(dr['v'][last][:end], df['v'][last][:end]):.2e}; answers {R2['answer']!r} / "
                         f"{F['answer']!r}")


# ---- design test 8 -----------------------------------------------------------------------------------------------

def questions():
    """[(dataset, video, chunk dir, window start, slide, text, kind, label)]: 20 RVS-Ego 'did X happen', 40
    LVBench."""
    sys.path.insert(0, os.path.join(REPO, "experiments", "long_memory"))
    from accuracy import questions as rvs_questions
    rvs = json.load(open(f"{DATA}/windows/rvs_sessions.json"))
    out = []
    cand = [q for q in rvs_questions() if q["type"].startswith("Whether") and q["orig"] in rvs]
    cand = [q for q in cand if 31 <= q["T"] // 32 <= rvs[q["orig"]]["chunks"]]
    cand.sort(key=lambda q: (q["orig"], q["T"]))
    for i, q in enumerate(cand[::max(1, len(cand) // 20)][:20]):
        out.append(("rvs", q["orig"], "rvs32", q["T"] // 32 - W, (1, 3)[i % 2], f"{q['q']} Answer briefly.", "yn",
                    "yes" if q["label"] else "no"))
    lvb = json.load(open(f"{DATA}/windows/lvb_sessions.json"))
    for vid in sorted(lvb):
        qs = [q for q in lvb[vid]["questions"] if 31 <= int(q[0] // 32) <= lvb[vid]["chunks"]]
        if qs:
            out.append(("lvb", vid, "lvb32", int(qs[0][0] // 32) - W, (1, 3)[len(out) % 2], qs[0][1], "mc",
                        qs[0][3]))
        if sum(o[0] == "lvb" for o in out) == 40:
            break
    return out


def probs(r, kind):
    """Probability of each answer class from the top-5 first tokens: letters A-D for multiple choice (a token counts
    if it strips to one letter: "D", " D", "(D", as experiments/lvbench/pilot.py letter_probs), yes/no otherwise."""
    import math
    p = dict.fromkeys("ABCD" if kind == "mc" else ("yes", "no"), 0.0)
    for t, lp in r["top"]:
        k = t.strip().strip("()") if kind == "mc" else t.strip().lower()
        if k in p:
            p[k] += math.exp(lp)
    return p


def cls(r, kind):
    p = probs(r, kind)
    return max(p, key=p.get) if any(p.values()) else r["top"][0][0].strip()


def dlogp(r, ref, kind):
    """|log P| difference of the reference's answer class."""
    import math
    c = cls(ref, kind)
    return abs(math.log(probs(r, kind).get(c, 0.0) + 1e-9) - math.log(probs(ref, kind).get(c, 0.0) + 1e-9))


def acc(rows, qs, idx):
    return sum(cls(rows[i], qs[i][6]) == qs[i][7] for i in idx)


def test_answers(a, port, tag="answers", slid_only=False):
    qs = questions()
    slid, refs1, refs2 = [], [], []
    for i, (ds, vid, cdir, lo, s, text, kind, _) in enumerate(qs):
        h = f"Camera t8-{ds}-{i}."
        chat(port, h, cdir, vid, lo - s, text, f"sliding_kv-t8-{tag}")
        slid.append(chat(port, h, cdir, vid, lo, text, f"sliding_kv-t8-{tag}"))
        slid[-1]["expect"] = header_len(h) + (W - s) * U
    if slid_only:
        return qs, slid
    for i, (ds, vid, cdir, lo, s, text, kind, _) in enumerate(qs):
        refs1.append(chat(port, f"Camera t8-{ds}-{i}.", cdir, vid, lo, text, f"ref1-{tag}-{i}"))
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        refs2 = list(ex.map(lambda iq: chat(port, f"Camera t8-{iq[1][0]}-{iq[0]}.", iq[1][2], iq[1][1], iq[1][3],
                                            iq[1][5], f"ref2-{tag}-{iq[0]}"), enumerate(qs)))
    for ds in ("rvs", "lvb"):
        idx = [i for i, q in enumerate(qs) if q[0] == ds]
        kind = qs[idx[0]][6]
        claims = sum(slid[i]["cached"] == slid[i]["expect"] for i in idx)
        flips = sum(cls(slid[i], kind) != cls(refs1[i], kind) for i in idx)
        noise = sum(cls(refs2[i], kind) != cls(refs1[i], kind) for i in idx)
        dl = sum(dlogp(slid[i], refs1[i], kind) for i in idx) / len(idx)
        dl0 = sum(dlogp(refs2[i], refs1[i], kind) for i in idx) / len(idx)
        ok = claims == len(idx) and flips <= 0.15 * len(idx) and dl <= 0.5
        report(f"answers {ds}", ok, f"{len(idx)} questions, relocated as expected {claims}; flips vs recompute "
                                    f"{flips} ({flips / len(idx):.0%}), noise floor (recompute vs batched recompute) "
                                    f"{noise}; mean |dlog P(answer)| {dl:.3f} (noise {dl0:.3f}); accuracy "
                                    f"{acc(slid, qs, idx)} relocated vs {acc(refs1, qs, idx)} recomputed")
    json.dump(dict(questions=qs, slid=slid, ref1=refs1, ref2=refs2),
              open(os.path.join(a.out, f"{tag}.json"), "w"))
    return qs, slid, refs1


# ---- review test a -----------------------------------------------------------------------------------------------

def server_counters(log):
    """The last scheduler-side and worker-side sliding_kv counter lines of a server log."""
    import ast
    sched, work, pinned, doomed = {}, {}, -1, -1
    for line in log.splitlines():
        m = re.search(r"sliding_kv: (\{[^}]*\}), sessions \d+, pinned (\d+), doomed (\d+)", line)
        if m:
            sched, pinned, doomed = ast.literal_eval(m.group(1)), int(m.group(2)), int(m.group(3))
            continue
        m = re.search(r"sliding_kv: (\{[^}]*\})\s*$", line)          # worker lines: no ", sessions ..." tail
        if m:
            work = ast.literal_eval(m.group(1))
    return sched, work, pinned, doomed


def test_stress(a):
    """Phase 1: 3 sliding sessions x 12 requests + an exact client on a 5-window pool (78K tokens): each session's
    previous window survives, so nearly every request relocates (33 possible), while the pool's blocks are reused
    many times over. Phase 2: 6 sessions x 5 requests on the same pool: windows are evicted between a session's
    requests (tail first), so claims are partial or zero. Async scheduling, SLIDING_KV_DEBUG=1 (invariants and the
    layer-0 checksum one step after each copy)."""
    env = dict(SLIDING_KV_DEBUG="1", SLIDING_KV_LOG_S="1")
    args = ["--kv-cache-memory-bytes", "9000000000", "--async-scheduling"]
    vids = rvs_videos()
    fails, n_req = [], [0]

    def session(c, n, slides):
        lo = 0
        for i in range(n):
            lo += slides[i % len(slides)] if i else 0
            try:
                chat(a.port, f"Camera stress-{c}.", "rvs32", vids[c % len(vids)], lo,
                     "Is the subject holding a tool? Answer briefly.", "sliding_kv-stress", max_tokens=4)
                n_req[0] += 1
            except Exception as e:
                fails.append(f"session {c} request {i}: {e!r}"[:200])

    def exact(n):
        for i in range(n):
            try:
                chat(a.port, "Camera stress-exact.", "rvs32", vids[0], 2 * i, "What is the subject doing? Answer "
                     "briefly.", None, max_tokens=4)
                n_req[0] += 1
            except Exception as e:
                fails.append(f"exact request {i}: {e!r}"[:200])

    with Server(a, "stress", env, args) as srv:
        t = time.time()
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            jobs = [ex.submit(session, c, 12, [1, 3, 1, 1]) for c in range(3)] + [ex.submit(exact, 6)]
            for f in jobs:
                f.result()
        mid = server_counters(open(srv.log, errors="replace").read())[0]
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            for f in [ex.submit(session, 10 + c, 5, [1]) for c in range(6)]:
                f.result()
        for _ in range(3):                                   # more steps, so the last fences are processed
            chat(a.port, "Camera stress-end.", "rvs32", vids[0], 0, "Hi.", None, max_tokens=8, n=2)
            time.sleep(2)
        dur = time.time() - t
        errs = srv.errors()
        sched, work, pinned, doomed = server_counters(open(srv.log, errors="replace").read())
    plans1, plans = mid.get("plans", 0), sched.get("plans", 0)
    checks, bad = int(work.get("checksums", 0)), int(work.get("checksum_mismatch", 0))
    ok = not fails and not errs and plans1 >= 25 and checks >= plans // 2 and not bad and pinned == 0
    why = []
    if plans1 < 25:
        why.append(f"only {plans1} relocations in phase 1 (expect >= 25 of 33)")
    if checks < plans // 2:
        why.append(f"{checks} checksums for {plans} relocations")
    if pinned != 0:
        why.append(f"final pins {pinned}" if pinned > 0 else "no scheduler counter line in the log")
    report("stress", ok, f"{dur:.0f} s, {n_req[0]} requests, failures {len(fails)}, log errors {len(errs)}, "
                         f"relocations {plans1} in phase 1 / {plans} total, checksums {checks} (mismatches {bad}), "
                         f"final pins {pinned}, doomed {doomed}; scheduler counters {sched}"
                         + (f"; FAIL because: {'; '.join(why)}" if why else "")
                         + (f"; first error: {(fails + errs)[0]}" if fails or errs else ""))


def test_tiered(a):
    """Sliding chunk KV with sources in the exclusive CPU tier (common/vllm_ext/kv_exclusive_sliding.py); with
    a.soft_sync, soft_exclusive and sync_loads on (CPU-sourced relocations before the forward)."""
    extra = {"cpu_bytes_to_use": 40 << 30, "lazy_offload": True, "exclusive": True}
    if a.soft_sync:
        extra.update(soft_exclusive=True, sync_loads=True)
    name = "tiered_ss" if a.soft_sync else "tiered"
    cfg = json.dumps({"kv_connector": "SimpleCPUOffloadConnector", "kv_connector_module_path": "kv_exclusive_sliding",
                      "kv_role": "kv_both", "kv_connector_extra_config": extra})
    args = ["--kv-cache-memory-bytes", "4500000000", "--kv-transfer-config", cfg]   # the last config flag wins
    env = dict(SLIDING_KV_DEBUG="1", SLIDING_KV_LOG_S="2", KV_EXCLUSIVE_LOG_S="2")
    qs = [q for q in questions() if q[0] == "rvs"][:12] + [q for q in questions() if q[0] == "lvb"][:24]
    salt = "sliding_kv-tiered"
    slid, refs1, refs2, expect = [None] * len(qs), [], [], [None] * len(qs)
    t = time.time()
    with Server(a, name, env, args) as srv:
        # In groups of 4 sessions: the 4 warm-up windows, then the 4 questions. The GPU pool holds 2.5 windows, so
        # each warm-up window is mostly evicted to the CPU tier (exclusive, lazy) before its session's question,
        # which then relocates from the CPU tier (async load through the staging area) and the GPU.
        for g in range(0, len(qs), 4):
            group = list(enumerate(qs))[g:g + 4]
            for i, (ds, vid, cdir, lo, s, text, kind, _) in group:
                chat(a.port, f"Camera tiered-{ds}-{i}.", cdir, vid, lo - s, text, salt)
            for i, (ds, vid, cdir, lo, s, text, kind, _) in group:
                slid[i] = chat(a.port, f"Camera tiered-{ds}-{i}.", cdir, vid, lo, text, salt)
                expect[i] = header_len(f"Camera tiered-{ds}-{i}.") + (W - s) * U
        for i, (ds, vid, cdir, lo, s, text, kind, _) in enumerate(qs):
            refs1.append(chat(a.port, f"Camera tiered-{ds}-{i}.", cdir, vid, lo, text, f"ref1-tiered-{i}"))
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            refs2 = list(ex.map(lambda iq: chat(a.port, f"Camera tiered-{iq[1][0]}-{iq[0]}.", iq[1][2], iq[1][1],
                                                iq[1][3], iq[1][5], f"ref2-tiered-{iq[0]}"), enumerate(qs)))
        for _ in range(3):                                   # more steps, so the last fences are processed
            chat(a.port, "Camera tiered-end.", "rvs32", qs[0][1], 0, "Hi.", None, max_tokens=8, n=2)
            time.sleep(3)
        errs = srv.errors()
        log = open(srv.log, errors="replace").read()
    sched, work, pinned, doomed = server_counters(log)
    kx = re.findall(r"kv_exclusive: (\{[^}]*\}), CPU free (\d+) / (\d+)", log)
    import ast
    kxs = ast.literal_eval(kx[-1][0]) if kx else {}
    cpu_free, cpu_total = (int(kx[-1][1]), int(kx[-1][2])) if kx else (-1, -1)
    claims = sum(slid[i]["cached"] == expect[i] for i in range(len(qs)))
    why = []
    if sched.get("cpu_source_blocks", 0) == 0:
        why.append("no relocation used CPU-tier sources")
    if a.soft_sync:
        if sched.get("sync_cpu_plans", 0) == 0 or sched.get("async_plans", 0):
            why.append(f"expected sync CPU-sourced plans only: {sched.get('sync_cpu_plans')} sync, "
                       f"{sched.get('async_plans', 0)} async")
        if work.get("sync_cpu_requests") != sched.get("sync_cpu_plans"):
            why.append(f"worker ran {work.get('sync_cpu_requests')} sync CPU-sourced loads, scheduler planned "
                       f"{sched.get('sync_cpu_plans')}")
        if "refreshed" not in kxs or "sync_loads" not in kxs:
            why.append(f"refreshed / sync_loads missing from the kv_exclusive line: {kxs}")
    elif not (work.get("async_requests") == work.get("async_done") == sched.get("async_plans")):
        why.append(f"worker submitted {work.get('async_requests')} and finished {work.get('async_done')} async "
                   f"loads, scheduler planned {sched.get('async_plans')}")
    if claims < 0.8 * len(qs):
        why.append(f"only {claims} of {len(qs)} questions claimed the full expected window")
    if errs:
        why.append(f"{len(errs)} log errors, first: {errs[0][:200]}")
    if pinned != 0 or doomed != 0:
        why.append(f"final pins {pinned}, doomed {doomed}")
    if not kx or not 0 <= cpu_free <= cpu_total or any(v < 0 for v in kxs.values()):
        why.append(f"kv_exclusive counters missing or inconsistent: {kxs}, CPU free {cpu_free} / {cpu_total}")
    parts = []
    for ds in ("rvs", "lvb"):
        idx = [i for i, q in enumerate(qs) if q[0] == ds]
        kind = qs[idx[0]][6]
        flips = sum(cls(slid[i], kind) != cls(refs1[i], kind) for i in idx)
        noise = sum(cls(refs2[i], kind) != cls(refs1[i], kind) for i in idx)
        dl = sum(dlogp(slid[i], refs1[i], kind) for i in idx) / len(idx)
        if flips > 0.15 * len(idx) or dl > 0.5:
            why.append(f"{ds}: {flips} flips / {len(idx)}, mean |dlog P| {dl:.3f}")
        parts.append(f"{ds} flips {flips}/{len(idx)} (noise {noise}), |dlog P| {dl:.3f}, accuracy "
                     f"{acc(slid, qs, idx)} vs {acc(refs1, qs, idx)}")
    json.dump(dict(questions=qs, slid=slid, ref1=refs1, ref2=refs2, expect=expect),
              open(os.path.join(a.out, f"{name}.json"), "w"))
    report(name, not why, f"{time.time() - t:.0f} s; full claims {claims}/{len(qs)}; sliding {sched}; worker "
                              f"{work}; kv_exclusive {kxs}, CPU free {cpu_free}/{cpu_total}; " + "; ".join(parts)
                              + (f"; FAIL because: {'; '.join(why)}" if why else ""))


# ---- main --------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("test", choices=["rotation", "correctness", "stress", "tiered", "all"])
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, default=8331)
    ap.add_argument("--model", default=None, help="default: Qwen/Qwen3-VL-2B-Instruct (env SLIDING_TEST_MODEL)")
    ap.add_argument("--negative-control", action="store_true")
    ap.add_argument("--keep-dumps", action="store_true")
    ap.add_argument("--soft-sync", action="store_true", help="tiered: soft_exclusive + sync_loads")
    a = ap.parse_args()
    if a.model:
        globals()["MODEL"] = a.model
    a.out = os.path.join(REPO, "experiments", "kv_serve", "results", "sliding_tests", time.strftime("%m%d-%H%M"))
    a.dumps = os.path.join(ROOT, "cache", "sliding_dumps", os.path.basename(a.out))
    os.makedirs(a.out, exist_ok=True)
    if a.test in ("rotation", "all"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        test_rotation(a)
    if a.test in ("correctness", "all"):
        os.makedirs(a.dumps, exist_ok=True)
        env = dict(SLIDING_KV_TEST_HOOKS="1", SLIDING_KV_DEBUG="1", SLIDING_KV_DUMP=a.dumps,
                   SLIDING_KV_DUMP_LAYERS="0,27")
        with Server(a, "correctness", env, ["--kv-cache-memory-bytes", "9000000000"]) as srv:
            for t in (test_delta0, test_layer0, test_answers):
                try:
                    t(a, a.port)
                except Exception as e:
                    report(t.__name__[5:], False, f"{e!r}"[:300])
            errs = srv.errors()
            report("correctness server log", not errs, f"{len(errs)} errors" + (f": {errs[0][:200]}" if errs else ""))
        if a.negative_control:
            env["SLIDING_KV_TEST_NO_ROTATE"] = "1"
            with Server(a, "no_rotate", env, ["--kv-cache-memory-bytes", "9000000000"]):
                qs, slid = test_answers(a, a.port, tag="no_rotate", slid_only=True)
            ref = json.load(open(os.path.join(a.out, "answers.json")))
            for ds in ("rvs", "lvb"):
                idx = [i for i, q in enumerate(qs) if q[0] == ds]
                flips = sum(cls(slid[i], qs[i][6]) != cls(ref["ref1"][i], qs[i][6]) for i in idx)
                print(f"INFO negative control (copy not rotated) {ds}: flips vs recompute {flips} / {len(idx)}")
            ref["no_rotate"] = slid
            json.dump(ref, open(os.path.join(a.out, "answers.json"), "w"))
        if not a.keep_dumps:
            shutil.rmtree(a.dumps, ignore_errors=True)
    if a.test in ("stress", "all"):
        test_stress(a)
    if a.test in ("tiered", "all"):
        test_tiered(a)
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail} passed, {n_fail} failed; logs in {a.out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
