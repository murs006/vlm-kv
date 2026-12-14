"""Summarize a py-spy raw (collapsed-stack) profile of a vLLM server (run_host_check.sh).

usage: python pyspy_analyze.py results/<gpu>/host_check/<model>.pyspy.txt [--rate 20] [--seconds 50]

py-spy samples only on-CPU Python stacks (idle waits are excluded), so per-process sample counts / (rate x duration)
= cores busy in Python code. For the engine-core process, the time is split by the vLLM function it is inside
(inclusive), to show where per-request host work goes, and by the innermost vLLM source line (where it is spent).
"""
import argparse
import collections
import re

GROUPS = [  # (label, regex on a frame) - first match from the leaf side wins for "self" bucket; inclusive for all
    ("scheduler.schedule", r"\bschedule \(.*sched/scheduler\.py"),
    ("scheduler.update_from_output", r"update_from_output \("),
    ("model runner: execute_model", r"execute_model \(.*worker/gpu/model_runner\.py"),
    ("model runner: prepare_inputs", r"prepare_inputs \(.*model_runner\.py"),
    ("multimodal: gather/encoder inputs", r"(gather_mm_embeddings|prepare_mm_inputs|execute_mm_encoder) \("),
    ("model runner: sample_tokens", r"sample_tokens \("),
    ("engine core: process input queue (deserialize requests)", r"(process_input_sockets|_handle_client_request|add_request|preprocess_add_request) \("),
    ("engine core: send outputs (serialize)", r"(process_output_sockets|encode|_send_outputs) \("),
    ("msgspec / serialization", r"(msgspec|serial_utils)"),
    ("torch ops (host side)", r"torch/"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--rate", type=float, default=20)
    ap.add_argument("--seconds", type=float, default=None, help="profiled wall time (default: estimate from samples)")
    a = ap.parse_args()
    per_proc = collections.Counter()
    proc_kind = {}
    engine = collections.Counter()
    leaf = collections.Counter()
    engine_total = 0
    for line in open(a.file):
        line = line.rstrip("\n")
        stack, _, n = line.rpartition(" ")
        if not n.isdigit():
            continue
        n = int(n)
        frames = stack.split(";")
        proc = next((f for f in frames[1:] if f.startswith("process ")), frames[0])
        pid = re.match(r"process (\d+)", proc).group(1) if proc.startswith("process ") else "?"
        text = stack
        kind = ("engine core" if re.search(r"run_engine_core|EngineCoreProc", text) else
                "api server" if re.search(r"run_api_server|api_server_worker|uvicorn|serve_http|run_server", text) else
                proc_kind.get(pid, "other"))
        proc_kind[pid] = kind if kind != "other" else proc_kind.get(pid, "other")
        per_proc[(kind, pid)] += n
        if kind == "engine core":
            engine_total += n
            inner = next((f for f in reversed(frames) if "vllm/" in f), None)
            if inner:
                leaf[inner] += n
            for label, rx in GROUPS:
                if any(re.search(rx, f) for f in frames):
                    engine[label] += n
    total = sum(per_proc.values())
    secs = a.seconds or max(per_proc.values()) / a.rate
    print(f"{total} samples; per-process on-CPU Python time (cores = samples / ({a.rate:g} Hz x {secs:.0f} s)):")
    kinds = collections.Counter()
    for (k, pid), n in per_proc.items():
        kinds[k] += n
    for k, n in kinds.most_common():
        print(f"  {k:12s} {n / (a.rate * secs):5.2f} cores  ({sum(1 for kk, _ in per_proc if kk == k)} processes)")
    print(f"\nengine core: {engine_total / (a.rate * secs):.2f} cores of Python; inclusive share by activity:")
    for label, n in engine.most_common():
        print(f"  {n / max(1, engine_total):6.1%}  {label}")
    print("\nengine core: innermost vLLM frame (top 8)")
    for f, n in leaf.most_common(8):
        print(f"  {n / max(1, engine_total):6.1%}  {f}")


if __name__ == "__main__":
    main()
