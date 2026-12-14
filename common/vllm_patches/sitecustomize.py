"""Local patches for vLLM 0.29 (the version the profiling results were taken with; not ported to 0.34), loaded only
into servers started with PYTHONPATH=common/vllm_patches (serve.sh does this when VLLM_PATCHES=1). The installed vLLM
is not modified.

EVS_FIX=1      apply the fix for the Qwen3-VL EVS position bug (evs_fix.py)
EVS_NOSYNC=1   Qwen3-VL EVS post-processing with one GPU->CPU sync per encoder batch (evs_nosync.py)
SELECT_COST    cost-only token selection (evs, vidcom2, pixel_gpu, pixel_gpu_sync, pixel_cpu): run it, keep all tokens
               (select_cost.py)
NVTX_STEPS=1   NVTX ranges around every engine step ("step tok=<scheduled tokens> reqs=<requests> dec=<decode
               requests> mm=<requests with media>"), the vision encoder ("encoder n=<items>") and sampling
               ("sample"), so Nsight can attribute every kernel to encoder / prefill+decode forward / sampling
"""
import importlib.abc
import importlib.util
import os
import sys

TARGETS = ("vllm.multimodal.video_prune.evs", "vllm.model_executor.models.qwen3_vl",
           "vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu.mm.encoder_runner")


def nvtx_wrap(fn, label):
    import functools
    import nvtx

    @functools.wraps(fn)
    def inner(*args, **kw):
        with nvtx.annotate(label(*args, **kw)):
            return fn(*args, **kw)
    return inner


def step_label(self, scheduler_output=None, *a, **kw):
    so = scheduler_output
    if so is None or not hasattr(so, "num_scheduled_tokens"):
        return "step"
    n = so.num_scheduled_tokens
    mm = sum(1 for r in so.scheduled_new_reqs if getattr(r, "mm_features", None))
    return f"step tok={so.total_num_scheduled_tokens} reqs={len(n)} dec={sum(1 for v in n.values() if v == 1)} mm={mm}"


def patch_nvtx(mod):
    if mod.__name__.endswith("gpu.model_runner") and hasattr(mod, "GPUModelRunner"):
        cls = mod.GPUModelRunner
        cls.execute_model = nvtx_wrap(cls.execute_model, step_label)
        cls.sample_tokens = nvtx_wrap(cls.sample_tokens, lambda *a, **k: "sample")
    if mod.__name__.endswith("mm.encoder_runner") and hasattr(mod, "EncoderRunner"):
        cls = mod.EncoderRunner
        cls.execute_mm_encoder = nvtx_wrap(cls.execute_mm_encoder,
                                           lambda self, mm_kwargs, *a, **k: f"encoder n={len(mm_kwargs)}")


def patch(mod):
    if os.environ.get("NVTX_STEPS") == "1":
        patch_nvtx(mod)
    if os.environ.get("EVS_NOSYNC") == "1" and mod.__name__.endswith("models.qwen3_vl"):
        import evs_nosync
        evs_nosync.patch(mod)
    if os.environ.get("SELECT_COST") and mod.__name__.endswith("models.qwen3_vl"):
        import select_cost
        select_cost.patch(mod)
    fn = getattr(mod, "recompute_mrope_positions", None)
    if fn is None or getattr(fn, "_patched", False):
        return
    if os.environ.get("EVS_FIX") == "1":
        from evs_fix import make_fixed
        fn = make_fixed(fn)
        fn._patched = True
        mod.recompute_mrope_positions = fn


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            patch(module)
        loader.exec_module = exec_module
        return spec


if any(os.environ.get(k) for k in ("EVS_FIX", "EVS_NOSYNC", "NVTX_STEPS", "SELECT_COST")):
    sys.meta_path.insert(0, Finder())
