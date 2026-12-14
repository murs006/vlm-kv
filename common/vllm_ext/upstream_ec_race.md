# ECCPUConnector: "Encoder cache miss" when a cached encoder output is evicted between has_cache_item and update_state_after_alloc

**Version.** vLLM 0.34.0, V2 GPU model runner, `ECCPUConnector` with `ec_role=ec_both`.

**Reproduction.**
- Multimodal requests with many items each (e.g. Qwen3-VL-2B, 28 video items per request).
- The CPU encoder cache (`ec_cpu_bytes`) is full, and an admitted request mixes items to encode with items cached
  on the CPU.
- The EngineCore dies with `RuntimeError: Encoder cache miss for <mm_hash>` at
  `vllm/v1/worker/gpu/mm/encoder_runner.py:277`.

**Root cause.**
1. `Scheduler._try_schedule_encoder_inputs` (`v1/core/sched/scheduler.py:2239`) decides to load item X from the CPU
   when `has_cache_item(X)` is true. `has_cache_item` does not pin X (`ec_connector/cpu/scheduler/__init__.py:200`).
2. `_allocate_encoder_inputs` (`scheduler.py:2050-2060`) then calls `update_state_after_alloc` for the request's
   computed items first. Their save allocations evict ready, unpinned entries oldest-first
   (`cpu/scheduler/embedding_cache.py:86-111, 178-184`), which can include X.
3. X is then allocated as a save instead of being loaded (`cpu/scheduler/__init__.py:518-543`). It is neither
   encoded nor loaded, so the worker's gather fails.

**Suggested fix.** Pin the entry when `has_cache_item` returns true, and release that pin once
`update_state_after_alloc` has pinned it for the load, or at `build_connector_meta` if the request was not
admitted. Alternatively, allocate loads before saves and re-check readiness at allocation time.

A CPU reproduction with the scheduler-side connector is in `tests/test_ec_counted.py`; the workaround is in
`ec_counted.py`.
