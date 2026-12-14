"""vLLM 0.34's ECCPUConnector (encoder outputs kept in CPU shared memory, keyed by the media hash, reused across
requests) with hit counters, which vLLM does not report, and a workaround for a race in ECCPUConnector.

The scheduler asks has_cache_item() for every media item it is about to schedule that is not already in the GPU
encoder cache: a hit loads the stored encoder output (deepstack included) instead of running the vision encoder.
Counted per call; logged every EC_COUNTED_LOG_S seconds (default 30) as "ec_counted: hits H, misses M, hit rate R,
pins released without admission P" and at shutdown.

The race (vLLM 0.34; details in upstream_ec_race.md):
  1. _try_schedule_encoder_inputs (vllm/v1/core/sched/scheduler.py:2239) asks has_cache_item(X). "True" means X is
     loaded, not encoded. has_cache_item does not pin the entry (ec_connector/cpu/scheduler/__init__.py:200-204).
  2. Only after the request is admitted does _allocate_encoder_inputs (scheduler.py:2050-2060) call
     update_state_after_alloc for every item, computed ones first. A computed item's CPU save allocation evicts
     ready, unpinned entries oldest-first (ec_connector/cpu/scheduler/embedding_cache.py:86-111, 178-184), which
     can include X.
  3. X is then re-allocated as a save and never loaded (cpu/scheduler/__init__.py:518-543). The worker gathers its
     embeddings and raises "Encoder cache miss" (vllm/v1/worker/gpu/mm/encoder_runner.py:277); the engine dies.
  This happens only when the CPU encoder cache is full. It was seen on an H200 at 200 sliding sessions with a
  32 GiB encoder tier, and reproduced in tests/test_ec_counted.py.
Workaround: a hit pins the entry. update_state_after_alloc releases that pin once the load's own pin is taken;
build_connector_meta releases the pins of hits whose request was not admitted in that step.

  --ec-transfer-config '{"ec_connector":"CountedECCPUConnector","ec_connector_module_path":"ec_counted",
                         "ec_role":"ec_both","ec_connector_extra_config":{"ec_cpu_bytes":<bytes>}}'
(common/vllm_ext on PYTHONPATH; serve.sh does this). A new name is needed: the EC factory looks up registered
names before the module path.
"""
import os
import time

from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.logger import init_logger

logger = init_logger("vllm.ext." + __name__)   # under vllm.*: only that tree has a handler


class CountedECCPUConnector(ECCPUConnector):
    def __init__(self, vllm_config, role) -> None:
        super().__init__(vllm_config, role)
        self._hits = self._misses = self._unadmitted = 0
        self._promised: dict[str, int] = {}             # mm hash -> pins taken by has_cache_item hits this step
        self._last = time.monotonic()

    def _log(self) -> None:
        n = self._hits + self._misses
        logger.info("ec_counted: hits %d, misses %d, hit rate %.3f, pins released without admission %d",
                    self._hits, self._misses, self._hits / n if n else 0.0, self._unadmitted)

    def has_cache_item(self, identifier: str) -> bool:
        hit = super().has_cache_item(identifier)
        if hit:
            self._hits += 1
            # Pin until update_state_after_alloc has pinned it for the load (see the module docstring).
            self.connector_scheduler._cache.pin(identifier)
            self._promised[identifier] = self._promised.get(identifier, 0) + 1
        else:
            self._misses += 1
        if time.monotonic() - self._last >= float(os.environ.get("EC_COUNTED_LOG_S", "30")):
            self._last = time.monotonic()
            self._log()
        return hit

    def update_state_after_alloc(self, request, index: int) -> None:
        super().update_state_after_alloc(request, index)   # pins a cached item for its load
        h = request.mm_features[index].identifier
        if self._promised.get(h):
            self._promised[h] -= 1
            self.connector_scheduler._cache.unpin(h)

    def build_connector_meta(self, scheduler_output):
        for h, n in self._promised.items():               # hits whose request was not admitted in this step
            for _ in range(n):
                self.connector_scheduler._cache.unpin(h)
            self._unadmitted += n
        self._promised.clear()
        return super().build_connector_meta(scheduler_output)

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self._log()
        super().shutdown()
