"""CPU reproduction of the "Encoder cache miss" crash (H200, slide_excl_ec at 200 sessions, 2026-12-02) in vLLM 0.34's
ECCPUConnector, which ec_counted.CountedECCPUConnector inherits.

The scheduler asks has_cache_item(X) for each media item of a request while deciding what to encode: True means
"load X from the CPU encoder cache instead of running the encoder" (scheduler.py _try_schedule_encoder_inputs). Only
after the request is admitted does it call update_state_after_alloc for every item, computed ones first
(_allocate_encoder_inputs). That is where a computed item gets its CPU save entry and a cached one gets pinned for
its load. has_cache_item does not pin, and the CPU cache evicts ready, unpinned entries oldest-first when a save
needs space (embedding_cache.py). So the saves of the request's own computed items can evict X in between. X is then
neither encoded (the scheduler chose to load it) nor loaded (its entry is gone, and it is re-allocated as a save),
and the worker raises "Encoder cache miss" when it gathers X's embeddings.

vLLM's ECCPUConnector shows the race; ec_counted.CountedECCPUConnector carries the workaround (a hit pins the entry
until update_state_after_alloc has taken the load's own pin, or until the end of the step if the request was not
admitted).
"""
import types

import pytest
import torch

from test_sliding_kv import MODEL  # noqa: F401  (sets the CPU-only env and sys.path)

import ec_counted
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector

EMBEDS = 480                                                     # one 32 s chunk


def make(cls, n_items):
    """A scheduler-side connector whose CPU cache holds n_items chunk outputs. The encoder output width is measured
    by the workers at server start; here it is set (2048 hidden x 4: the output plus 3 deepstack levels)."""
    from vllm.engine.arg_utils import EngineArgs
    width = 2048 * 4
    item_bytes = EMBEDS * width * 2                               # bf16
    cfg = EngineArgs(model=MODEL, max_model_len=16384,
                     ec_transfer_config={"ec_connector": "CountedECCPUConnector",
                                         "ec_connector_module_path": "ec_counted", "ec_role": "ec_both",
                                         "ec_connector_extra_config": {"ec_cpu_bytes": n_items * item_bytes}}
                     ).create_engine_config()
    cfg.ec_transfer_config.mm_encoder_output_widths = {"video": width}
    return cls(cfg, ECConnectorRole.SCHEDULER)


def request(rid, hashes):
    feats = [types.SimpleNamespace(identifier=h, modality="video",
                                   mm_position=types.SimpleNamespace(get_num_embeds=lambda: EMBEDS))
             for h in hashes]
    return types.SimpleNamespace(request_id=rid, mm_features=feats)


def fill(con, hashes):
    """Items computed and saved earlier: ready, unpinned (oldest first)."""
    r = request("old", hashes)
    for i in range(len(hashes)):
        con.update_state_after_alloc(r, i)
    con.build_connector_meta(None)
    for h in hashes:
        con.connector_scheduler._cache.mark_ready(h)


def schedule(con, hashes, computed):
    """vLLM's order: has_cache_item for each item; then update_state_after_alloc, computed items first."""
    r = request("r", hashes)
    load = [i for i, h in enumerate(hashes) if i not in computed and con.has_cache_item(h)]
    for i in computed + load:
        con.update_state_after_alloc(r, i)
    return load, con.build_connector_meta(None)


@pytest.mark.parametrize("cls,crashes", [(ECCPUConnector, True), (ec_counted.CountedECCPUConnector, False)])
def test_cached_item_evicted_between_hit_and_alloc(cls, crashes):
    con = make(cls, 3)                                           # room for 3 items
    fill(con, ["x", "old1", "old2"])                             # x is the oldest: evicted first
    load, meta = schedule(con, ["a", "x"], computed=[0])        # a is encoded (needs a save), x looks cached
    assert load == [1]                                           # the scheduler will not encode x
    if crashes:
        # a's save evicted x; x is re-allocated as a save and never loaded: the worker has no output for it
        assert "x" not in meta.loads and "x" in meta.saves
    else:
        assert "x" in meta.loads and "x" not in meta.saves
        assert "old1" not in con.connector_scheduler._cache._entries     # the next oldest went instead
    con.shutdown()


def test_pin_released_when_not_admitted():
    con = make(ec_counted.CountedECCPUConnector, 3)
    fill(con, ["x", "old1", "old2"])
    assert con.has_cache_item("x")                              # looked up, then not admitted this step
    con.build_connector_meta(None)
    assert con.connector_scheduler._cache.get("x").evictable and con._unadmitted == 1   # unpinned again
    con.shutdown()
