# SPDX-License-Identifier: Apache-2.0
"""The gate layer's per-token gate (Gate.enter) for the rows the runner stages.

Runs on CUDA when available, else on CPU; the CUDA graph test needs CUDA.
"""

import pytest
import torch

from fp4local_abliterated import ablation
from fp4local_abliterated.ablation import Gate

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LONG = {"device": DEV, "dtype": torch.long}


def _direction(hidden=8):
    v = torch.zeros(hidden, device=DEV)
    v[0] = 1.0
    return v


def _latch_gate(**kw):
    return Gate({"layer": 0, "lo": 0.0, "hi": 1.0, "latch": True}, max_tokens=16, max_reqs=8, **kw)


def _run(gate, scores, v=None):
    v = _direction() if v is None else v
    residual = torch.zeros(len(scores), v.numel(), device=DEV)
    residual[:, 0] = torch.tensor(scores, device=DEV)
    gate.enter(residual, torch.zeros(len(scores), **LONG), v)
    return gate.g_buf[: len(scores)].tolist()


def _stage(gate, qsl, slots, plen, done, fresh=None, x=None, new=None):
    """Rows: query start, request slot, prompt length, tokens computed before
    this step, FRESH flag, gate for prompt tokens of non-FRESH rows. ``new``
    maps the slots of requests added this step to their first gate."""
    n = len(slots)
    fresh = [0] * n if fresh is None else fresh
    x = [0.0] * n if x is None else x
    new_slots = new_x = None
    if new:
        new_slots = torch.tensor(list(new), **LONG)
        new_x = torch.tensor(list(new.values()), device=DEV)
    gate.stage(
        torch.tensor(qsl, **LONG),
        torch.tensor(slots, **LONG),
        torch.tensor([plen, done, fresh], **LONG),
        torch.tensor(x, device=DEV),
        new_slots,
        new_x,
    )


def test_gate_ramp_and_residual_projection():
    hidden, streams = 8, 2
    v = _direction(hidden)
    gate = Gate({"layer": 0, "lo": 0.3, "hi": 0.4, "latch": False, "residual_lambda": 1.0})
    residual = torch.zeros(3, streams * hidden, device=DEV)
    residual[:, 0] = residual[:, hidden] = torch.tensor([0.2, 0.35, 0.9], device=DEV)

    out = gate.enter(residual, torch.arange(3, device=DEV), v)

    torch.testing.assert_close(gate.g_buf[:3], torch.tensor([0.0, 0.5, 1.0], device=DEV))
    torch.testing.assert_close(out[:, 0], torch.tensor([0.2, 0.175, 0.0], device=DEV))
    assert torch.equal(out[:, 1:hidden], residual[:, 1:hidden])


def test_latch_applies_one_gate_to_a_whole_request():
    gate = _latch_gate()
    # Two FRESH prompts, each whole in this step: every prompt token takes the
    # raw gate of the request's last prompt token.
    _stage(gate, [0, 3, 5], [3, 5], [3, 2], [0, 0], fresh=[1, 1], new={3: 0.0, 5: 0.0})
    assert _run(gate, [0.0, 0.0, 1.0, 1.0, 0.0]) == [1.0] * 3 + [0.0] * 2
    # Decode, padded to 4 tokens: generated tokens keep their request's gate.
    _stage(gate, [0, 1, 2], [3, 5], [3, 2], [3, 2])
    assert _run(gate, [0.0, 1.0, 1.0, 1.0]) == [1.0, 0.0, 0.0, 0.0]
    # Speculative verification: three generated tokens per request.
    _stage(gate, [0, 3, 6], [5, 3], [2, 3], [3, 4])
    assert _run(gate, [1.0] * 3 + [0.0] * 3) == [0.0] * 3 + [1.0] * 3


def test_rows_that_cannot_see_the_last_token_whole_take_x():
    gate = _latch_gate()
    # A request with a cached prefix (not FRESH) applies the scheduler's x to
    # the rest of its prompt and then to its generated tokens.
    _stage(gate, [0, 2], [3], [6], [4], x=[0.25], new={3: 0.25})
    assert _run(gate, [1.0, 1.0]) == [0.25, 0.25]
    _stage(gate, [0, 1], [3], [6], [6])
    assert _run(gate, [1.0]) == [0.25]
    # A FRESH request whose prompt is chunked: both chunks take x; the report
    # (applied x, raw gate of the last token) lets the scheduler redo it.
    _stage(gate, [0, 2], [1], [4], [0], fresh=[1], x=[0.5], new={1: 0.5})
    assert _run(gate, [0.0, 1.0]) == [0.5, 0.5]
    _stage(gate, [0, 2], [1], [4], [2], fresh=[1], x=[0.5])
    assert _run(gate, [0.0, 1.0]) == [0.5, 0.5]
    assert gate.raw_buf[1].item() == 1.0 and gate.g_buf[1].item() == 0.5
    _stage(gate, [0, 1], [1], [4], [4])
    assert _run(gate, [1.0]) == [0.5]


def test_recomputed_request_gates_prompt_and_generated_tokens_alike():
    gate = _latch_gate()
    # A preempted request resent FRESH, recomputing its 2 prompt tokens and
    # 1 generated token in one row.
    _stage(gate, [0, 3], [6], [2], [0], fresh=[1], new={6: 0.0})
    assert _run(gate, [0.0, 1.0, 0.0]) == [1.0, 1.0, 1.0]
    _stage(gate, [0, 1], [6], [2], [3])
    assert _run(gate, [0.0]) == [1.0]


def test_new_request_in_a_reused_slot_starts_from_its_own_gate():
    gate = _latch_gate()
    _stage(gate, [0, 2], [2], [2], [0], fresh=[1], new={2: 0.0})
    assert _run(gate, [0.0, 1.0]) == [1.0, 1.0]
    _stage(gate, [0, 1], [2], [2], [5], x=[0.75], new={2: 0.75})
    assert _run(gate, [1.0]) == [0.75]


def test_micro_batches_gate_only_their_own_tokens(monkeypatch):
    gate = _latch_gate()
    # Tokens 0..1: FRESH row in slot 0; tokens 2..5: FRESH row in slot 1, split
    # across the micro-batches [0, 4) and [4, 6), so it takes x on both sides.
    _stage(gate, [0, 2, 6], [0, 1], [2, 4], [0, 0], fresh=[1, 1], x=[0.0, 0.5],
           new={0: 0.0, 1: 0.5})
    scores = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    for off, t in ((4, 2), (0, 4)):
        monkeypatch.setattr(ablation, "_token_offset", lambda off=off: off)
        _run(gate, scores[off : off + t].tolist())
    assert gate.g_buf[:6].tolist() == [1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    assert gate.slot_g[:2].tolist() == [1.0, 0.5]


def test_dummy_runs_gate_nothing_and_keep_slots():
    gate = _latch_gate()
    _stage(gate, [0, 2], [5], [2], [0], fresh=[1], new={5: 0.0})
    assert _run(gate, [0.0, 1.0]) == [1.0, 1.0]
    gate.clear()
    assert _run(gate, [1.0, 1.0]) == [0.0, 0.0]
    _stage(gate, [0, 1], [5], [2], [2])
    assert _run(gate, [0.0]) == [1.0]


def test_gate_buffers_allocated_in_inference_mode_update_outside():
    # vLLM's first forward runs under inference mode, its warm-up runs do not.
    gate = _latch_gate()
    with torch.inference_mode():
        _stage(gate, [0, 2], [3], [2], [0], fresh=[1], new={3: 0.0})
        assert _run(gate, [0.0, 1.0]) == [1.0, 1.0]
    gate.clear()
    _stage(gate, [0, 1], [3], [2], [2])
    assert _run(gate, [0.0]) == [1.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_latch_replays_in_a_cuda_graph():
    v = _direction()
    gate = _latch_gate()
    residual = torch.zeros(4, 8, device="cuda")
    positions = torch.zeros(4, dtype=torch.long, device="cuda")
    gate.clear()
    gate.allocate(residual.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gate.enter(residual, positions, v)  # warm up
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gate.enter(residual, positions, v)
    torch.cuda.current_stream().wait_stream(stream)

    def replay(scores):
        residual[:, 0] = torch.tensor(scores, device="cuda")
        graph.replay()
        return gate.g_buf[:4].tolist()

    _stage(gate, [0, 2, 4], [2, 6], [2, 2], [0, 0], fresh=[1, 1], new={2: 0.0, 6: 0.0})
    assert replay([0.0, 1.0, 1.0, 0.0]) == [1.0, 1.0, 0.0, 0.0]
    _stage(gate, [0, 1, 2], [6, 2], [2, 2], [2, 2])
    assert replay([1.0, 0.0, 1.0, 1.0]) == [0.0, 1.0, 0.0, 0.0]


def test_only_warm_up_requests_may_lack_gate_metadata():
    # vLLM's warm-up builds requests in the worker, past the scheduler.
    class Runner:
        class req_states:  # noqa: N801
            req_id_to_index = {"_warmup_0_": 4}

    class New:
        req_id = "_warmup_0_"

        class sampling_params:  # noqa: N801
            extra_args = None

    class SchedulerOutput:
        scheduled_new_reqs = [New]

    runner = Runner()
    ablation._warmup_scope(ablation._note_new_requests)(runner, SchedulerOutput)
    assert runner._fp4la_slots[4] == (True, 0.0, 0) and runner._fp4la_new == {4: 0.0}
    with pytest.raises(RuntimeError, match="no gate metadata"):
        ablation._note_new_requests(runner, SchedulerOutput)
    assert ablation._WARMUP == [0]


def test_hybrid_shared_prefix_without_aligned_state_keys_by_its_class():
    # A hybrid model's first follower of a shared prefix has attention blocks
    # in class x but no aligned state yet: reconciled hit 0, uncached 1088.
    # vLLM pins a junction there only if the request is keyed by x.
    from collections import OrderedDict
    from types import SimpleNamespace

    from fp4local_abliterated.scheduler import GateCoordinator

    hits = {3: (0, 1088), 5: (0, 0)}

    def find_longest_cache_hit(block_hashes, max_len, num_tokens):
        n, u = hits[block_hashes[0]]
        return (), n, u

    km = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda r: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=find_longest_cache_hit),
    )
    coord = object.__new__(GateCoordinator)
    coord.s = SimpleNamespace(kv_cache_manager=km)
    coord.ns = "ns"
    coord.registry = OrderedDict([(3, None), (5, None)])
    r = SimpleNamespace(
        _block_hasher=lambda r: [r._fp4la_ns[1]],
        block_hashes=[],
        num_tokens=2000,
        get_max_cache_hit_length=lambda m: 1999,
    )
    assert coord._best_hit(r) == 3
    assert r.block_hashes == []
    hits[3] = (0, 0)
    assert coord._best_hit(r) is None
