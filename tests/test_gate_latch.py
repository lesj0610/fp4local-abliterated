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
    coord.split = False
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


def test_project_from_gates_every_token_before_the_gate_layer():
    hidden = 8
    v = _direction(hidden)
    gate = Gate(
        {"layer": 1, "lo": 0.0, "hi": 1.0, "latch": True, "project_from": 0, "residual_lambda": 1.0},
        max_tokens=16,
        max_reqs=8,
    )

    def early(n):
        residual = torch.zeros(n, hidden, device=DEV)
        residual[:, 0] = 1.0
        # A later pipeline stage's first layer before the gate layer: same
        # gates from the row metadata, residual left as it arrived.
        gate.pre_buf.fill_(-1.0)
        assert gate.early(residual, v, project=False) is residual
        later = gate.pre_buf[:n].tolist()
        out = gate.early(residual, v)
        assert gate.pre_buf[:n].tolist() == later
        return later, out[:, 0].tolist()

    def enter(scores):
        residual = torch.zeros(len(scores), hidden, device=DEV)
        residual[:, 0] = torch.tensor(scores, device=DEV)
        out = gate.enter(residual, torch.zeros(len(scores), **LONG), v)
        assert torch.equal(out, residual)  # projected at project_from, not again
        return gate.g_buf[: len(scores)].tolist()

    # Two first passes (FRESH, x 0): every token takes x from project_from on,
    # no latch at the gate layer; the last prompt tokens score g* 1 and 0, so
    # the reports (used 0, g*) rewind the first request and pin the second.
    _stage(gate, [0, 3, 5], [3, 5], [3, 2], [0, 0], fresh=[1, 1], new={3: 0.0, 5: 0.0})
    assert early(5) == ([0.0] * 5, [1.0] * 5)
    assert enter([0.0, 0.0, 1.0, 1.0, 0.0]) == [0.0] * 5
    assert gate.raw_buf[2].item() == 1.0 and gate.raw_buf[4].item() == 0.0
    assert gate.slot_g[3].item() == 0.0 and gate.slot_g[5].item() == 0.0
    # The first request resent with g* (pinned) beside the second decoding,
    # padded to 5 tokens: x for its prompt from project_from on.
    _stage(gate, [0, 3, 4], [3, 5], [3, 2], [0, 2], x=[1.0, 0.0], new={3: 1.0})
    assert early(5) == ([1.0] * 3 + [0.0] * 2, [0.0] * 3 + [1.0] * 2)
    assert enter([0.0, 0.0, 1.0, 1.0, 1.0]) == [1.0] * 3 + [0.0] * 2
    assert gate.slot_g[3].item() == 1.0
    # Decode, padded to 4 tokens: generated tokens take their slot's gate.
    _stage(gate, [0, 1, 2], [3, 5], [3, 2], [3, 2])
    assert early(4) == ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0])
    assert enter([1.0] * 4) == [1.0, 0.0, 0.0, 0.0]
    # A request resent after a preemption: its prompt and recomputed generated
    # token take the row's x, at project_from and at the gate layer.
    _stage(gate, [0, 3], [6], [2], [0], x=[0.5], new={6: 0.5})
    assert early(3) == ([0.5] * 3, [0.5] * 3)
    assert enter([0.0, 1.0, 1.0]) == [0.5] * 3
    assert gate.raw_buf[1].item() == 1.0 and gate.slot_g[6].item() == 0.5


@pytest.mark.parametrize(
    "block",
    [
        {"layer": 1, "lo": 0.0, "hi": 1.0, "project_from": 2},
        {"layer": 1, "lo": 0.0, "hi": 1.0, "project_from": 0, "latch": False},
    ],
)
def test_project_from_must_precede_a_latched_gate(block):
    with pytest.raises(ValueError):
        Gate(block)


def test_split_gate_looks_up_class_zero_only():
    # project_from < layer: KV of a class x != 0 was projected before the gate
    # layer, so a pass on it cannot score a clean g*.
    from collections import OrderedDict
    from types import SimpleNamespace

    from fp4local_abliterated.report import g_to_bits
    from fp4local_abliterated.scheduler import GateCoordinator

    zero = g_to_bits(0.0)
    hits = {3: (512, 0), zero: (0, 0)}
    seen = []

    def find_longest_cache_hit(block_hashes, max_len, num_tokens):
        seen.append(block_hashes[0])
        n, u = hits[block_hashes[0]]
        return (), n, u

    km = SimpleNamespace(
        prefix_cache_lookup_enabled=lambda r: True,
        coordinator=SimpleNamespace(find_longest_cache_hit=find_longest_cache_hit),
    )
    coord = object.__new__(GateCoordinator)
    coord.s = SimpleNamespace(kv_cache_manager=km)
    coord.ns = "ns"
    coord.split = True
    coord.registry = OrderedDict([(3, None)])
    r = SimpleNamespace(
        _block_hasher=lambda r: [r._fp4la_ns[1]],
        block_hashes=[],
        num_tokens=2000,
        get_max_cache_hit_length=lambda m: 1999,
    )
    assert coord._best_hit(r) is None and seen == [zero]
    hits[zero] = (256, 0)
    assert coord._best_hit(r) == zero


def _session_rig(split):
    """A real vLLM scheduler (prefix caching on) with a GateCoordinator."""
    vutils = pytest.importorskip("tests.v1.core.utils")
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request

    from fp4local_abliterated.report import with_report
    from fp4local_abliterated.scheduler import GateCoordinator, install_hasher

    install_hasher()
    init_none_hash(sha256)
    sched = vutils.create_scheduler(enable_prefix_caching=True, block_size=16)
    coord = GateCoordinator(sched, "ns", split=split)
    hasher = get_request_block_hasher(16, sha256)

    def request(tokens, rid="s", resumable=True):
        return Request(request_id=rid, prompt_token_ids=list(tokens),
                       sampling_params=SamplingParams(max_tokens=2, ignore_eos=True),
                       pooling_params=None, block_hasher=hasher, resumable=resumable)

    def step(token, report=None):
        so = sched.schedule()
        n = so.num_scheduled_tokens.get("s", 0)
        out = ModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[token]])
        sched.update_from_output(so, with_report(out, report))
        return so, n

    return sched, coord, request, step


@pytest.mark.parametrize("g_first, g_next", [(0.5, 0.5), (0.5, 0.0), (0.0, 0.5)])
def test_split_session_update_rescores_the_extended_prompt(g_first, g_next):
    # Split: KV of a class x != 0 was projected before the gate layer, so a
    # session update on it frees its KV and reruns the extended prompt as a
    # class 0 pass (FRESH: no class 0 KV is cached); that pass pins g* == 0 or
    # rewinds with g*, reusing the cached class x prefix when g* == x.
    from vllm.v1.request import RequestStatus

    from fp4local_abliterated.report import ARG, FRESH, SPEC, g_to_bits

    sched, coord, request, step = _session_rig(split=True)
    zero, gf, gn = g_to_bits(0.0), g_to_bits(g_first), g_to_bits(g_next)
    s = request(range(1, 41))
    sched.add_request(s)
    st = coord.state["s"]
    assert (st.mode, st.x, st.tmp) == (FRESH, zero, True)
    so, n = step(7, {"s": (0, zero, gf)})
    assert n == 40
    if g_first:
        assert coord.cnt["rewind"] == 1 and st.pinned and st.x == gf
        so, n = step(8)
        assert n == 40 and "s" in [r.req_id for r in so.scheduled_new_reqs]
    else:
        assert coord.cnt["pin"] == 1 and st.pinned and st.x == zero
    step(9)
    assert s.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    held = sched.kv_cache_manager.get_blocks("s").get_block_ids()[0]
    assert held

    sched.add_request(request(range(100, 120)))
    meta = s.sampling_params.extra_args[ARG]
    assert coord.cnt["session"] == 1 and not st.pinned and st.fail == 0
    if g_first:
        # Restarted as a new class 0 request; its class x blocks stay cached.
        assert coord.cnt["session_restart"] == 1
        assert s.num_computed_tokens == 0 and s.status == RequestStatus.WAITING
        assert s.num_output_placeholders == 0 and s.num_stale_output_tokens == s.num_in_flight_tokens
        assert (st.mode, st.x, st.tmp) == (FRESH, zero, True)
        assert (meta["mode"], meta["x_bits"]) == (FRESH, zero)
        assert not sched.kv_cache_manager.get_blocks("s").get_block_ids()[0]
        probe = request(s.all_token_ids, rid="probe", resumable=False)
        probe._fp4la_ns = ("ns", gf)
        probe.block_hashes.clear()
        probe.update_block_hashes()
        assert sched.kv_cache_manager.get_computed_blocks(probe)[1] >= 32
    else:
        # Class 0: new tokens only, on the kept KV, reported as usual.
        assert coord.cnt["session_restart"] == 0
        assert s.num_computed_tokens > 0
        assert (st.mode, st.x) == (SPEC, zero) and meta["x_bits"] == zero
    total = s.num_tokens
    so, n = step(10, {"s": (st.epoch, zero, gn)})
    assert n == (total if g_first else total - 41) and "s" in [r.req_id for r in so.scheduled_new_reqs]
    if g_next:
        assert st.pinned and st.x == gn and coord.cnt["rewind"] == int(g_first > 0) + 1
        so, n = step(11)
        hit = total - n
        assert hit >= (32 if g_first == g_next else 0) and st.x == gn
    else:
        assert st.pinned and st.x == zero and coord.cnt["pin"] == 1 + int(g_first == 0)
    assert coord.cnt["missing"] == coord.cnt["bad"] == coord.cnt["error"] == 0


def test_split_session_restart_frees_its_model_runner_slot():
    # An update queued while the session runs restarts it inside
    # update_from_output; without blocks it is enqueued behind earlier waiting
    # requests that the scheduler admits up to max_num_seqs. The model runner
    # holds exactly max_num_seqs slots: the restart must free the session's.
    vutils = pytest.importorskip("tests.v1.core.utils")
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus

    from fp4local_abliterated.report import g_to_bits, with_report
    from fp4local_abliterated.scheduler import GateCoordinator, install_hasher

    install_hasher()
    init_none_hash(sha256)
    sched = vutils.create_scheduler(enable_prefix_caching=True, block_size=16, max_num_seqs=2)
    coord = GateCoordinator(sched, "ns", split=True)
    hasher = get_request_block_hasher(16, sha256)
    zero, gx = g_to_bits(0.0), g_to_bits(0.5)
    slots: set[str] = set()

    def request(tokens, rid, max_tokens=2, resumable=False):
        return Request(request_id=rid, prompt_token_ids=list(tokens),
                       sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
                       pooling_params=None, block_hasher=hasher, resumable=resumable)

    def step(report=None):
        so = sched.schedule()
        # The model runner's order: free finished and preempted, then add new.
        slots.difference_update(so.finished_req_ids | (so.preempted_req_ids or set()))
        for n in so.scheduled_new_reqs:
            slots.discard(n.req_id)
            assert len(slots) < 2, f"No free indices: {sorted(slots)} + {n.req_id}"
            slots.add(n.req_id)
        ids = [n.req_id for n in so.scheduled_new_reqs] + list(so.scheduled_cached_reqs.req_ids)
        out = ModelRunnerOutput(req_ids=ids, sampled_token_ids=[[7] for _ in ids])
        sched.update_from_output(so, with_report(out, report or {}))
        return so

    s = request(range(1, 41), "s", resumable=True)
    sched.add_request(s)
    sched.add_request(request(range(500, 540), "c", max_tokens=3))
    step({"s": (0, zero, gx), "c": (0, zero, zero)})  # s rewinds to class x, c pins
    step()  # s resent in full: pins, samples its 1st token; c its 2nd
    sched.add_request(request(range(200, 240), "a"))
    sched.add_request(request(range(300, 340), "b"))
    sched.add_request(request(range(100, 120), "s", resumable=True))  # queued while running
    assert s.status == RequestStatus.RUNNING and coord.state["s"].x == gx
    step()  # s and c stop; s continues with the update: restarted, enqueued behind a, b
    assert coord.cnt["session_restart"] == 1 and s.status == RequestStatus.WAITING
    so = step({"a": (0, zero, zero), "b": (0, zero, zero)})
    assert {n.req_id for n in so.scheduled_new_reqs} == {"a", "b"}
    assert "s" in so.preempted_req_ids and "s" not in slots
    for _ in range(4):
        step({"s": (coord.state["s"].epoch, zero, zero)})
    assert coord.state["s"].pinned and "s" in slots and coord.cnt["error"] == 0


def test_session_update_without_split_stays_a_spec_pass_on_its_class():
    from fp4local_abliterated.report import SPEC, g_to_bits

    sched, coord, request, step = _session_rig(split=False)
    gx = g_to_bits(0.5)
    s = request(range(1, 41))
    sched.add_request(s)
    step(7, {"s": (0, gx, gx)})  # whole prompt in one forward: latched, pins g*
    assert coord.state["s"].pinned and coord.state["s"].x == gx
    step(8)
    kept = s.num_computed_tokens
    sched.add_request(request(range(100, 120)))
    st = coord.state["s"]
    assert (st.mode, st.x, st.pinned) == (SPEC, gx, False)
    assert coord.cnt["session_restart"] == 0 and s.num_computed_tokens == kept > 0
