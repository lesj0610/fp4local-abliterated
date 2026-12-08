# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fp4local_abliterated.ablation import Gate, ablate, attach_abliteration
from fp4local_abliterated.adapters import QWEN4EXP

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(x: torch.Tensor, v: torch.Tensor, lam: float) -> torch.Tensor:
    xf = x.float()
    return (xf - lam * (xf @ v)[..., None] * v).to(x.dtype)


@pytest.mark.parametrize("shape", [(1, 2560), (7, 4, 2560)])
@pytest.mark.parametrize("lam", [1.0, 1.5])
def test_matches_fp32_projection(shape, lam):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(2560, device="cuda")
    v /= v.norm()

    out = ablate(x, v, lam)

    torch.testing.assert_close(out, _reference(x, v, lam), atol=0, rtol=1.6e-2)
    if lam == 1.0:
        assert (out.float() @ v).abs().max() < 0.05


def test_inplace_on_a_column_slice_leaves_the_rest():
    torch.manual_seed(0)
    kv = torch.randn(5, 3 * 2560, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(2560, device="cuda")
    v /= v.norm()
    expected = torch.cat([kv[:, :5120], _reference(kv[:, 5120:], v, 1.5)], dim=1)

    ablate(kv[:, 5120:], v, 1.5, inplace=True)

    torch.testing.assert_close(kv, expected, atol=0, rtol=1.6e-2)


def test_sharded_rows_are_rejected():
    x = torch.randn(3, 1280, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="full hidden rows"):
        ablate(x, torch.ones(2560, device="cuda"), 1.0)


class PPMissingLayer(nn.Identity):
    pass


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Linear(hidden, hidden, bias=False)


class Qwen4ExpPLELayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.kv_proj = nn.Linear(hidden, 3 * hidden, bias=False)


class Qwen4ExpModel(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.embed_tokens = PPMissingLayer()
        self.layers = nn.ModuleList([Qwen4ExpDecoderLayer(hidden), Qwen4ExpPLELayer(hidden)])


def test_hooks_follow_the_adapter():
    torch.manual_seed(0)
    hidden = 64
    v = torch.randn(hidden)
    v /= v.norm()
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0})
    with torch.device("cuda"):
        model = Qwen4ExpModel(hidden).to(torch.bfloat16)
        attach_abliteration(model, config, QWEN4EXP)
        x = torch.randn(5, hidden, dtype=torch.bfloat16)
    layer, ple = model.layers
    kv = ple.kv_proj(x)

    for write in (layer.self_attn(x), layer.mlp(x), kv[:, -hidden:]):
        assert (write.float() @ v.cuda()).abs().max() < 0.05
    assert torch.equal(kv[:, :-hidden], (x @ ple.kv_proj.weight.T)[:, :-hidden])
    assert torch.equal(model.embed_tokens(x), x)


def test_gated_rows_scale_lambda():
    torch.manual_seed(0)
    x = torch.randn(4, 2560, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(2560, device="cuda")
    v /= v.norm()
    gate = torch.tensor([0.0, 0.25, 1.0, 0.5], device="cuda")

    out = ablate(x, v, 1.5, gate=gate)

    expected = torch.stack([_reference(x[i], v, 1.5 * g) for i, g in enumerate(gate.tolist())])
    torch.testing.assert_close(out, expected, atol=0, rtol=1.6e-2)
    assert torch.equal(out[0], x[0])


def test_gate_ramp_and_residual_projection():
    hidden, streams = 8, 2
    v = torch.zeros(hidden, device="cuda")
    v[0] = 1.0
    gate = Gate({"layer": 0, "lo": 0.3, "hi": 0.4, "latch": False, "residual_lambda": 1.0})
    residual = torch.zeros(3, streams * hidden, device="cuda")
    residual[:, 0] = residual[:, hidden] = torch.tensor([0.2, 0.35, 0.9], device="cuda")

    out = gate.enter(residual, torch.arange(3, device="cuda"), v)

    torch.testing.assert_close(gate.g, torch.tensor([0.0, 0.5, 1.0], device="cuda"))
    torch.testing.assert_close(out[:, 0], torch.tensor([0.2, 0.175, 0.0], device="cuda"))
    assert torch.equal(out[:, 1:hidden], residual[:, 1:hidden])


def _run_gate(gate, v, scores, positions):
    residual = torch.zeros(len(scores), v.numel(), device="cuda")
    residual[:, 0] = torch.tensor(scores, device="cuda")
    gate.enter(residual, torch.tensor(positions, device="cuda"), v)
    return gate.g.tolist()


def _stage(gate, query_start_loc, slots, prompt_lens, fresh=()):
    cuda = {"device": "cuda", "dtype": torch.long}
    gate.stage(
        torch.tensor(query_start_loc, **cuda),
        torch.tensor(slots, **cuda),
        torch.tensor(prompt_lens, **cuda),
        torch.tensor(fresh, **cuda),
    )


def test_latch_holds_the_last_prompt_token_gate():
    v = torch.zeros(8, device="cuda")
    v[0] = 1.0
    gate = Gate({"layer": 0, "lo": 0.0, "hi": 1.0, "latch": True}, max_tokens=16, max_reqs=8)
    run = lambda scores, positions: _run_gate(gate, v, scores, positions)  # noqa: E731

    # Prefill: request in slot 3 (prompt ends on a scoring token), slot 5 (does not).
    _stage(gate, [0, 3, 5], [3, 5], [3, 2], fresh=[0, 1])
    assert run([0.0, 0.0, 1.0, 1.0, 0.0], [0, 1, 2, 0, 1]) == [1.0] * 3 + [0.0] * 2
    # Decode, padded to 4 tokens: generated tokens keep their request's gate.
    _stage(gate, [0, 1, 2], [3, 5], [3, 2])
    assert run([0.0, 1.0, 1.0, 1.0], [3, 2, 0, 0]) == [1.0, 0.0, 0.0, 0.0]
    # Speculative verification: three tokens per request, still generated tokens.
    _stage(gate, [0, 3, 6], [5, 3], [2, 3])
    assert run([1.0] * 3 + [0.0] * 3, [3, 4, 5, 4, 5, 6]) == [0.0] * 3 + [1.0] * 3
    # A new request in slot 3 whose cached prefix ends before its last prompt
    # token (prefix caching): the chunk latches its last prompt token, and a
    # generated token scheduled with it (placeholder draft) keeps that gate.
    _stage(gate, [0, 3], [3], [6], fresh=[0])
    assert run([1.0, 0.0, 1.0], [4, 5, 6]) == [0.0, 0.0, 0.0]
    # A chunked prompt: the first chunk's gate, then the last prompt token's.
    _stage(gate, [0, 2], [1], [4], fresh=[0])
    assert run([0.0, 1.0], [0, 1]) == [1.0, 1.0]
    _stage(gate, [0, 2], [1], [4])
    assert run([1.0, 0.0], [2, 3]) == [0.0, 0.0]
    _stage(gate, [0, 1], [1], [4])
    assert run([1.0], [4]) == [0.0]
    # A resumed request past its prompt latches the gate of its last token.
    _stage(gate, [0, 2], [6], [1], fresh=[0])
    assert run([0.0, 1.0], [7, 8]) == [1.0, 1.0]
    # Dummy runs: no rows, gate 0, latches untouched.
    gate.clear()
    assert run([1.0, 1.0], [0, 1]) == [0.0, 0.0]
    _stage(gate, [0, 1], [5], [2])
    assert run([1.0], [9]) == [0.0]


def test_gate_buffers_allocated_in_inference_mode_update_outside():
    # vLLM's first forward runs under inference mode, its warm-up runs do not.
    v = torch.zeros(8, device="cuda")
    v[0] = 1.0
    gate = Gate({"layer": 0, "lo": 0.0, "hi": 1.0, "latch": True}, max_tokens=16, max_reqs=8)
    with torch.inference_mode():
        _stage(gate, [0, 2], [3], [2], fresh=[0])
        assert _run_gate(gate, v, [0.0, 1.0], [0, 1]) == [1.0, 1.0]
    gate.clear()
    _stage(gate, [0, 1], [3], [2])
    assert _run_gate(gate, v, [0.0], [2]) == [1.0]


def test_latch_replays_in_a_cuda_graph():
    v = torch.zeros(8, device="cuda")
    v[0] = 1.0
    gate = Gate({"layer": 0, "lo": 0.0, "hi": 1.0, "latch": True}, max_tokens=16, max_reqs=8)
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

    def replay(scores, pos):
        residual[:, 0] = torch.tensor(scores, device="cuda")
        positions.copy_(torch.tensor(pos, device="cuda"))
        graph.replay()
        return gate.g_buf[:4].tolist()

    _stage(gate, [0, 2, 4], [2, 6], [2, 2], fresh=[0, 1])
    assert replay([0.0, 1.0, 1.0, 0.0], [0, 1, 0, 1]) == [1.0, 1.0, 0.0, 0.0]
    _stage(gate, [0, 1, 2], [6, 2], [2, 2])
    assert replay([1.0, 0.0, 1.0, 1.0], [2, 2, 0, 0]) == [0.0, 1.0, 0.0, 0.0]


class GatedResidual(nn.Module):
    def combine(self, hidden_states, block_output, injection):
        return hidden_states + block_output + injection


class GatedLayer(Qwen4ExpDecoderLayer):
    def __init__(self, hidden):
        super().__init__(hidden)
        self.attn_hyper_connection = GatedResidual()

    def forward(self, hidden_states, prev_block_output, prev_injection, positions):
        if prev_block_output is not None:
            hidden_states = self.attn_hyper_connection.combine(
                hidden_states, prev_block_output, prev_injection
            )
        return hidden_states, self.mlp(hidden_states)


GatedLayer.__name__ = "Qwen4ExpDecoderLayer"  # the adapter matches class names


class GatedModel(nn.Module):
    def __init__(self, hidden, n):
        super().__init__()
        self.embed_tokens = nn.Identity()
        self.layers = nn.ModuleList([GatedLayer(hidden) for _ in range(n)])


def test_gate_hooks_follow_the_gate_layer():
    torch.manual_seed(0)
    hidden = 64
    v = torch.zeros(hidden)
    v[0] = 1.0
    block = {"layer": 1, "lo": -100.0, "hi": -99.0, "latch": False, "residual_lambda": 1.0}
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0, "gate": block})
    with torch.device("cuda"):
        model = GatedModel(hidden, 3).to(torch.bfloat16)
        attach_abliteration(model, config, QWEN4EXP)
        x = torch.randn(5, hidden, dtype=torch.bfloat16)
        pos = torch.arange(5)
    before, at, after = model.layers

    _, out0 = before(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert torch.equal(out0, before.mlp(x))  # before the gate layer: untouched
    residual, out1 = at(hidden_states=x, prev_block_output=x, prev_injection=x, positions=pos)
    assert residual[:, 0].abs().max() < 0.05  # pending output folded in, then projected
    _, out2 = after(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    for write in (out1, out2):
        assert write[:, 0].abs().max() < 0.05


def _vllm_config(**kw):
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=object(),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=4),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=32),
        parallel_config=SimpleNamespace(pipeline_parallel_size=kw.get("pp", 1)),
    )


def test_gate_serves_with_default_features():
    config = SimpleNamespace(
        abliteration_config={"direction": [1.0, 0.0], "lambda": 1.0,
                             "gate": {"layer": 0, "lo": 0.0, "hi": 1.0}}
    )
    model = GatedModel(2, 1)
    attach_abliteration(model, config, QWEN4EXP, _vllm_config())
    assert model.ablit_gate.max_tokens == 64 and model.ablit_gate.max_reqs == 4
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert GPUModelRunner._fp4local_abliteration_gate


def test_gate_leaves_a_draft_model_unprojected():
    config = SimpleNamespace(
        abliteration_config={"direction": [1.0, 0.0], "lambda": 1.0,
                             "gate": {"layer": 0, "lo": 0.0, "hi": 1.0}}
    )
    draft = type("Qwen4ExpMTP", (GatedModel,), {})(2, 1)
    attach_abliteration(draft, config, QWEN4EXP, _vllm_config())
    assert not hasattr(draft, "ablit_gate")
    assert not draft.layers[0].mlp._forward_hooks


@pytest.mark.parametrize(
    "version,ok",
    [("0.32.0", False), ("0.32.1rc0", True), ("0.35.0rc1.dev460+g31ab6299e", True)],
)
def test_vllm_version_check(monkeypatch, version, ok):
    import vllm

    from fp4local_abliterated.ablation import _check_vllm_version

    monkeypatch.setattr(vllm, "__version__", version)
    if ok:
        _check_vllm_version()
    else:
        with pytest.raises(RuntimeError, match="0.32.1rc0 or newer"):
            _check_vllm_version()
