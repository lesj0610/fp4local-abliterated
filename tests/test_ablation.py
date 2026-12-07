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


def _metadata(query_start_loc, slots):
    return SimpleNamespace(
        non_spec_query_start_loc=torch.tensor(query_start_loc, device="cuda"),
        non_spec_state_indices_tensor=torch.tensor(slots, device="cuda"),
        num_spec_decodes=0,
    )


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


def test_latch_holds_the_last_prompt_token_gate(monkeypatch):
    hidden = 8
    v = torch.zeros(hidden, device="cuda")
    v[0] = 1.0
    gate = Gate({"layer": 0, "lo": 0.0, "hi": 1.0, "latch": True})
    step = {}
    monkeypatch.setattr(gate, "_metadata", lambda: step["md"])

    def run(scores, positions):
        residual = torch.zeros(len(scores), hidden, device="cuda")
        residual[:, 0] = torch.tensor(scores, device="cuda")
        gate.enter(residual, torch.tensor(positions, device="cuda"), v)
        return gate.g.tolist()

    # Prefill: request in slot 3 (prompt ends on a scoring token), slot 5 (does not).
    step["md"] = _metadata([0, 3, 5], [3, 5])
    assert run([0.0, 0.0, 1.0, 1.0, 0.0], [0, 1, 2, 0, 1]) == [1.0] * 3 + [0.0] * 2
    # Decode: generated tokens keep their request's gate whatever they score.
    step["md"] = _metadata([0, 1, 2], [3, 5])
    assert run([0.0, 1.0], [3, 2]) == [1.0, 0.0]
    # A new request reusing slot 3 latches its own gate.
    step["md"] = _metadata([0, 2, 3], [3, 5])
    assert run([1.0, 0.0, 1.0], [0, 1, 3]) == [0.0, 0.0, 0.0]
    # Dummy runs without metadata get gate 0.
    step["md"] = None
    assert run([1.0, 1.0], [0, 1]) == [0.0, 0.0]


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


@pytest.mark.parametrize(
    "setting, message",
    [
        ({"enable_prefix_caching": True}, "--no-enable-prefix-caching"),
        ({"enforce_eager": False}, "--enforce-eager"),
        ({"speculative_config": object()}, "--speculative-config"),
    ],
)
def test_gate_refuses_unsupported_serving(setting, message):
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=setting.get("enable_prefix_caching", False)),
        model_config=SimpleNamespace(enforce_eager=setting.get("enforce_eager", True)),
        speculative_config=setting.get("speculative_config"),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    config = SimpleNamespace(
        abliteration_config={"direction": [1.0, 0.0], "lambda": 1.0,
                             "gate": {"layer": 0, "lo": 0.0, "hi": 1.0}}
    )
    with pytest.raises(ValueError, match=message):
        attach_abliteration(GatedModel(2, 1), config, QWEN4EXP, vllm_config)
