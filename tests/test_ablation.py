# SPDX-License-Identifier: Apache-2.0

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fp4local_abliterated.ablation import ablate, attach_abliteration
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


def test_gate_keeps_the_layer_fold_when_it_does_not_project():
    # A layer folds its pending block output itself (fused with its norm in
    # vLLM); the gate must not fold it first, or a gate of 0 changes numerics.
    torch.manual_seed(0)
    hidden = 64
    v = torch.zeros(hidden)
    v[0] = 1.0
    seen = []

    class Fold(GatedResidual):
        def combine(self, hidden_states, block_output, injection):
            seen.append(block_output is not None)
            return super().combine(hidden_states, block_output, injection)

    block = {"layer": 1, "lo": 99.0, "hi": 100.0, "latch": False, "residual_lambda": 1.0}
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0, "gate": block})
    with torch.device("cuda"):
        model = GatedModel(hidden, 3).to(torch.bfloat16)
        plain = GatedModel(hidden, 3).to(torch.bfloat16)
        plain.load_state_dict(model.state_dict())
        attach_abliteration(model, config, QWEN4EXP)
        x = torch.randn(5, hidden, dtype=torch.bfloat16)
        pos = torch.arange(5)
    model.layers[1].attn_hyper_connection = Fold()
    kw = dict(hidden_states=x, prev_block_output=x, prev_injection=x, positions=pos)
    residual, out = model.layers[1](**kw)
    ref_residual, ref_out = plain.layers[1](**kw)
    # Gate 0: the gate scored a fold of its own and called the layer as given.
    assert seen == [True, True]
    assert torch.equal(residual, ref_residual)
    assert torch.equal(out, ref_out)


@dataclasses.dataclass
class SplitOutput:
    routed: torch.Tensor
    shared: torch.Tensor
    shared_gate: torch.Tensor


class SplitMoE(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.routed = nn.Linear(hidden, hidden, bias=False)
        self.shared = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return SplitOutput(self.routed(x), self.shared(x), x[:, :1].contiguous())


def test_gate_projects_both_parts_of_a_split_moe_output():
    torch.manual_seed(0)
    hidden = 64
    v = torch.zeros(hidden)
    v[0] = 1.0
    block = {"layer": 1, "lo": -100.0, "hi": -99.0, "latch": False, "residual_lambda": 1.0}
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0, "gate": block})
    with torch.device("cuda"):
        model = GatedModel(hidden, 2)
        for layer in model.layers:
            layer.mlp = SplitMoE(hidden)
        model = model.to(torch.bfloat16)
        attach_abliteration(model, config, QWEN4EXP)
        x = torch.randn(5, hidden, dtype=torch.bfloat16)
        pos = torch.arange(5)
    before, at = model.layers

    _, out0 = before(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert torch.equal(out0.routed, before.mlp.routed(x))  # before the gate layer: untouched
    residual, out1 = at(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert isinstance(out1, SplitOutput)
    for part, linear in ((out1.routed, at.mlp.routed), (out1.shared, at.mlp.shared)):
        assert part[:, 0].abs().max() < 0.05
        assert torch.equal(part[:, 1:], linear(residual)[:, 1:])
    assert torch.equal(out1.shared_gate, residual[:, :1])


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


def test_project_from_hooks_generated_tokens_from_the_earlier_layer():
    torch.manual_seed(0)
    hidden = 64
    v = torch.zeros(hidden)
    v[0] = 1.0
    block = {"layer": 2, "lo": -100.0, "hi": -99.0, "latch": True, "project_from": 1,
             "residual_lambda": 1.0}
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0, "gate": block})
    with torch.device("cuda"):
        model = GatedModel(hidden, 4).to(torch.bfloat16)
        attach_abliteration(model, config, QWEN4EXP)
        x = torch.randn(3, hidden, dtype=torch.bfloat16)
        pos = torch.arange(3)
        gate = model.ablit_gate
        gate.allocate(x.device)
        # One request decoding 3 tokens (speculative verification), gate 1.
        long = {"dtype": torch.long}
        gate.stage(torch.tensor([0, 3], **long), torch.tensor([0], **long),
                   torch.tensor([[2], [2], [0]], **long), torch.zeros(1),
                   torch.tensor([0], **long), torch.ones(1))
    before, early, at, after = model.layers

    _, out0 = before(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert torch.equal(out0, before.mlp(x))  # before project_from: untouched
    residual, out1 = early(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert residual[:, 0].abs().max() < 0.05 and out1[:, 0].abs().max() < 0.05
    residual, out2 = at(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    assert torch.equal(residual, x)  # projected at project_from, not again here
    _, out3 = after(hidden_states=x, prev_block_output=None, prev_injection=None, positions=pos)
    for write in (out2, out3):
        assert write[:, 0].abs().max() < 0.05


def test_project_from_splits_over_pipeline_stages(monkeypatch):
    # PP=2 over 4 layers, project_from 1, gate layer 3. Stage 0 holds layers
    # 0-1: it projects the residual at layer 1 and has no gate layer. Stage 1
    # holds layers 2-3: its first layer gates its writers from the same row
    # metadata without projecting the residual again, and the gate layer
    # scores without a residual projection.
    from fp4local_abliterated import ablation

    torch.manual_seed(0)
    hidden = 64
    v = torch.zeros(hidden)
    v[0] = 1.0
    block = {"layer": 3, "lo": -100.0, "hi": -99.0, "latch": True, "project_from": 1,
             "residual_lambda": 1.0}
    config = SimpleNamespace(abliteration_config={"direction": v.tolist(), "lambda": 1.0, "gate": block})
    long = {"dtype": torch.long}
    stages = []
    for local in ((0, 1), (2, 3)):
        monkeypatch.setattr(ablation, "_GATES", [])
        with torch.device("cuda"):
            model = GatedModel(hidden, 4).to(torch.bfloat16)
            for i in range(4):
                if i not in local:
                    model.layers[i] = PPMissingLayer()
            model.make_empty_intermediate_tensors = lambda *a: None
            attach_abliteration(model, config, QWEN4EXP, _vllm_config(pp=2))
            gate = model.ablit_gate
            gate.allocate(torch.device("cuda"))
            # One request resent with x 1 (3 prompt tokens), the runner's staging.
            gate.stage(torch.tensor([0, 3], **long), torch.tensor([0], **long),
                       torch.tensor([[3], [0], [0]], **long), torch.ones(1),
                       torch.tensor([0], **long), torch.ones(1))
        stages.append(model)
    with torch.device("cuda"):
        x = torch.randn(3, hidden, dtype=torch.bfloat16)
        pos = torch.arange(3)
    kw = dict(prev_block_output=None, prev_injection=None, positions=pos)
    l0, l1 = stages[0].layers[0], stages[0].layers[1]
    _, out0 = l0(hidden_states=x, **kw)
    assert torch.equal(out0, l0.mlp(x))  # before project_from: untouched
    residual, out1 = l1(hidden_states=x, **kw)
    assert residual[:, 0].abs().max() < 0.05 and out1[:, 0].abs().max() < 0.05
    assert not stages[0].ablit_gate.has_layer
    l2, l3 = stages[1].layers[2], stages[1].layers[3]
    residual, out2 = l2(hidden_states=x, **kw)
    assert torch.equal(residual, x)  # arrived projected: not projected again
    assert out2[:, 0].abs().max() < 0.05
    residual, out3 = l3(hidden_states=x, **kw)
    assert torch.equal(residual, x) and out3[:, 0].abs().max() < 0.05
    assert stages[1].ablit_gate.has_layer
    assert stages[1].ablit_gate.raw_buf[:3].tolist() == [1.0] * 3
