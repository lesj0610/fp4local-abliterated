# SPDX-License-Identifier: Apache-2.0
"""Inference-time abliteration.

Every write into the residual stream has its component along the refusal
direction ``v`` scaled by ``1 - lam``: ``x - lam * (v . x) v``. This equals
editing those weights to ``W - lam * v v^T W`` but leaves the quantized weights
untouched. The writes are module outputs, so forward hooks apply it without
touching vLLM's model code; adapters.py says which modules they are.

The checkpoint enables it with a top-level ``abliteration_config`` block in
config.json (``direction``: hidden_size floats, ``lambda``), written by the
``fp4local-abliterate`` CLI.

With a ``gate`` sub-block the projection is conditional on the prompt:

* writers before decoder layer ``gate.layer`` (and the embedding) are left
  alone, so the residual entering that layer is the model's own;
* at the entry of that layer the score ``s = v . mean_streams(residual)`` of
  every token gives a gate ``g = clamp((s - lo) / (hi - lo), 0, 1)``, the
  residual is projected once with ``residual_lambda * g``, and the writers of
  that layer and later ones use ``lambda * g``;
* with ``latch`` each request keeps the gate of its last prompt token for the
  whole generation, so a prompt that does not score is served unchanged.

The latch keys requests by their linear-attention state slot, which needs
prefix caching off, eager mode and no speculative decoding; startup refuses
other settings.
"""

import os
import re

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .adapters import Adapter

logger = init_logger(f"vllm.{__name__}")

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
# Latch log every this many forwards (0: only the first three).
_STATS_EVERY = int(os.environ.get("FP4LOCAL_ABLITERATION_LATCH_LOG_EVERY", "0"))


@triton.jit
def _ablate_kernel(
    x_ptr,
    out_ptr,
    direction_ptr,
    gate_ptr,
    x_stride,
    out_stride,
    lam,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    GATED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    direction = tl.load(direction_ptr + offs, mask=mask, other=0.0)
    coef = tl.sum(x * direction) * lam
    if GATED:
        coef = coef * tl.load(gate_ptr + row)
    out = x - coef * direction
    tl.store(
        out_ptr + row * out_stride + offs, out.to(out_ptr.dtype.element_ty), mask=mask
    )


def ablate(
    x: torch.Tensor,
    direction: torch.Tensor,
    lam: float,
    inplace: bool = False,
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project ``x`` along its last dim in fp32; rows may be strided views.

    ``gate`` (fp32, one value per row) scales ``lam`` row by row.
    """
    if x.shape[-1] != direction.numel():
        raise ValueError(
            f"Abliteration needs full hidden rows ({direction.numel()}), got "
            f"{tuple(x.shape)}; tensor-parallel shards are not supported here"
        )
    rows = x.reshape(-1, x.shape[-1])
    if gate is not None and gate.shape != (rows.shape[0],):
        raise RuntimeError(
            f"Abliteration gate has shape {tuple(gate.shape)}, write has "
            f"{rows.shape[0]} rows"
        )
    if rows.stride(-1) != 1:
        if inplace:
            raise ValueError("In-place abliteration needs unit-stride rows")
        rows = rows.contiguous()
    out = rows if inplace else torch.empty(rows.shape, dtype=x.dtype, device=x.device)
    _ablate_kernel[(rows.shape[0],)](
        rows,
        out,
        direction,
        direction if gate is None else gate,
        rows.stride(0),
        out.stride(0),
        lam,
        N=rows.shape[1],
        BLOCK=triton.next_power_of_2(rows.shape[1]),
        GATED=gate is not None,
    )
    return x if inplace else out.view(x.shape)


class Gate:
    """Per-token gate computed at the gate layer, read by later writers."""

    # Latch table size: linear-attention state slots are indices below this.
    SLOTS = 1 << 20

    def __init__(self, block: dict):
        self.layer = int(block["layer"])
        self.lo = float(block["lo"])
        self.hi = float(block["hi"])
        self.latch = bool(block.get("latch", True))
        self.residual_lambda = float(block.get("residual_lambda", 0.0))
        if not self.hi > self.lo:
            raise ValueError("abliteration_config.gate: hi must exceed lo")
        self.g: torch.Tensor | None = None
        self.latch_g: torch.Tensor | None = None
        self.latch_pos: torch.Tensor | None = None
        self.md_key: str | None = None
        self.calls = 0
        self.no_md = 0

    def _metadata(self):
        """The linear-attention metadata of this forward, or None (dummy runs)."""
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        if not is_forward_context_available():
            return None
        md = get_forward_context().attn_metadata
        if isinstance(md, list):
            raise NotImplementedError("gate latch does not support micro-batching")
        if not md:
            return None
        if self.md_key not in md:
            key = next(
                (
                    k
                    for k, v in md.items()
                    if hasattr(v, "non_spec_state_indices_tensor")
                ),
                None,
            )
            if key is None:
                # Kernel-autotune dummy runs carry no linear-attention metadata:
                # treat them like profiling (gate 0).
                self.no_md += 1
                if self.no_md <= 3:
                    logger.info(
                        "abliteration gate latch: no linear-attention metadata "
                        "(keys=%d), gate 0 for this forward",
                        len(md),
                    )
                return None
            self.md_key = key
        return md[self.md_key]

    def _latched(self, gate: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Per-request gate held from the last prompt token through generation.

        A request's gate is the per-token gate of the last token it scheduled
        in a prefill step (query length > 1). A single-token step keeps the
        latched value when the slot was last set at the previous position of
        the same request; otherwise (a fresh request whose only scheduled token
        is its last prompt token) it latches that token's gate.
        """
        md = self._metadata()
        t = gate.shape[0]
        if md is None:  # profiling / dummy run
            return torch.zeros_like(gate)
        if md.num_spec_decodes:
            raise NotImplementedError(
                "gate latch does not support speculative decoding"
            )
        qsl = md.non_spec_query_start_loc.long()
        slots = md.non_spec_state_indices_tensor.long()
        if self.latch_g is None:
            self.latch_g = torch.zeros(
                self.SLOTS, dtype=torch.float32, device=gate.device
            )
            self.latch_pos = torch.full(
                (self.SLOTS,), -2, dtype=torch.long, device=gate.device
            )
        pos = positions.reshape(-1, positions.shape[-1])[0].long()
        ntok = qsl[-1]
        last = (qsl[1:] - 1).clamp(0, t - 1)
        g_last = gate[last]
        p_last = pos[last]
        qlen = qsl[1:] - qsl[:-1]
        keep = (qlen == 1) & (self.latch_pos[slots] == p_last - 1)
        g_req = torch.where(keep, self.latch_g[slots], g_last)
        real = qlen > 0
        self.latch_g[slots[real]] = g_req[real]
        self.latch_pos[slots[real]] = p_last[real]
        self.calls += 1
        if self.calls <= 3 or (_STATS_EVERY and self.calls % _STATS_EVERY == 0):
            logger.info(
                "abliteration gate latch: call=%d reqs=%d kept=%d on=%d tokens=%d",
                self.calls,
                int(real.sum()),
                int((keep & real).sum()),
                int(((g_req > 0.5) & real).sum()),
                t,
            )
        tok = torch.arange(t, device=gate.device)
        req = torch.searchsorted(qsl[1:].contiguous(), tok, right=True).clamp_(
            max=qsl.numel() - 2
        )
        return torch.where(tok < ntok, g_req[req], torch.zeros_like(gate))

    def enter(
        self, residual: torch.Tensor, positions: torch.Tensor, direction: torch.Tensor
    ) -> torch.Tensor:
        """Set the gate from the residual ``[T, streams * H]`` entering the gate
        layer; return that residual, projected when ``residual_lambda`` is set
        (writer projection alone cannot remove what earlier layers wrote)."""
        hidden = direction.numel()
        rows = residual.reshape(-1, residual.shape[-1])
        streams = rows.view(rows.shape[0], -1, hidden).float()
        score = streams.mean(1) @ direction
        gate = ((score - self.lo) / (self.hi - self.lo)).clamp_(0.0, 1.0)
        if self.latch:
            gate = self._latched(gate, positions)
        self.g = gate.contiguous()
        if self.residual_lambda == 0.0:
            return residual
        coef = (streams @ direction) * (gate * self.residual_lambda).unsqueeze(1)
        out = streams - coef.unsqueeze(-1) * direction
        return out.to(residual.dtype).view(residual.shape)


def _hook(owner: nn.Module, lam: float, packed: bool, gate: Gate | None = None):
    def hook(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        direction = owner.ablit_direction
        g = None
        if gate is not None:
            g = gate.g
            if g is None:
                raise RuntimeError("abliteration gate was not set before this write")
        if packed:
            ablate(out[..., -direction.numel() :], direction, lam, inplace=True, gate=g)
            return output
        out = ablate(out, direction, lam, gate=g)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    return hook


def _gate_hook(owner: nn.Module, gate: Gate, adapter: Adapter):
    def hook(module, args, kwargs):
        if args:
            raise RuntimeError("abliteration gate expects keyword arguments")
        residual, kwargs = adapter.gate_residual(module, kwargs)
        kwargs["hidden_states"] = gate.enter(
            residual, kwargs["positions"], owner.ablit_direction
        )
        return args, kwargs

    return hook


def _check_gate_support(vllm_config, adapter: Adapter, model: nn.Module) -> None:
    if adapter.gate_residual is None:
        raise NotImplementedError(f"{adapter.module} has no abliteration gate support")
    if type(model).__name__.endswith("MTP"):
        raise NotImplementedError(
            "abliteration gate does not support speculative decoding (MTP draft)"
        )
    if vllm_config is None:
        return
    problems = []
    if vllm_config.cache_config.enable_prefix_caching:
        problems.append("pass --no-enable-prefix-caching")
    if not vllm_config.model_config.enforce_eager:
        problems.append("pass --enforce-eager")
    if vllm_config.speculative_config is not None:
        problems.append("drop --speculative-config")
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        problems.append("use pipeline parallel size 1")
    if problems:
        raise ValueError(
            "abliteration_config.gate keeps per-request state: " + "; ".join(problems)
        )


def attach_abliteration(
    model: nn.Module, hf_config, adapter: Adapter, vllm_config=None
) -> None:
    config = getattr(hf_config, "abliteration_config", None)
    if config is None:
        return
    lam = float(config["lambda"])
    direction = torch.tensor(config["direction"], dtype=torch.float32)
    model.register_buffer(
        "ablit_direction", direction / direction.norm(), persistent=False
    )
    gate = None
    if config.get("gate") is not None:
        _check_gate_support(vllm_config, adapter, model)
        gate = Gate(config["gate"])

    sites = 0
    layers = 0
    hooked_layers = 0
    gate_layer = None
    for name, module in model.named_modules():
        kind = type(module).__name__
        match = _LAYER_RE.search(name)
        index = int(match.group(1)) if match else None
        if kind == adapter.layer_class:
            layers += 1
            if gate is not None and index == gate.layer:
                gate_layer = module
        # Gated: writers before the gate layer (and the embedding) stay as they are.
        if gate is not None and (index is None or index < gate.layer):
            continue
        before = sites
        for attr in adapter.writers.get(kind, ()):
            target = getattr(module, attr, None)
            if target is None or type(target).__name__ == "PPMissingLayer":
                continue
            packed = (kind, attr) in adapter.packed_writers
            target.register_forward_hook(_hook(model, lam, packed, gate))
            sites += 1
        if kind == adapter.layer_class and sites > before:
            hooked_layers += 1

    if layers == 0:
        raise RuntimeError(
            f"{type(model).__name__} has an abliteration_config but no "
            f"{adapter.layer_class} was found; this vLLM version is not supported"
        )
    if gate is not None:
        if gate_layer is None:
            raise RuntimeError(f"abliteration gate layer {gate.layer} not found")
        gate_layer.register_forward_pre_hook(
            _gate_hook(model, gate, adapter), with_kwargs=True
        )
        logger.info(
            "Abliteration gate on %s: layer %d, ramp %.4g..%.4g, latch %s, "
            "residual lambda %.4g",
            type(model).__name__,
            gate.layer,
            gate.lo,
            gate.hi,
            gate.latch,
            gate.residual_lambda,
        )
    logger.info(
        "Abliteration on %s: lambda %.4g, %d residual writes in %d layers",
        type(model).__name__,
        lam,
        sites,
        hooked_layers,
    )
