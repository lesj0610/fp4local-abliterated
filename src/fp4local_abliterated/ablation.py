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

The latch keys requests by the model runner's request slot (see
``_install_runner_hooks``) and only runs tensor ops on fixed buffers, so it
works with prefix caching, CUDA graphs, speculative decoding and pipeline
parallelism. A draft (MTP) model runs unprojected.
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


# Key of the per-token gate in the tensors pipeline-parallel stages exchange.
GATE_KEY = "fp4local_abliteration_gate"
# Query start of rows past the batch, so tokens past it map to no request.
_PAST_END = 1 << 62


class Gate:
    """Per-token gate computed at the gate layer, read by later writers.

    Every buffer has a fixed address and the hooks only run tensor ops on them,
    so the gate also works inside captured CUDA graphs: the model runner fills
    the per-row buffers (:meth:`stage`) before each forward, outside the graph.
    """

    def __init__(self, block: dict, max_tokens: int = 1 << 16, max_reqs: int = 1024):
        self.layer = int(block["layer"])
        self.lo = float(block["lo"])
        self.hi = float(block["hi"])
        self.latch = bool(block.get("latch", True))
        self.residual_lambda = float(block.get("residual_lambda", 0.0))
        if not self.hi > self.lo:
            raise ValueError("abliteration_config.gate: hi must exceed lo")
        self.max_tokens = max_tokens
        self.max_reqs = max_reqs
        self.has_layer = False  # this pipeline stage holds the gate layer
        self.t = 0  # tokens of the current forward (set eagerly or at capture)
        self.steps = 0
        self.g_buf: torch.Tensor | None = None

    def allocate(self, device) -> None:
        if self.g_buf is not None:
            return
        # The first forward runs under inference mode, but warm-up runs and
        # input staging may not: keep the buffers ordinary tensors so both
        # can update them in place.
        with torch.inference_mode(False):
            rows = self.max_reqs + 1  # the last row and slot take padding
            kw = {"device": device}
            self.g_buf = torch.zeros(self.max_tokens, dtype=torch.float32, **kw)
            self.latch_g = torch.zeros(rows, dtype=torch.float32, **kw)
            self.row_qsl = torch.full((rows + 1,), _PAST_END, dtype=torch.long, **kw)
            self.row_req = torch.full((rows,), self.max_reqs, dtype=torch.long, **kw)
            self.row_plen = torch.zeros(rows, dtype=torch.long, **kw)
            self.row_valid = torch.zeros(rows, dtype=torch.bool, **kw)
            self.row_fresh = torch.zeros(rows, dtype=torch.bool, **kw)
            # Last gated forward: requests, latches set, requests gated on.
            self.stats = torch.zeros(3, dtype=torch.long, **kw)

    @property
    def g(self) -> torch.Tensor:
        return self.g_buf[: self.t]

    def stage(
        self,
        query_start_loc: torch.Tensor,
        req_idx: torch.Tensor,
        prompt_len: torch.Tensor,
        fresh_rows: torch.Tensor | None = None,
    ) -> None:
        """Describe the next forward's batch rows: query starts, stable request
        slots (``< max_reqs``), prompt lengths, and rows of requests that are
        new to their slot. Runs eagerly, before the forward or graph replay."""
        n = req_idx.numel()
        if n > self.max_reqs:
            raise RuntimeError(f"abliteration gate: {n} requests > {self.max_reqs}")
        self.allocate(req_idx.device)
        self.row_qsl.fill_(_PAST_END)
        self.row_qsl[: n + 1].copy_(query_start_loc[: n + 1])
        self.row_req.fill_(self.max_reqs)
        self.row_req[:n].copy_(req_idx)
        self.row_plen.zero_()
        self.row_plen[:n].copy_(prompt_len)
        self.row_valid.zero_()
        self.row_valid[:n] = True
        self.row_fresh.zero_()
        if fresh_rows is not None and fresh_rows.numel():
            self.row_fresh[fresh_rows] = True

    def clear(self) -> None:
        """No request rows (dummy runs): gate 0 and no latch updates."""
        if self.g_buf is None:
            return
        self.row_qsl.fill_(_PAST_END)
        self.row_req.fill_(self.max_reqs)
        self.row_valid.zero_()
        self.row_fresh.zero_()

    def _latched(self, gate: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Per-request gate held from the last prompt token through generation.

        A row whose scheduled tokens include prompt tokens latches the gate of
        the last of them; every token of the row then uses the request's latched
        gate, so prompt tokens of a chunk share the gate of its last prompt token
        and generated tokens (decode, speculative verification) keep the gate of
        the last prompt token. A request new to its slot that schedules no prompt
        token (resumed past its prompt) latches the gate of its last token.
        """
        t = gate.shape[0]
        last_row = self.max_reqs
        pos = positions.reshape(-1, positions.shape[-1])[0].long()
        qsl = self.row_qsl
        tok = torch.arange(t, device=gate.device)
        row = torch.searchsorted(qsl[1:], tok, right=True).clamp_(max=last_row)
        start = qsl[:-1].clamp(max=t)
        qlen = (qsl[1:].clamp(max=t) - start).clamp_(min=0)
        start = start.clamp_(max=t - 1)
        n_prompt = torch.minimum((self.row_plen - pos[start]).clamp_(min=0), qlen)
        has_prompt = n_prompt > 0
        sets = self.row_valid & (has_prompt | (self.row_fresh & (qlen > 0)))
        src = (start + torch.where(has_prompt, n_prompt, qlen) - 1).clamp_(0, t - 1)
        new = torch.where(sets, gate[src], self.latch_g[self.row_req])
        self.latch_g[self.row_req] = new
        self.stats.copy_(
            torch.stack(
                (
                    self.row_valid.sum(),
                    sets.sum(),
                    (self.row_valid & (new > 0.5)).sum(),
                )
            )
        )
        return torch.where(self.row_valid[row], new[row], torch.zeros_like(gate))

    def enter(
        self, residual: torch.Tensor, positions: torch.Tensor, direction: torch.Tensor
    ) -> torch.Tensor:
        """Set the gate from the residual ``[T, streams * H]`` entering the gate
        layer; return that residual, projected when ``residual_lambda`` is set
        (writer projection alone cannot remove what earlier layers wrote)."""
        hidden = direction.numel()
        rows = residual.reshape(-1, residual.shape[-1])
        t = rows.shape[0]
        self.allocate(residual.device)
        if t > self.max_tokens:
            raise RuntimeError(f"abliteration gate: {t} tokens > {self.max_tokens}")
        streams = rows.view(t, -1, hidden).float()
        score = streams.mean(1) @ direction
        gate = ((score - self.lo) / (self.hi - self.lo)).clamp_(0.0, 1.0)
        if self.latch:
            gate = self._latched(gate, positions)
        self.t = t
        self.g_buf[:t].copy_(gate)
        if self.residual_lambda == 0.0:
            return residual
        coef = (streams @ direction) * (self.g * self.residual_lambda).unsqueeze(1)
        out = streams - coef.unsqueeze(-1) * direction
        return out.to(residual.dtype).view(residual.shape)

    # Pipeline parallelism: stages after the gate layer get the gate with the
    # hidden states (see models.py).
    def receive(self, gate: torch.Tensor) -> None:
        self.allocate(gate.device)
        self.t = gate.shape[0]
        self.g_buf[: self.t].copy_(gate)

    def send(self, num_tokens: int) -> torch.Tensor:
        self.allocate(torch.device("cuda", torch.cuda.current_device()))
        return self.g_buf[:num_tokens]

    def log(self) -> None:
        """Log the last forward's latch counts (synchronizes; call rarely)."""
        self.steps += 1
        if not (self.has_layer and self.latch and self.g_buf is not None):
            return
        if self.steps <= 3 or (_STATS_EVERY and self.steps % _STATS_EVERY == 0):
            reqs, sets, on = self.stats.tolist()
            logger.info(
                "abliteration gate latch: call=%d reqs=%d set=%d on=%d",
                self.steps,
                reqs,
                sets,
                on,
            )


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


# Gates of the models this process serves; the runner hooks below feed them.
_GATES: list[Gate] = []


def _stage_batch(gate: Gate, runner, scheduler_output, batch) -> None:
    n = batch.num_reqs
    idx = batch.idx_mapping[:n]
    new_ids = {r.req_id for r in scheduler_output.scheduled_new_reqs}
    fresh = [i for i, req_id in enumerate(batch.req_ids) if req_id in new_ids]
    fresh_rows = None
    if fresh:
        fresh_rows = torch.tensor(fresh, dtype=torch.long, pin_memory=True).to(
            idx.device, non_blocking=True
        )
    gate.log()
    gate.stage(
        batch.query_start_loc,
        idx,
        runner.req_states.prompt_len.gpu[idx],
        fresh_rows,
    )


def _install_runner_hooks() -> None:
    """Have vLLM's GPU model runner describe each batch to the gates.

    The latch needs the stable request slot and prompt length of every batch
    row, which the model's forward does not get; the runner has them right
    after it prepares the inputs, before it runs or replays the model.
    """
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except ImportError as e:
        raise RuntimeError(
            "abliteration gate latch needs vLLM's v1 GPU model runner "
            "(vllm.v1.worker.gpu.model_runner); this vLLM version is not supported"
        ) from e
    if getattr(GPUModelRunner, "_fp4local_abliteration_gate", False):
        return
    for name in ("prepare_inputs", "_dummy_run"):
        if not callable(getattr(GPUModelRunner, name, None)):
            raise RuntimeError(f"GPUModelRunner.{name} not found; vLLM not supported")
    prepare_inputs = GPUModelRunner.prepare_inputs
    dummy_run = GPUModelRunner._dummy_run

    def _prepare_inputs(self, scheduler_output, *args, **kwargs):
        batch = prepare_inputs(self, scheduler_output, *args, **kwargs)
        if getattr(self, "pcp_manager", None) is not None:
            raise NotImplementedError("abliteration gate latch: context parallel")
        for gate in _GATES:
            _stage_batch(gate, self, scheduler_output, batch)
        return batch

    def _dummy_run(self, *args, **kwargs):
        for gate in _GATES:
            gate.clear()
        return dummy_run(self, *args, **kwargs)

    GPUModelRunner.prepare_inputs = _prepare_inputs
    GPUModelRunner._dummy_run = _dummy_run
    GPUModelRunner._fp4local_abliteration_gate = True


def _add_gate_to_intermediate_tensors(model: nn.Module) -> None:
    """Pipeline stages after the gate layer get the gate with the hidden
    states: vLLM sends every tensor of these persistent buffers."""
    make_empty = model.make_empty_intermediate_tensors

    def make_empty_intermediate_tensors(batch_size, dtype, device):
        tensors = make_empty(batch_size, dtype, device)
        tensors.tensors[GATE_KEY] = torch.zeros(
            batch_size, dtype=torch.float32, device=device
        )
        return tensors

    model.make_empty_intermediate_tensors = make_empty_intermediate_tensors


def _gate_sizes(vllm_config) -> dict:
    if vllm_config is None:
        return {}
    scheduler = vllm_config.scheduler_config
    tokens = scheduler.max_num_batched_tokens
    capture = getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", 0)
    return {"max_tokens": max(tokens, capture or 0), "max_reqs": scheduler.max_num_seqs}


# 0.32.0 has no NVFP4 PLE tables (vllm-project/vllm#56273), which the NVFP4
# Qwen4Exp checkpoints this was tested with use. Checked here rather than
# declared as a dependency, so installing the plugin never makes the resolver
# replace packages of an existing vLLM install.
MIN_VLLM = "0.32.1rc0"


def _check_vllm_version() -> None:
    import vllm
    from packaging.version import InvalidVersion, Version

    try:
        too_old = Version(vllm.__version__) < Version(MIN_VLLM)
    except InvalidVersion:
        return
    if too_old:
        raise RuntimeError(
            f"abliteration needs vLLM {MIN_VLLM} or newer, found {vllm.__version__}"
        )


def attach_abliteration(
    model: nn.Module, hf_config, adapter: Adapter, vllm_config=None
) -> None:
    config = getattr(hf_config, "abliteration_config", None)
    if config is None:
        return
    _check_vllm_version()
    lam = float(config["lambda"])
    direction = torch.tensor(config["direction"], dtype=torch.float32)
    model.register_buffer(
        "ablit_direction", direction / direction.norm(), persistent=False
    )
    gate = None
    if config.get("gate") is not None:
        if adapter.gate_residual is None:
            raise NotImplementedError(
                f"{adapter.module} has no abliteration gate support"
            )
        if type(model).__name__.endswith("MTP"):
            # A draft model only proposes tokens and the target verifies them:
            # left unprojected it costs acceptance on gated requests only.
            logger.info(
                "Abliteration off on %s: the gate is applied by the target model",
                type(model).__name__,
            )
            return
        gate = Gate(config["gate"], **_gate_sizes(vllm_config))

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
    pp_size = 1 if vllm_config is None else vllm_config.parallel_config.pipeline_parallel_size
    if gate is not None and gate_layer is None and pp_size == 1:
        raise RuntimeError(f"abliteration gate layer {gate.layer} not found")
    if gate is not None and gate_layer is not None:
        gate_layer.register_forward_pre_hook(
            _gate_hook(model, gate, adapter), with_kwargs=True
        )
        gate.has_layer = True
    if gate is not None:
        model.ablit_gate = gate
        if gate.latch and vllm_config is not None:
            _install_runner_hooks()
            _GATES.append(gate)
        if pp_size > 1:
            _add_gate_to_intermediate_tensors(model)
    if gate is not None:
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
