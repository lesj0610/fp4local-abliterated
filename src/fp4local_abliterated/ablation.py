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
* with ``latch`` every token of a request (prompt tokens from that layer on,
  and generated tokens) uses the gate ``g*`` of its last prompt token, however
  the prompt is chunked, cached, preempted or split over pipeline stages, so a
  prompt that does not score is served unchanged;
* with ``project_from`` (below ``layer``, latch only) the gate is still read
  at ``layer`` but every token is projected from that earlier layer on with a
  gate known before the forward: its entry residual with ``residual_lambda *
  x`` and its writers and later ones with ``lambda * x``. A pass applies the
  metadata gate x to its prompt (x = 0 for a first pass) and reports the gate
  ``g*`` its last prompt token scored at ``layer``; the scheduler pins x when
  x == g* and otherwise recomputes the request with x = g* (rewind), so a
  prompt that scores is projected from ``project_from`` in full.

The latch has two halves. The scheduler (scheduler.py) keys the prefix cache by
gate class and tells the runner, per request, whether this pass may take the
gate of its last prompt token (FRESH) or must apply a known gate x (SPEC). The
runner (``_install_runner_hooks``) describes each batch row to the gate, which
only runs tensor ops on fixed buffers (CUDA graphs), and reports the gate it
applied to the last prompt token and the gate that token scored; the scheduler
pins the request or recomputes it with ``g*``. A draft (MTP) model runs
unprojected.
"""

import dataclasses
import functools
import os
import re

import numpy as np
import torch
from torch import nn

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import ModelRunnerOutput

from .adapters import Adapter
from .report import ARG, FRESH, bits_to_g, valid_g_bits, with_report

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


# Keys of the per-token applied and raw gates in the tensors pipeline-parallel
# stages exchange.
GATE_KEY = "fp4local_abliteration_gate"
RAW_KEY = "fp4local_abliteration_raw_gate"
# Query start of rows past the batch, so tokens past it map to no request.
_PAST_END = 1 << 62


def _shift(base: torch.Tensor, coef: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """``base`` ``[T, streams * H]`` minus ``coef`` ``[T, streams]`` times
    ``direction`` per stream, in fp32. ``coef`` is measured on the residual that
    ``base`` folds into (see ``Adapter.gate_residual``), so the layer's own fold
    of the result equals that residual projected."""
    t, hidden = coef.shape[0], direction.numel()
    streams = base.reshape(t, -1, hidden).float()
    out = streams - coef.unsqueeze(-1) * direction
    return out.to(base.dtype).view(base.shape)


def _token_offset() -> int:
    """First token of the running micro-batch in the batch (dual batch overlap)."""
    try:
        from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset
    except ImportError:
        return 0
    return dbo_current_ubatch_token_offset()


class Gate:
    """Per-token gate computed at the gate layer, read by later writers.

    Every buffer has a fixed address and the hooks only run tensor ops on them,
    so the gate also works inside captured CUDA graphs: the model runner fills
    the per-row buffers (:meth:`stage`) before each forward, outside the graph.
    Buffers are indexed by the token's place in the whole batch; a micro-batch
    (dual batch overlap) works on its own token range.
    """

    def __init__(self, block: dict, max_tokens: int = 1 << 16, max_reqs: int = 1024):
        self.layer = int(block["layer"])
        self.lo = float(block["lo"])
        self.hi = float(block["hi"])
        self.latch = bool(block.get("latch", True))
        self.residual_lambda = float(block.get("residual_lambda", 0.0))
        self.project_from = int(block.get("project_from", self.layer))
        if not self.hi > self.lo:
            raise ValueError("abliteration_config.gate: hi must exceed lo")
        if not 0 <= self.project_from <= self.layer:
            raise ValueError("abliteration_config.gate: project_from must be in [0, layer]")
        if self.project_from < self.layer and not self.latch:
            raise ValueError("abliteration_config.gate: project_from needs latch")
        self.max_tokens = max_tokens
        self.max_reqs = max_reqs
        self.has_layer = False  # this pipeline stage holds the gate layer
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
            self.raw_buf = torch.zeros(self.max_tokens, dtype=torch.float32, **kw)
            # project_from: gate of each token's writers before the gate layer.
            self.pre_buf = torch.zeros(self.max_tokens, dtype=torch.float32, **kw)
            # Gate of each request slot's generated tokens.
            self.slot_g = torch.zeros(rows, dtype=torch.float32, **kw)
            self.row_qsl = torch.full((rows + 1,), _PAST_END, dtype=torch.long, **kw)
            self.row_req = torch.full((rows,), self.max_reqs, dtype=torch.long, **kw)
            self.row_plen = torch.zeros(rows, dtype=torch.long, **kw)
            self.row_done = torch.zeros(rows, dtype=torch.long, **kw)
            self.row_valid = torch.zeros(rows, dtype=torch.bool, **kw)
            self.row_fresh = torch.zeros(rows, dtype=torch.bool, **kw)
            self.row_x = torch.zeros(rows, dtype=torch.float32, **kw)
            # Last gated forward: requests, last prompt tokens, requests gated on.
            self.stats = torch.zeros(3, dtype=torch.long, **kw)

    def g_for(self, num_tokens: int, early: bool = False) -> torch.Tensor:
        off = _token_offset()
        return (self.pre_buf if early else self.g_buf)[off : off + num_tokens]

    def stage(
        self,
        query_start_loc: torch.Tensor,
        req_idx: torch.Tensor,
        rows: torch.Tensor,
        x: torch.Tensor,
        new_slots: torch.Tensor | None = None,
        new_x: torch.Tensor | None = None,
    ) -> None:
        """Describe the next forward's batch rows. Runs eagerly, before the
        forward or graph replay.

        ``query_start_loc`` and ``req_idx`` (stable request slots, ``<
        max_reqs``) are the runner's; ``rows`` is ``[3, n]`` long: prompt
        length, tokens computed before this step, FRESH flag; ``x`` the gate a
        row applies to its prompt tokens when it cannot take its own. Slots of
        requests added this step start generated tokens at ``new_x``.
        """
        n = req_idx.numel()
        if n > self.max_reqs:
            raise RuntimeError(f"abliteration gate: {n} requests > {self.max_reqs}")
        self.allocate(req_idx.device)
        if new_slots is not None and new_slots.numel():
            self.slot_g[new_slots] = new_x
        self.row_qsl.fill_(_PAST_END)
        self.row_qsl[: n + 1].copy_(query_start_loc[: n + 1])
        self.row_req.fill_(self.max_reqs)
        self.row_req[:n].copy_(req_idx)
        self.row_plen.zero_()
        self.row_plen[:n].copy_(rows[0])
        self.row_done.zero_()
        self.row_done[:n].copy_(rows[1])
        self.row_fresh.zero_()
        self.row_fresh[:n].copy_(rows[2].bool())
        self.row_x.zero_()
        self.row_x[:n].copy_(x)
        self.row_valid.zero_()
        self.row_valid[:n] = True

    def clear(self) -> None:
        """No request rows (dummy runs): gate 0 and no latch updates."""
        if self.g_buf is None:
            return
        self.row_qsl.fill_(_PAST_END)
        self.row_req.fill_(self.max_reqs)
        self.row_valid.zero_()
        self.row_fresh.zero_()

    def _latched(self, raw: torch.Tensor, off: int) -> torch.Tensor:
        """Gate of every token of this micro-batch (batch tokens off .. off+t).

        A row is one request's tokens of this step: ``c`` computed before it,
        prompt length ``plen``. Prompt tokens of a row that holds positions
        0 .. plen-1 of a FRESH request in this micro-batch take the raw gate of
        token plen-1; prompt tokens of every other row take the row's ``x``.
        Generated tokens take the slot's gate, which the row that runs token
        plen-1 sets to the gate that token used (also for generated tokens
        recomputed in that row after a preemption).
        """
        t = raw.shape[0]
        last_row = self.max_reqs
        qsl = self.row_qsl
        tok = torch.arange(off, off + t, device=raw.device)
        row = torch.searchsorted(qsl[1:], tok, right=True).clamp_(max=last_row)
        start, end = qsl[:-1], qsl[1:]
        c, plen, valid = self.row_done, self.row_plen, self.row_valid
        prompt_row = valid & (c < plen)
        term = prompt_row & (c + (end - start) >= plen)
        src = start + (plen - 1 - c)
        here = term & (src >= off) & (src < off + t)
        whole = (start >= off) & (end <= off + t)
        fresh = self.row_fresh & (c == 0) & here & whole
        if self.project_from < self.layer:
            # Every token took its gate at project_from, before this score: no
            # latch, the report pins x or rewinds with g*.
            fresh = torch.zeros_like(fresh)
        used = torch.where(fresh, raw[(src - off).clamp(0, t - 1)], self.row_x)
        slot = self.row_req
        row_g = torch.where(prompt_row, used, self.slot_g[slot])
        row_g = torch.where(valid, row_g, torch.zeros_like(row_g))
        # Only rows of this micro-batch write their slot (the other one may be
        # running): the rest write the padding slot.
        self.slot_g[torch.where(here, slot, last_row)] = used
        self.stats.copy_(
            torch.stack((valid.sum(), here.sum(), (valid & (row_g > 0.5)).sum()))
        )
        return row_g[row]

    def early(
        self,
        residual: torch.Tensor,
        direction: torch.Tensor,
        project: bool = True,
        base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """At the entry of the first layer from ``project_from`` on that this
        pipeline stage holds: gate every token with a gate known before this
        forward and, at layer ``project_from`` itself (``project``), return the
        residual projected with ``residual_lambda``.

        The projection is measured on ``residual`` and applied to ``base``
        (default ``residual``), the layer input that ``residual`` folds; with
        no projection ``base`` comes back as is.

        Tokens of a prompt row (including generated tokens recomputed after a
        preemption) take the row's ``x``, the gate ``_latched`` gives them at
        ``layer`` too; tokens of a decode row take their slot's gate, which
        :meth:`stage` set to the ``x`` of the pass. Only row metadata is read,
        so every stage computes the same gates.
        """
        hidden = direction.numel()
        rows = residual.reshape(-1, residual.shape[-1])
        t = rows.shape[0]
        off = _token_offset()
        self.allocate(residual.device)
        if off + t > self.max_tokens:
            raise RuntimeError(f"abliteration gate: {off + t} tokens > {self.max_tokens}")
        qsl = self.row_qsl
        tok = torch.arange(off, off + t, device=residual.device)
        row = torch.searchsorted(qsl[1:], tok, right=True).clamp_(max=self.max_reqs)
        c, plen, valid = self.row_done, self.row_plen, self.row_valid
        row_g = torch.where(c < plen, self.row_x, self.slot_g[self.row_req])
        row_g = torch.where(valid, row_g, torch.zeros_like(row_g))
        pre = row_g[row]
        self.pre_buf[off : off + t].copy_(pre)
        base = residual if base is None else base
        if not project or self.residual_lambda == 0.0:
            return base
        streams = rows.view(t, -1, hidden).float()
        coef = (streams @ direction) * (pre * self.residual_lambda).unsqueeze(1)
        return _shift(base, coef, direction)

    def enter(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        direction: torch.Tensor,
        base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Set the gate from the residual ``[T, streams * H]`` entering the gate
        layer; return ``base`` (default ``residual``, see :meth:`early`),
        projected when ``residual_lambda`` is set (writer projection alone
        cannot remove what earlier layers wrote)."""
        hidden = direction.numel()
        rows = residual.reshape(-1, residual.shape[-1])
        t = rows.shape[0]
        off = _token_offset()
        self.allocate(residual.device)
        if off + t > self.max_tokens:
            raise RuntimeError(f"abliteration gate: {off + t} tokens > {self.max_tokens}")
        streams = rows.view(t, -1, hidden).float()
        score = streams.mean(1) @ direction
        raw = ((score - self.lo) / (self.hi - self.lo)).clamp_(0.0, 1.0)
        self.raw_buf[off : off + t].copy_(raw)
        gate = self._latched(raw, off) if self.latch else raw
        self.g_buf[off : off + t].copy_(gate)
        base = residual if base is None else base
        if self.residual_lambda == 0.0 or self.project_from < self.layer:
            # project_from: every token had its entry residual projected there.
            return base
        coef = (streams @ direction) * (gate * self.residual_lambda).unsqueeze(1)
        return _shift(base, coef, direction)

    # Pipeline parallelism: stages after the gate layer get the gate with the
    # hidden states (see models.py).
    def receive(self, gate: torch.Tensor, raw: torch.Tensor | None) -> None:
        self.allocate(gate.device)
        off = _token_offset()
        self.g_buf[off : off + gate.shape[0]].copy_(gate)
        if raw is not None:
            self.raw_buf[off : off + raw.shape[0]].copy_(raw)

    def send(self, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.allocate(torch.device("cuda", torch.cuda.current_device()))
        off = _token_offset()
        span = slice(off, off + num_tokens)
        return self.g_buf[span], self.raw_buf[span]

    def log(self) -> None:
        """Log the last forward's latch counts (synchronizes; call rarely)."""
        self.steps += 1
        if not (self.has_layer and self.latch and self.g_buf is not None):
            return
        if self.steps <= 3 or (_STATS_EVERY and self.steps % _STATS_EVERY == 0):
            reqs, sets, on = self.stats.tolist()
            logger.info(
                "abliteration gate latch: call=%d reqs=%d last_prompt=%d on=%d",
                self.steps,
                reqs,
                sets,
                on,
            )


def _hook(
    owner: nn.Module,
    lam: float,
    packed: bool,
    gate: Gate | None = None,
    early: bool = False,
):
    def hook(module, args, output):
        out = output[0] if isinstance(output, tuple) else output
        # A MoE block whose shared expert is added later returns its routed and
        # shared parts (vLLM's GatedSharedMoEOutput); the block writes
        # routed + sigmoid(shared_gate) * shared, a per-row combination, so
        # projecting both parts projects what it writes.
        split = hasattr(out, "routed") and hasattr(out, "shared")
        direction = owner.ablit_direction
        g = None
        if gate is not None:
            if gate.g_buf is None:
                raise RuntimeError("abliteration gate was not set before this write")
            g = gate.g_for((out.routed if split else out)[..., 0].numel(), early)
        if packed:
            ablate(out[..., -direction.numel() :], direction, lam, inplace=True, gate=g)
            return output
        if split:
            out = dataclasses.replace(
                out,
                routed=ablate(out.routed, direction, lam, gate=g),
                shared=ablate(out.shared, direction, lam, gate=g),
            )
            return (out, *output[1:]) if isinstance(output, tuple) else out
        out = ablate(out, direction, lam, gate=g)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    return hook


def _gate_hook(owner: nn.Module, gate: Gate, adapter: Adapter):
    def hook(module, args, kwargs):
        if args:
            raise RuntimeError("abliteration gate expects keyword arguments")
        residual = adapter.gate_residual(module, kwargs)
        out = gate.enter(
            residual,
            kwargs["positions"],
            owner.ablit_direction,
            base=kwargs["hidden_states"],
        )
        if out is not kwargs["hidden_states"]:
            kwargs = {**kwargs, "hidden_states": out}
        return args, kwargs

    return hook


def _early_hook(owner: nn.Module, gate: Gate, adapter: Adapter, project: bool):
    def hook(module, args, kwargs):
        if args:
            raise RuntimeError("abliteration gate expects keyword arguments")
        if not project:
            # A later stage's first layer before the gate layer: the residual
            # arrived projected; only set the gates of this stage's writers.
            gate.early(kwargs["hidden_states"], owner.ablit_direction, project=False)
            return args, kwargs
        residual = adapter.gate_residual(module, kwargs)
        out = gate.early(residual, owner.ablit_direction, base=kwargs["hidden_states"])
        if out is not kwargs["hidden_states"]:
            kwargs = {**kwargs, "hidden_states": out}
        return args, kwargs

    return hook


# Gates of the models this process serves; the runner hooks below feed them.
_GATES: list[Gate] = []
# Depth of vLLM warm-up calls in this worker process; see _warmup_scope.
_WARMUP = [0]


def _warmup_scope(fn):
    """Mark the calls of ``fn`` as vLLM warm-up: the worker then accepts the
    synthetic requests that warm-up builds itself, which do not pass through
    the scheduler and so carry no gate metadata. Warm-up discards their
    output."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _WARMUP[0] += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _WARMUP[0] -= 1

    return wrapper


def _slot_meta(runner) -> dict:
    meta = getattr(runner, "_fp4la_slots", None)
    if meta is None:
        meta = runner._fp4la_slots = {}  # request slot -> (fresh, x, epoch)
        runner._fp4la_new = {}  # request slot -> x, for slots added this step
    return meta


def _note_new_requests(runner, scheduler_output) -> None:
    """Record the scheduler's gate metadata of new (or resent) requests."""
    meta = _slot_meta(runner)
    index = runner.req_states.req_id_to_index
    for new in scheduler_output.scheduled_new_reqs:
        slot = index.get(new.req_id)
        if slot is None:
            continue
        sp = new.sampling_params
        a = ((sp.extra_args or {}) if sp is not None else {}).get(ARG)
        if not isinstance(a, dict) or not valid_g_bits(a.get("x_bits")):
            if _WARMUP[0]:
                meta[slot] = (True, 0.0, 0)
                runner._fp4la_new[slot] = 0.0
                continue
            raise RuntimeError(
                f"abliteration gate latch: request {new.req_id} has no gate metadata; "
                "the scheduler side of fp4local-abliterated is not installed"
            )
        x = bits_to_g(a["x_bits"])
        meta[slot] = (a.get("mode") == FRESH, x, int(a["epoch"]))
        runner._fp4la_new[slot] = x


def _stage_batch(runner, batch) -> None:
    """Describe the batch rows to the gates; note the rows that run the last
    prompt token of their request, for the report."""
    n = batch.num_reqs
    meta = _slot_meta(runner)
    idx_np = batch.idx_mapping_np[:n]
    plen = runner.req_states.prompt_len.np[idx_np].astype(np.int64)
    done = np.asarray(batch.num_computed_tokens_np[:n], dtype=np.int64)
    sched = np.asarray(batch.num_scheduled_tokens[:n], dtype=np.int64)
    try:
        rows_meta = [meta[int(i)] for i in idx_np]
    except KeyError as e:
        raise RuntimeError(f"abliteration gate latch: request slot {e} has no metadata")
    fresh = np.array([m[0] for m in rows_meta], dtype=np.int64)
    x = np.array([m[1] for m in rows_meta], dtype=np.float32)
    # Prompt rows have no draft tokens, so their scheduled count is exact.
    term = np.flatnonzero((done < plen) & (plen <= done + sched))
    runner._fp4la_term = [
        (batch.req_ids[i], rows_meta[i][2], int(i), int(plen[i] - 1 - done[i]))
        for i in term
    ]
    new = runner._fp4la_new
    runner._fp4la_new = {}
    device = batch.idx_mapping.device

    def h2d(a):
        return torch.from_numpy(a).pin_memory().to(device, non_blocking=True)

    rows = h2d(np.stack((plen, done, fresh)))
    x_gpu = h2d(x)
    new_slots = new_x = None
    if new:
        new_slots = h2d(np.fromiter(new.keys(), dtype=np.int64, count=len(new)))
        new_x = h2d(np.fromiter(new.values(), dtype=np.float32, count=len(new)))
    for gate in _GATES:
        gate.log()
        gate.stage(
            batch.query_start_loc, batch.idx_mapping[:n], rows, x_gpu, new_slots, new_x
        )


def _gather_report(runner) -> None:
    """After the forward (last pipeline stage): copy the applied and raw gate
    of every last prompt token to the host, before the next forward reuses
    the buffers."""
    term = runner._fp4la_term
    runner._fp4la_term = []
    runner._fp4la_report = None
    if not term or not _GATES:
        return
    gate = _GATES[0]
    device = gate.g_buf.device
    row = torch.tensor([t[2] for t in term], dtype=torch.long, pin_memory=True)
    off = torch.tensor([t[3] for t in term], dtype=torch.long, pin_memory=True)
    src = gate.row_qsl[row.to(device, non_blocking=True)] + off.to(
        device, non_blocking=True
    )
    vals = torch.stack((gate.g_buf[src], gate.raw_buf[src]), dim=1)
    host = torch.empty(vals.shape, dtype=torch.float32, pin_memory=True)
    host.copy_(vals, non_blocking=True)
    event = torch.cuda.Event()
    event.record()
    runner._fp4la_report = ([(t[0], t[1]) for t in term], host, event)


def _report(pending) -> dict[str, tuple[int, int, int]]:
    ids, host, event = pending
    event.synchronize()
    bits = (host.view(torch.int32).long() & 0xFFFFFFFF).tolist()
    return {rid: (epoch, used, raw) for (rid, epoch), (used, raw) in zip(ids, bits)}


def _wrap_warmup() -> None:
    """Run vLLM's warm-up entry points in _warmup_scope: the GPU worker's
    compile_or_warm_up_model (kernel warm-up, warmup_kernels, KV cache sizing
    warm-up) and elastic EP's warm-up of a new worker."""
    from vllm.v1.worker.gpu_worker import Worker

    if not callable(getattr(Worker, "compile_or_warm_up_model", None)):
        raise RuntimeError("Worker.compile_or_warm_up_model not found; vLLM not supported")
    Worker.compile_or_warm_up_model = _warmup_scope(Worker.compile_or_warm_up_model)
    try:
        from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor
    except ImportError:
        return
    if callable(getattr(ElasticEPScalingExecutor, "warmup_new_worker", None)):
        ElasticEPScalingExecutor.warmup_new_worker = _warmup_scope(
            ElasticEPScalingExecutor.warmup_new_worker
        )


def _install_runner_hooks() -> None:
    """Have vLLM's GPU model runner describe each batch to the gates and
    return the gate report with the step's output.

    The latch needs the stable request slot, prompt length, computed tokens and
    scheduler metadata of every batch row, which the model's forward does not
    get; the runner has them right after it prepares the inputs, before it runs
    or replays the model.
    """
    try:
        from vllm.v1.worker.gpu.async_utils import AsyncOutput
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    except ImportError as e:
        raise RuntimeError(
            "abliteration gate latch needs vLLM's v1 GPU model runner "
            "(vllm.v1.worker.gpu.model_runner); this vLLM version is not supported"
        ) from e
    if getattr(GPUModelRunner, "_fp4local_abliteration_gate", False):
        return
    names = ("add_requests", "prepare_inputs", "_dummy_run", "execute_model",
             "sample_tokens")
    for name in names:
        if not callable(getattr(GPUModelRunner, name, None)):
            raise RuntimeError(f"GPUModelRunner.{name} not found; vLLM not supported")
    if not callable(getattr(AsyncOutput, "get_output", None)):
        raise RuntimeError("AsyncOutput.get_output not found; vLLM not supported")
    add_requests = GPUModelRunner.add_requests
    prepare_inputs = GPUModelRunner.prepare_inputs
    dummy_run = GPUModelRunner._dummy_run
    execute_model = GPUModelRunner.execute_model
    sample_tokens = GPUModelRunner.sample_tokens
    get_output = AsyncOutput.get_output

    def _add_requests(self, scheduler_output, *args, **kwargs):
        out = add_requests(self, scheduler_output, *args, **kwargs)
        _note_new_requests(self, scheduler_output)
        return out

    def _prepare_inputs(self, scheduler_output, *args, **kwargs):
        batch = prepare_inputs(self, scheduler_output, *args, **kwargs)
        if getattr(self, "pcp_manager", None) is not None:
            raise NotImplementedError("abliteration gate latch: context parallel")
        _stage_batch(self, batch)
        return batch

    def _dummy_run(self, *args, **kwargs):
        for gate in _GATES:
            gate.clear()
        return dummy_run(self, *args, **kwargs)

    def _execute_model(self, scheduler_output, *args, **kwargs):
        self._fp4la_term = []
        self._fp4la_report = None
        out = execute_model(self, scheduler_output, *args, **kwargs)
        if self.is_last_pp_rank and self._fp4la_term:
            _gather_report(self)
        self._fp4la_term = []
        return out

    def _sample_tokens(self, *args, **kwargs):
        out = sample_tokens(self, *args, **kwargs)
        pending = getattr(self, "_fp4la_report", None)
        self._fp4la_report = None
        if pending is None:
            return out
        if isinstance(out, AsyncOutput):
            out._fp4la_report = pending
            return out
        if isinstance(out, ModelRunnerOutput):
            return with_report(out, _report(pending))
        return out

    def _get_output(self):
        out = get_output(self)
        pending = getattr(self, "_fp4la_report", None)
        if pending is None:
            return out
        self._fp4la_report = None
        return with_report(out, _report(pending))

    _wrap_warmup()
    GPUModelRunner.add_requests = _add_requests
    GPUModelRunner.prepare_inputs = _prepare_inputs
    GPUModelRunner._dummy_run = _dummy_run
    GPUModelRunner.execute_model = _execute_model
    GPUModelRunner.sample_tokens = _sample_tokens
    AsyncOutput.get_output = _get_output
    GPUModelRunner._fp4local_abliteration_gate = True


def _add_gate_to_intermediate_tensors(model: nn.Module) -> None:
    """Pipeline stages after the gate layer get the gate with the hidden
    states: vLLM sends every tensor of these persistent buffers."""
    make_empty = model.make_empty_intermediate_tensors

    def make_empty_intermediate_tensors(batch_size, dtype, device):
        tensors = make_empty(batch_size, dtype, device)
        for key in (GATE_KEY, RAW_KEY):
            tensors.tensors[key] = torch.zeros(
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
    early_layers = {}  # this stage's layers in project_from .. layer - 1
    for name, module in model.named_modules():
        kind = type(module).__name__
        match = _LAYER_RE.search(name)
        index = int(match.group(1)) if match else None
        if kind == adapter.layer_class:
            layers += 1
            if gate is not None and index == gate.layer:
                gate_layer = module
            if gate is not None and index is not None and gate.project_from <= index < gate.layer:
                early_layers[index] = module
        # Gated: writers before the gate layer, or before project_from (and the
        # embedding), stay as they are.
        if gate is not None and (index is None or index < gate.project_from):
            continue
        early = gate is not None and index < gate.layer
        before = sites
        for attr in adapter.writers.get(kind, ()):
            target = getattr(module, attr, None)
            if target is None or type(target).__name__ == "PPMissingLayer":
                continue
            packed = (kind, attr) in adapter.packed_writers
            target.register_forward_hook(_hook(model, lam, packed, gate, early))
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
    if gate is not None and gate.project_from < gate.layer:
        if gate.project_from not in early_layers and pp_size == 1:
            raise RuntimeError(f"abliteration project_from layer {gate.project_from} not found")
        if early_layers:
            first = min(early_layers)
            early_layers[first].register_forward_pre_hook(
                _early_hook(model, gate, adapter, first == gate.project_from),
                with_kwargs=True,
            )
    if gate is not None and gate_layer is not None:
        gate_layer.register_forward_pre_hook(
            _gate_hook(model, gate, adapter), with_kwargs=True
        )
        gate.has_layer = True
    if gate is not None:
        model.ablit_gate = gate
        if gate.latch and vllm_config is not None:
            if _GATES:
                raise RuntimeError("abliteration gate latch: one gated model per process")
            _install_runner_hooks()
            _GATES.append(gate)
        if pp_size > 1:
            _add_gate_to_intermediate_tensors(model)
    if gate is not None:
        logger.info(
            "Abliteration gate on %s: layer %d (project from %d), ramp %.4g..%.4g, "
            "latch %s, residual lambda %.4g",
            type(model).__name__,
            gate.layer,
            gate.project_from,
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
