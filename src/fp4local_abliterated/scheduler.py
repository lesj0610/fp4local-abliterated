# SPDX-License-Identifier: Apache-2.0
"""Scheduler side of the latched gate: one gate per request, cache-safe.

The runner latches the gate ``g*`` of a request's last prompt token for every
prompt token (layers from the gate layer on) and every generated token. KV
written under a gate is only valid for that gate, so the prefix cache is keyed
by it (``_fp4la_ns``, see :func:`install_hasher`):

FRESH: a request with no hit in a published gate class is keyed by a private
class (namespace, "tmp", request id, epoch) nobody else can look up, so every
vLLM cache path runs unchanged. If the runner sees positions 0 .. plen-1 in one
forward it applies the gate of token plen-1 to every token; otherwise it
applies the metadata guess x.
SPEC(x): a request with a hit in gate class x is keyed by x at once.
Report (epoch, used, g*) at the last prompt token:
  used == g*  -> pin g*; a FRESH pass renames its private keys to the g* keys
                 (every key is block_hashes[j] + group id, so old j -> new j);
  used != g*  -> rewind before the original update: preempt with
                 drop_stale_output, evict the private keys, key by g*, pin,
                 resume (resent in full).
A pinned request ignores later reports, so at most one rewind per request.
Failed report (terminal prompt step executed but no report, or a report whose
bits are not a valid gate): preempt with drop_stale_output (sample and prompt
logprobs of that step are never delivered), new epoch, same mode; a second
failure finishes the request with an error. Nothing is pinned on failure.
KV events: a private pass's BlockStored are held and released renamed at pin
(live (hash, group) prefix only); its BlockRemoved are never published; a
take_events filter drops any event naming a private hash.
KV connector: plugin requests are invisible to it (no load, no save/export).
Streaming session update: new SPEC pass on the pinned class, unpinned.
project_from (split): the runner projects every token of a pass with x from
project_from on, before the gate layer that scores g*, so a pass with x != 0
cannot report a clean g*. A new request only looks up class 0 (FRESH or
SPEC(0)); g* != 0 rewinds it once to SPEC(g*) pinned. A session update on
class 0 reports as above; on a class x != 0 the session frees its KV and the
extended prompt runs as a new class 0 pass.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import msgspec

from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.request import Request, RequestStatus

from .report import ARG, FRESH, NS_KEY, SPEC, g_to_bits, valid_g_bits

logger = init_logger(f"vllm.{__name__}")


@dataclass
class _St:
    epoch: int
    mode: str
    x: int  # gate bits applied when FRESH is not possible / SPEC class
    pinned: bool = False
    tmp: bool = False  # keyed by the private class of this epoch
    held: list = field(default_factory=list)  # KV events of the private pass
    fail: int = 0  # failed terminal reports


class GateCoordinator:
    def __init__(self, scheduler, ns: str, registry_size: int = 8, split: bool = False):
        self.s = scheduler
        self.ns = ns
        self.split = split  # gate project_from < layer (see the module docstring)
        self.registry_size = registry_size
        self.registry: OrderedDict[int, None] = OrderedDict()  # published g classes
        self.state: dict[str, _St] = {}
        self.cnt = dict(late=0, unknown=0, rewind=0, pin=0, bad=0, missing=0, error=0,
                        rewind_preempted=0, new_pass=0, session=0, session_restart=0,
                        ext_hidden=0, renamed=0, evicted=0, events_dropped=0, events_trimmed=0,
                        removed_private=0, ev_filtered=0, ev_leak_stored=0)
        self._term: dict[int, tuple] = {}  # id(scheduler_output) -> (so, {rid: epoch})
        self._gone: set = set()  # plugin ids that left state since the last connector build
        self._retired: set = set()  # private chain hashes of ended passes
        self._schedule = scheduler.schedule
        scheduler.schedule = self.schedule
        self._session = scheduler._update_request_as_session
        scheduler._update_request_as_session = self.update_session
        self._add = scheduler.add_request
        self._update = scheduler.update_from_output
        self._free = scheduler._free_request
        scheduler.add_request = self.add_request
        scheduler.update_from_output = self.update_from_output
        scheduler._free_request = self.free_request
        self._preempt = scheduler._preempt_request
        scheduler._preempt_request = self.preempt_request
        pool = scheduler.kv_cache_manager.block_pool
        for name in ("cache_full_blocks", "cache_partial_block"):
            setattr(pool, name, self._hold_events(getattr(pool, name)))
        self._take = pool.take_events
        pool.take_events = self.take_events

    # ---- keys -------------------------------------------------------------
    def _rekey(self, r: Request, bits: int) -> None:
        r._fp4la_ns = (self.ns, bits)
        r.block_hashes.clear()
        r.update_block_hashes()

    def _key_tmp(self, r: Request, st: _St) -> None:
        r._fp4la_ns = (self.ns, ("tmp", r.request_id, st.epoch))
        r.block_hashes.clear()
        r.update_block_hashes()
        st.tmp = True

    def _hold_events(self, fn):
        def wrapped(request, *args, **kwargs):
            st = self.state.get(request.request_id)
            pool = self.s.kv_cache_manager.block_pool
            if st is None or not st.tmp or not pool.enable_kv_cache_events:
                return fn(request, *args, **kwargs)
            q = pool.kv_event_queue
            n0 = len(q)
            try:
                return fn(request, *args, **kwargs)
            finally:
                st.held.extend(q[n0:])
                del q[n0:]

        return wrapped

    def _group_ids(self) -> range:
        return range(len(self.s.kv_cache_manager.coordinator.single_type_managers))

    def _blocks_under(self, key) -> list:
        m = self.s.kv_cache_manager.block_pool.cached_block_hash_to_block
        dup = m._dup_ids.get(key)
        ids = list(dup) if dup is not None else ([m._cache[key]] if key in m._cache else [])
        return [m._blocks[i] for i in ids]

    def _rename(self, r: Request, st: _St, old: list, new: list) -> None:
        """Re-key the private pass's cache entries: old chain hash j -> new j."""
        pool = self.s.kv_cache_manager.block_pool
        m = pool.cached_block_hash_to_block
        hmap = dict(zip(old, new))
        renamed = set()
        for o, n in hmap.items():
            for gid in self._group_ids():
                okey = make_block_hash_with_group_id(o, gid)
                nkey = make_block_hash_with_group_id(n, gid)
                for blk in self._blocks_under(okey):
                    m.pop(okey, blk.block_id)
                    if blk.block_hash == okey:
                        ntok = blk.block_hash_num_tokens
                        blk.reset_hash()
                        blk.set_block_hash(nkey, num_tokens=ntok)
                    else:
                        sec = pool.cached_block_hashes_by_block[blk.block_id]
                        sec.discard(okey)
                        sec.add(nkey)
                    m.insert(nkey, blk)
                    renamed.add((o, gid))
                    self.cnt["renamed"] += 1
        self._remap_ledgers(r, hmap)
        self._release_events(st, hmap, renamed)
        self._retired.update(old)

    def _remap_ledgers(self, r: Request, hmap: dict) -> None:
        def rk(key):  # BlockHashWithGroupId
            n = hmap.get(get_block_hash(key))
            return key if n is None else n + key[-4:]

        for mgr in self.s.kv_cache_manager.coordinator.single_type_managers:
            cbs = getattr(mgr, "cached_blocks_this_step", None)
            if cbs:
                upd = {rk(k) for k in cbs}
                cbs.clear()
                cbs.update(upd)
            tips = getattr(mgr, "_tips", None)
            if tips:
                items = list(tips.items())
                tips.clear()
                for k, v in items:
                    tips[hmap.get(k, k)] = v if not isinstance(v, bytes) else hmap.get(v, v)
            for name in ("_req_hit", "_req_tip"):
                d = getattr(mgr, name, None)
                if d and r.request_id in d:
                    v = d[r.request_id]
                    d[r.request_id] = (v[0], hmap.get(v[1], v[1])) if isinstance(v, tuple) else hmap.get(v, v)

    def _release_events(self, st: _St, hmap: dict, renamed: set) -> None:
        """Publish the private pass's BlockStored under the g* hashes.

        Only the leading blocks whose (hash, group) entry was renamed (still
        cached) are announced. Removals of private keys are never published:
        their BlockStored was never announced, and the public hash may name a
        block another request published.
        """
        held, st.held = st.held, []
        if not held:
            return
        ext = {maybe_convert_block_hash(o): maybe_convert_block_hash(n) for o, n in hmap.items()}
        live = {(maybe_convert_block_hash(o), gid) for o, gid in renamed}
        groups = list(self._group_ids())
        q = self.s.kv_cache_manager.block_pool.kv_event_queue
        for ev in held:
            if isinstance(ev, BlockStored):
                gids = groups if ev.group_idx is None else [ev.group_idx]
                hs = ev.block_hashes
                k = 0
                while k < len(hs) and all((hs[k], g) in live for g in gids):
                    k += 1
                if k == 0:
                    self.cnt["events_dropped"] += 1  # evicted before pin: never announce
                    continue
                kw = dict(block_hashes=[ext[h] for h in hs[:k]],
                          parent_block_hash=ext.get(ev.parent_block_hash, ev.parent_block_hash))
                if k < len(hs):
                    self.cnt["events_trimmed"] += 1
                    kw["token_ids"] = ev.token_ids[:k * ev.block_size]
                    if ev.extra_keys is not None:
                        kw["extra_keys"] = ev.extra_keys[:k]
                    if ev.lookahead_token_ids is not None:
                        kw["lookahead_token_ids"] = ev.lookahead_token_ids[:k]
                q.append(msgspec.structs.replace(ev, **kw))
            elif isinstance(ev, BlockRemoved):
                self.cnt["removed_private"] += 1
            else:
                q.append(ev)

    def take_events(self):
        """Drop every event that names a private hash (eviction, reuse, any path)."""
        evs = self._take()
        priv = set(self._retired)
        for rid, st in self.state.items():
            if st.tmp and (r := self.s.requests.get(rid)) is not None:
                priv.update(r.block_hashes)
        if self._retired:
            m = self.s.kv_cache_manager.block_pool.cached_block_hash_to_block
            gids = list(self._group_ids())
            self._retired = {h for h in self._retired if any(
                (k := make_block_hash_with_group_id(h, g)) in m._cache or k in m._dup_ids
                for g in gids)}
        if not evs or not priv:
            return evs
        ext = {maybe_convert_block_hash(h) for h in priv}
        out = []
        for ev in evs:
            hs = getattr(ev, "block_hashes", None)
            if hs and any(h in ext for h in hs):
                self.cnt["ev_filtered"] += 1
                if isinstance(ev, BlockStored):
                    self.cnt["ev_leak_stored"] += 1
                continue
            out.append(ev)
        return out

    def _evict_tmp(self, st: _St, old: list) -> None:
        """Drop the private pass's cache entries (its blocks are already freed)."""
        pool = self.s.kv_cache_manager.block_pool
        for o in old:
            for gid in self._group_ids():
                for blk in self._blocks_under(make_block_hash_with_group_id(o, gid)):
                    if blk.ref_cnt == 0:
                        pool._maybe_evict_cached_block(blk)
                        self.cnt["evicted"] += 1
        self._retired.update(old)
        st.held = []
        st.tmp = False

    def _set_meta(self, r: Request, st: _St) -> None:
        sp = copy.copy(r.sampling_params)
        sp.extra_args = {
            **(sp.extra_args or {}),
            ARG: {"ns": self.ns, "mode": st.mode, "x_bits": st.x, "epoch": st.epoch},
        }
        r.sampling_params = sp

    def _best_hit(self, r: Request) -> int | None:
        km = self.s.kv_cache_manager
        # Split: only class 0 KV was computed before the gate was known.
        classes = (g_to_bits(0.0),) if self.split else tuple(reversed(self.registry))
        if not classes or not km.prefix_cache_lookup_enabled(r):
            return None
        hasher = r._block_hasher
        best, best_len = None, 0
        max_len = r.get_max_cache_hit_length(None)
        for bits in classes:  # most recent first
            r._fp4la_ns = (self.ns, bits)
            r.block_hashes.clear()
            r.block_hashes.extend(hasher(r))
            # Score by the longest single-group hit (reconciled hit + uncached
            # shared prefix), as vLLM sets shared_prefix_boundary: on hybrid
            # models a shared prefix with no aligned state yet must still key
            # the request by x so its junction state is kept for the next one.
            _, n, u = km.coordinator.find_longest_cache_hit(r.block_hashes, max_len, r.num_tokens)
            if n + u > best_len:
                best, best_len = bits, n + u
        r.block_hashes.clear()
        return best

    def _note_class(self, bits: int) -> None:
        self.registry.pop(bits, None)
        self.registry[bits] = None
        while len(self.registry) > self.registry_size:
            self.registry.popitem(last=False)

    # ---- add --------------------------------------------------------------
    def add_request(self, r: Request) -> None:
        if r.request_id in self.s.requests:
            return self._add(r)  # streaming update: separate item (r3.5)
        if r.kv_transfer_params and r.kv_transfer_params.get("do_remote_prefill"):
            r.kv_transfer_params = None
            sp = copy.copy(r.sampling_params)
            if sp.extra_args:
                sp.extra_args = {k: v for k, v in sp.extra_args.items() if k != "kv_transfer_params"}
            r.sampling_params = sp
        if r._block_hasher is None:  # prefix caching off: nothing is keyed
            st = _St(epoch=0, mode=FRESH, x=g_to_bits(0.0))
            self.state[r.request_id] = st
            self._set_meta(r, st)
            return self._add(r)
        x = self._best_hit(r)
        if x is not None:
            st = _St(epoch=0, mode=SPEC, x=x)
            self._rekey(r, x)
        else:
            st = _St(epoch=0, mode=FRESH, x=g_to_bits(0.0))
            self._key_tmp(r, st)
        self.state[r.request_id] = st
        self._set_meta(r, st)
        self._add(r)

    # ---- schedule / output ----------------------------------------------
    def schedule(self, *args, **kwargs):
        """Tag the steps that run the last prompt token of an unpinned request."""
        so = self._schedule(*args, **kwargs)
        tag = {}
        for rid, n in so.num_scheduled_tokens.items():
            st = self.state.get(rid)
            if st is None or st.pinned or (r := self.s.requests.get(rid)) is None:
                continue
            nc = r.num_computed_tokens  # already advanced by this step
            if nc - n < r.num_prompt_tokens <= nc:
                tag[rid] = st.epoch
        if tag:
            self._term[id(so)] = (so, tag)
        return so

    def update_from_output(self, scheduler_output, mro):
        tag = self._term.pop(id(scheduler_output), (None, {}))[1]
        reps = getattr(mro, "ablit_report", None) or {}
        for rid in reps:
            if rid not in tag:  # pinned pass, or no terminal step of a pass here
                self.cnt["late" if rid in self.state else "unknown"] += 1
        for rid, ep in tag.items():
            st = self.state.get(rid)
            r = self.s.requests.get(rid)
            if st is None or r is None or r.is_finished() or st.pinned or st.epoch != ep:
                if rid in reps:  # stale step: its output is dropped (new pass started)
                    self.cnt["late"] += 1
                continue
            rep = reps.get(rid)
            if rep is None or rep[0] != ep:
                self.cnt["missing"] += 1
                self._fail(r, st)
            else:
                self._on_report(r, st, rep)
        return self._update(scheduler_output, mro)

    def _on_report(self, r: Request, st: _St, rep) -> None:
        _, used, gstar = rep
        if not (valid_g_bits(used) and valid_g_bits(gstar)):
            self.cnt["bad"] += 1
            self._fail(r, st)
            return
        if used == gstar:
            if st.tmp:
                old = list(r.block_hashes)
                self._rekey(r, gstar)
                st.tmp = False
                self._rename(r, st, old, list(r.block_hashes))
            elif r._block_hasher is not None:
                self._rekey(r, gstar)
            st.epoch += 1
            st.mode, st.x, st.pinned = SPEC, gstar, True
            self._set_meta(r, st)  # resumed passes (memory preemption) apply g* constant
            self._note_class(gstar)
            self.cnt["pin"] += 1
            return
        self._rewind(r, st, gstar)

    def _drop_running(self, r: Request) -> None:
        """Preempt so that this step's sample and prompt logprobs are dropped."""
        if r.status == RequestStatus.RUNNING:
            self.s.running.remove(r)
            self._preempt(r, time.monotonic(), True)
        else:
            # Unreachable for a current-epoch terminal step: every preemption
            # of an unpinned request bumps the epoch. Kept as a counted guard.
            if r.num_stale_output_tokens > 0:
                r.drop_stale_output = True
            self.cnt["rewind_preempted"] += 1

    def _fail(self, r: Request, st: _St) -> None:
        """Report missing or invalid: same mode again; finish with error on the 2nd."""
        self._drop_running(r)
        st.fail += 1
        st.epoch += 1
        if st.tmp:
            self._evict_tmp(st, list(r.block_hashes))
            self._key_tmp(r, st)
        self._set_meta(r, st)
        if st.fail >= 2:
            self.cnt["error"] += 1
            self.s.grammar_compile_error_reqs[r.request_id] = RequestError(
                code="internal_error",
                message="fp4local-abliterated: gate report of the last prompt token failed twice")

    def _rewind(self, r: Request, st: _St, gstar: int) -> None:
        self._drop_running(r)
        if st.tmp:
            self._evict_tmp(st, list(r.block_hashes))
        if r._block_hasher is not None:
            self._rekey(r, gstar)
        st.epoch += 1
        st.mode, st.x, st.pinned = SPEC, gstar, True
        self._set_meta(r, st)
        self._note_class(gstar)
        self.cnt["rewind"] += 1

    # ---- streaming session -------------------------------------------------
    def update_session(self, session: Request, update) -> bool:
        """Extended prompt: its g* may differ. New unpinned pass, reported again.

        Earlier tokens keep their KV (computed with st.x) and the new tokens
        apply st.x (SPEC on the pinned class); the report at the new last
        prompt token pins (g* == x) or rewinds (full recompute with g*).
        Split with st.x != 0: that KV projects layers project_from .. layer - 1,
        so the gate layer cannot score the extended prompt cleanly. The session
        drops its blocks (they stay cached under class x) and runs the whole
        extended prompt as a new class 0 pass (FRESH or SPEC(0)), which pins
        g* == 0 or rewinds once with g* (a class x hit when g* == x).
        """
        ok = self._session(session, update)
        st = self.state.get(session.request_id)
        if ok and st is not None:
            if st.tmp:  # not reachable: a stopped session pinned at its first sample
                self._evict_tmp(st, list(session.block_hashes))
                if session._block_hasher is not None:
                    self._rekey(session, st.x)
            st.epoch += 1
            st.pinned, st.fail = False, 0
            if self.split and st.x != g_to_bits(0.0):
                self._session_restart(session, st)
            else:
                st.mode = SPEC
            self._set_meta(session, st)  # sampling_params were replaced by the update
            self.cnt["session"] += 1
        return ok

    def _session_restart(self, session: Request, st: _St) -> None:
        """Free a waiting session's KV and key it as a new class 0 request.

        Same release as vLLM's _preempt_request (deferred block free when an
        in-flight step may still write them); the session is WAITING and is
        resent in full when scheduled. Also as there, the model runner is told
        to free the request's slot: an update queued while the session ran
        restarts it in update_from_output, and vLLM then enqueues it without
        blocks behind other waiting requests, which the scheduler may admit up
        to the runner's slot count (held KV would have put it first in line).
        """
        s = self.s
        if s.aux_output_connector is not None:
            s.aux_output_connector.request_finished(session)
        s._free_request_blocks(session)
        s.reset_preempted_req_ids.add(session.request_id)
        s.encoder_cache_manager.free(session)
        s._pending_encoder_input_ids.pop(session.request_id, None)
        s._inflight_prefills.discard(session)
        session.num_computed_tokens = 0
        if session.spec_token_ids:
            session.spec_token_ids = []
        # vLLM's resumable-finish path already marked the old turn's in-flight
        # output as drop-mode stale; keep that invariant explicit (as in
        # _preempt_request) since the old pass ran with a different x.
        session.num_stale_output_tokens = session.num_in_flight_tokens
        session.drop_stale_output = session.num_stale_output_tokens > 0
        session.num_output_placeholders = 0
        session.num_output_placeholder_steps = 0
        st.x = g_to_bits(0.0)
        x = self._best_hit(session) if session._block_hasher is not None else None
        if x is not None:
            st.mode = SPEC
            self._rekey(session, x)
        elif session._block_hasher is not None:
            st.mode = FRESH
            self._key_tmp(session, st)
        else:
            st.mode = FRESH
        self.cnt["session_restart"] += 1

    # ---- preemption ------------------------------------------------------
    def preempt_request(self, request, timestamp, drop_stale_output=False):
        """Any preemption of an unpinned request starts a new pass.

        In-flight output of the old pass is unverified: drop it. The old pass
        report then carries a stale epoch and is ignored; the resumed pass is
        resent in full with the new epoch and reports again.
        """
        st = self.state.get(request.request_id)
        if st is None or st.pinned:
            return self._preempt(request, timestamp, drop_stale_output)
        self._preempt(request, timestamp, True)
        st.epoch += 1
        if st.tmp:
            self._evict_tmp(st, list(request.block_hashes))
            self._key_tmp(request, st)
        self._set_meta(request, st)
        self.cnt["new_pass"] += 1

    # ---- external KV ------------------------------------------------------
    def install_connector_gate(self) -> None:
        """Plugin requests are invisible to the KV connector: no load, no save/export.

        Every scheduler-side entry that takes a request answers as if the
        connector had nothing for it, and the connector metadata is built from
        a copy of the scheduler output without plugin requests, so the worker
        side never stores or sends their KV. (Gate-class-aware connector paths
        are a later version.)
        """
        conn = self.s.connector
        if conn is None:
            return
        mine = lambda req: req.request_id in self.state  # noqa: E731

        def guard(name, answer):
            orig = getattr(conn, name, None)
            if orig is None:
                return

            def wrapped(request, *args, **kwargs):
                if mine(request):
                    self.cnt["ext_hidden"] += 1
                    return answer()
                return orig(request, *args, **kwargs)

            setattr(conn, name, wrapped)

        guard("get_num_new_matched_tokens", lambda: (0, False))
        guard("update_state_after_alloc", lambda: None)
        guard("on_new_request", lambda: None)
        guard("may_load_async", lambda: False)
        guard("get_external_cache_hit_sources", dict)
        guard("request_finished", lambda: (False, None))
        guard("request_finished_all_groups", lambda: (False, None))
        guard("register_finished_partial_tail", lambda: False)
        orig_meta = conn.build_connector_meta

        def build_connector_meta(scheduler_output):
            return orig_meta(self._hide(scheduler_output))

        conn.build_connector_meta = build_connector_meta

    def _hide(self, so):
        hide = set(self.state) | self._gone
        self._gone = set()
        if not hide:
            return so
        c = copy.copy(so)
        c.scheduled_new_reqs = [n for n in so.scheduled_new_reqs if n.req_id not in hide]
        cr = so.scheduled_cached_reqs
        keep = [i for i, rid in enumerate(cr.req_ids) if rid not in hide]
        pick = lambda lst: [lst[i] for i in keep] if len(lst) == len(cr.req_ids) else lst  # noqa: E731
        c.scheduled_cached_reqs = CachedRequestData(
            req_ids=pick(cr.req_ids), new_token_ids=pick(cr.new_token_ids),
            new_block_ids=pick(cr.new_block_ids), num_computed_tokens=pick(cr.num_computed_tokens),
            num_output_tokens=pick(cr.num_output_tokens))
        c.num_scheduled_tokens = {k: v for k, v in so.num_scheduled_tokens.items() if k not in hide}
        c.total_num_scheduled_tokens = sum(c.num_scheduled_tokens.values())
        c.scheduled_spec_decode_tokens = {
            k: v for k, v in so.scheduled_spec_decode_tokens.items() if k not in hide}
        c.scheduled_encoder_inputs = {
            k: v for k, v in so.scheduled_encoder_inputs.items() if k not in hide}
        c.encoder_input_updates = {
            k: v for k, v in so.encoder_input_updates.items() if k not in hide}
        c.finished_req_ids = {k for k in so.finished_req_ids if k not in hide}
        if so.preempted_req_ids is not None:
            c.preempted_req_ids = {k for k in so.preempted_req_ids if k not in hide}
        if so.mamba_prefill_checkpoints:
            c.mamba_prefill_checkpoints = {
                g: {k: v for k, v in per.items() if k not in hide}
                for g, per in so.mamba_prefill_checkpoints.items()}
        return c

    # ---- end of a request ------------------------------------------------
    def free_request(self, request, *args, **kwargs):
        """Every finished request (stop, abort, error) leaves through here."""
        st = self.state.get(request.request_id)
        old = list(request.block_hashes) if st is not None and st.tmp else None
        # The state stays until vLLM has freed the request, so the connector
        # guards still hide its finish.
        out = self._free(request, *args, **kwargs)
        if st is not None:
            self.state.pop(request.request_id, None)
            self._gone.add(request.request_id)
            if old is not None:
                self._evict_tmp(st, old)
        return out


def install_hasher() -> None:
    """Key every block hash by the request's gate class (``_fp4la_ns``).

    kv_cache_utils calls the function through its module global; block_pool
    imported the name for KV event extra keys, so both are replaced.
    """
    from vllm.v1.core import block_pool, kv_cache_utils

    orig = kv_cache_utils.generate_block_hash_extra_keys
    if getattr(orig, "_fp4la", False):
        return

    def generate_block_hash_extra_keys(request, start, end, start_mm_idx):
        keys, mm_idx = orig(request, start, end, start_mm_idx)
        ns = getattr(request, "_fp4la_ns", None)
        if ns is not None:
            keys = (*(keys or ()), (NS_KEY, *ns))
        return keys, mm_idx

    generate_block_hash_extra_keys._fp4la = True
    kv_cache_utils.generate_block_hash_extra_keys = generate_block_hash_extra_keys
    if getattr(block_pool, "generate_block_hash_extra_keys", None) is orig:
        block_pool.generate_block_hash_extra_keys = generate_block_hash_extra_keys


def latch_namespace(hf_config) -> str | None:
    """Cache namespace of a latched-gate checkpoint, None if it has no latch."""
    config = getattr(hf_config, "abliteration_config", None)
    gate = None if config is None else config.get("gate")
    if gate is None or not gate.get("latch", True):
        return None
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def install_scheduler_hooks() -> None:
    """Attach a GateCoordinator to every scheduler of a latched-gate model."""
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_fp4la", False):
        return
    init = Scheduler.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if getattr(self, "_fp4la_coordinator", None) is not None:
            return
        ns = latch_namespace(self.vllm_config.model_config.hf_config)
        if ns is None:
            return
        install_hasher()
        gate = self.vllm_config.model_config.hf_config.abliteration_config["gate"]
        split = int(gate.get("project_from", gate["layer"])) < int(gate["layer"])
        coordinator = GateCoordinator(self, ns, split=split)
        coordinator.install_connector_gate()
        self._fp4la_coordinator = coordinator
        logger.info("Abliteration gate latch: scheduler coordinator on (ns %s, split %s)", ns, split)

    Scheduler.__init__ = __init__
    Scheduler._fp4la = True
