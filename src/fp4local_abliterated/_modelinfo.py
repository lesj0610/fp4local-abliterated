# SPDX-License-Identifier: Apache-2.0
"""Key vLLM's model-info cache by the classes the plugin subclasses.

vLLM caches what it learns from inspecting a lazily registered model class in
``$VLLM_CACHE_ROOT/modelinfos`` and reuses an entry while the hash of the
registered module is unchanged. The registered module here, ``models.py``,
only subclasses vLLM's own class when it is looked up, so its hash stays the
same when a vLLM upgrade changes that class. The stale entry then wins: after
vLLM gave the Qwen4Exp MTP models ``has_own_embed_tokens``, an old entry still
said ``may_use_target_embed=False`` and pipeline-parallel MTP failed to start.

The entries registered here read and write the cache under a key made of the
vLLM version, the plugin package and the vLLM package the subclass comes from.
The key replaces the module hash at the cache read and write and is computed
once per process; other arguments of those calls are passed through. Changes elsewhere in vLLM that
keep the version string are not detected. vLLM imports this module only
through ``register()``, and subprocesses unpickle the entries from it.
"""

import dataclasses
import functools
import hashlib
import importlib.util
from pathlib import Path

import vllm
from vllm.logger import init_logger
from vllm.model_executor.models.registry import _LazyRegisteredModel, _ModelInfo

from .adapters import find_adapter
from .models import PREFIX

logger = init_logger(f"vllm.{__name__}")


def _package_hash(name: str) -> str | None:
    spec = importlib.util.find_spec(name)
    origin = Path(spec.origin) if spec is not None and spec.origin else None
    if origin is None or not origin.exists():
        return None
    # A package's __init__.py makes vLLM hash every module under it.
    return _LazyRegisteredModel._get_modelinfo_module_hash(origin)


@functools.cache
def _key_for(class_name: str) -> str | None:
    """Cache key for one registered class, computed once per process."""
    try:
        adapter = find_adapter(class_name.removeprefix(PREFIX))
        parts = [
            vllm.__version__,
            _package_hash(__package__),
            _package_hash(adapter.module) if adapter is not None else None,
        ]
    except Exception:
        parts = [None]
    if any(part is None for part in parts):
        logger.warning(
            "No model-info cache key for %s; vLLM inspects it on every start.",
            class_name,
        )
        return None
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


class PluginLazyModel(_LazyRegisteredModel):
    def _plugin_key(self) -> str | None:
        return _key_for(self.class_name)

    # Extra arguments a later vLLM may add are passed through unchanged.
    def _load_modelinfo_from_cache(
        self, module_hash: str, *args, **kwargs
    ) -> _ModelInfo | None:
        key = self._plugin_key()
        if key is None:
            return None
        return super()._load_modelinfo_from_cache(key, *args, **kwargs)

    def _save_modelinfo_to_cache(
        self, mi: _ModelInfo, module_hash: str, *args, **kwargs
    ) -> None:
        key = self._plugin_key()
        if key is not None:
            super()._save_modelinfo_to_cache(mi, key, *args, **kwargs)


def key_modelinfo_cache(registry, arch: str) -> None:
    """Swap the plain lazy entry ``register_model`` made for ``arch``.

    On any failure the plain entry stays, with vLLM's own cache behaviour.
    """
    try:
        entry = registry.models.get(arch)
        if type(entry) is _LazyRegisteredModel:
            fields = dataclasses.fields(entry)
            registry.models[arch] = PluginLazyModel(
                **{f.name: getattr(entry, f.name) for f in fields if f.init}
            )
    except Exception:
        logger.warning(
            "Could not key the model-info cache for %s.", arch, exc_info=True
        )
