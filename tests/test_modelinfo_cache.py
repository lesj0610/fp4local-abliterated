# SPDX-License-Identifier: Apache-2.0
"""vLLM's model-info cache key for the plugin's lazily registered classes."""

import dataclasses

import pytest

registry = pytest.importorskip("vllm.model_executor.models.registry")
torch = pytest.importorskip("torch")

from fp4local_abliterated import ENV, _modelinfo, register  # noqa: E402
from fp4local_abliterated.adapters import ADAPTERS  # noqa: E402
from fp4local_abliterated.models import PREFIX  # noqa: E402

ARCH = ADAPTERS[0].architectures[0]


@pytest.fixture(autouse=True)
def _fresh_keys(monkeypatch):
    monkeypatch.setenv(ENV, "1")  # register() is a no-op while the plugin is off
    _modelinfo._key_for.cache_clear()
    yield
    _modelinfo._key_for.cache_clear()


def _entry():
    register()
    return registry.ModelRegistry.models[ARCH]


def test_register_keys_every_architecture():
    register()
    for adapter in ADAPTERS:
        for arch in adapter.architectures:
            entry = registry.ModelRegistry.models[arch]
            assert type(entry) is _modelinfo.PluginLazyModel
            assert entry.class_name == f"{PREFIX}{arch}"


def test_stale_entry_is_inspected_again_then_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    entry = _entry()
    plain = registry._LazyRegisteredModel(entry.module_name, entry.class_name)
    stale = registry._ModelInfo.from_model_cls(torch.nn.Module)
    fresh = dataclasses.replace(stale, architecture="Fresh")
    # What vLLM wrote before: keyed by the hash of models.py alone.
    plain._save_modelinfo_to_cache(stale, _modelinfo._package_hash(entry.module_name))

    monkeypatch.setattr(registry, "_run_in_subprocess", lambda _: fresh)
    assert plain.inspect_model_cls().architecture == stale.architecture
    assert entry.inspect_model_cls().architecture == "Fresh"

    monkeypatch.setattr(
        registry, "_run_in_subprocess", lambda _: pytest.fail("cache miss")
    )
    assert entry.inspect_model_cls().architecture == "Fresh"


def test_key_follows_the_subclassed_vllm_package(monkeypatch):
    entry = _entry()
    key = entry._plugin_key()
    real = _modelinfo._package_hash
    base = ADAPTERS[0].module

    def changed(name):
        return "changed" if name == base else real(name)

    monkeypatch.setattr(_modelinfo, "_package_hash", changed)
    _modelinfo._key_for.cache_clear()
    assert entry._plugin_key() not in (None, key)

    monkeypatch.setattr(_modelinfo, "_package_hash", lambda name: None)
    _modelinfo._key_for.cache_clear()
    assert entry._plugin_key() is None


def test_key_is_computed_once_and_extra_arguments_pass_through(monkeypatch):
    entry = _entry()
    calls = []
    real = _modelinfo._package_hash
    monkeypatch.setattr(
        _modelinfo, "_package_hash", lambda name: calls.append(name) or real(name)
    )
    key = entry._plugin_key()
    assert entry._plugin_key() == key and len(calls) == 2

    seen = {}

    def load(self, module_hash, *args, **kwargs):
        seen["load"] = (module_hash, args, kwargs)

    def save(self, mi, module_hash, *args, **kwargs):
        seen["save"] = (module_hash, args, kwargs)

    monkeypatch.setattr(
        registry._LazyRegisteredModel, "_load_modelinfo_from_cache", load
    )
    monkeypatch.setattr(registry._LazyRegisteredModel, "_save_modelinfo_to_cache", save)
    entry._load_modelinfo_from_cache("h", 1, extra=2)
    entry._save_modelinfo_to_cache(None, "h", 1, extra=2)
    assert seen == {
        "load": (key, (1,), {"extra": 2}),
        "save": (key, (1,), {"extra": 2}),
    }


def test_failed_swap_keeps_the_plain_entry(monkeypatch):
    plain = registry._LazyRegisteredModel("fp4local_abliterated.models", "X")
    models = {ARCH: plain}

    def broken(**kwargs):
        raise TypeError("new required field")

    monkeypatch.setattr(_modelinfo, "PluginLazyModel", broken)
    _modelinfo.key_modelinfo_cache(type("R", (), {"models": models}), ARCH)
    assert models[ARCH] is plain


def test_entry_survives_a_cloudpickle_round_trip():
    cloudpickle = pytest.importorskip("cloudpickle")
    entry = _entry()
    clone = cloudpickle.loads(cloudpickle.dumps(entry))
    assert type(clone) is _modelinfo.PluginLazyModel and clone == entry
