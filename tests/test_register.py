# SPDX-License-Identifier: Apache-2.0
"""The plugin does nothing unless FP4LOCAL_ABLITERATED turns it on."""

import os

import pytest

pytest.importorskip("torch")
vllm = pytest.importorskip("vllm")
registry = pytest.importorskip("vllm.model_executor.models.registry")

from fp4local_abliterated import ENV, RAY_COPY, _modelinfo, enabled, register  # noqa: E402
from fp4local_abliterated import scheduler  # noqa: E402
from fp4local_abliterated.adapters import ADAPTERS  # noqa: E402
from fp4local_abliterated.models import PREFIX  # noqa: E402

ARCHS = [a for adapter in ADAPTERS for a in adapter.architectures]


class _FakeRegistry:
    def __init__(self):
        self.models = {}

    def register_model(self, arch, path):
        self.models[arch] = registry._LazyRegisteredModel(*path.split(":"))


@pytest.fixture
def fake(monkeypatch):
    fake = _FakeRegistry()
    hooks = []
    monkeypatch.setattr(vllm, "ModelRegistry", fake)
    monkeypatch.setattr(scheduler, "install_scheduler_hooks", lambda: hooks.append(1))
    monkeypatch.delenv(RAY_COPY, raising=False)  # register() may set it
    _modelinfo._key_for.cache_clear()
    fake.hooks = hooks
    yield fake
    _modelinfo._key_for.cache_clear()


@pytest.mark.parametrize("value", [None, "", "0", "off", "False", " NO "])
def test_off_registers_and_hooks_nothing(fake, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert not enabled()

    register()

    assert fake.models == {}
    assert fake.hooks == []
    assert RAY_COPY not in os.environ


@pytest.mark.parametrize("value", ["1", "on", "ON", "true", "Yes"])
def test_on_registers_every_architecture_and_hooks_the_scheduler(
    fake, monkeypatch, value
):
    monkeypatch.setenv(ENV, value)
    assert enabled()

    register()

    assert fake.hooks == [1]
    assert set(fake.models) == set(ARCHS)
    for arch, entry in fake.models.items():
        assert type(entry) is _modelinfo.PluginLazyModel
        assert entry.class_name == f"{PREFIX}{arch}"


@pytest.mark.parametrize("value", ["2", "enable", "onn"])
def test_an_unknown_value_is_an_error_not_off(fake, monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError, match=ENV):
        register()
    assert fake.models == {}
    assert fake.hooks == []


@pytest.mark.parametrize(
    "before, after",
    [(None, ENV), ("", ENV), ("FOO", f"FOO,{ENV}"), (f"FOO, {ENV}", f"FOO, {ENV}")],
)
def test_on_makes_ray_workers_inherit_the_switch(fake, monkeypatch, before, after):
    monkeypatch.setenv(ENV, "1")
    if before is None:
        monkeypatch.delenv(RAY_COPY, raising=False)
    else:
        monkeypatch.setenv(RAY_COPY, before)

    register()
    register()  # idempotent

    assert os.environ[RAY_COPY] == after
