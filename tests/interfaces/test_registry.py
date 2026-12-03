"""Tests for the strategy registry and plugin discovery."""

from __future__ import annotations

from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, ValidationError, create_model

from vexeed.registry import Registry, RegistryError, RegistryKeyError
from vexeed.utils.strict_model import StrictSpec


@pytest.fixture
def reg() -> Registry:
    return Registry("test_registry")


def _make_strategy(key: str):
    class Strategy:
        Spec = create_model(
            f"Spec_{key}",
            __base__=StrictSpec,
            style=(Literal[key], ...),  # type: ignore[valid-type]
            value=(int, 0),
        )

        def __init__(self, spec, extra=None):
            self.spec = spec
            self.extra = extra

    Strategy.__qualname__ = f"Strategy_{key}"
    return Strategy


def test_register_and_create(reg):
    cls = reg.register("alpha")(_make_strategy("alpha"))

    assert "alpha" in reg
    assert reg.keys() == ["alpha"]
    assert reg.get("alpha") is cls
    assert reg.get_spec_cls("alpha") is cls.Spec

    obj = reg.create(cls.Spec(style="alpha", value=3), extra="x")
    assert isinstance(obj, cls)
    assert obj.spec.value == 3
    assert obj.extra == "x"


def test_duplicate_registration_raises(reg):
    reg.register("alpha")(_make_strategy("alpha"))
    with pytest.raises(RegistryError):
        reg.register("alpha")(_make_strategy("beta"))


def test_override_is_allowed_when_requested(reg):
    reg.register("alpha")(_make_strategy("alpha"))
    new_cls = _make_strategy("alpha")
    new_cls.__qualname__ = "Replacement"
    reg.register("alpha", allow_override=True)(new_cls)
    assert reg.get("alpha") is new_cls


def test_unknown_key_raises(reg):
    with pytest.raises(RegistryKeyError):
        reg.get("missing")
    # RegistryKeyError is also a KeyError for convenience
    with pytest.raises(KeyError):
        reg.get("missing")


def test_create_requires_discriminator(reg):
    class NoStyle:
        pass

    with pytest.raises(RegistryError):
        reg.create(NoStyle())


def test_cached_registry_reuses_instances():
    reg = Registry("cached", cache_instances=True, hash_excluded_fields={"alias"})

    @reg.register("cov")
    class Cov:
        class Spec(StrictSpec):
            style: Literal["cov"]
            k: int
            alias: str | None = None

        def __init__(self, spec):
            self.aliases = []

        def add_ff_alias(self, alias, cov_type):
            self.aliases.append(alias)

    a = reg.create(Cov.Spec(style="cov", k=1, alias="first"))
    b = reg.create(Cov.Spec(style="cov", k=1, alias="second"))
    c = reg.create(Cov.Spec(style="cov", k=2))

    assert a is b
    assert a is not c
    assert a.aliases == ["first", "second"]


def test_spec_union_dispatches_on_discriminator(reg):
    alpha = reg.register("alpha")(_make_strategy("alpha"))
    beta = reg.register("beta")(_make_strategy("beta"))

    class Holder(BaseModel):
        strategy: Annotated[StrictSpec, reg.union]

    assert isinstance(Holder(strategy={"style": "alpha"}).strategy, alpha.Spec)
    assert isinstance(Holder(strategy={"style": "beta", "value": 2}).strategy, beta.Spec)
    with pytest.raises(ValidationError):
        Holder(strategy={"style": "gamma"})


def test_discovery_populates_every_builtin_registry(registries):
    expected = {
        "fitness": {"constant", "coverage", "coverage_efficiency"},
        "termination": {
            "iteration_count_termination",
            "runtime_duration_termination",
            "over_mutation_termination",
            "pool_diversity_termination",
        },
        "coverage": {"neuron_activation", "k_multisection", "jensen_shannon"},
        "seed_selection": {"fitness_based"},
        "mutation": {"rule", "LLM"},
        "oracle": {"metamorphic"},
        "seed_population_builder": {"columnar"},
    }
    by_name = {r.name: r for r in registries._ALL}
    for name, keys in expected.items():
        assert keys <= set(by_name[name].keys()), name
    for r in registries._ALL:
        assert len(r.keys()) > 0, f"registry {r.name} is empty"
