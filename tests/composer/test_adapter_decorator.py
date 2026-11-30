"""Unit tests for the universal ``@adapter`` decorator."""

from typing import Any

import pytest

from malthusjax.composer import adapter


def test_adapter_respects_custom_state_mapping() -> None:
    """Custom ``state_mapping`` keys resolve the configured init/step methods."""

    @adapter(
        framework="dummy",
        state_mapping={"init": "custom_init", "step": "custom_step"},
        eval_translators={"native": lambda *a, **kw: None},
        metrics_catalog=[],
    )
    class DummyAdapter:
        def custom_init(self, *args: Any, **kwargs: Any) -> Any:
            return {"step": 0}

        def custom_step(self, *args: Any, **kwargs: Any) -> Any:
            return {"step": 1}, {}

    inst = DummyAdapter(strategy=object(), params=None, pop_size=4, num_generations=2)
    assert inst.engine.init_fn == inst.custom_init
    assert inst.engine.step_fn == inst.custom_step


def test_adapter_raises_on_missing_mapped_method() -> None:
    """Missing init/step method referenced by ``state_mapping`` fails fast."""

    @adapter(
        framework="dummy",
        state_mapping={"init": "missing_init", "step": "_adapter_step"},
        eval_translators={"native": lambda *a, **kw: None},
        metrics_catalog=[],
    )
    class MissingInitAdapter:
        def _adapter_step(self, *args: Any, **kwargs: Any) -> Any:
            return {}, {}

    with pytest.raises(NotImplementedError, match="missing_init"):
        MissingInitAdapter(strategy=object(), params=None, pop_size=4, num_generations=2)


def test_adapter_raises_on_unsupported_eval_mode() -> None:
    """Requesting an unregistered ``eval_mode`` raises ValueError."""

    @adapter(
        framework="dummy",
        state_mapping={"init": "_adapter_init", "step": "_adapter_step"},
        eval_translators={"native": lambda *a, **kw: None},
        metrics_catalog=[],
    )
    class NativeOnlyAdapter:
        def _adapter_init(self, *args: Any, **kwargs: Any) -> Any:
            return {}

        def _adapter_step(self, *args: Any, **kwargs: Any) -> Any:
            return {}, {}

    with pytest.raises(ValueError, match="malthusjax"):
        NativeOnlyAdapter(
            strategy=object(),
            params=None,
            pop_size=4,
            num_generations=2,
            eval_mode="malthusjax",
        )
