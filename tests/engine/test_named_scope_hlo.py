"""Verify zero-barrier jax.named_scope phase tagging in GeneticEngine HLO."""

from __future__ import annotations

import re
from typing import Any

import jax
import numpy as np
import pytest

from malthusjax.composer import EngineFactory, ExperimentConfig
from malthusjax.engine import genetic_fastengine as gf

_WHILE_RE = re.compile(r"=\s+.*\bwhile\(")
_SORT_RE = re.compile(r"=\s+.*\bsort\(")
_FUSION_RE = re.compile(r"=\s+.*\bfusion\(")

EXPECTED_SCOPES = (
    "mjax/entropy",
    "mjax/selection",
    "mjax/crossover",
    "mjax/mutation",
    "mjax/evaluation",
    "mjax/survivor_update",
)


def _compile_pipeline(selection: str, scopes_enabled: bool) -> tuple[Any, str, np.ndarray]:
    jax.clear_caches()
    prev = gf._NAMED_SCOPES_ENABLED
    gf._NAMED_SCOPES_ENABLED = scopes_enabled
    try:
        key0 = jax.random.PRNGKey(42)
        init0 = jax.random.uniform(jax.random.PRNGKey(1042), (32, 10), minval=-5.0, maxval=5.0)
        cfg = ExperimentConfig.from_quick_run_kwargs(
            backend="malthusjax",
            fitness="bbob:fn_name=sphere,num_dims=10,maximize=false,seed=1",
            selection=selection,
            crossover="evosax_uniform_crossover:crossover_rate=0.3",
            mutation="evosax_gaussian:mutation_strength=1.0",
            elitism=0,
            pop_size=32,
            generations=5,
            genome_length=10,
            bounds=(-5.0, 5.0),
            maximize=False,
            initial_population=init0,
        )
        prep = EngineFactory.build(cfg).prepare(key0, initial_population=init0)
        hlo = prep.executable.as_text()
        out = prep.executable(*prep.args)
        genes = np.asarray(out[0].population.genes.values)
        return prep.executable, hlo, genes
    finally:
        gf._NAMED_SCOPES_ENABLED = prev


@pytest.mark.parametrize(
    "selection",
    [
        "evosax_mimic_selection:num_selections=64,elite_k=5",
        "tournament:num_selections=64,tournament_size=3",
    ],
)
def test_named_scopes_preserve_xla_fusion_and_outputs(selection: str) -> None:
    """``jax.named_scope`` tags must appear in HLO without changing XLA fusion or outputs."""
    exe_on, hlo_on, genes_on = _compile_pipeline(selection, scopes_enabled=True)
    exe_off, hlo_off, genes_off = _compile_pipeline(selection, scopes_enabled=False)

    for scope in EXPECTED_SCOPES:
        assert scope in hlo_on, f"Missing expected scope {scope!r} in HLO"
        assert scope not in hlo_off, f"Unexpected scope {scope!r} when disabled"

    assert len(_FUSION_RE.findall(hlo_on)) == len(_FUSION_RE.findall(hlo_off))
    assert len(_WHILE_RE.findall(hlo_on)) == len(_WHILE_RE.findall(hlo_off))
    assert len(_SORT_RE.findall(hlo_on)) == len(_SORT_RE.findall(hlo_off))
    assert hlo_on.count("searchsorted") == hlo_off.count("searchsorted")
    assert np.array_equal(genes_on, genes_off)

    ma_on, ma_off = exe_on.memory_analysis(), exe_off.memory_analysis()
    if ma_on is not None and ma_off is not None:
        assert ma_on.temp_size_in_bytes == ma_off.temp_size_in_bytes
        assert ma_on.argument_size_in_bytes == ma_off.argument_size_in_bytes

    try:
        c_on, c_off = exe_on.cost_analysis(), exe_off.cost_analysis()
        if isinstance(c_on, dict) and isinstance(c_off, dict):
            assert c_on.get("flops") == c_off.get("flops")
    except (AttributeError, TypeError):
        pass
