"""Unit tests for the public ``PreparableEngine.prepare()`` and ``PreparedRun`` API."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import struct
from qdax.core.emitters.standard_emitters import MixingEmitter

from malthusjax.composer import (
    EngineFactory,
    ExperimentConfig,
    PreparableEngine,
    PreparedRun,
    build_mo_engine,
)
from malthusjax.composer.strategies.core import MapElitesStrategy, QDAXStrategy
from malthusjax.core.fitness.base import BaseEvaluatorConfig
from malthusjax.core.fitness.mo.evaluator import BaseMOEvaluator
from malthusjax.core.genome.real_genome import RealGenomeConfig
from malthusjax.engine.schedules import TrackBest
from malthusjax.operators.emitters.genetic import GeneticMutationEmitter
from malthusjax.operators.emitters.qdax_replica import QDAXReplicaMixingEmitter
from malthusjax.operators.mutation.real import GaussianMutation


def _clone(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x,
        tree,
    )


def _qd_fns() -> tuple[Any, Any]:
    def mut(x: jax.Array, rng: jax.Array) -> jax.Array:
        return x + 0.1 * jax.random.normal(rng, x.shape)

    def var(x: jax.Array, y: jax.Array, rng: jax.Array) -> jax.Array:
        return jnp.where(jax.random.bernoulli(rng, 0.5, x.shape), x, y)

    return mut, var


@struct.dataclass
class _BiObjSphere(BaseMOEvaluator[Any, BaseEvaluatorConfig, Any]):
    """Minimal 2-objective evaluator for testing MOEngineAdapter.prepare()."""

    def evaluate(self, genome: Any) -> jax.Array:
        x = genome.values
        f1 = jnp.sum(x**2)
        f2 = jnp.sum((x - 1.0) ** 2)
        return jnp.array([f1, f2])


@pytest.mark.parametrize("maximize", [False, True])
def test_evosax_adapter_prepare_matches_run_once(maximize: bool) -> None:
    pop, dim, gens = 16, 4, 5
    ipop0 = jax.random.uniform(jax.random.PRNGKey(10), (pop, dim), minval=-5.0, maxval=5.0)
    ipop1 = jax.random.uniform(jax.random.PRNGKey(11), (pop, dim), minval=-5.0, maxval=5.0)
    spec = f"bbob:fn_name=sphere,num_dims={dim},maximize={'true' if maximize else 'false'},seed=1"

    cfg = ExperimentConfig.from_quick_run_kwargs(
        backend="evosax",
        evosax_strategy="SimpleGA",
        strategy_params={"crossover_rate": 0.3, "elite_ratio": 0.25},
        fitness=spec,
        pop_size=pop,
        generations=gens,
        genome_length=dim,
        bounds=(-5.0, 5.0),
        maximize=maximize,
        initial_population=ipop0,
    )
    engine = EngineFactory.build(cfg)
    assert isinstance(engine, PreparableEngine)

    k0, k1 = jax.random.PRNGKey(100), jax.random.PRNGKey(101)
    prep = engine.prepare(k0, initial_population=ipop0)
    assert isinstance(prep, PreparedRun)
    assert prep.compile_seconds > 0.0

    # Same seed bitwise parity with run_once
    ref0 = engine.run_once(k0)
    out0 = prep.executable(*_clone(prep.args))
    sum0 = prep.summarize(out0)
    assert sum0["best_fitness"] == ref0["summary"]["best_fitness"]

    # Multi-seed reuse without recompiling matches fresh engine.run_once(k1)
    cfg1 = ExperimentConfig.from_quick_run_kwargs(
        backend="evosax",
        evosax_strategy="SimpleGA",
        strategy_params={"crossover_rate": 0.3, "elite_ratio": 0.25},
        fitness=spec,
        pop_size=pop,
        generations=gens,
        genome_length=dim,
        bounds=(-5.0, 5.0),
        maximize=maximize,
        initial_population=ipop1,
    )
    ref1 = EngineFactory.build(cfg1).run_once(k1)
    args1 = prep.init_args(k1, initial_population=ipop1)
    sum1 = prep.summarize(prep.executable(*_clone(args1)))
    assert sum1["best_fitness"] == ref1["summary"]["best_fitness"]

    # Mismatched shape raises instead of retracing
    bad_pop = jnp.zeros((pop + 2, dim))
    with pytest.raises((TypeError, ValueError)):
        bad_args = prep.init_args(k1, initial_population=bad_pop)
        prep.executable(*bad_args)


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("track_best", [TrackBest.LIGHT, TrackBest.NONE])
def test_genetic_adapter_prepare_matches_run_once(maximize: bool, track_best: TrackBest) -> None:
    pop, dim, gens = 16, 4, 5
    ipop0 = jax.random.uniform(jax.random.PRNGKey(20), (pop, dim), minval=-5.0, maxval=5.0)
    ipop1 = jax.random.uniform(jax.random.PRNGKey(21), (pop, dim), minval=-5.0, maxval=5.0)
    spec = f"bbob:fn_name=sphere,num_dims={dim},maximize={'true' if maximize else 'false'},seed=1"

    cfg = ExperimentConfig.from_quick_run_kwargs(
        backend="malthusjax",
        selection=f"evosax_mimic_selection:num_selections={pop},elite_k=4",
        crossover="evosax_uniform_crossover:crossover_rate=0.3",
        mutation="evosax_gaussian:mutation_strength=1.0",
        elitism=0,
        fitness=spec,
        pop_size=pop,
        generations=gens,
        genome_length=dim,
        bounds=(-5.0, 5.0),
        maximize=maximize,
        initial_population=ipop0,
    )
    engine: Any = EngineFactory.build(cfg)
    engine.genetic_engine = engine.genetic_engine.replace(
        engine_params=engine.genetic_engine.engine_params.replace(track_best=track_best)
    )
    assert isinstance(engine, PreparableEngine)

    k0, k1 = jax.random.PRNGKey(200), jax.random.PRNGKey(201)
    prep = engine.prepare(k0, initial_population=ipop0)

    ref0 = engine.run_once(k0)
    sum0 = prep.summarize(prep.executable(*_clone(prep.args)))
    assert sum0["best_fitness"] == ref0["summary"]["best_fitness"]

    setattr(engine, "initial_population", ipop1)
    ref1 = engine.run_once(k1)
    args1 = prep.init_args(k1, initial_population=ipop1)
    sum1 = prep.summarize(prep.executable(*_clone(args1)))
    assert sum1["best_fitness"] == ref1["summary"]["best_fitness"]


@pytest.mark.parametrize("backend", ["qdax", "malthusjax"])
def test_qd_adapters_prepare_matches_run_once(backend: str) -> None:
    pop, dim, gens, n_cent = 16, 4, 5, 25
    ipop0 = jax.random.uniform(jax.random.PRNGKey(30), (pop, dim), minval=-5.0, maxval=5.0)
    cent0 = jax.random.uniform(jax.random.PRNGKey(31), (n_cent, 2), minval=0.0, maxval=1.0)
    ipop1 = jax.random.uniform(jax.random.PRNGKey(32), (pop, dim), minval=-5.0, maxval=5.0)
    cent1 = jax.random.uniform(jax.random.PRNGKey(33), (n_cent, 2), minval=0.0, maxval=1.0)
    spec = f"bbob:fn_name=sphere,num_dims={dim},maximize=false,seed=1"
    mut, var = _qd_fns()

    def _make_engine(ipop: jax.Array, cent: jax.Array) -> Any:
        if backend == "qdax":
            strategy: Any = QDAXStrategy(
                emitter=MixingEmitter(mut, var, variation_percentage=0.5, batch_size=pop),
                centroids=cent,
                num_centroids=n_cent,
            )
        else:
            strategy = MapElitesStrategy(
                emitter=QDAXReplicaMixingEmitter(
                    mutation_fn=mut,
                    variation_fn=var,
                    variation_percentage=0.5,
                    _batch_size=pop,
                    genome_config=RealGenomeConfig(shape=(dim,), bounds=(-5.0, 5.0)),
                ),
                centroids=cent,
                num_centroids=n_cent,
            )
        return EngineFactory.build(
            ExperimentConfig.from_quick_run_kwargs(
                backend=backend,
                strategy=strategy,
                fitness=spec,
                pop_size=pop,
                generations=gens,
                genome_length=dim,
                bounds=(-5.0, 5.0),
                maximize=False,
                initial_population=ipop,
            )
        )

    engine0 = _make_engine(ipop0, cent0)
    assert isinstance(engine0, PreparableEngine)
    k0, k1 = jax.random.PRNGKey(300), jax.random.PRNGKey(301)

    prep = engine0.prepare(k0, initial_population=ipop0, centroids=cent0)
    ref0 = engine0.run_once(k0)
    sum0 = prep.summarize(prep.executable(*_clone(prep.args)))
    assert sum0["best_fitness"] == ref0["summary"]["best_fitness"]
    assert sum0["qd_score"] == ref0["summary"]["qd_score"]
    assert sum0["coverage"] == ref0["summary"]["coverage"]
    assert sum0["occupied_cells"] > 0

    ref1 = _make_engine(ipop1, cent1).run_once(k1)
    args1 = prep.init_args(k1, initial_population=ipop1, centroids=cent1)
    sum1 = prep.summarize(prep.executable(*_clone(args1)))
    assert sum1["best_fitness"] == ref1["summary"]["best_fitness"]
    assert sum1["qd_score"] == ref1["summary"]["qd_score"]
    assert sum1["coverage"] == ref1["summary"]["coverage"]


def test_mo_adapter_prepare_matches_run_once() -> None:
    pop, dim, gens = 16, 4, 5
    ipop0 = jax.random.uniform(jax.random.PRNGKey(40), (pop, dim), minval=-3.0, maxval=3.0)
    ipop1 = jax.random.uniform(jax.random.PRNGKey(41), (pop, dim), minval=-3.0, maxval=3.0)
    gcfg = RealGenomeConfig(shape=(dim,), bounds=(-3.0, 3.0))
    evaluator = _BiObjSphere(config=BaseEvaluatorConfig(maximize=False), data=None)
    emitter = GeneticMutationEmitter(
        mutation=GaussianMutation(mutation_rate=0.5, mutation_strength=0.2),
        genome_config=gcfg,
        batch_size=pop,
    )

    engine = build_mo_engine(
        fitness_evaluator=evaluator,
        emitter=emitter,
        genome_config=gcfg,
        pop_size=pop,
        generations=gens,
        initial_population=ipop0,
    )
    assert isinstance(engine, PreparableEngine)
    k0, k1 = jax.random.PRNGKey(400), jax.random.PRNGKey(401)

    prep = engine.prepare(k0, initial_population=ipop0)
    ref0 = engine.run_once(k0)
    sum0 = prep.summarize(prep.executable(*_clone(prep.args)))
    assert sum0["best_fitness"] == ref0["summary"]["best_fitness"]
    assert sum0["num_pareto_optimal"] == ref0["summary"]["num_pareto_optimal"]

    setattr(engine, "initial_population", ipop1)
    ref1 = engine.run_once(k1)
    args1 = prep.init_args(k1, initial_population=ipop1)
    sum1 = prep.summarize(prep.executable(*_clone(args1)))
    assert sum1["best_fitness"] == ref1["summary"]["best_fitness"]
    assert sum1["num_pareto_optimal"] == ref1["summary"]["num_pareto_optimal"]
