"""Tests for P1 API ergonomics: canonical imports, emitter batch_size, single-key apply,
typed Composer arguments, and build_qd_engine."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from flax import struct

from malthusjax.composer import (
    Composer,
    EngineFactory,
    EvosaxBackendConfig,
    MalthusJAXBackendConfig,
    MapElitesEngineAdapter,
    build_mo_engine,
    build_qd_engine,
    build_qdax_engine,
)
from malthusjax.core.fitness import (
    BaseDescriptorFn,
    BaseEnvironment,
    BaseEvaluatorConfig,
    BaseInterpreter,
    BaseMOEvaluator,
    BaseOptimizationEnvironment,
    BaseQDEvaluator,
    BaseRLEnvironment,
    BaseSupervisedEnvironment,
)
from malthusjax.core.genome import RealGenome, RealGenomeConfig, RealPopulation
from malthusjax.operators.crossover import UniformCrossover
from malthusjax.operators.emitters.genetic import (
    GeneticCrossoverEmitter,
    GeneticMixingEmitter,
    GeneticMutationEmitter,
)
from malthusjax.operators.mutation import GaussianMutation
from malthusjax.operators.selection import TournamentSelection


def test_p1_1_canonical_public_imports() -> None:
    """P1.1: Core extension base classes and composer factories are publicly exported."""
    assert EngineFactory.__module__.endswith("engine_factory_v2")
    for cls in (
        BaseEnvironment,
        BaseOptimizationEnvironment,
        BaseSupervisedEnvironment,
        BaseRLEnvironment,
        BaseMOEvaluator,
        BaseQDEvaluator,
        BaseDescriptorFn,
        BaseInterpreter,
        MapElitesEngineAdapter,
        build_mo_engine,
        build_qd_engine,
        build_qdax_engine,
    ):
        assert cls is not None


def test_p1_2_emitter_public_batch_size_and_alias() -> None:
    """P1.2: Emitters accept public batch_size= as well as legacy _batch_size=."""
    cfg = RealGenomeConfig(shape=(4,), bounds=(-1.0, 1.0))
    mut = GaussianMutation(mutation_rate=0.5, mutation_strength=0.1)
    cross = UniformCrossover(crossover_rate=0.5, num_offspring=1)

    em_pub = GeneticMutationEmitter(mutation=mut, genome_config=cfg, batch_size=8)
    em_leg = GeneticMutationEmitter(mutation=mut, genome_config=cfg, _batch_size=8)
    assert em_pub == em_leg
    assert em_pub.batch_size == 8
    assert em_pub._batch_size == 8
    assert em_pub.replace(batch_size=16).batch_size == 16
    assert em_pub.replace(_batch_size=12).batch_size == 12
    assert em_pub.set_input_length(20).batch_size == 20

    # PyTree roundtrip
    leaves, treedef = jax.tree_util.tree_flatten(em_pub)
    assert jax.tree_util.tree_unflatten(treedef, leaves) == em_pub

    cx_pub = GeneticCrossoverEmitter(crossover=cross, genome_config=cfg, batch_size=6)
    cx_leg = GeneticCrossoverEmitter(crossover=cross, genome_config=cfg, _batch_size=6)
    assert cx_pub == cx_leg and cx_pub.batch_size == 6

    mix_pub = GeneticMixingEmitter(
        mutation=mut, crossover=cross, variation_percentage=0.5, genome_config=cfg, batch_size=10
    )
    mix_leg = GeneticMixingEmitter(
        mutation=mut, crossover=cross, variation_percentage=0.5, genome_config=cfg, _batch_size=10
    )
    assert mix_pub == mix_leg and mix_pub.batch_size == 10


def test_p1_3_single_key_operator_apply() -> None:
    """P1.3: Single-key .apply() matches explicit key-budgeted __call__()."""
    cfg = RealGenomeConfig(shape=(5,), bounds=(-5.0, 5.0))
    k_init, k_mut, k_cross, k_sel = jr.split(jr.PRNGKey(0), 4)
    pop = RealPopulation.init_random(k_init, cfg, size=8)
    pop = pop.replace(fitness=jnp.sum(pop.genes.values**2, axis=-1))

    # Mutation
    mut = GaussianMutation(mutation_rate=0.4, mutation_strength=0.2)
    out_apply = mut.apply(k_mut, pop, config=cfg, generation=0)
    out_call = mut(jr.split(k_mut, mut.num_keys((8,))), pop, config=cfg, generation=0)
    assert jnp.allclose(out_apply.genes.values, out_call.genes.values)

    # Crossover
    cross = UniformCrossover(crossover_rate=0.5, num_offspring=1)
    c_apply = cross.apply(k_cross, pop, pop, config=cfg, generation=0)
    c_call = cross(jr.split(k_cross, cross.num_keys((8,))), pop, pop, config=cfg, generation=0)
    assert jnp.allclose(c_apply.genes.values, c_call.genes.values)

    # Selection (without manually calling set_input_length)
    sel = TournamentSelection(num_selections=4, tournament_size=3, n_elites=1)
    p_apply, e_apply = sel.apply(k_sel, pop, config=cfg)
    sel_bound = sel.set_input_length(8)
    p_call, e_call = sel_bound(
        jr.split(k_sel, sel_bound.num_keys(pop.fitness.shape)), pop, config=cfg
    )
    assert jnp.array_equal(p_apply, p_call)
    assert jnp.array_equal(e_apply, e_call)


def test_p1_4_composer_typed_operators_and_backend_config(tmp_path: Path) -> None:
    """P1.4: Composer.quick_run accepts typed operator instances and typed BackendConfig."""
    composer = Composer.create_default()

    # 1. Typed operator objects directly in quick_run
    res_ops = composer.quick_run(
        fitness="native_sphere",
        selection=TournamentSelection(num_selections=8, tournament_size=3),
        crossover=UniformCrossover(crossover_rate=0.5, num_offspring=1),
        mutation=GaussianMutation(mutation_rate=0.2, mutation_strength=0.1),
        genome_length=4,
        pop_size=16,
        generations=3,
        seeds=(42,),
        output_dir=tmp_path / "typed_ops",
    )
    assert res_ops.runs[0].status == "success", res_ops.runs[0].error

    # 2. Typed MalthusJAXBackendConfig directly as backend=
    res_cfg = composer.quick_run(
        backend=MalthusJAXBackendConfig(
            fitness="native_sphere",
            mutation=GaussianMutation(mutation_rate=0.2, mutation_strength=0.1),
        ),
        genome_length=4,
        pop_size=16,
        generations=3,
        seeds=(42,),
        output_dir=tmp_path / "typed_backend",
    )
    assert res_cfg.runs[0].status == "success", res_cfg.runs[0].error

    # 3. Typed EvosaxBackendConfig directly as backend= (if evosax installed)
    if importlib.util.find_spec("evosax") is not None:
        res_evosax = composer.quick_run(
            backend=EvosaxBackendConfig(strategy="SimpleGA", fitness="native_sphere"),
            genome_length=4,
            pop_size=16,
            generations=2,
            seeds=(42,),
            output_dir=tmp_path / "typed_evosax",
        )
        assert res_evosax.runs[0].status == "success", res_evosax.runs[0].error


@pytest.mark.skipif(importlib.util.find_spec("qdax") is None, reason="qdax not installed")
def test_p1_5_build_qd_engine() -> None:
    """P1.5: build_qd_engine builds and runs a native MapElitesEngineAdapter cleanly."""

    @struct.dataclass
    class SphereQD(BaseQDEvaluator):
        def evaluate_qd(self, genome: RealGenome):
            vals = genome.values
            fit = jnp.sum(vals**2)
            desc = jnp.clip((vals[:2] + 5.0) / 10.0, 0.0, 1.0)
            return fit, desc

    cfg = RealGenomeConfig(shape=(4,), bounds=(-5.0, 5.0))
    em = GeneticMutationEmitter(
        mutation=GaussianMutation(mutation_rate=0.5, mutation_strength=0.2),
        genome_config=cfg,
        batch_size=16,
    )
    grid = jnp.array([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]])
    engine = build_qd_engine(
        SphereQD(config=BaseEvaluatorConfig(maximize=False), data=None),
        em,
        pop_size=16,
        generations=3,
        centroids=grid,
    )
    assert isinstance(engine, MapElitesEngineAdapter)
    out = engine.run_once(jr.PRNGKey(7))
    assert "best_fitness" in out["summary"]
    assert out["summary"]["coverage"] > 0.0


def test_p2_3_result_archive_and_pareto_helpers(tmp_path: Path) -> None:
    """P2.3: RunResult and ExperimentResult load archive/pareto .npz artifacts ergonomically."""
    import numpy as np

    from malthusjax.benchmarking.results import ExperimentResult, RunResult

    archive_path = tmp_path / "archive.npz"
    pareto_path = tmp_path / "pareto.npz"
    np.savez(
        archive_path,
        genotypes=np.array([[1.0, 2.0], [3.0, 4.0]]),
        archive_fitness=np.array([-1.0, -2.0]),
    )
    np.savez(
        pareto_path,
        genotypes=np.array([[0.1, 0.9]]),
        objectives=np.array([[0.1, 0.68]]),
    )

    run = RunResult(
        seed=42,
        status="success",
        metrics={"best_fitness": 0.1},
        artifacts={"archive": str(archive_path), "pareto": str(pareto_path)},
        solution={"value": [0.1, 0.9], "fitness": 0.1},
    )
    exp = ExperimentResult(name="p2_test", runs=[run])

    assert np.allclose(run.load_archive()["genotypes"], [[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(run.load_pareto()["objectives"], [[0.1, 0.68]])
    assert np.allclose(exp.load_archive()["archive_fitness"], [-1.0, -2.0])
    assert np.allclose(exp.load_pareto()["genotypes"], [[0.1, 0.9]])
    assert 42 in exp.load_archives()
    assert 42 in exp.load_paretos()
    sol = run.best_solution_array()
    assert sol is not None and np.allclose(sol, [0.1, 0.9])

    with pytest.raises(KeyError):
        run.load_artifact("missing")
