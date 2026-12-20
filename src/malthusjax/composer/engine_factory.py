"""Helpers for constructing engines from string/catalog specifications.

This module contains adapters and factory functions that bridge the
low-level :class:`~malthusjax.engine.GeneticEngine` implementation with the
higher-level Composer infrastructure.  The primary entry points are
``build_engine`` and ``build_engine_from_catalog`` which take resolved
operator instances (or strings) along with configuration parameters and
produce a :class:`GeneticEngineAdapter` conforming to the
:class:`~malthusjax.benchmarking.runner.Engine` protocol.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import chex
import jax.numpy as jnp

from ..core.genome.binary_genome import BinaryGenomeConfig

# for now it only supports real genomes but it will be extended in the future
from ..core.genome.real_genome import RealGenomeConfig
from ..core.logger import StepLoggingConfig, get_logger
from ..core.random import resolve_prng_impl
from ..core.timing import TimingCapture, block_until_ready
from ..engine.genetic_fastengine import GeneticEngine, GeneticEngineParams
from ..engine.schedules import TrackBest, TrackMetrics
from .engine_protocol import (
    EngineOutputOptions,
    PreparedRun,
    RunSummary,
    population_fingerprint,
)
from .initial_population import prepare_initial_population

logger = get_logger("composer.adapters")


class GeneticEngineAdapter:
    """Adapter to make GeneticEngine compatible with BenchmarkRunner.Engine protocol.

    Accepts an optional `initial_population` (array-like) to override the
    engine-initialised population for reproducible cross-engine comparisons.
    """

    def __init__(
        self,
        genetic_engine: GeneticEngine,
        genome_config: Any,
        initial_population: Any = None,
        prng_impl: Optional[str] = None,
        maximize: bool = False,
        history_metrics: Optional[Sequence[str]] = None,
        step_logging: Optional[StepLoggingConfig] = None,
    ):
        self.genetic_engine = genetic_engine
        self.genome_config = genome_config
        self.initial_population = initial_population
        self.prng_impl = prng_impl
        self.maximize = maximize
        self.history_metrics = history_metrics
        self.step_logging = step_logging

    def init_state(self, key: chex.Array) -> Any:
        return self.genetic_engine.init_state(key)

    def step(self, state: Any) -> Any:
        return self.genetic_engine.step(state)

    def run(self, state: Any, **kwargs: Any) -> Any:
        return self.genetic_engine.run(state, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.genetic_engine, name)

    def _init_state(self, key: chex.Array, initial_population: Any = None) -> Tuple[Any, float]:
        """Initialize ``GeneticEngine`` state with optional initial-population override."""
        state = self.genetic_engine.init_state(key)
        state.best_fitness.block_until_ready()
        initial_best = float(state.best_fitness)

        init_pop = initial_population if initial_population is not None else self.initial_population
        if init_pop is not None:
            pop = prepare_initial_population(
                init_pop,
                self.genome_config,
                self.genetic_engine.engine_params.pop_size,
            )
            from malthusjax.core.fitness.base import dispatch_evaluate_population

            evaluated_pop = dispatch_evaluate_population(self.genetic_engine.evaluator, pop, key)
            fitness = evaluated_pop.fitness
            best_idx = int(jnp.argmin(fitness))
            best_fitness = fitness[best_idx]
            best_genome = evaluated_pop.genes[best_idx]
            state = replace(
                state,
                population=replace(evaluated_pop, fitness=fitness),
                best_genome=best_genome,
                best_fitness=best_fitness,
            )
            initial_best = float(best_fitness)

        block_until_ready(state, effects=True)
        return state, initial_best

    def _summarize_raw(self, output: Any) -> RunSummary:
        """Extract sign-normalized terminal metrics from ``(final_state, scan_history)``."""
        final_state, _ = output
        sign = -1.0 if self.maximize else 1.0
        params: Any = self.genetic_engine.engine_params
        if params.track_best == TrackBest.NONE:
            raw_best = jnp.min(final_state.population.fitness)
        else:
            raw_best = final_state.best_fitness
        return {
            "best_fitness": float(sign * raw_best),
            "final_generation": int(final_state.generation),
            "total_evaluations": int(final_state.generation * params.pop_size),
        }

    def prepare(
        self,
        key: chex.Array,
        *,
        initial_population: Any = None,
        centroids: Any = None,
        options: EngineOutputOptions = EngineOutputOptions(),
    ) -> PreparedRun:
        """Initialize state and AOT-compile the scan loop for repeated execution."""
        del centroids
        state0, _ = self._init_state(key, initial_population)
        t0 = time.perf_counter()
        prepared = self.genetic_engine.prepare_run(
            state0, step_logging=self.step_logging, return_history=options.collect_history
        )
        compile_sec = time.perf_counter() - t0
        return PreparedRun(
            executable=prepared.executable,
            args=(state0,),
            compile_seconds=compile_sec,
            _init_args_fn=lambda k, pop, _cent: (self._init_state(k, pop)[0],),
            _summarize_fn=self._summarize_raw,
        )

    def run_once(
        self, key: chex.Array, step_logging: Optional[StepLoggingConfig] = None
    ) -> Dict[str, Any]:
        result = self._run(key, EngineOutputOptions(), step_logging)
        if "solution" in result:
            result["summary"]["best_solution"] = result["solution"]["value"]
        return result

    def run_with_options(self, key: chex.Array, options: EngineOutputOptions) -> Dict[str, Any]:
        return self._run(key, options)

    def _run(
        self,
        key: chex.Array,
        options: EngineOutputOptions,
        step_logging: Optional[StepLoggingConfig] = None,
    ) -> Dict[str, Any]:
        """Run one evolutionary experiment and return BenchmarkRunner-compatible results.

        Notes
        -----
        **Timing methodology**:
        The method separates JIT compilation cost ("warmup") from pure
        evolution execution time.  The warmup phase includes state
        initialization, population setup, and explicit JIT compilation.
        The execution phase times only the pre-compiled scan loop,
        matching the EvoSAX adapter's identical timing structure.
        Both adapters report ``warmup``, ``execution``, and ``total``.
        """
        # ---- Warmup phase: state init + JIT compilation ----
        t_warmup_start = time.perf_counter()
        capture = TimingCapture()
        state, initial_best = self._init_state(key)

        initialization = {}
        fingerprint_seconds = None
        if options.capture_population_fingerprint:
            fingerprint_started = time.perf_counter()
            initialization = population_fingerprint(state.population.genes)
            fingerprint_seconds = time.perf_counter() - fingerprint_started

        # JIT compilation warmup — trigger tracing + XLA optimisation so
        # the cost is captured in the "warmup" bucket, not "execution".
        active_logging = step_logging or self.step_logging
        capture.initialized(state, self.genetic_engine)
        prepared = self.genetic_engine.prepare_run(
            state, step_logging=active_logging, return_history=options.collect_history
        )
        capture.prepared()
        t_warmup_end = time.perf_counter()

        # ---- Execution phase: run the pre-compiled scan (JIT cache warm) ----
        t_exec_start = time.perf_counter()
        final_state, scan_history, _ = self.genetic_engine.run(
            state,
            time_it=True,
            compile=True,
            step_logging=active_logging,
            prepared_run=prepared,
            return_history=options.collect_history,
        )
        # GeneticEngine.run performs best-genome finalization after its base scan.
        block_until_ready((final_state, scan_history), effects=True)
        t_exec_end = time.perf_counter()
        capture.executed()

        num_gens = int(self.genetic_engine.engine_params.num_generations)
        history = []
        sign = -1.0 if self.maximize else 1.0

        track_keys = self.history_metrics or ["best_fitness", "mean_fitness", "std_fitness"]

        engine_params: Any = self.genetic_engine.engine_params
        track_metrics = engine_params.track_metrics
        unavailable_metrics = {}
        if track_metrics == TrackMetrics.NONE:
            unavailable_metrics["mean_fitness"] = "Mean fitness tracking disabled"
        if track_metrics in (TrackMetrics.NONE, TrackMetrics.BASIC):
            unavailable_metrics["std_fitness"] = "Fitness deviation tracking disabled"
        fitness_auc = 0.0
        for g in range(num_gens if options.collect_history else 0):
            gen_stats: Dict[str, Any] = {"generation": g + 1}
            for k in track_keys:
                if k not in unavailable_metrics and hasattr(scan_history, k):
                    val = getattr(scan_history, k)[g]
                    if k in ("best_fitness", "mean_fitness"):
                        val = val * sign
                    gen_stats[k] = float(val)
                    if k == "best_fitness":
                        fitness_auc += float(val)
            history.append(gen_stats)

        total_evals = int(final_state.generation * self.genetic_engine.engine_params.pop_size)
        report_initial = float(sign * initial_best)
        report_best = float(sign * final_state.best_fitness)
        summary = {
            "initial_fitness": report_initial,
            "best_fitness": report_best,
            "final_generation": int(final_state.generation),
            "total_evaluations": total_evals,
        }

        if options.collect_history and "best_fitness" in track_keys:
            summary["fitness_auc"] = fitness_auc
        else:
            unavailable_metrics["fitness_auc"] = "Best-fitness history was not collected"

        solution = None
        if options.capture_solution:
            from jax.flatten_util import ravel_pytree

            best_genome_flat, _ = ravel_pytree(final_state.best_genome)
            best_seen = engine_params.track_best == TrackBest.FULL
            solution = {
                "representation": "encoded_genome",
                "selection_scope": "best_seen" if best_seen else "final_population_best",
                "value": best_genome_flat.tolist(),
                "fitness": report_best
                if best_seen
                else float(sign * jnp.min(final_state.population.fitness)),
            }

        # Add gap to optimum if available
        gap = self.genetic_engine.evaluator.get_gap_to_optimum(report_best)
        if gap is not None:
            summary["gap_to_optimum"] = float(gap)

        timings = {
            "warmup": t_warmup_end - t_warmup_start,
            "execution": t_exec_end - t_exec_start,
            "total": t_exec_end - t_warmup_start,
        }

        if fingerprint_seconds is not None:
            timings["population_fingerprint"] = fingerprint_seconds

        logger.debug(
            "GeneticEngineAdapter completed in %.4fs (warmup: %.4fs, exec: %.4fs)",
            timings["total"],
            timings["warmup"],
            timings["execution"],
        )

        return {
            "history": history,
            "summary": summary,
            "initialization": initialization,
            "unavailable_metrics": unavailable_metrics,
            **({"solution": solution} if solution is not None else {}),
            "timings": timings,
            "timing_metadata": capture.metadata(),
        }


def build_engine(
    fitness_evaluator: Any,
    selection_op: Any,
    crossover_op: Any,
    mutation_op: Any,
    genome_type: str = "real",
    pop_size: int = 50,
    generations: int = 100,
    elitism: int = 2,
    genome_shape: Optional[Union[int, Tuple[int, ...]]] = None,
    bounds: Tuple[float, float] = (-5.0, 5.0),
    unroll_factor: int = 1,
    history_metrics: Optional[Sequence[str]] = None,
    **kwargs: Any,
) -> GeneticEngineAdapter:
    """Build a :class:`GeneticEngine` from concrete operator instances.

    The caller must supply a fitness evaluator plus selection, crossover and
    mutation operators. Optional parameters control population size,
    generations, elitism, genome shape/type and real bounds; any additional
    keyword arguments are forwarded to the engine constructor (e.g.
    ``prng_impl`` or strength schedules).  The result is wrapped in a
    :class:`GeneticEngineAdapter` suitable for use with
    :class:`~.benchmarking.BenchmarkRunner`.
    """
    if "genome_config" in kwargs:
        genome_config = kwargs.pop("genome_config")
    else:
        explicit_shape = genome_shape
        if "genome_length" in kwargs:
            explicit_shape = (int(kwargs.pop("genome_length")),)
        elif explicit_shape is not None:
            if isinstance(explicit_shape, int):
                explicit_shape = (explicit_shape,)

        if explicit_shape is None:
            env = getattr(fitness_evaluator, "env", None)
            if env is not None:
                if hasattr(env, "weights") and env.weights is not None:
                    explicit_shape = (env.weights.shape[-1],)
                elif hasattr(env, "distance_matrix") and env.distance_matrix is not None:
                    explicit_shape = (env.distance_matrix.shape[0],)
                elif hasattr(env, "num_dims") and env.num_dims is not None:
                    explicit_shape = (int(env.num_dims),)
            if explicit_shape is None:
                explicit_shape = (10,)

        genome_shape = explicit_shape

        if genome_type == "real":
            genome_config = RealGenomeConfig(
                shape=genome_shape,
                bounds=bounds,
                dtype=jnp.dtype(kwargs.get("dtype", "float32")),
            )
        elif genome_type == "binary":
            genome_config = BinaryGenomeConfig(shape=genome_shape)
        else:
            from malthusjax.composer.genome_catalog import GenomeCatalog

            try:
                # Fallback to the composer's genome registry
                genome_spec = kwargs.get("genome", genome_type)
                genome_config = GenomeCatalog().get(genome_spec)
            except Exception as e:
                raise ValueError(f"Unsupported genome type: {genome_type}. {str(e)}")

    OperatorCatalog: Any = None
    try:
        from .catalog import OperatorCatalog as _OperatorCatalog

        OperatorCatalog = _OperatorCatalog
    except Exception:
        OperatorCatalog = None

    if isinstance(selection_op, str):
        if OperatorCatalog is None:
            raise TypeError("selection_op provided as string but OperatorCatalog is unavailable")
        selection_op = OperatorCatalog().get(selection_op)

    if isinstance(crossover_op, str):
        if OperatorCatalog is None:
            raise TypeError("crossover_op provided as string but OperatorCatalog is unavailable")
        crossover_op = OperatorCatalog().get(crossover_op)

    if isinstance(mutation_op, str):
        if OperatorCatalog is None:
            raise TypeError("mutation_op provided as string but OperatorCatalog is unavailable")
        mutation_op = OperatorCatalog().get(mutation_op)

    for name, op in [
        ("selection", selection_op),
        ("crossover", crossover_op),
        ("mutation", mutation_op),
    ]:
        if not hasattr(op, "replace") or not callable(getattr(op, "replace")):
            raise TypeError(
                f"Operator '{name}' lacks required 'replace' method (type {type(op)}). "
                "Provide operator instance from OperatorCatalog.get(spec)"
                " or a proper implementation."
            )
    prng_impl_str = kwargs.pop("prng_impl", None)
    prng_extra: Dict[str, Any] = {}
    if prng_impl_str is not None:
        prng_extra["prng_impl"] = resolve_prng_impl(prng_impl_str)

    _schedule_keys = [
        "schedule_type",
        "initial_strength",
        "final_strength",
        "track_best",
        "track_metrics",
    ]
    schedule_extra: Dict[str, Any] = {k: v for k, v in kwargs.items() if k in _schedule_keys}

    if "track_best" not in schedule_extra:
        schedule_extra["track_best"] = TrackBest.LIGHT

    if "track_metrics" in schedule_extra:
        metrics = schedule_extra["track_metrics"]
        if isinstance(metrics, bool):
            metrics = TrackMetrics.ALL if metrics else TrackMetrics.NONE
        elif isinstance(metrics, str):
            try:
                metrics = TrackMetrics[metrics.upper()]
            except KeyError as exc:
                raise ValueError(f"Unknown track_metrics mode: {metrics}") from exc
        schedule_extra["track_metrics"] = TrackMetrics(metrics)

    engine_cls = kwargs.pop("engine_cls", GeneticEngine)
    step_logging = kwargs.pop("step_logging", None)

    engine_params = GeneticEngineParams(
        pop_size=pop_size,
        num_generations=generations,
        elitism=elitism,
        unroll_num=unroll_factor,
        step_logging=step_logging,
        **prng_extra,
        **schedule_extra,
    )
    engine_extra_args = {}
    if "use_vectorized_operators" in kwargs:
        engine_extra_args["use_vectorized_operators"] = kwargs.pop("use_vectorized_operators")

    genetic_engine = engine_cls(
        engine_params=engine_params,
        genome_config=genome_config,
        evaluator=fitness_evaluator,
        selection=selection_op,
        crossover=crossover_op,
        mutation=mutation_op,
        enable_progress_bar=kwargs.get("enable_progress_bar", False),
        **engine_extra_args,
    )

    initial_population = kwargs.get("initial_population", None)

    # Get maximize flag from kwargs, or infer from fitness evaluator
    if "maximize" in kwargs:
        maximize_flag = kwargs["maximize"]
    elif hasattr(fitness_evaluator, "config") and hasattr(fitness_evaluator.config, "maximize"):
        maximize_flag = fitness_evaluator.config.maximize
    else:
        maximize_flag = False

    return GeneticEngineAdapter(
        genetic_engine,
        genome_config,
        initial_population=initial_population,
        prng_impl=prng_impl_str,
        maximize=maximize_flag,
        history_metrics=history_metrics,
        step_logging=step_logging,
    )


def build_engine_from_catalog(
    catalog_operators: Dict[str, Any], config: Dict[str, Any]
) -> GeneticEngineAdapter:
    """Convenience wrapper that calls :func:`build_engine` using a dict of
    catalog operator instances and a separate configuration dictionary.

    The *catalog_operators* mapping must contain ``'fitness'``,
    ``'selection'``, ``'crossover'`` and ``'mutation'`` entries; remaining
    engine parameters are read from *config*.  Returns a
    :class:`GeneticEngineAdapter` prepared for benchmarking.
    """
    return build_engine(
        fitness_evaluator=catalog_operators["fitness"],
        selection_op=catalog_operators["selection"],
        crossover_op=catalog_operators["crossover"],
        mutation_op=catalog_operators["mutation"],
        **config,
    )


from .engine_factory_v2 import EngineFactory

__all__ = [
    "GeneticEngineAdapter",
    "build_engine",
    "build_engine_from_catalog",
    "EngineFactory",
]
