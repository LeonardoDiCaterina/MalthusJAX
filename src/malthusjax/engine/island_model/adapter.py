"""Adapter for Island Models to conform with both GeneticEngine execution and BenchmarkRunner Engine protocol."""

from __future__ import annotations

import time
from functools import partial
from numbers import Integral
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
from flax import struct

from malthusjax.core.logger import StepLoggingConfig, get_logger
from malthusjax.core.timing import TimingCapture, block_until_ready
from malthusjax.engine.island_model.base import BaseIslandModel

if TYPE_CHECKING:
    from malthusjax.composer.engine_protocol import EngineOutputOptions, PreparedRun, RunSummary

logger = get_logger("engine.island_model.adapter")


@struct.dataclass
class IslandEvolutionState:
    """Evolution state wrapper returned by IslandEngineAdapter.run().

    Provides consistent attribute access (best_genome, best_fitness, population, generation)
    compatible with GeneticEvolutionState.
    """

    multi_state: Any
    best_genome: Any
    best_fitness: Any
    population: Any
    generation: int = struct.field(pytree_node=False, default=0)


class IslandEngineAdapter:
    """Adapts a BaseIslandModel to expose .run(), .init_state(), .step(), and .run_once()."""

    def __init__(
        self,
        island_model: BaseIslandModel[Any],
        generations: int = 100,
        genome_config: Any = None,
        maximize: bool = False,
        history_metrics: Optional[Sequence[str]] = None,
        step_logging: Optional[StepLoggingConfig] = None,
    ) -> None:
        self.island_model = island_model
        self.generations = generations
        self.genome_config = genome_config
        self.maximize = maximize
        self.history_metrics = history_metrics
        self.step_logging = step_logging
        self._compiled_run: Any = None
        self._compiled_spec: Any = None

    @property
    def engine(self) -> Any:
        return self.island_model.engine

    def init_state(self, key: chex.PRNGKey) -> Any:
        return self.island_model.init_state(key)

    def step(self, multi_state: Any) -> Tuple[Any, Any]:
        return self.island_model.step(multi_state)

    def run(
        self, init_state: Any, *, return_history: bool = True, **kwargs: Any
    ) -> Tuple[IslandEvolutionState, Any, Any]:
        """Execute exactly the horizon, migrating only at completed boundaries.

        History's leading axes are (generations, islands), including remainders.
        """
        if (
            not isinstance(self.generations, Integral)
            or isinstance(self.generations, bool)
            or self.generations < 0
        ):
            raise ValueError("generations must be a nonnegative integer")
        interval = self.island_model.migration_interval
        if interval <= 0:
            raise ValueError("migration_interval must be positive")

        def train_loop(state, index):
            evolved, history = self.island_model.evolve_one(state)
            migrated = jax.lax.cond(
                (index + 1) % interval == 0, self.island_model.migrate_state, lambda x: x, evolved
            )
            return migrated, history if return_history else None

        final_multi_state, history = jax.lax.scan(
            train_loop, init_state, jnp.arange(self.generations)
        )

        # Extract global best genome and fitness across all islands and individuals
        # final_multi_state.population.fitness shape: (num_islands, pop_size)
        fitness_matrix = final_multi_state.population.fitness
        best_idx = jnp.argmin(fitness_matrix)

        island_idx, ind_idx = jnp.unravel_index(best_idx, fitness_matrix.shape)
        global_best_fitness = fitness_matrix[island_idx, ind_idx]
        global_best_genome = jax.tree_util.tree_map(
            lambda arr: arr[island_idx, ind_idx], final_multi_state.population.genes
        )

        final_state = IslandEvolutionState(
            multi_state=final_multi_state,
            best_genome=global_best_genome,
            best_fitness=global_best_fitness,
            population=final_multi_state.population,
            generation=self.generations,
        )

        return final_state, history, None

    def run_once(
        self, key: chex.Array, step_logging: Optional[StepLoggingConfig] = None
    ) -> Dict[str, Any]:
        """Preserve the legacy metric-only runner entry point."""
        from malthusjax.composer.engine_protocol import EngineOutputOptions

        return self._run(
            key, EngineOutputOptions(capture_solution=False), step_logging, legacy=True
        )

    def run_with_options(self, key: chex.Array, options: EngineOutputOptions) -> Dict[str, Any]:
        return self._run(key, options)

    def _summarize_raw(
        self, raw_output: Tuple[IslandEvolutionState, Any, Any], *, collect_history: bool = True
    ) -> RunSummary:
        del collect_history
        final_state, _, _ = raw_output
        sign = -1.0 if self.maximize else 1.0
        best_fit = float(final_state.best_fitness)
        return {
            "best_fitness": sign * best_fit,
            "final_generation": self.generations,
            "total_evaluations": int(self.generations * final_state.population.fitness.size),
        }

    def prepare(
        self,
        key: chex.Array,
        *,
        initial_population: Any = None,
        centroids: Any = None,
        options: Optional[EngineOutputOptions] = None,
    ) -> PreparedRun:
        """Initialize island state and AOT-compile the scan+migration loop."""
        from malthusjax.composer.engine_protocol import EngineOutputOptions, PreparedRun

        opts = options if options is not None else EngineOutputOptions()
        state0 = self.init_state(key)
        block_until_ready(state0, effects=True)
        t0 = time.perf_counter()
        jitted = jax.jit(partial(self.run, return_history=opts.collect_history))
        compiled = jitted.lower(state0).compile()
        compile_sec = time.perf_counter() - t0
        return PreparedRun(
            executable=compiled,
            args=(state0,),
            compile_seconds=compile_sec,
            _init_args_fn=lambda k, _pop, _cent: (self.init_state(k),),
            _summarize_fn=lambda out: self._summarize_raw(
                out, collect_history=opts.collect_history
            ),
        )

    def _run(
        self,
        key: chex.Array,
        options: EngineOutputOptions,
        step_logging: Optional[StepLoggingConfig] = None,
        *,
        legacy: bool = False,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()
        capture = TimingCapture()
        init_state = self.init_state(key)
        block_until_ready(init_state, effects=True)
        capture.initialized(init_state, self)
        spec = (
            self.generations,
            id(self.island_model),
            self.island_model.migration_interval,
            getattr(self.island_model, "num_migrants", None),
            options.collect_history,
        )
        if self._compiled_spec != spec:
            self._compiled_run = jax.jit(partial(self.run, return_history=options.collect_history))
            self._compiled_spec = spec
        prepared = self._compiled_run.lower(init_state).compile()
        capture.prepared()
        t_warmup_end = time.perf_counter()
        t_execution_start = time.perf_counter()
        final_state, history, _ = prepared(init_state)
        block_until_ready((final_state, history), effects=True)
        t_end = time.perf_counter()
        capture.executed()

        best_fit = float(final_state.best_fitness)
        sign = -1.0 if self.maximize else 1.0
        reported_best = sign * best_fit

        summary = {
            "best_fitness": reported_best,
            "final_generation": self.generations,
            "total_evaluations": self.generations * final_state.population.fitness.size,
        }
        timings = {
            "total": t_end - t_start,
            "warmup": t_warmup_end - t_start,
        }
        unavailable = None
        if step_logging is not None or self.step_logging is not None:
            unavailable = "Island step logging is not implemented by this adapter"
        else:
            timings["execution"] = t_end - t_execution_start
        rows = []
        if options.collect_history and not legacy and history is not None:
            tracked = self.history_metrics or ("best_fitness", "mean_fitness", "std_fitness")
            columns = {
                name: jax.device_get(getattr(history, name))
                for name in tracked
                if hasattr(history, name)
            }
            for generation in range(self.generations):
                row: dict[str, Any] = {"generation": generation + 1}
                for name, values in columns.items():
                    per_island = values[generation]
                    if name == "best_fitness":
                        row[name] = float(sign * per_island.min())
                    row[f"island_{name}"] = (
                        per_island * sign
                        if name in {"best_fitness", "mean_fitness"}
                        else per_island
                    ).tolist()
                rows.append(row)
        solution = {}
        if options.capture_solution:
            from malthusjax.composer.design_exports import encoded_solution

            solution["solution"] = encoded_solution(
                final_state.best_genome, reported_best, "final_population_best"
            )
        return {
            **solution,
            "history": rows,
            "summary": summary,
            "timings": timings,
            "timing_metadata": capture.metadata(unavailable),
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self.island_model, name)
