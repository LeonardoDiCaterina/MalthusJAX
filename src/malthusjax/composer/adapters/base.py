"""Universal adapter core for integrating external JAX evolutionary frameworks.

This module provides the `UniversalAdapterEngine`, which abstracts the JAX
lax.scan compilation loop, timing methodology, and fitness evaluation mapping
so that any external framework (evosax, qdax, etc.) can be seamlessly dropped
into MalthusJAX's ecosystem.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
import numpy as np

from malthusjax.core.fitness.base import BaseEvaluator
from malthusjax.core.logger import (
    StepLoggingConfig,
    _host_log_nan_anomaly,
    _host_log_step,
    get_logger,
)
from malthusjax.core.timing import TimingCapture, block_until_ready

from ..engine_protocol import (
    EngineOutputOptions,
    PreparedRun,
    RunSummary,
    population_fingerprint,
)

logger = get_logger("composer.adapters")


def _has_block_until_ready(obj: Any) -> bool:
    try:
        return callable(getattr(obj, "block_until_ready", None))
    except Exception:
        return False


def _block_all_until_ready(obj: Any) -> None:
    """Compatibility wrapper around the shared, error-propagating PyTree barrier."""
    block_until_ready(obj, effects=True)


class UniversalAdapterEngine:
    """Universal adapter to make external frameworks compatible with the BenchmarkRunner.Engine protocol.

    Implements the `run_once(key)` contract interchangeably with `GeneticEngineAdapter`.
    """

    def __init__(
        self,
        framework_obj: Any,
        framework_params: Any,
        init_fn: Callable[..., Any],
        step_fn: Callable[..., Any],
        eval_mode: str,
        eval_translator: Callable[..., Any],
        metrics_catalog: list[Any],
        pop_size: int,
        num_generations: int,
        maximize: bool = False,
        initial_population: chex.Array = None,
        evaluator: Optional[Any] = None,
        malthusjax_evaluator: Optional[BaseEvaluator[Any, Any, Any]] = None,
        history_metrics: Optional[Sequence[str]] = None,
        state_has_randkey: bool = False,
        use_python_loop: bool = False,
        backend_maximizes: bool = False,
        step_logging: Optional[StepLoggingConfig] = None,
    ) -> None:
        self.framework_obj = framework_obj
        self.framework_params = framework_params
        self.init_fn = init_fn
        self.step_fn = step_fn
        self.eval_mode = eval_mode
        self.eval_translator = eval_translator
        self.metrics_catalog = metrics_catalog
        self.pop_size = pop_size
        self.num_generations = num_generations
        self.maximize = maximize
        self.initial_population = initial_population
        self.evaluator = evaluator
        self.malthusjax_evaluator = malthusjax_evaluator
        self.history_metrics = history_metrics
        self.state_has_randkey = state_has_randkey
        self.use_python_loop = use_python_loop
        self.backend_maximizes = backend_maximizes
        self.step_logging = step_logging
        self.default_output_options = EngineOutputOptions()

        self._jit_run_loops: dict[bool, Any] = {}
        self._jit_run_spec: Any = None

    def _build_jit_loop(self, collect_history: bool = True) -> Any:
        """Build and cache the JIT-compiled evolution loop."""
        # Replaced static objects/options require preparation of a new loop.
        # In-place mutation of third-party strategy internals is unsupported;
        # callers must construct a new adapter for those changes.
        spec = (
            id(self.framework_obj),
            id(self.framework_params),
            id(self.step_fn),
            id(self.eval_translator),
            id(self.evaluator),
            self.num_generations,
            self.maximize,
            self.backend_maximizes,
            self.step_logging,
            tuple(
                (m.name, id(m.source) if callable(m.source) else m.source, m.is_objective_value)
                for m in self.metrics_catalog
            ),
        )
        if self._jit_run_spec != spec:
            self._jit_run_loops.clear()
            self._jit_run_spec = spec
        if collect_history in self._jit_run_loops:
            return self._jit_run_loops[collect_history]

        def wrapped_eval_translator(*args: Any, **kwargs: Any) -> Any:
            return self.eval_translator(*args, **kwargs)

        step_logging = self.step_logging
        active_step_logging = step_logging is not None and step_logging.is_active()

        def scan_step(carry: Tuple[Any, Any], step_idx: Any) -> Tuple[Tuple[Any, Any], Any]:
            rng, state = carry
            rng, key_step = jax.random.split(rng)

            # Step the framework
            if self.state_has_randkey:
                state, metrics = self.step_fn(
                    self.framework_obj,
                    state,
                    key_step,
                    self.framework_params,
                    self.evaluator,
                    wrapped_eval_translator,
                )
            else:
                state, metrics = self.step_fn(
                    self.framework_obj,
                    state,
                    key_step,
                    self.framework_params,
                    self.evaluator,
                    wrapped_eval_translator,
                )

            # Process metrics
            normalized_metrics = {}
            for metric in self.metrics_catalog:
                if callable(metric.source):
                    val = metric.source(metrics)
                else:
                    val = metrics.get(metric.source, jnp.nan)

                if self.backend_maximizes != self.maximize and metric.is_objective_value:
                    val = -val

                normalized_metrics[metric.name] = val

            if active_step_logging and step_logging is not None:
                gen = jnp.int32(1) + step_idx
                best_fit = normalized_metrics.get("best_fitness", jnp.nan)
                mean_fit = normalized_metrics.get("mean_fitness", jnp.nan)

                def _log_step_cb():
                    jax.debug.callback(
                        _host_log_step,
                        gen,
                        best_fit,
                        mean_fit,
                        step_logging.logger_name,
                    )

                if step_logging.log_interval is not None and step_logging.log_interval > 0:
                    jax.lax.cond(
                        (gen % step_logging.log_interval) == 0,
                        _log_step_cb,
                        lambda: None,
                    )

                if step_logging.log_nan_watchdog:

                    def _nan_watchdog_cb():
                        jax.debug.callback(
                            _host_log_nan_anomaly,
                            gen,
                            best_fit,
                            "best_fitness",
                            step_logging.logger_name,
                        )

                    jax.lax.cond(
                        jnp.isnan(best_fit) | jnp.isinf(best_fit),
                        _nan_watchdog_cb,
                        lambda: None,
                    )

            return (rng, state), normalized_metrics

        def run_loop(rng: Any, state_init: Any) -> Tuple[Any, Any]:
            carry = (rng, state_init)
            if not collect_history:
                carry, terminal = scan_step(carry, 0)

                def advance(index, previous):
                    return scan_step(previous[0], index)

                carry, terminal = jax.lax.fori_loop(
                    1, self.num_generations, advance, (carry, terminal)
                )
                return carry[1], terminal

            scan_xs = jnp.arange(self.num_generations) if active_step_logging else None
            carry, metrics = jax.lax.scan(
                scan_step, carry, scan_xs, length=self.num_generations, unroll=1
            )
            return carry[1], metrics

        compiled_loop = jax.jit(run_loop)
        self._jit_run_loops[collect_history] = compiled_loop
        return compiled_loop

    def _build_python_loop(self, collect_history: bool = True) -> Any:
        """Build a python loop for non-jittable frameworks."""

        def wrapped_eval_translator(*args: Any, **kwargs: Any) -> Any:
            return self.eval_translator(*args, **kwargs)

        step_logging = self.step_logging
        active_step_logging = step_logging is not None and step_logging.is_active()

        def scan_step(carry: Tuple[Any, Any], step_idx: Any) -> Tuple[Tuple[Any, Any], Any]:
            rng, state = carry
            rng, key_step = jax.random.split(rng)

            # Step the framework
            state, metrics = self.step_fn(
                self.framework_obj,
                state,
                key_step,
                self.framework_params,
                self.evaluator,
                wrapped_eval_translator,
            )

            # Process metrics
            normalized_metrics = {}
            for metric in self.metrics_catalog:
                if callable(metric.source):
                    val = metric.source(metrics)
                else:
                    val = metrics.get(metric.source, jnp.nan)

                if self.backend_maximizes != self.maximize and metric.is_objective_value:
                    val = -val

                normalized_metrics[metric.name] = val

            return (rng, state), normalized_metrics

        def run_loop(rng: Any, state_init: Any) -> Tuple[Any, Any]:
            carry = (rng, state_init)
            metrics_history = []
            metrics: dict[str, Any] = {}

            for g in range(self.num_generations):
                carry, metrics = scan_step(carry, g)
                if collect_history:
                    metrics_history.append(metrics)
                if (
                    active_step_logging
                    and step_logging is not None
                    and step_logging.log_interval is not None
                    and ((g + 1) % step_logging.log_interval == 0)
                ):
                    best_fit = metrics.get("best_fitness", float("nan"))
                    mean_fit = metrics.get("mean_fitness", float("nan"))
                    _host_log_step(g + 1, best_fit, mean_fit, step_logging.logger_name)

            if not collect_history:
                return carry[1], metrics

            # Stack metrics to match lax.scan output format
            stacked_metrics = {}
            if len(metrics_history) > 0:
                for k in metrics_history[0].keys():
                    stacked_metrics[k] = jnp.stack([m[k] for m in metrics_history])

            return carry[1], stacked_metrics

        return run_loop

    def _init_inputs(
        self,
        key: chex.Array,
        initial_population: Any = None,
        centroids: Any = None,
    ) -> Tuple[chex.Array, Any]:
        """Build synchronized ``(loop_key, state_init)`` inputs for the scan loop."""
        k_loop, k_init, _ = jax.random.split(key, 3)
        pop = initial_population if initial_population is not None else self.initial_population
        params = self.framework_params
        if isinstance(params, dict) and (initial_population is not None or centroids is not None):
            params = dict(params)
            if initial_population is not None and "init_variables" in params:
                params["init_variables"] = initial_population
            if centroids is not None and "centroids" in params:
                params["centroids"] = centroids
        state_init = self.init_fn(self.framework_obj, k_init, params, pop)
        block_until_ready((k_loop, state_init), effects=True)
        return (k_loop, state_init)

    def _summarize_raw(self, output: Any, *, collect_history: bool = True) -> RunSummary:
        """Extract normalized terminal metrics from ``(final_state, scan_history)``."""
        final_state, scan_history = output
        terminal = (
            {name: scan_history[name][-1] for name in scan_history}
            if collect_history
            else scan_history
        )
        if "best_fitness" not in terminal:
            raise ValueError("Adapter did not report a terminal best_fitness")
        report_best = float(terminal["best_fitness"])
        if not math.isfinite(report_best):
            raise ValueError("Adapter reported a nonfinite terminal best_fitness")
        summary: RunSummary = {
            "best_fitness": report_best,
            "final_generation": self.num_generations,
            "total_evaluations": self.num_generations * self.pop_size,
        }
        if "qd_score" in terminal:
            summary["qd_score"] = float(terminal["qd_score"])
        if "coverage" in terminal:
            summary["coverage"] = float(terminal["coverage"])
        if (
            isinstance(final_state, tuple)
            and len(final_state) > 0
            and hasattr(final_state[0], "fitnesses")
        ):
            fits = np.asarray(jax.device_get(final_state[0].fitnesses))
            summary["occupied_cells"] = int(np.sum(np.isfinite(fits)))
        return summary

    def prepare(
        self,
        key: chex.Array,
        *,
        initial_population: Any = None,
        centroids: Any = None,
        options: EngineOutputOptions = EngineOutputOptions(),
    ) -> PreparedRun:
        """Initialize state and AOT-compile the scan loop for repeated execution."""
        if self.use_python_loop:
            raise ValueError("Python-loop adapters cannot be AOT-compiled via prepare()")
        args0 = self._init_inputs(key, initial_population, centroids)
        t0 = time.perf_counter()
        compiled = self._build_jit_loop(options.collect_history).lower(*args0).compile()
        compile_sec = time.perf_counter() - t0
        return PreparedRun(
            executable=compiled,
            args=args0,
            compile_seconds=compile_sec,
            _init_args_fn=lambda k, pop, cent: self._init_inputs(k, pop, cent),
            _summarize_fn=lambda out: self._summarize_raw(
                out, collect_history=options.collect_history
            ),
        )

    def run_once(
        self, key: chex.Array, unroll_factor: int = 1, compile: bool = True
    ) -> Dict[str, Any]:
        return self._run(key, self.default_output_options, compile)

    def run_with_options(self, key: chex.Array, options: EngineOutputOptions) -> Dict[str, Any]:
        return self._run(key, options, True)

    def _run(self, key: chex.Array, options: EngineOutputOptions, compile: bool) -> Dict[str, Any]:
        """Run one evolutionary experiment and return BenchmarkRunner-compatible results."""
        if self.num_generations < 1:
            raise ValueError("A terminal objective requires at least one generation")
        logger.debug(
            "UniversalAdapterEngine starting run for %d generations (pop_size=%d)...",
            self.num_generations,
            self.pop_size,
        )
        t_warmup_start = time.perf_counter()
        capture = TimingCapture()

        key, state_init = self._init_inputs(key)

        population_extractor = getattr(self, "population_extractor", None)
        initialization = {}
        fingerprint_seconds = None
        if options.capture_population_fingerprint and population_extractor is not None:
            started = time.perf_counter()
            genes = population_extractor(state_init)
            if genes is not None:
                initialization = population_fingerprint(genes)
            fingerprint_seconds = time.perf_counter() - started

        capture.initialized((key, state_init), self)
        # Build JIT loop or Python loop
        if self.use_python_loop:
            run_loop = (
                self._build_python_loop()
                if options.collect_history
                else self._build_python_loop(False)
            )
        else:
            run_loop = (
                self._build_jit_loop() if options.collect_history else self._build_jit_loop(False)
            )
            if compile:
                run_loop = run_loop.lower(key, state_init).compile()

        capture.prepared()
        t_warmup_end = time.perf_counter()

        # Execute
        t_exec_start = time.perf_counter()
        final_state, scan_history = run_loop(key, state_init)

        # Block until all GPU computations are finished
        _block_all_until_ready((final_state, scan_history))

        t_exec_end = time.perf_counter()
        capture.executed()

        # Format history output
        history = []

        # If history_metrics is explicitly provided, filter by it, else include all available metrics
        if self.history_metrics:
            track_keys = self.history_metrics
            if "best_fitness" not in track_keys and "best_fitness" in scan_history:
                track_keys = list(track_keys) + ["best_fitness"]
        else:
            track_keys = list(scan_history.keys())

        fitness_auc = 0.0
        for g in range(self.num_generations if options.collect_history else 0):
            gen_stats: Dict[str, Any] = {"generation": g + 1}
            for k in track_keys:
                if k in scan_history:
                    val = scan_history[k][g]
                    gen_stats[k] = float(val)
                    if k == "best_fitness":
                        fitness_auc += float(val)
            history.append(gen_stats)

        terminal = (
            {name: scan_history[name][-1] for name in track_keys if name in scan_history}
            if options.collect_history
            else scan_history
        )
        if "best_fitness" not in terminal:
            raise ValueError("Adapter did not report a terminal best_fitness")
        report_best = float(terminal["best_fitness"])
        if not math.isfinite(report_best):
            raise ValueError("Adapter reported a nonfinite terminal best_fitness")

        summary = {
            "best_fitness": report_best,
            "final_generation": self.num_generations,
            "total_evaluations": self.num_generations * self.pop_size,
        }
        unavailable_metrics = {}
        if options.collect_history:
            summary["fitness_auc"] = fitness_auc
        else:
            unavailable_metrics["fitness_auc"] = "Best-fitness history was not collected"

        for name in track_keys:
            if name != "best_fitness" and name in terminal:
                summary[name] = float(terminal[name])

        mjx_evaluator = getattr(self, "malthusjax_evaluator", None) or self.evaluator
        if mjx_evaluator is not None and hasattr(mjx_evaluator, "get_gap_to_optimum"):
            gap = mjx_evaluator.get_gap_to_optimum(report_best)
            if gap is not None:
                summary["gap_to_optimum"] = float(gap)

        timings = {
            "warmup": t_warmup_end - t_warmup_start,
            "total": t_exec_end - t_warmup_start,
        }
        unavailable = None
        if self.use_python_loop:
            unavailable = "Python-loop mode does not provide prepared compiled execution timing"
        elif not compile:
            unavailable = "Compilation was not prepared; execution may include tracing/compilation"
        else:
            timings["execution"] = t_exec_end - t_exec_start

        logger.debug(
            "UniversalAdapterEngine completed in %.4fs (warmup: %.4fs, exec: %s)",
            timings["total"],
            timings["warmup"],
            timings.get("execution", "unavailable"),
        )

        if fingerprint_seconds is not None:
            timings["population_fingerprint"] = fingerprint_seconds
        solution_extractor = getattr(self, "solution_extractor", None)
        solution = (
            solution_extractor(final_state)
            if options.capture_solution and solution_extractor
            else None
        )
        archive_extractor = (
            getattr(self, "archive_extractor", None) if options.export_archive else None
        )
        return {
            "history": history,
            "summary": summary,
            "unavailable_metrics": unavailable_metrics,
            "initialization": initialization,
            **({"solution": solution} if solution is not None else {}),
            **({"archive": archive_extractor(final_state)} if archive_extractor else {}),
            "timings": timings,
            "timing_metadata": capture.metadata(unavailable),
            **(
                {"metric_metadata": self.metric_metadata}
                if hasattr(self, "metric_metadata")
                else {}
            ),
        }

    def get_supported_metrics(self) -> list[Any]:
        """Returns the catalog of all metrics supported by this adapter."""
        return self.metrics_catalog
