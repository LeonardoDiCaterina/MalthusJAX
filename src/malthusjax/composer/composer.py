"""High-level API for declarative and programmatic experiments.

The :class:`Composer` class wraps the benchmarking system with convenient
helper methods like :meth:`quick_run`, :meth:`compare`, and :meth:`from_toml`.
It orchestrates engine construction, seeding, result aggregation and provides
sensible defaults for rapid prototyping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax

from malthusjax.composer.config import infer_genome_length, normalize_seeds
from malthusjax.composer.engine_factory_v2 import EngineFactory
from malthusjax.composer.experiment_config import ExperimentConfig, normalize_output_aliases
from malthusjax.composer.strategies.base import BaseStrategy

from ..benchmarking.results import ComparisonResult, ExperimentResult
from ..benchmarking.runner import BenchmarkRunner
from ..core.logger import (
    StepLoggingConfig,
    configure_logging,
    get_logger,
    set_log_level,
)
from .config import load_experiment_config

logger = get_logger("composer")

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None


@dataclass
class Composer:
    """High-level interface for running evolutionary algorithms.

    The :class:`Composer` class provides three primary entry points for
    running genetic algorithms with different levels of configuration:

    1. **:meth:`quick_run` — Interactive exploration**
       Use when exploring hyperparameters, testing fitness functions, or
       learning MalthusJAX. Accepts programmatic operator specifications
       (e.g., ``fitness="sphere:dim=10"``) and runs a full experiment with
       multiple seeds, returning aggregated results immediately.

    2. **:meth:`from_toml` — Reproducible declarative experiments**
       Use when you want versioned, reproducible experiments for papers or
       production benchmarking. Define pipelines in a TOML file; the method
       loads, parses, and executes all pipelines automatically while
       preserving shared configuration like seeds and population bounds.

    3. **:meth:`compare` — Programmatic multi-pipeline benchmarking**
       Use when comparing algorithm variants. Accepts a dict of pipeline
       configurations (each a :meth:`quick_run` kwargs dict), shares initial
       populations and seeds across pipelines for fair comparison, and returns
       utilities for statistical summary and visualization.

    All methods return result objects (:class:`ExperimentResult` from
    :meth:`quick_run`, :class:`ComparisonResult` from :meth:`from_toml` and
    :meth:`compare`) with aggregated metrics and convergence histories.

    Examples
    --------
    Quick exploration::

        composer = Composer.create_default()
        result = composer.quick_run(
            fitness="sphere:dim=5",
            selection="tournament:num_selections=25,tournament_size=3",
            crossover="blend:alpha=0.5",
            mutation="gaussian:mutation_rate=0.1,mutation_strength=0.2",
            pop_size=50,
            generations=50,
            seeds=(42, 43, 44),
        )
        print(result.aggregated_summary())

    Reproducible TOML-based experiment::

        result = Composer.from_toml(
            "experiment.toml",
            trace_dir="results/traces"
        )
        result.plot_convergence(seed_index=0)

    Benchmarking multiple pipelines::

        comparison = composer.compare(
            pipelines={
                "Blend+Gaussian": dict(
                    crossover="blend:alpha=0.5",
                    mutation="gaussian:mutation_rate=0.1",
                ),
                "SBX+Polynomial": dict(
                    crossover="simulated_binary:eta=2",
                    mutation="polynomial:mutation_rate=0.1",
                ),
            },
            fitness="sphere:dim=10",
            pop_size=50,
            generations=100,
        )
        print(comparison.summary_table())
        comparison.plot_convergence()
    """

    registry: Optional[Any] = None
    config: Dict[str, Any] = field(default_factory=dict)

    def quick_run(
        self,
        seeds: Sequence[int] = (1, 2, 3),
        experiment_name: str = "quick_experiment",
        output_dir: Optional[Path | str] = None,
        engine: Optional[Any] = None,
        # Backend selection
        backend: Any = "malthusjax",
        engine_type: str = "ga",
        evosax_strategy: str = "SimpleGA",
        qdax_strategy: str = "MAPElites",
        tensorneat_algorithm: str = "NEAT",
        tensorneat_genome: str = "default",
        tensorneat_problem: Optional[str] = None,
        tensorneat_num_inputs: int = 2,
        tensorneat_num_outputs: int = 1,
        qdax_num_descriptors: int = 2,
        qdax_num_centroids: int = 100,
        qdax_mutation_sigma: float = 0.1,
        # Real operator specifications (malthusjax backend: string specs or typed instances)
        strategy: Optional[BaseStrategy] = None,
        genome: Optional[str] = None,
        fitness: Optional[Any] = None,
        selection: Optional[Any] = None,
        crossover: Optional[Any] = None,
        mutation: Optional[Any] = None,
        genome_type: Optional[str] = None,
        pop_size: int = 50,
        generations: int = 100,
        genome_length: Optional[int] = None,
        bounds: Optional[Tuple[float, float]] = None,
        elitism: int = 2,
        maximize: bool = False,
        prng_impl: Optional[str] = None,
        use_history_for_final: bool = False,
        trace_dir: Optional[Path | str] = None,
        data_config: Optional[Dict[str, Any]] = None,
        history_metrics: Optional[Sequence[str]] = None,
        # Logging configuration
        log_interval: Optional[int] = None,
        log_level: Optional[str] = None,
        log_nan_watchdog: bool = True,
        step_logging: Optional[StepLoggingConfig] = None,
        **kwargs: Any,
    ) -> ExperimentResult:
        """Run a full evolutionary experiment with programmatic operator specs.

        This is the main entry point for interactive exploration and benchmarking.
        It accepts operator specifications as string specs (for the ``"malthusjax"``
        backend) or strategy names (for the ``"evosax"`` backend), orchestrates
        multiple independent runs (one per seed), aggregates results, and returns
        an :class:`ExperimentResult`.

        Parameters
        ----------
        fitness : str, optional
            Fitness function specification (MalthusJAX backend only).
            Format: ``"name:key1=val,key2=val"``

            **Built-in fitness functions**:

            - ``"sphere:dim=INT"`` — Sphere function: $f(x) = \\sum_i x_i^2$
            - ``"rastrigin:dim=INT"`` — Rastrigin: highly multimodal
            - ``"griewank:dim=INT"`` — Griewank: multimodal with low local frequencies
            - ``"bbob:fn=INT,dims=INT"`` — Black-Box Optimization Benchmarking
              (BBOB) suite function (fn=1–24, dims=2–40)
            - ``"knapsack:capacity=INT,num_items=INT"`` — 0/1 knapsack
            - ``"binary_sum:length=INT"`` — Binary sum of bits (for binary genomes)

            Examples: ``"sphere:dim=10"``, ``"bbob:fn=3,dims=10"``,
            ``"knapsack:capacity=100,num_items=20"``.

        selection : str, optional
            Selection operator specification.
            Format: ``"name:key1=val,key2=val"``

            **Valid operators**:

            - ``"tournament:num_selections=INT,tournament_size=INT"``
              Select via tournament competition (default: size=3).
            - ``"roulette:num_selections=INT"``
              Fitness-proportional selection (SUS-like).
            - ``"elite_pool:num_selections=INT,elite_k=INT"``
              Keep top-k individuals, select from them.

            Examples: ``"tournament:num_selections=25,tournament_size=3"``,
            ``"roulette:num_selections=25"``.

        crossover : str, optional
            Crossover operator specification.
            Format: ``"name:key1=val,key2=val"``

            **For real genomes**:

            - ``"uniform_real"`` — Uniform crossover (each gene has 50% chance).
            - ``"blend:alpha=FLOAT"`` — Blend crossover with expansion factor.
            - ``"simulated_binary:eta=FLOAT"`` — SBX (eta controls spread).
            - ``"binomial:cr=FLOAT"`` — DE-style binomial crossover.

            **For binary genomes**:

            - ``"uniform_binary"`` — Uniform bit-wise crossover.
            - ``"single_point"`` — Single-point crossover.

            Examples: ``"blend:alpha=0.5"``, ``"simulated_binary:eta=20"``.

        mutation : str, optional
            Mutation operator specification.
            Format: ``"name:key1=val,key2=val"``

            **For real genomes**:

            - ``"gaussian:mutation_rate=FLOAT,mutation_strength=FLOAT"``
              Add Gaussian noise (mutation_strength = std dev).
            - ``"ball:mutation_rate=FLOAT"``
              Uniform ball (hypersphere) mutation.
            - ``"polynomial:mutation_rate=FLOAT,eta=FLOAT"``
              Polynomial mutation (eta controls distribution).

            **For binary genomes**:

            - ``"bitflip:mutation_rate=FLOAT"``
              Flip each bit independently.
            - ``"scramble"`` — Random reordering (order-based).
            - ``"swap"`` — Random bit swap (order-based).

            Examples:
            ``"gaussian:mutation_rate=0.5,mutation_strength=0.1"``,
            ``"polynomial:mutation_rate=0.1,eta=20"``,
            ``"bitflip:mutation_rate=0.05"``.

        seeds : Sequence[int], optional
            Random seeds for independent runs. Each seed generates a fully
            independent evolutionary run; results are then aggregated.
            Default: ``(1, 2, 3)``.

        generations : int, optional
            Number of full generational cycles to evolve. Default: 100.
            (Note: some backends may interpret this differently; see backend-specific
            documentation.)

        pop_size : int, optional
            Population size (number of individuals per generation).
            For GPU efficiency, powers of 2 (32, 64, 128, 256) are preferred.
            Default: 50.

        genome_length : int, optional
            For continuous genomes: number of decision variables (dimension).
            For discrete: number of bits or items. Default: 10.

        bounds : Tuple[float, float], optional
            Search space bounds ``(lower, upper)`` for real genomes.
            Default: ``(-5.0, 5.0)``.

        genome_type : str, optional
            Genome representation: ``"real"`` or ``"binary"``.
            Controls which operator specs are valid (real vs binary crossover/mutation).
            Default: ``"real"``.

        genome : str, optional
            Declarative specification of the genome type, shape, and bounds.
            Format: ``"type:key1=val,key2=val"``
            Examples: ``"real:dim=10,bounds=(-5.0, 5.0)"``, ``"binary:length=20"``.
            Explicit arguments (e.g., `genome_type`, `genome_length`) override the
            values provided in this specification.

        maximize : bool, optional
            Optimization direction: ``True`` for maximization, ``False`` for
            minimization. Default: ``False``.

        backend : str, optional
            Execution backend: ``"malthusjax"`` (default) or ``"evosax"``.

            - ``"malthusjax"``: Uses MalthusJAX operators (requires
              fitness/selection/crossover/mutation specs)
            - ``"evosax"``: Uses evosax strategy (requires evosax_strategy; ignores
              operator specs)

        evosax_strategy : str, optional
            Evosax strategy name (only if ``backend="evosax"``).
            Examples: ``"SimpleGA"``, ``"OpenES"``, ``"CMA_ES"``, ``"DE"``.
            Default: ``"SimpleGA"``.

        engine_type : str, optional
            MalthusJAX engine type (only if ``backend="malthusjax"``).
            Currently supported: ``"ga"`` (generational GA). Default: ``"ga"``.

        elitism : int, optional
            Number of best individuals to carry forward without modification
            (MalthusJAX backend only). Default: 2.

        experiment_name : str, optional
            Experiment identifier (used in output directory and logging).
            Default: ``"quick_experiment"``.

        output_dir : Path or str, optional
            Output directory for results, artifacts, and logs.
            If not provided, defaults to ``results/{experiment_name}/``.

        engine : optional
            A pre-configured engine object. If provided, all operator specs
            (fitness, selection, crossover, mutation) are ignored; use a custom
            engine to bypass automatic configuration.

        prng_impl : str, optional
            PRNG implementation for JAX key splitting (advanced).
            Default: ``None`` (auto-select).

        trace_dir : Path or str, optional
            Directory to write Perfetto-compatible JAX profiler traces.
            Default: ``None`` (disabled).

        Returns
        -------
        ExperimentResult
            Result object containing per-seed run records and aggregation methods:

            - ``.runs`` : List[:class:`RunResult`] — Individual runs, one per seed
            - ``.aggregated_summary()`` — Dict mapping metric names → (mean, median, stdev)
            - ``.combined_history(seed_field="seed")`` — All generation records with seed labels
            - ``.canonical_summary`` — Best-of metrics from first seed

        Raises
        ------
        ValueError
            If operator specs have invalid format or unknown operator names.
        RuntimeError
            If the underlying engine encounters a critical error during execution.

        Examples
        --------
        MalthusJAX backend (default)::

            composer = Composer.create_default()
            result = composer.quick_run(
                fitness="sphere:dim=25",
                selection="tournament:num_selections=25,tournament_size=3",
                crossover="blend:alpha=0.5",
                mutation="gaussian:mutation_rate=0.5,mutation_strength=0.1",
                pop_size=100,
                generations=200,
                seeds=(42, 43, 44),
            )
            print(result.aggregated_summary())

        Evosax backend::

            result = composer.quick_run(
                backend="evosax",
                evosax_strategy="OpenES",
                fitness="sphere:dim=10",
                pop_size=64,
                generations=500,
                seeds=(1, 2, 3),
            )

        No operator specs (uses StubEngine for testing the pipeline)::

            result = composer.quick_run(
                generations=50,
                seeds=(1, 2),
            )
        """
        if log_level is not None:
            set_log_level(log_level)
        kwargs_dict = {
            "fitness": fitness,
            "selection": selection,
            "crossover": crossover,
            "mutation": mutation,
            "seeds": seeds,
            "generations": generations,
            "pop_size": pop_size,
            "genome_length": genome_length,
            "bounds": bounds,
            "genome_type": genome_type,
            "genome": genome,
            "maximize": maximize,
            "backend": backend,
            "evosax_strategy": evosax_strategy,
            "qdax_strategy": qdax_strategy,
            "tensorneat_algorithm": tensorneat_algorithm,
            "tensorneat_genome": tensorneat_genome,
            "tensorneat_problem": tensorneat_problem,
            "tensorneat_num_inputs": tensorneat_num_inputs,
            "tensorneat_num_outputs": tensorneat_num_outputs,
            "qdax_num_descriptors": qdax_num_descriptors,
            "qdax_num_centroids": qdax_num_centroids,
            "qdax_mutation_sigma": qdax_mutation_sigma,
            "strategy": strategy,
            "engine_type": engine_type,
            "elitism": elitism,
            "experiment_name": experiment_name,
            "output_dir": output_dir,
            "prng_impl": prng_impl,
            "trace_dir": trace_dir,
            "history_metrics": history_metrics,
            "log_level": log_level,
            "log_interval": log_interval,
            "log_nan_watchdog": log_nan_watchdog,
            "use_history_for_final": use_history_for_final,
            "data_config": data_config,
            **kwargs,
        }

        return self._prepare_run(engine=engine, step_logging=step_logging, **kwargs_dict)()

    def _prepare_run(
        self,
        *,
        engine: Any = None,
        step_logging: Optional[StepLoggingConfig] = None,
        _initialization: Optional[Dict[str, Any]] = None,
        _artifact_dir: Optional[Path] = None,
        write_artifacts: bool = True,
        **configuration: Any,
    ) -> Callable[[], ExperimentResult]:
        """Validate and build the pipeline without running any optimization."""
        log_level = configuration.get("log_level")
        log_interval = configuration.get("log_interval")
        if step_logging is None and log_interval is not None:
            step_logging = StepLoggingConfig(
                log_interval=log_interval,
                log_nan_watchdog=configuration.get("log_nan_watchdog", True),
                logger_name="malthusjax.composer",
            )

        # Step 1: CONFIGURE — flat kwargs -> structured config
        config = ExperimentConfig.from_quick_run_kwargs(**configuration)

        # Step 2: RESOLVE ENGINE — config -> engine
        if engine is None:
            factory = EngineFactory()
            engine = factory.build(config)
        else:
            config.validate()
            if step_logging is not None and hasattr(engine, "step_logging"):
                engine.step_logging = step_logging

        # Step 3: EXECUTE — engine -> results
        out_dir = _artifact_dir or (
            Path(config.output.output_dir)
            if config.output.output_dir
            else Path("results") / config.output.experiment_name / __import__("uuid").uuid4().hex
        )
        tr_dir = (
            Path(config.output.trace_dir) if config.output.trace_dir else Path("results/traces")
        )

        runner = BenchmarkRunner(
            engine=engine,
            experiment_name=config.output.experiment_name,
            output_dir=out_dir,
            write_artifacts=False,
            prng_impl=config.execution.prng_impl,
            trace_dir=tr_dir,
            engine_outputs=config.engine_outputs,
            artifact_options=config.artifacts,
            configuration=config.to_dict(),
        )

        def execute() -> ExperimentResult:
            if log_level is not None:
                set_log_level(log_level)
            normalized_seeds = normalize_seeds(config.execution.seeds)
            logger.info(
                "Starting quick_run: experiment='%s', backend='%s', seeds=%s",
                config.output.experiment_name,
                config.backend.name,
                list(normalized_seeds),
            )
            experiment = runner.run(normalized_seeds)
            logger.info(
                "Completed quick_run: experiment='%s' across %d seeds",
                config.output.experiment_name,
                len(normalized_seeds),
            )

            # Composer-level postprocessing: when engines run with
            # TrackBest.NONE for speed they may omit or produce an
            # invalid `summary['best_fitness']`. Allow callers to request
            # that the final best is derived from the last history entry
            # (history[-1]) instead. We also auto-fix non-finite summaries.
            self._postprocess_experiment_final_from_history(
                experiment, config.execution.use_history_for_final
            )

            if _initialization is not None:
                for run in experiment.runs:
                    run.initialization = {
                        **_initialization,
                        "optimizer_seed": run.seed,
                        **run.initialization,
                    }
            if write_artifacts:
                from ..benchmarking.io import write_experiment_artifacts

                paths = write_experiment_artifacts(
                    experiment,
                    out_dir,
                    write_history_csv=experiment.metadata["output_options"]["write_history_csv"],
                )
                experiment.metadata["artifact_paths"] = {
                    key: str(path) for key, path in paths.items()
                }
            return experiment

        return execute

    def _postprocess_experiment_final_from_history(
        self, experiment: Any, force: bool = False
    ) -> None:
        """Ensure per-run summary best_fitness is consistent with history.

        When engines disable internal best-tracking (for speed), the
        returned ``summary`` may be missing or invalid. This helper will
        copy the final generation's best metrics from ``run.history[-1]``
        into ``run.metrics['best_fitness']`` (and ``final_generation``)
        when either *force* is True or when the existing metric is
        absent/non-finite.
        """
        import math

        for run in experiment.runs:
            # skip errored runs
            if run.status != "success":
                continue

            # determine whether we should replace the summary
            best_val = run.metrics.get("best_fitness")
            need_replace = force or (
                best_val is None
                or (
                    isinstance(best_val, (int, float))
                    and (math.isnan(best_val) or math.isinf(best_val))
                )
            )

            if not need_replace:
                continue

            if not run.history:
                # nothing to do
                continue

            last = run.history[-1]
            if "best_fitness" in last:
                try:
                    run.metrics["best_fitness"] = float(last["best_fitness"])
                except Exception:
                    pass

            if "generation" in last:
                try:
                    run.metrics.setdefault("final_generation", int(last["generation"]))
                except Exception:
                    pass

    def _generate_initial_population(self, config: Any, pop_seed: int) -> Any:
        """Deterministically generate a shared initial population for a given pipeline config.

        Dispatches to the registered BackendProvider.generate_initial_population()
        to support backend- and genome-specific initialization polymorphically.
        """
        from .backend_registry import get_backend

        backend_name = "malthusjax"
        if hasattr(config, "backend") and hasattr(config.backend, "name"):
            backend_name = config.backend.name
        elif isinstance(config, dict):
            backend_name = config.get("backend", "malthusjax")

        provider = get_backend(backend_name)
        if provider is not None and hasattr(provider, "generate_initial_population"):
            return provider.generate_initial_population(config, pop_seed)

        from .backends._population_init import generate_initial_population

        return generate_initial_population(config, pop_seed)

    def compare(
        self,
        pipelines: Dict[str, Dict[str, Any]],
        seeds: Sequence[int] = (42, 43, 44),
        shared_initial_population: bool = True,
        pop_seed: int = 123,
        **shared_kwargs: Any,
    ) -> ComparisonResult:
        """Run multiple algorithm variants and return comparison results.

        This method executes several experiment pipelines with identical seeding
        and optional population initialization, enabling fair statistical
        comparison of different evolutionary strategies.

        Parameters
        ----------
        pipelines : Dict[str, Dict[str, Any]]
            Mapping of display names (pipeline identifiers) to kwarg dicts.
            Each dict contains :meth:`quick_run` parameters (fitness, selection,
            crossover, mutation, backend, evosax_strategy, etc.) that override
            the shared configuration. Keys determine plot legend labels and table
            headers in results.

            Example::

                pipelines={
                    "Blend+Gaussian": dict(
                        crossover="blend:alpha=0.5",
                        mutation="gaussian:mutation_rate=0.1",
                    ),
                    "SBX+Polynomial": dict(
                        crossover="simulated_binary:eta=2.0",
                        mutation="polynomial:mutation_rate=0.1,eta=20",
                    ),
                    "Evosax CMA-ES": dict(
                        backend="evosax",
                        evosax_strategy="CMA_ES",
                    ),
                }

            Backend selection: Include ``backend`` and ``evosax_strategy`` in
            each pipeline dict to mix MalthusJAX and Evosax strategies in one
            comparison.

        seeds : Sequence[int], optional
            Random seeds shared across all pipelines. Using the same seeds
            ensures statistically comparable runs. Default: ``(42, 43, 44)``.

        shared_initial_population : bool, optional
            If ``True``, generate a single random population and inject it into
            every pipeline's first run. This isolates algorithmic differences
            from initialization variance, enhancing fair comparison.
            Default: ``True``.

        pop_seed : int, optional
            Random seed for generating the shared initial population.
            Default: 123.
            (Only used if ``shared_initial_population=True``.)

        shared_kwargs : dict, optional
            Default configuration applied to all pipelines (merged before
            pipeline-specific overrides). Use for common settings like
            ``fitness``, ``pop_size``, ``generations``, ``bounds``.

            Example::

                compare(
                    pipelines={...},
                    fitness="sphere:dim=10",  # shared
                    pop_size=50,               # shared
                    generations=100,           # shared
                )

        Returns
        -------
        ComparisonResult
            Contains:

            - ``.pipelines`` : Dict[str, :class:`ExperimentResult`]
              Per-pipeline results with aggregation methods.
            - ``.summary_table()`` : Dict[str, Dict[str, float]]
              Per-pipeline aggregated metrics (mean across seeds).
              Fitness is always normalized to "lower is better".
            - ``.plot_convergence(seed_index=0, ax=None)`` -> matplotlib axis
              Overlay convergence curves for all pipelines.
            - ``.convergence_data(seed_index=0)`` : Dict[str, List[Dict]]
              Raw per-pipeline generation histories for custom plotting.

        Raises
        ------
        ValueError
            If pipelines dict is empty or contains invalid operator specs.
        KeyError
            If required shared config keys (e.g., fitness, pop_size) are missing
            from both shared and pipeline-specific settings.

        Notes
        -----
        The method automatically handles backend normalization: Evosax pipelines
        have their fitness values negated before display so that all pipelines
        use a consistent "lower is better" convention. This behavior is
        transparent to the user (controlled by ComparisonResult.negate_map).

        Examples
        --------
        Three-way comparison with shared fitness::

            composer = Composer.create_default()
            comparison = composer.compare(
                pipelines={
                    "Blend+Gaussian": dict(
                        crossover="blend:alpha=0.5",
                        mutation="gaussian:mutation_rate=0.5,mutation_strength=0.1",
                    ),
                    "SBX+Polynomial": dict(
                        crossover="simulated_binary:eta=20",
                        mutation="polynomial:mutation_rate=0.1,eta=20",
                    ),
                    "Evosax OpenES": dict(
                        backend="evosax",
                        evosax_strategy="OpenES",
                    ),
                },
                fitness="sphere:dim=10",           # shared across all
                pop_size=100,                     # shared
                generations=200,                  # shared
                seeds=(42, 43, 44, 45),          # shared
            )
            print(comparison.summary_table())
            comparison.plot_convergence(seed_index=0)

        Fair initialization (shared first population)::

            comparison = composer.compare(
                pipelines={...},
                shared_initial_population=True,   # use same init pop
                pop_seed=999,                     # populate seed
                fitness="rastrigin:dim=10",
                pop_size=50,
            )
            # All pipelines start from identical population
        """

        trace_base = shared_kwargs.pop("trace_dir", None)

        log_level = shared_kwargs.get("log_level")
        if log_level is not None:
            set_log_level(log_level)

        normalized_seeds = normalize_seeds(seeds)

        logger.info(
            "Comparing %d pipelines across %d seeds: %s",
            len(pipelines),
            len(normalized_seeds),
            list(pipelines.keys()),
        )

        results: Dict[str, ExperimentResult] = {}
        negate_map: Dict[str, bool] = {}
        last_init_pop = None

        artifact_root = shared_kwargs.pop("_artifact_root", None)
        shared_kwargs = normalize_output_aliases(shared_kwargs)
        prepared_runs: Dict[str, Callable[[], ExperimentResult]] = {}
        iterable = pipelines.items()
        if tqdm is not None:
            iterable = tqdm(iterable, total=len(pipelines), desc="pipelines")

        for name, pipeline_kwargs in iterable:
            merged = {**shared_kwargs, **normalize_output_aliases(pipeline_kwargs)}
            merged["seeds"] = seeds
            merged.setdefault("experiment_name", name)

            if trace_base is not None:
                merged["trace_dir"] = Path(trace_base) / name

            initialization: dict[str, Any] = {"policy": "backend_seeded"}
            if merged.get("initial_population") is not None:
                initialization = {"policy": "explicit_population"}
            if shared_initial_population and "initial_population" not in merged:
                pipeline_init_pop = self._generate_initial_population(merged, pop_seed)
                if pipeline_init_pop is not None:
                    p_genome_length = infer_genome_length(merged)

                    if hasattr(pipeline_init_pop, "shape"):
                        if int(pipeline_init_pop.shape[1]) != p_genome_length:
                            raise ValueError(
                                "Shared initial population dimension mismatch: "
                                f"expected {p_genome_length}, got {pipeline_init_pop.shape[1]}"
                            )
                    merged["initial_population"] = pipeline_init_pop
                    last_init_pop = pipeline_init_pop
                    initialization = {"policy": "fixed_population", "population_seed": pop_seed}
            if artifact_root is not None or merged.get("output_dir") is not None:
                if not name or "/" in name or "\\" in name:
                    raise ValueError(f"Invalid pipeline name for result export: {name!r}")
                if artifact_root is not None:
                    merged["_artifact_dir"] = artifact_root / f"pipeline_{name}"
                else:
                    merged["output_dir"] = Path(merged["output_dir"]) / f"pipeline_{name}"

            try:
                prepared_runs[name] = self._prepare_run(_initialization=initialization, **merged)
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Pipeline {name!r}: {exc}") from exc
            maximize_flag = bool(merged.get("maximize", False))

            # Normalize displayed metrics/history to the canonical
            # "lower-is-better" convention used by ComparisonResult.
            #
            # Current adapters for both MalthusJAX and Evosax return metrics
            # in the objective's natural direction:
            #   - maximize=False -> lower is better (no sign flip needed)
            #   - maximize=True  -> higher is better (flip sign for display)
            #
            # avoid regressions when backend internals change.
            negate_map[name] = maximize_flag

        for name in pipelines:
            prepared = prepared_runs.pop(name)
            results[name] = prepared()
            del prepared
            # Clear JAX compilation caches to prevent RESOURCE_EXHAUSTED OOMs
            # on large sweeps (e.g., 100+ pipelines)

            jax.clear_caches()

        return ComparisonResult(
            pipelines=results,
            shared_config=dict(shared_kwargs),
            initial_population=last_init_pop,
            negate_map=negate_map,
        )

    @classmethod
    def from_toml(
        cls,
        path: str | Path,
        pipelines: Optional[List[str]] = None,
        shared_initial_population: bool = True,
        pop_seed: int = 123,
        trace_dir: Optional[str | Path] = None,
        log_interval: Optional[int] = None,
        configure_log: bool = True,
        write_artifacts: bool = True,
        artifact_root: Path | None = None,
    ) -> ComparisonResult:
        """Load and execute a declarative TOML experiment specification.

        This classmethod provides a reproducible, version-controllable way to
        define and run experiments. TOML files specify shared configuration,
        pipeline-specific overrides, and seeds in a human-readable format.
        The method parses the file, runs all pipelines with fair comparison
        settings, and returns a :class:`ComparisonResult` with visualization
        and summary utilities.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a TOML experiment configuration file. The file must contain
            at least ``[experiment.shared]`` section with default settings and
            one or more ``[pipelines.NAME]`` sections defining algorithm variants.
            See Notes for full TOML schema.

        pipelines : List[str], optional
            If provided, only execute pipelines with these names. If ``None``,
            all pipelines defined in the TOML file are executed.
            Default: ``None``.

        shared_initial_population : bool, optional
            If ``True``, generate a single random population and inject it into
            each pipeline's first run for fair initialization. Default: ``True``.

        pop_seed : int, optional
            Random seed for generating the shared initial population.
            Default: 123.

        trace_dir : str or pathlib.Path, optional
            Directory for Perfetto JAX profiler traces. If provided, traces are
            written to ``trace_dir/<pipeline_name>/`` for the first seed of each
            run. Default: ``None`` (no traces).

        Returns
        -------
        ComparisonResult
            Multi-pipeline result object. Contains:
            - ``.summary_table()`` : aggregated metrics per pipeline
            - ``.plot_convergence()`` : matplotlib visualization
            - ``.convergence_data()`` : raw history data
            - ``.pipelines`` : dict of per-pipeline :class:`ExperimentResult`

        Raises
        ------
        FileNotFoundError
            If the specified TOML file does not exist.
        ValueError
            If TOML structure is invalid or required keys are missing.
        KeyError
            If a pipeline references undefined operators or configs.

        Notes
        -----
        **TOML File Structure**:

        The TOML file must follow this schema::

            [experiment]
            name = "my_experiment"           # optional

            [experiment.shared]
            fitness = "sphere:dim=10"
            selection = "tournament:num_selections=25,tournament_size=3"
            pop_size = 50
            generations = 100
            seeds = [42, 43, 44]             # list of seeds
            bounds = [-5.0, 5.0]             # optional
            maximize = false                 # optional

            [pipelines.blend_gaussian]
            crossover = "blend:alpha=0.5"
            mutation = "gaussian:mutation_rate=0.5,mutation_strength=0.1"

            [pipelines.sbx_polynomial]
            crossover = "simulated_binary:eta=20"
            mutation = "polynomial:mutation_rate=0.1,eta=20"

            [pipelines.evosax_cmaes]
            backend = "evosax"
            evosax_strategy = "CMA_ES"

        **Operator Spec Format**:

        All operator specs (fitness, selection, crossover, mutation) use the
        format: ``"operator_name:param1=val1,param2=val2"``.

        Common parameters:
        - Fitness dim/num_dims/fn: Problem dimension or function ID
        - Selection num_selections: Number of individuals to select
        - Mutation/crossover rates: Probability values (0.0-1.0)

        **Inheritance and Override**:

        Each pipeline inherits all keys from ``[experiment.shared]`` and can
        override them. Pipeline-specific values take precedence.

        Examples
        --------
        Simple TOML-based experiment::

            # experiment.toml content:
            # [experiment.shared]
            # fitness = "sphere:dim=10"
            # pop_size = 100
            # generations = 200
            # seeds = [42, 43, 44]
            # [pipelines.ga_blend]
            # crossover = "blend:alpha=0.5"
            # [pipelines.ga_sbx]
            # crossover = "simulated_binary:eta=20"

            result = Composer.from_toml("experiment.toml")
            print(result.summary_table())
            result.plot_convergence()

        Execute selected pipelines::

            result = Composer.from_toml(
                "experiment.toml",
                pipelines=["ga_blend", "ga_sbx"],  # skip others
                trace_dir="results/traces",
            )

        Reproducible benchmark (same TOML used in paper)::

            # experiment.toml is versioned in git
            result = Composer.from_toml("experiment.toml")
            result.summary_table()  # Reproducible: same config -> same results
        """
        config_res = load_experiment_config(str(path), pipelines=pipelines)
        experiment_meta = config_res.meta
        resolved = config_res.pipelines
        data_registry = config_res.data_registry
        shared = dict(experiment_meta.get("shared", {}))

        output_dir = experiment_meta.get("output_dir")
        if output_dir:
            shared.setdefault("output_dir", output_dir)

        logging_meta = experiment_meta.get("logging")
        if logging_meta:
            if configure_log:
                lvl = logging_meta.get("level", "INFO")
                log_file = logging_meta.get("file")
                configure_logging(level=lvl, log_file=log_file)
            if "interval" in logging_meta:
                shared.setdefault("log_interval", logging_meta["interval"])
            if "nan_watchdog" in logging_meta:
                shared.setdefault("log_nan_watchdog", logging_meta["nan_watchdog"])

        if log_interval is not None:
            shared["log_interval"] = log_interval

        seeds = normalize_seeds(shared.pop("seeds", (42, 43, 44)))
        shared_policy = shared.pop("shared_initial_population", None)
        top_policy = experiment_meta.get("shared_initial_population")
        for policy in (shared_policy, top_policy):
            if policy is not None and not isinstance(policy, bool):
                raise ValueError("shared_initial_population must be a boolean")
        if top_policy is not None and shared_policy is not None and top_policy != shared_policy:
            raise ValueError(
                "Conflicting shared_initial_population values in experiment and experiment.shared"
            )
        shared_init_pop = experiment_meta.get(
            "shared_initial_population",
            shared_initial_population if shared_policy is None else shared_policy,
        )

        pipeline_overrides: Dict[str, Dict[str, Any]] = {}
        for name, merged_cfg in resolved.items():
            overrides = {
                k: v
                for k, v in merged_cfg.items()
                if k != "shared_initial_population" and ((k not in shared) or (v != shared[k]))
            }
            if not write_artifacts:
                overrides.pop("output_dir", None)
                overrides.pop("write_artifacts", None)
            pipeline_overrides[name] = overrides
        if not write_artifacts:
            shared.pop("output_dir", None)
        if artifact_root is not None:
            shared["_artifact_root"] = artifact_root
        shared["write_artifacts"] = write_artifacts

        composer = cls.create_default()
        return composer.compare(
            pipelines=pipeline_overrides,
            seeds=seeds,
            shared_initial_population=bool(shared_init_pop),
            pop_seed=pop_seed,
            trace_dir=trace_dir,
            data_config=data_registry,
            **shared,
        )

    @classmethod
    def create_default(cls) -> "Composer":
        """Create a :class:`Composer` instance with default configuration.

        This is a convenience factory method that initializes a :class:`Composer`
        with empty registry and minimal default config. Equivalent to calling
        ``Composer(config={"version": "0.1"})``. Most users should call this
        before invoking :meth:`quick_run`, :meth:`compare`, or :meth:`from_toml`.

        Returns
        -------
        Composer
            A ready-to-use :class:`Composer` instance with defaults applied.

        Examples
        --------
        Standard initialization::

            composer = Composer.create_default()
            result = composer.quick_run(
                fitness="sphere:dim=10",
                pop_size=50,
                generations=100,
            )
        """
        return cls(config={"version": "0.1"})
