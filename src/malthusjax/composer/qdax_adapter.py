"""QDax adapter for the BenchmarkRunner.Engine protocol.

Wraps qdax.MAPElites using the universal @adapter decorator.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
import numpy as np

from malthusjax.composer.adapters import EvalMode, adapter
from malthusjax.composer.engine_protocol import EngineOutputOptions


def list_strategies() -> list[str]:
    """Returns a list of available QDAX strategy names by inspecting qdax.core.

    Dynamically scans the QDAX library for any class that implements the basic
    MAP-Elites interface (init and update methods), making this future-proof
    against new QDAX releases.
    """
    try:
        import importlib
        import inspect
        import pkgutil

        import qdax.core

        strategies = []
        for _, name, is_pkg in pkgutil.iter_modules(qdax.core.__path__):
            if not is_pkg:
                try:
                    mod = importlib.import_module(f"qdax.core.{name}")
                    for cls_name, cls_obj in inspect.getmembers(mod, inspect.isclass):
                        if (
                            cls_obj.__module__ == mod.__name__
                            and hasattr(cls_obj, "init")
                            and hasattr(cls_obj, "update")
                        ):
                            strategies.append(cls_name)
                except Exception:
                    continue

        return sorted(list(set(strategies)))
    except ImportError:
        return []


def _qdax_native_eval(evaluator, pop, state, key):
    """Executes the QDAX native scoring function."""
    # QDAX scoring functions are passed at MAPElites instantiation.
    # The universal adapter framework provides this translator mostly for standard GAs.
    # For QDax, we provide a helper to build the scoring_function.
    pass


def _qdax_malthusjax_eval(
    evaluator: Any,
    genome_config: Any,
    maximize: bool = True,
    bounds: Tuple[float, float] = (-5.0, 5.0),
    num_descriptors: int = 2,
) -> Callable[..., Any]:
    """Creates a QDax-compatible scoring function from a MalthusJAX evaluator.

    QDAX MAPElites expects a scoring_function with signature:
    (genotypes, random_key) -> (fitnesses, descriptors, extra_scores)
    """
    from malthusjax.core.fitness.qd.evaluator import ensure_qd_evaluator, to_repertoire_fitness
    from malthusjax.core.genome.qd.population import has_descriptors

    qd_eval = ensure_qd_evaluator(evaluator, num_descriptors=num_descriptors, bounds=bounds)

    def scoring_fn(
        genotypes: chex.Array, random_key: chex.PRNGKey
    ) -> Tuple[chex.Array, chex.Array, Dict[str, Any]]:
        # QDax passes genotypes as a batch array. We wrap it in a MalthusJAX Population.
        from malthusjax.core.fitness.base import dispatch_evaluate_population
        from malthusjax.core.genome.real_genome import RealGenome, RealPopulation

        # Instantiate a population PyTree
        genes = RealGenome(values=genotypes)
        pop = RealPopulation(
            genes=genes, fitness=jnp.zeros(genotypes.shape[0]), config=genome_config
        )

        # Evaluate QD
        updated_pop = dispatch_evaluate_population(qd_eval, pop, random_key)
        if has_descriptors(updated_pop):
            descriptors = getattr(updated_pop, "descriptors")
        elif hasattr(updated_pop, "info") and "descriptors" in updated_pop.info:
            descriptors = updated_pop.info["descriptors"]
        else:
            lo, hi = float(bounds[0]), float(bounds[1])
            span = max(hi - lo, 1e-6)
            descriptors = jnp.clip((genotypes[:, :num_descriptors] - lo) / span, 0.0, 1.0)

        # extra_scores can be empty dict
        extra_scores: dict[str, Any] = {}

        # Convert to higher-is-better repertoire fitness
        fit = to_repertoire_fitness(evaluator, updated_pop.fitness, maximize)

        return fit, descriptors, extra_scores

    return scoring_fn


from malthusjax.composer.adapters.metrics import archive_metric_metadata, archive_metric_specs
from malthusjax.core.fitness.qd.metrics import archive_metrics

QDAX_METRICS = archive_metric_specs()


def _export_archive(state: Any) -> dict[str, Any]:
    repertoire = state[0]
    fitnesses, genotypes, descriptors, centroids = jax.device_get(
        (repertoire.fitnesses, repertoire.genotypes, repertoire.descriptors, repertoire.centroids)
    )
    fitnesses = fitnesses.reshape(centroids.shape[0])
    occupied = np.isfinite(fitnesses)
    return {
        "cell_index": np.flatnonzero(occupied),
        "genotypes": genotypes[occupied],
        "descriptors": descriptors[occupied],
        "archive_fitness": fitnesses[occupied],
        "centroids": centroids,
    }


@adapter(
    framework="qdax",
    state_mapping={"init": "_adapter_init", "step": "_adapter_step"},
    eval_translators={
        EvalMode.NATIVE: _qdax_native_eval,
        # We map MALTHUSJAX to the helper that returns the scoring function closure.
        EvalMode.MALTHUSJAX: _qdax_malthusjax_eval,
    },
    metrics_catalog=QDAX_METRICS,
    backend_maximizes=True,
)
class QDaxEngineAdapter:
    """Universal QDAX Adapter automatically generated by the @adapter decorator."""

    _extract_archive = staticmethod(_export_archive)

    def _adapter_init(
        self, strategy: Any, key: chex.Array, params: Any, pop_init: Any = None
    ) -> Any:
        # For QDAX, strategy is the MAPElites instance.
        # params would contain centroids, initial variables.
        init_variables = params.get("init_variables")

        # Override with pop_init if provided
        if pop_init is not None:
            if hasattr(pop_init, "genes") and hasattr(pop_init.genes, "values"):
                init_variables = pop_init.genes.values
            elif isinstance(pop_init, jnp.ndarray):
                init_variables = pop_init

        # Or dynamically generate if entirely missing using the true runtime `key`
        if init_variables is None:
            bounds = params.get("bounds", (-5.0, 5.0))
            pop_size = params.get("pop_size", 100)
            genome_length = params.get("genome_length", 1)
            init_variables = jax.random.uniform(
                key,
                (pop_size, genome_length),
                minval=float(bounds[0]),
                maxval=float(bounds[1]),
            )

        centroids = params.get("centroids")

        # In MalthusJAX EvalMode, we can lazily inject the scoring function if the strategy is actually a class
        # But generally, build_qdax_engine handles that.

        repertoire, emitter_state, metrics = strategy.init(init_variables, centroids, key)
        # QDAX MAPElites.init returns (repertoire, emitter_state, metrics).
        # But MAPElites.update requires (repertoire, emitter_state, key)
        return (repertoire, emitter_state, key)

    def _adapter_step(
        self,
        strategy: Any,
        state: Any,
        key: chex.Array,
        params: Any,
        evaluator: Any,
        eval_translator: Callable[..., Any],
    ) -> Tuple[Any, Dict[str, Any]]:
        repertoire, emitter_state, randkey = state

        randkey, subkey = jax.random.split(randkey)

        repertoire, emitter_state, metrics = strategy.update(repertoire, emitter_state, subkey)

        # We also manually pack the metrics required
        # Note: the decorator will extract `max_fitness` as `best_fitness`

        metrics = dict(metrics)
        metrics.update(archive_metrics(repertoire.fitnesses))
        return (repertoire, emitter_state, randkey), metrics


from malthusjax.core.fitness.qd.evaluator import BaseQDEvaluator


def build_qdax_engine(
    strategy_cls: Any,
    emitter: Any,
    metrics_function: Callable[..., Any],
    evaluator: BaseQDEvaluator[Any, Any, Any],
    init_variables: chex.Array,
    centroids: chex.Array,
    pop_size: int = 100,
    generations: int = 50,
    maximize: bool = True,
    eval_mode: str = EvalMode.MALTHUSJAX,
    seed: int = 42,
    history_metrics: Optional[Sequence[str]] = None,
    use_python_loop: bool = False,
    **kwargs: Any,
) -> Any:
    """Builds a QDaxEngineAdapter from QDAX components and a MalthusJAX evaluator."""

    from malthusjax.composer.adapters.utils import resolve_bounds

    # Bounds extraction
    resolved_bounds = resolve_bounds(
        kwargs.get("bounds"), evaluator, caller_name="build_qdax_engine"
    )
    num_desc = (
        centroids.shape[1]
        if centroids is not None and hasattr(centroids, "shape")
        else int(kwargs.get("num_descriptors", kwargs.get("qdax_num_descriptors", 2)))
    )

    scoring_fn: Any
    if eval_mode == EvalMode.MALTHUSJAX:
        # We need the genome config to know how to build Populations.
        # In QDax continuous domains, we infer from init_variables shape or interpreter.
        from malthusjax.core.genome.real_genome import RealGenomeConfig

        eval_cfg = getattr(evaluator, "config", None)
        genome_config = getattr(eval_cfg, "genome_config", None) if eval_cfg is not None else None
        if genome_config is None:
            if "genome_length" in kwargs or "num_dims" in kwargs:
                shape = (int(kwargs.get("genome_length", kwargs.get("num_dims")) or 1),)
            elif (
                hasattr(evaluator, "interpreter")
                and getattr(evaluator.interpreter, "num_params", None) is not None
                and getattr(evaluator.interpreter, "num_params") > 0
            ):
                shape = (evaluator.interpreter.num_params,)
            elif init_variables is not None:
                shape = init_variables.shape[1:]
            else:
                shape = (kwargs.get("genome_length", 1),)
            genome_config = RealGenomeConfig(shape=shape)

        # Build the scoring function wrapper
        scoring_fn = _qdax_malthusjax_eval(
            evaluator,
            genome_config,
            maximize,
            bounds=resolved_bounds,
            num_descriptors=num_desc,
        )
        problem_eval = evaluator
    else:
        # Native QDAX tasks like Brax/Jumanji come with their own scoring_function natively
        # we expect it passed in kwargs or we assume it's attached to the evaluator somehow.
        scoring_fn = getattr(evaluator, "scoring_function", None)
        if scoring_fn is None:
            raise ValueError("Native QDAX tasks require a scoring_function on the evaluator")
        problem_eval = None

    strategy = strategy_cls(
        scoring_function=scoring_fn, emitter=emitter, metrics_function=metrics_function
    )

    init_pop = kwargs.get("initial_population", init_variables)
    if init_pop is not None and init_variables is None:
        if hasattr(init_pop, "genes") and hasattr(init_pop.genes, "values"):
            init_variables = init_pop.genes.values
        elif hasattr(init_pop, "values"):
            init_variables = init_pop.values
        else:
            init_variables = jnp.asarray(init_pop)

    params = {
        "init_variables": init_variables,
        "centroids": centroids,
        "bounds": resolved_bounds,
        "pop_size": pop_size,
        "genome_length": init_variables.shape[1]
        if init_variables is not None
        else kwargs.get("genome_length", 1),
    }

    adapter_engine = QDaxEngineAdapter(
        strategy=strategy,
        params=params,
        pop_size=pop_size,
        num_generations=generations,
        maximize=maximize,
        eval_mode=eval_mode,
        evaluator=problem_eval,
        history_metrics=history_metrics,
        use_python_loop=use_python_loop,
        backend_maximizes=True,
        initial_population=init_pop,
    )  # type: ignore[call-arg]
    adapter_engine_any: Any = adapter_engine
    adapter_engine_any.metric_metadata = archive_metric_metadata(maximize)
    adapter_engine_any.engine.metric_metadata = adapter_engine_any.metric_metadata
    adapter_engine_any.engine.default_output_options = EngineOutputOptions(
        export_archive=kwargs.get("export_archive", False)
    )
    return adapter_engine
