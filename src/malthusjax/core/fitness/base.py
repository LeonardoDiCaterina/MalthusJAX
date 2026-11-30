"""Core fitness evaluation interfaces and configurations.

Defines the abstract base classes that concrete evaluators inherit from.
Includes helper types such as regression data tuples and the static
configuration dataclass used across the evaluator hierarchy.
"""

from __future__ import annotations

from typing import Any, Generic, Tuple, TypeVar, cast

import chex
import jax
from flax import struct

from malthusjax.core.base import BaseGenome, BasePopulation

G = TypeVar("G", bound="BaseGenome")
C = TypeVar("C", bound="BaseEvaluatorConfig")  # Config type
D = TypeVar("D")  # Data type (e.g., training data, environment params)


@struct.dataclass
class BaseEvaluatorConfig:
    """Base configuration for fitness evaluation.

    OPTIMIZATION DIRECTION CONTRACT (SINGLE SOURCE OF TRUTH):
        All evaluators MUST return fitness in LOWER-IS-BETTER form. An evaluator
        constructed with maximize=True must internally negate (or otherwise invert)
        its raw objective before returning it as fitness. No engine-level code may
        branch on `maximize`; the engine uniformly minimizes.

    Attributes:
        maximize: Optimization direction. If True, the evaluator internally negates
            the raw objective so that the engine's uniform minimization maximizes
            the user objective. If False (default), the raw objective is returned
            unchanged for minimization.
        batch_size: Optional mini-batch size for subsampling datasets.
        loss_function: Loss function identifier (e.g. "mse", "bce").
    """

    maximize: bool = struct.field(pytree_node=False, default=False)  # type: ignore[no-untyped-call]
    batch_size: int | None = struct.field(pytree_node=False, default=None)
    loss_function: str = struct.field(pytree_node=False, default="mse")


@struct.dataclass
class BaseEvaluator(Generic[G, C, D]):
    """JAX-native fitness evaluation interface with vmap composition.

    Defines single-genome evaluate(genome) -> scalar, which vmaps into
    evaluate_population(population) -> population for Struct-of-Arrays (SoA)
    batching. Config (C) and data (D) are static (pytree_node=False) to
    remain constant across vmap lifting; only genomes are batched.

    Type Parameters:
        G: Genome type (e.g., RealGenome, BinaryGenome).
        C: Config type; typically pytree_node=False (static across vmap).
        D: Data type (e.g., training data, problem parameters); static.
    """

    config: C
    data: D

    def evaluate(self, genome: G) -> chex.Numeric:
        """Compute fitness for a single genome.

        The provided genome (`G`) is an unbatched PyTree instance. Evaluators
        should extract necessary fields (e.g., `.values`) themselves according
        to the specific genome structure they expect.

        The return value is a scalar (or a small vector for multiobjective cases)
        suitable for JIT‑compiled pipelines. Implementations may use ``self.config``
        and ``self.data`` during evaluation.
        """
        raise NotImplementedError

    def evaluate_population(
        self, population: BasePopulation[G], rng: chex.PRNGKey | None = None, **kwargs: Any
    ) -> BasePopulation[G]:
        """Vectorized population evaluation via :func:`jax.vmap`.

        Each member of *population.genes* is passed through ``evaluate``; the
        resulting fitness array replaces the old values in a new population
        object. Optional ``rng`` and ``kwargs`` are accepted for uniform interface
        compatibility with stochastic evaluators, but ignored by deterministic evaluators.
        """
        fitness_scores = jax.vmap(self.evaluate)(population.genes)
        return cast(BasePopulation[G], cast(Any, population).replace(fitness=fitness_scores))

    @property
    def f_opt(self) -> chex.Numeric | None:
        """Reference optimal fitness value (e.g., global minimum).

        Returns None if the evaluator does not have a known reference optimum.
        Concrete evaluators (e.g., OptimizationEvaluator) override this property.
        """
        return None

    @property
    def x_opt(self) -> chex.Array | None:
        """Reference optimal solution location.

        Returns None if the evaluator does not have a known reference optimum.
        Concrete evaluators (e.g., OptimizationEvaluator) override this property.
        """
        return None

    def get_gap_to_optimum(self, fitness_value: chex.Numeric) -> chex.Numeric | None:
        """Compute gap between a fitness value and the known optimum.

        Args:
            fitness_value: The fitness value to compare.

        Returns:
            The absolute gap to the optimum, or None if no optimum reference exists.
            A gap of 0 means the value is optimal.
        """
        if self.f_opt is None:
            return None
        return jax.numpy.abs(fitness_value - self.f_opt)


RegressionData = Tuple[chex.Array, chex.Array]


@struct.dataclass
class StochasticEvaluator(BaseEvaluator[G, C, D]):
    """Base class for evaluators that require a PRNGKey (e.g., RL environments)."""

    def evaluate(self, genome: G, rng: chex.PRNGKey | None = None) -> chex.Numeric:
        """Compute fitness for a single genome, requiring an RNG key."""
        raise NotImplementedError

    def evaluate_population(
        self, population: BasePopulation[G], rng: chex.PRNGKey | None = None, **kwargs: Any
    ) -> BasePopulation[G]:
        """Vectorized stochastic population evaluation."""
        if rng is None:
            raise ValueError(
                f"{self.__class__.__name__} is a StochasticEvaluator and requires an "
                "`rng` key for evaluation, but None was provided."
            )
        rngs = jax.random.split(rng, population.fitness.shape[0])
        fitness_scores = jax.vmap(self.evaluate)(population.genes, rngs)
        return cast(BasePopulation[G], cast(Any, population).replace(fitness=fitness_scores))


def dispatch_evaluate_population(
    evaluator: BaseEvaluator[G, C, D] | Any,
    population: BasePopulation[G],
    key: chex.PRNGKey | None = None,
    **kwargs: Any,
) -> BasePopulation[G]:
    """Dynamically dispatch population evaluation based on evaluator type."""
    if isinstance(evaluator, StochasticEvaluator):
        if key is None:
            raise ValueError(
                f"Evaluator {evaluator.__class__.__name__} is stochastic, but no key was provided "
                "to dispatch_evaluate_population."
            )
        return evaluator.evaluate_population(population, key, **kwargs)
    elif hasattr(evaluator, "transform") or hasattr(evaluator, "requires_rng"):
        return evaluator.evaluate_population(population, rng=key, **kwargs)
    elif key is not None:
        try:
            return evaluator.evaluate_population(population, rng=key, **kwargs)
        except TypeError:
            try:
                return evaluator.evaluate_population(population, key=key, **kwargs)
            except TypeError:
                pass
    return evaluator.evaluate_population(population, **kwargs)
