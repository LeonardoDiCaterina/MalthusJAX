"""The Engine protocol — the one unified contract every backend satisfies.

This is the PyTorch nn.Module.forward() equivalent for MalthusJAX.
Every adapter, backend, and custom engine implements this protocol.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Protocol, Tuple, TypedDict, Union, runtime_checkable

import chex
import jax


@dataclass(frozen=True)
class EngineOutputOptions:
    """Per-execution controls shared by output-aware engine extensions."""

    capture_population_fingerprint: bool = False
    capture_solution: bool = True
    export_archive: bool = False
    collect_history: bool = True
    export_pareto: bool = False

    def __post_init__(self) -> None:
        for option in fields(self):
            if type(getattr(self, option.name)) is not bool:
                raise ValueError(f"{option.name} must be a boolean")


def population_fingerprint(genes: Any) -> Dict[str, str]:
    """Fingerprint ordered array leaves of the genomes actually used."""
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(jax.device_get(genes)):
        digest.update(f"{leaf.dtype}:{leaf.shape}:".encode())
        digest.update(leaf.tobytes())
    return {
        "population_sha256": digest.hexdigest(),
        "population_hash_scheme": "jax-leaves-dtype-shape-bytes-v1",
    }


@runtime_checkable
class OutputConfigurableEngine(Protocol):
    def run_with_options(self, key: chex.Array, options: EngineOutputOptions) -> RunOutput:
        """Execute with explicitly requested outputs."""
        ...


class StepMetrics(TypedDict, total=False):
    """Per-generation metrics recorded in run history."""

    best_fitness: float
    mean_fitness: float
    std_fitness: float
    generation: int


class RunOutput(TypedDict, total=False):
    """Standard return type for Engine.run_once()."""

    history: List[Dict[str, Any]]
    summary: Dict[str, Any]
    timings: Dict[str, float]
    metric_metadata: Dict[str, Any]
    timing_metadata: Dict[str, Any]
    timing_record: Dict[str, Any]
    solution: Dict[str, Any]
    initialization: Dict[str, Any]
    archive: Dict[str, Any]
    pareto: Dict[str, Any]
    unavailable_outputs: Dict[str, str]
    unavailable_metrics: Dict[str, str]


@runtime_checkable
class Engine(Protocol):
    """The single protocol for all evolutionary engines.

    Any object with a run_once(key, ...) method is an Engine.
    This replaces implicit and duplicate protocol definitions.

    The protocol is intentionally minimal:
    - run_once() is the single required execution entry point.
    - Additional properties/methods are optional for introspection.
    """

    def run_once(self, key: chex.Array, **kwargs: Any) -> Union[RunOutput, Dict[str, Any]]:
        """Execute one complete evolutionary run and return results.

        Parameters
        ----------
        key : chex.Array
            JAX PRNG key for this run.
        \\*\\*kwargs : Any
            Optional execution parameters (e.g., step_logging).

        Returns
        -------
        RunOutput or Dict[str, Any]
            Dict with 'history', 'summary', and 'timings'.
        """
        ...


class RunSummary(TypedDict, total=False):
    """Normalized terminal metrics in the user's objective sign convention."""

    best_fitness: float
    final_generation: int
    total_evaluations: int
    qd_score: float
    coverage: float
    occupied_cells: int
    num_pareto_optimal: int


@dataclass(frozen=True)
class PreparedRun:
    """AOT-compiled evolutionary loop bound to reusable input and summary hooks.

    Attributes
    ----------
    executable : Any
        Compiled XLA executable (``jax.stages.Compiled``); never retraces.
    args : Tuple[Any, ...]
        Synchronized device input tuple prepared for the initial PRNG key.
    compile_seconds : float
        Wall-clock XLA lowering and compilation duration in seconds.
    """

    executable: Any
    args: Tuple[Any, ...]
    compile_seconds: float
    _init_args_fn: Callable[[chex.Array, Any, Any], Tuple[Any, ...]]
    _summarize_fn: Callable[[Any], RunSummary]

    def init_args(
        self,
        key: chex.Array,
        *,
        initial_population: Any = None,
        centroids: Any = None,
    ) -> Tuple[Any, ...]:
        """Build synchronized execution inputs for a new seed without recompiling.

        Parameters
        ----------
        key : chex.Array
            JAX PRNG key for the new run.
        initial_population : Any, optional
            Optional per-seed starting population overriding the adapter default.
        centroids : Any, optional
            Optional per-seed archive centroids for QD backends.

        Returns
        -------
        Tuple[Any, ...]
            Positional arguments ready to pass to ``executable(*args)``.
        """
        return self._init_args_fn(key, initial_population, centroids)

    def summarize(self, output: Any) -> RunSummary:
        """Extract sign-normalized terminal metrics from ``executable(*args)`` output.

        Parameters
        ----------
        output : Any
            Raw tuple returned by invoking ``self.executable(*args)``.

        Returns
        -------
        RunSummary
            Normalized terminal summary dictionary.
        """
        return self._summarize_fn(output)


@runtime_checkable
class PreparableEngine(Engine, Protocol):
    """Opt-in protocol for engines supporting AOT compilation across seeds."""

    def prepare(
        self,
        key: chex.Array,
        *,
        initial_population: Any = None,
        centroids: Any = None,
        options: EngineOutputOptions = EngineOutputOptions(),
    ) -> PreparedRun:
        """Initialize state and AOT-compile the scan loop for repeated execution.

        Parameters
        ----------
        key : chex.Array
            JAX PRNG key used to trace and compile the initial state.
        initial_population : Any, optional
            Optional starting population overriding the adapter default.
        centroids : Any, optional
            Optional archive centroids for QD backends.
        options : EngineOutputOptions, optional
            Output collection options (such as ``collect_history``).

        Returns
        -------
        PreparedRun
            Compiled executable bundle with ``init_args`` and ``summarize`` hooks.
        """
        ...
