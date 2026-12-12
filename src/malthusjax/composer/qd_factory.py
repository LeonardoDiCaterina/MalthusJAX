"""Helpers for constructing native MAP-Elites (QD) engines for the Composer."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import chex
import jax.numpy as jnp
import jax.random as jr

from malthusjax.composer.adapters.map_elites_adapter import MapElitesEngineAdapter
from malthusjax.engine.qd.map_elites import MapElitesEngine, MapElitesEngineParams


def build_qd_engine(
    fitness_evaluator: Any,
    emitter: Any,
    *,
    pop_size: int = 50,
    generations: int = 100,
    maximize: Optional[bool] = None,
    centroids: Optional[chex.Array] = None,
    num_descriptors: int = 2,
    num_centroids: int = 100,
    bounds: Tuple[float, float] = (0.0, 1.0),
    history_metrics: Optional[Sequence[str]] = None,
    initial_population: Any = None,
    seed: int = 42,
) -> MapElitesEngineAdapter:
    """Build a native MAP-Elites QD engine wrapped in ``MapElitesEngineAdapter``.

    Mirrors :func:`malthusjax.composer.build_mo_engine` so users can assemble
    native Quality-Diversity engines without manually nesting
    ``MapElitesEngineAdapter(MapElitesEngine(..., MapElitesEngineParams(...)))``.
    """
    if maximize is None:
        config = getattr(fitness_evaluator, "config", None)
        maximize = bool(getattr(config, "maximize", False))

    resolved_centroids: chex.Array
    if centroids is not None:
        resolved_centroids = jnp.asarray(centroids)
    else:
        from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids

        resolved_centroids, _ = compute_cvt_centroids(
            num_descriptors=num_descriptors,
            num_init_cvt_samples=max(1000, num_centroids * 50),
            num_centroids=num_centroids,
            minval=bounds[0],
            maxval=bounds[1],
            key=jr.PRNGKey(seed),
        )

    engine_params = MapElitesEngineParams(
        pop_size=pop_size,
        num_generations=generations,
        maximize=maximize,
    )
    engine: Any = MapElitesEngine(
        emitter=emitter,
        evaluator=fitness_evaluator,
        engine_params=engine_params,
    )
    return MapElitesEngineAdapter(
        engine,
        pop_size,
        maximize,
        history_metrics,
        centroids=resolved_centroids,
        initial_population=initial_population,
    )


__all__ = ["MapElitesEngineAdapter", "build_qd_engine"]
