"""MalthusJAX compiled execution engines and static resource planning."""

from malthusjax.engine.island_model.adapter import IslandEngineAdapter, IslandEvolutionState
from malthusjax.engine.island_model.base import BaseIslandModel
from malthusjax.engine.island_model.topologies import FullyConnectedIsland, RingTopologyIsland
from malthusjax.engine.mo.mo_engine import MOEngine
from malthusjax.engine.qd.adapter import (
    IslandMapElitesAdapter,
    IslandMapElitesEvolutionState,
    MapElitesEngineAdapter,
    MapElitesEvolutionState,
)
from malthusjax.engine.qd.map_elites import MapElitesEngine

from ._catalog import _register_engines, register_engine_catalog
from .base import (
    AbstractEngine,
    AbstractEngineParams,
    AbstractEvolutionState,
    AbstractGenerationOutput,
    PreparedEvolution,
    compute_unroll_num,
    validate_engine_params,
)
from .genetic_fastengine import (
    GeneticEngine,
    GeneticEngineParams,
    GeneticFastEngine,
    GeneticGenerationOutput,
)
from .resource_mapper import ResourceMap, ResourceMapper, compute_resource_map
from .schedules import ScheduleType, TrackBest, compute_scheduled_strength

__all__ = [
    "AbstractEngine",
    "AbstractEvolutionState",
    "AbstractEngineParams",
    "AbstractGenerationOutput",
    "PreparedEvolution",
    "validate_engine_params",
    "BaseIslandModel",
    "FullyConnectedIsland",
    "RingTopologyIsland",
    "IslandEngineAdapter",
    "IslandEvolutionState",
    "MapElitesEngine",
    "MapElitesEngineAdapter",
    "IslandMapElitesAdapter",
    "MapElitesEvolutionState",
    "IslandMapElitesEvolutionState",
    "MOEngine",
    "GeneticEngine",
    "GeneticFastEngine",
    "GeneticEngineParams",
    "GeneticGenerationOutput",
    "ResourceMap",
    "ResourceMapper",
    "compute_resource_map",
    "ScheduleType",
    "TrackBest",
    "compute_scheduled_strength",
    "compute_unroll_num",
    "register_engine_catalog",
    "_register_engines",
]
