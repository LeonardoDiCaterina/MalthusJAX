"""
MalthusJAX: High-Performance Evolutionary Computation in JAX.
"""

__version__ = "0.2.0"

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .composer import Composer

# Runtime stabilization and crash handlers are opted into explicitly
# by entrypoints/CLIs via malthusjax.stabilize_runtime_environment().
from .core.diagnostics import (
    format_crash_banner,
    get_environment_diagnostics,
    install_crash_handler,
    print_environment_diagnostics,
    stabilize_runtime_environment,
    uninstall_crash_handler,
)

# Attach NullHandler to root library logger according to PEP 282
logging.getLogger("malthusjax").addHandler(logging.NullHandler())

from .core.base import BaseGenome, BasePopulation, DistanceMetric
from .core.fitness.base import BaseEvaluator
from .core.fitness.binary_evaluators import (
    BinarySumConfig,
    BinarySumEvaluator,
    KnapsackConfig,
    KnapsackEvaluator,
)
from .core.genome.binary_genome import BinaryGenome, BinaryGenomeConfig, BinaryPopulation
from .core.genome.categorical_genome import (
    CategoricalGenome,
    CategoricalGenomeConfig,
    CategoricalPopulation,
)
from .core.genome.real_genome import RealGenome, RealGenomeConfig, RealPopulation
from .core.logger import (
    StepLoggingConfig,
    configure_logging,
    get_logger,
    set_log_level,
)
from .operators import crossover, mutation, selection

# Explicitly define what `from malthusjax import *` exports

__all__ = [
    # Submodules
    "selection",
    "crossover",
    "mutation",
    # Diagnostics & stabilization
    "stabilize_runtime_environment",
    "install_crash_handler",
    "uninstall_crash_handler",
    "format_crash_banner",
    "get_environment_diagnostics",
    "print_environment_diagnostics",
    # Core top-level types
    "BaseGenome",
    "BasePopulation",
    "DistanceMetric",
    # Evaluator bases & configs
    "BaseEvaluator",
    "BinarySumConfig",
    "BinarySumEvaluator",
    "KnapsackConfig",
    "KnapsackEvaluator",
    # Genomes & populations
    "BinaryGenome",
    "BinaryGenomeConfig",
    "BinaryPopulation",
    "CategoricalGenome",
    "CategoricalGenomeConfig",
    "CategoricalPopulation",
    "RealGenome",
    "RealGenomeConfig",
    "RealPopulation",
    # Engine abstractions & helpers
    "AbstractEngine",
    "AbstractEngineParams",
    "AbstractEvolutionState",
    "PreparedEvolution",
    "validate_engine_params",
    "compute_unroll_num",
    "GeneticEngine",
    "GeneticEngineParams",
    "GeneticGenerationOutput",
    "MOEngine",
    "MapElitesEngine",
    "ResourceMap",
    "ResourceMapper",
    "compute_resource_map",
    "ScheduleType",
    "compute_scheduled_strength",
    # Logging subsystem
    "get_logger",
    "set_log_level",
    "configure_logging",
    "StepLoggingConfig",
    # High-level declarative Composer
    "Composer",
    "skill",
]

# --- 3. ENGINE (Top Level) ---
# --- 4. COMPOSER (Top Level) ---
from .engine.base import (
    AbstractEngine,
    AbstractEngineParams,
    AbstractEvolutionState,
    PreparedEvolution,
    compute_unroll_num,
    validate_engine_params,
)
from .engine.genetic_fastengine import GeneticEngine, GeneticEngineParams, GeneticGenerationOutput
from .engine.mo.mo_engine import MOEngine
from .engine.qd.map_elites import MapElitesEngine
from .engine.resource_mapper import ResourceMap, ResourceMapper, compute_resource_map
from .engine.schedules import ScheduleType, compute_scheduled_strength


def __getattr__(name: str) -> Any:
    if name == "skill":
        from importlib import import_module

        return import_module(".skill", __name__)
    if name == "Composer":
        from .composer import Composer

        globals()[name] = Composer
        return Composer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
