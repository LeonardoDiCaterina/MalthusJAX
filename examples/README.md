# MalthusJAX Examples & Tutorials

Build and install the wheel using the [quickstart](../docs/source/quickstart.md).
Copy an example directory into a scratch directory before running it.

Maintained examples below are covered by automated CPU smoke tests ([`tests/test_maintained_examples.py`](../tests/test_maintained_examples.py)) and Ruff linting (`make lint`).

## 4-Level Learning Progression

### Level 1 — Beginner: Run an Experiment (`Composer` & TOML)
| Example | Dependencies | Command and result |
| --- | --- | --- |
| [First Sphere run](../docs/source/quickstart.md) | Base wheel | `mjax run sphere.toml` writes seed JSON under `results/sphere_test`. |
| [Binary genome quick_run](binary_genome_test_string.py) | Base wheel | `python examples/binary_genome_test_string.py` runs `Composer.quick_run` with string specs (`binary:length=50`, `binary_sum`). |
| [Typed ExperimentConfig & EngineFactory](showcase_composer_modern.py) | Base wheel | `python examples/showcase_composer_modern.py` demonstrates typed `ExperimentConfig`, validation, serialization, and custom backends via `from malthusjax.composer import EngineFactory`. |

### Level 2 — Define a Custom Problem (4-Axis Composable Pattern)
| Example | Dependencies | Command and result |
| --- | --- | --- |
| [Corridor sensor placement](corridor_sensors) | Base for native GA; `evosax` / `qdax` extras for external backends | `python run.py malthusjax` recovers verified sensor coordinates; `mjax parity sensors.toml` runs multi-pipeline parity. Uses the 4-axis pattern (`Environment × Transform × Interpreter × Output`) and `@register_fitness`. |

### Level 3 — Compose & Compare Algorithms (GA, ES, MAP-Elites, NSGA-II)
| Example | Dependencies | Command and result |
| --- | --- | --- |
| [Permutation inspection routes](permutation_routes/run.py) | `qdax` for native archive storage | `python run.py` composes `build_mo_engine` (NSGA-II) and `build_qd_engine` (MAP-Elites), verifying exported Pareto and archive routes via `run.load_pareto()` / `run.load_archive()`. |
| [Native NSGA-II on ZDT1](showcase/05_multiobjective_nsga2.py) | Base + `matplotlib` | `MPLBACKEND=Agg python examples/showcase/05_multiobjective_nsga2.py` evolves a rank-0 ZDT1 front and verifies IGD and hypervolume against $f_2 = 1 - \sqrt{f_1}$. |
| [Universal RL composition](showcase_universal_composition.py) | `rl`, `qdax`, `evosax` | `python examples/showcase_universal_composition.py` reuses `BraxEnv` + `MLPInterpreter` across QDax MAP-Elites (with 2D behavioral descriptors) and EvoSAX CMA-ES. |

### Level 4 — Advanced: Custom Operators, Emitters & Low-Level JAX Loops
| Example | Dependencies | Command and result |
| --- | --- | --- |
| [Level 2 operators & emitters](operators_basic_demo.py) | Base wheel | `python examples/operators_basic_demo.py` demonstrates `TournamentSelection`, `UniformCrossover`, JIT-compiled `GaussianMutation`, explicit PRNG key budgeting, and `GeneticMutationEmitter`. |
| [Framework dissection (TensorNEAT)](showcase_framework_dissection.py) | `tensorneat`, `qdax` | `python examples/showcase_framework_dissection.py` drives TensorNEAT XOR through `TensorNeatEmitter` and `TensorNeatEvaluator` in a pure-JAX loop. |

## Result & Artifact Access

| Tested path | Result access |
| --- | --- |
| Native GA | `run.solution` / `run.best_solution_array()` gives the winning genome and fitness. |
| Native MAP-Elites | `run.solution` gives the best occupied cell. Pass `export_archive=True` and call `run.load_archive()` (or `result.load_archive()` / `result.load_archives()`). |
| Native multi-objective | Pass `export_pareto=True` and call `run.load_pareto()` (or `result.load_pareto()` / `result.load_paretos()`). |
| Ring island GA | `run.solution` gives the terminal winner across islands through the output-aware runner. |
| QDax adapter | Pass `export_archive=True` and call `run.load_archive()` for occupied archive cells. |

Pass collection options through `EngineOutputOptions` and file retention
options through `RunArtifactOptions` when using `BenchmarkRunner` directly.
A QD evaluator's `evaluate_qd` returns fitness and descriptors; scalar engines
can use its `evaluate` interface. When you call prepared engines directly,
copy state or population buffers you intend to reuse after donation.

## Historical & Experimental Scripts

Other files in `examples/` and `examples/showcase/*.ipynb` are historical research scripts, diagnostic benchmarks, or exploratory notebooks kept for reference and are outside the maintained CI smoke suite. See [the framework guides](../docs/framework_guides/index.rst) for full extension APIs and the [benchmark results](../README.md#benchmark-results) for the published study scope.
