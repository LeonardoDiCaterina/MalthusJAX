#!/usr/bin/env python3
"""Controlled 1x2P vs 2xP parent-selection batching benchmark for second-GPU validation.

Reproduces the controlled ``BaseSelection._select`` intervention (batched_search
vs. split_search over shared 2P uniform variates) using public ``malthusjax`` APIs,
isolating AOT ``prepare_run()`` compilation from discarded warmup and synchronized
steady-state repeats, inspecting HLO ``while``-loop counts, and asserting bitwise
parent-index and final-genome parity.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from scipy.stats import t as student_t

from malthusjax.composer.engine_factory import build_engine
from malthusjax.composer.initial_population import prepare_initial_population
from malthusjax.core.fitness.base import dispatch_evaluate_population
from malthusjax.core.fitness.composable.base import IdentityTransform, ScalarOutput
from malthusjax.core.fitness.composable.environments import BBOBEnv, MuJoCoMJXEnv, SphereEnv
from malthusjax.core.fitness.composable.evaluators import OptimizationEvaluator, RLEvaluator
from malthusjax.core.fitness.composable.interpreters import IdentityInterpreter, MLPInterpreter
from malthusjax.core.genome.real_genome import RealGenomeConfig
from malthusjax.core.random import create_key
from malthusjax.core.timing import block_until_ready
from malthusjax.operators.base import BaseSelection
from malthusjax.operators.crossover.evosax_crossover import EvosaxUniformCrossoverWrapper
from malthusjax.operators.mutation.evosax_mutation import EvosaxGaussianWrapper

VARIANTS = ("split_search", "batched_search")

PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "tasks": ["sphere", "gallagher_101_me"],
        "dim": 10,
        "populations": [32, 128],
        "generations": 30,
        "seeds": [2000, 2001, 2002],
        "warmup_repeats": 1,
        "steady_repeats": 3,
        "include_hopper": False,
        "hopper_seeds": [],
    },
    "tier1-bbob": {
        "tasks": ["sphere", "gallagher_101_me"],
        "dim": 10,
        "populations": [32, 128, 512, 2048],
        "generations": 150,
        "seeds": list(range(2000, 2020)),
        "warmup_repeats": 1,
        "steady_repeats": 5,
        "include_hopper": False,
        "hopper_seeds": [],
    },
    "tier1-hopper5": {
        "tasks": ["sphere", "gallagher_101_me"],
        "dim": 10,
        "populations": [32, 128, 512, 2048],
        "generations": 150,
        "seeds": list(range(2000, 2020)),
        "warmup_repeats": 1,
        "steady_repeats": 5,
        "include_hopper": True,
        "hopper_seeds": list(range(2000, 2005)),
        "hopper_pop": 32,
        "hopper_generations": 20,
        "hopper_horizon": 200,
    },
    "tier2-full": {
        "tasks": ["sphere", "gallagher_101_me"],
        "dim": 10,
        "populations": [32, 128, 512, 2048],
        "generations": 150,
        "seeds": list(range(2000, 2020)),
        "warmup_repeats": 1,
        "steady_repeats": 5,
        "include_hopper": True,
        "hopper_seeds": list(range(2000, 2020)),
        "hopper_pop": 32,
        "hopper_generations": 20,
        "hopper_horizon": 200,
    },
}


@struct.dataclass
class ControlledParentSelection(BaseSelection):
    """Controlled selection operator toggling single-call vs. split CDF lookup."""

    variant: str = struct.field(pytree_node=False, default="batched_search")
    elite_k: int = struct.field(pytree_node=False, default=21)

    @property
    def num_keys_per_atomic_operation(self) -> int:
        """Consume one PRNG key per generation-wide selection step."""
        return 1

    def _select(
        self,
        keys: jax.Array,
        fitness: jax.Array,
        config: Any = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Sample ``num_selections`` parent indices from the top ``elite_k`` individuals."""
        del config, kwargs
        if keys.ndim == 0:
            key = keys
        elif keys.shape == (1,):
            key = keys[0]
        else:
            key = keys if keys.ndim <= 1 else keys[0]

        indices = jnp.argsort(fitness)
        weights = (jnp.arange(fitness.shape[0]) < self.elite_k).astype(jnp.float32)
        cdf = jnp.cumsum(weights / jnp.sum(weights))
        uniforms = cdf[-1] * (1.0 - jax.random.uniform(key, (self.num_selections,)))

        if self.variant == "split_search":
            half = self.num_selections // 2
            selected = jnp.concatenate(
                (
                    jnp.searchsorted(cdf, uniforms[:half], side="left"),
                    jnp.searchsorted(cdf, uniforms[half:], side="left"),
                )
            )
        else:
            selected = jnp.searchsorted(cdf, uniforms, side="left")

        return indices[selected]


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _clone_tree(tree: Any) -> Any:
    """Deep-copy JAX array leaves so donated buffers remain reusable across repeats."""
    return jax.tree_util.tree_map(
        lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x,
        tree,
    )


def _execute_prepared(executable: Any, state: Any) -> tuple[Any, float]:
    """Execute a compiled AOT executable on a cloned state with full barrier sync."""
    call_state = _clone_tree(state)
    block_until_ready(call_state, effects=True)
    started = time.perf_counter()
    result = executable(call_state)
    block_until_ready(result, effects=True)
    return result, time.perf_counter() - started


def _build_task_evaluator(
    task: str,
    dim: int,
    *,
    use_native_sphere: bool = False,
    hopper_horizon: int = 200,
) -> tuple[Any, int, tuple[float, float]]:
    """Construct evaluator, dimension, and bounds for BBOB or Hopper tasks."""
    if task == "hopper":
        env = MuJoCoMJXEnv.create(env_name="hopper", max_steps=hopper_horizon)
        if env.backend_pipeline is None:
            raise RuntimeError("Hopper creation fell back to Cartpole; refusing substituted task")
        interpreter = MLPInterpreter(
            input_dim=env.obs_dim,
            output_dim=env.action_dim,
            hidden=(64, 64),
            activation="tanh",
        )
        evaluator = RLEvaluator(
            env=env,
            interpreter=interpreter,
            output=ScalarOutput(maximize=True),
            max_steps=hopper_horizon,
            num_eval_envs=1,
        )
        return evaluator, int(interpreter.num_params), (-1.0, 1.0)

    if task == "native_sphere" or (task == "sphere" and use_native_sphere):
        evaluator = OptimizationEvaluator(
            env=SphereEnv(),
            transform=IdentityTransform(),
            interpreter=IdentityInterpreter(),
            output=ScalarOutput(maximize=False),
        )
        return evaluator, dim, (-5.0, 5.0)

    env = BBOBEnv.create(fn_name=task, num_dims=dim, seed=1)
    evaluator = OptimizationEvaluator(
        env=env,
        transform=IdentityTransform(),
        interpreter=IdentityInterpreter(),
        output=ScalarOutput(maximize=False),
    )
    return evaluator, dim, (-5.0, 5.0)


def _init_variant_state(adapter: Any, seed: int, initial: jax.Array) -> Any:
    """Initialize GeneticEvolutionState with an explicit shared initial population."""
    engine = adapter.genetic_engine
    key = create_key(seed)
    state = engine.init_state(key)
    pop = prepare_initial_population(initial, adapter.genome_config, engine.engine_params.pop_size)
    evaluated = dispatch_evaluate_population(engine.evaluator, pop, key)
    best_idx = int(jnp.argmin(evaluated.fitness))
    state = replace(
        state,
        population=evaluated,
        best_genome=evaluated.genes[best_idx],
        best_fitness=evaluated.fitness[best_idx],
    )
    block_until_ready(state, effects=True)
    return state


def _inspect_hlo_loops(hlo_text: str) -> dict[str, int]:
    """Count total XLA ``while`` loops and ``searchsorted``-labelled ``while`` loops."""
    lines = hlo_text.splitlines()
    return {
        "total_while_loops": sum(" while(" in line for line in lines),
        "searchsorted_while_loops": sum(
            " while(" in line and "searchsorted" in line for line in lines
        ),
    }


def _summarize_paired_log_ratios(log_ratios: list[float]) -> dict[str, float | int | None]:
    """Compute geometric-mean speedup and two-sided 95% Student-t CI over log(split/batched)."""
    n = len(log_ratios)
    arr = np.asarray(log_ratios, dtype=np.float64)
    mean_lr = float(np.mean(arr))
    geom_speedup = float(math.exp(mean_lr))
    if n < 2:
        return {
            "n_seeds": n,
            "mean_log_ratio": mean_lr,
            "sd_log_ratio": None,
            "geom_mean_speedup": geom_speedup,
            "ci95_lower": None,
            "ci95_upper": None,
        }
    sd_lr = float(np.std(arr, ddof=1))
    half = float(student_t.ppf(0.975, df=n - 1) * sd_lr / math.sqrt(n))
    return {
        "n_seeds": n,
        "mean_log_ratio": mean_lr,
        "sd_log_ratio": sd_lr,
        "geom_mean_speedup": geom_speedup,
        "ci95_lower": float(math.exp(mean_lr - half)),
        "ci95_upper": float(math.exp(mean_lr + half)),
    }


def _run_cell(
    task: str,
    pop: int,
    dim: int,
    generations: int,
    seeds: list[int],
    warmup_repeats: int,
    steady_repeats: int,
    *,
    use_native_sphere: bool = False,
    hopper_horizon: int = 200,
) -> dict[str, Any]:
    """Compile and benchmark one (task, pop, dim, generations) cell across variants & seeds."""
    jax.clear_caches()
    evaluator, resolved_dim, bounds = _build_task_evaluator(
        task, dim, use_native_sphere=use_native_sphere, hopper_horizon=hopper_horizon
    )

    init_seed = seeds[0]
    init0 = jax.random.uniform(
        jax.random.fold_in(create_key(init_seed), 101),
        (pop, resolved_dim),
        minval=bounds[0],
        maxval=bounds[1],
    )

    adapters: dict[str, Any] = {}
    prepared: dict[str, Any] = {}
    compile_seconds: dict[str, float] = {}
    hlo_loops: dict[str, dict[str, int]] = {}

    for variant in VARIANTS:
        adapter = build_engine(
            evaluator,
            ControlledParentSelection(
                num_selections=2 * pop,
                elite_k=max(2, pop // 6),
                variant=variant,
            ),
            EvosaxUniformCrossoverWrapper(crossover_rate=0.3),
            EvosaxGaussianWrapper(mutation_strength=1.0),
            genome_config=RealGenomeConfig(shape=(resolved_dim,), bounds=bounds),
            pop_size=pop,
            generations=generations,
            elitism=0,
            initial_population=init0,
        )
        state0 = _init_variant_state(adapter, init_seed, init0)
        t0 = time.perf_counter()
        prep = adapter.genetic_engine.prepare_run(state0)
        block_until_ready(state0, effects=True)
        compile_seconds[variant] = time.perf_counter() - t0
        hlo_loops[variant] = _inspect_hlo_loops(prep.executable.as_text())
        adapters[variant] = adapter
        prepared[variant] = prep.executable

    per_seed: list[dict[str, Any]] = []
    log_ratios: list[float] = []
    parent_passed = 0
    genes_bitwise_passed = 0
    genes_allclose_passed = 0
    steady_deterministic_passed = 0

    for seed in seeds:
        initial = jax.random.uniform(
            jax.random.fold_in(create_key(seed), 101),
            (pop, resolved_dim),
            minval=bounds[0],
            maxval=bounds[1],
        )
        order = list(VARIANTS)
        if seed % 2 == 1:
            order.reverse()

        variant_results: dict[str, Any] = {}
        variant_parents: dict[str, np.ndarray] = {}
        variant_records: dict[str, Any] = {}

        for variant in order:
            state = _init_variant_state(adapters[variant], seed, initial)
            sel_key = create_key(seed)
            selected = state.operators.selection._select(sel_key, state.population.fitness)
            block_until_ready(selected, effects=True)
            variant_parents[variant] = np.asarray(selected)

            for _ in range(warmup_repeats):
                _execute_prepared(prepared[variant], state)

            steady_times: list[float] = []
            ref_result: Any = None
            det_ok = True
            for rep in range(steady_repeats):
                res, elapsed = _execute_prepared(prepared[variant], state)
                steady_times.append(elapsed)
                if rep == 0:
                    ref_result = res
                else:
                    same = all(
                        np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
                        for a, b in zip(
                            jax.tree_util.tree_leaves(ref_result[0].population.genes),
                            jax.tree_util.tree_leaves(res[0].population.genes),
                        )
                    )
                    det_ok = det_ok and same

            assert det_ok, f"Non-deterministic steady repeat on {task} P={pop} seed={seed} ({variant})"
            variant_results[variant] = ref_result
            variant_records[variant] = {
                "steady_ms": [t_s * 1000.0 for t_s in steady_times],
                "steady_median_ms": float(np.median(steady_times) * 1000.0),
                "best_fitness": float(ref_result[0].best_fitness),
                "steady_deterministic": det_ok,
            }

        p_split = variant_parents["split_search"]
        p_batch = variant_parents["batched_search"]
        np.testing.assert_array_equal(p_split, p_batch)
        parents_eq = bool(np.array_equal(p_split, p_batch))

        g_split = np.asarray(variant_results["split_search"][0].population.genes.values)
        g_batch = np.asarray(variant_results["batched_search"][0].population.genes.values)
        f_split = np.asarray(variant_results["split_search"][0].population.fitness)
        f_batch = np.asarray(variant_results["batched_search"][0].population.fitness)

        genes_bitwise = bool(np.array_equal(g_split, g_batch))
        genes_close = bool(np.allclose(g_split, g_batch, rtol=1e-4, atol=1e-4))
        fitness_close = bool(np.allclose(f_split, f_batch, rtol=1e-4, atol=1e-4))

        if task == "hopper":
            np.testing.assert_allclose(g_split, g_batch, rtol=1e-4, atol=1e-4)
        else:
            np.testing.assert_array_equal(g_split, g_batch)
        np.testing.assert_allclose(f_split, f_batch, rtol=1e-4, atol=1e-4)

        parent_passed += int(parents_eq)
        genes_bitwise_passed += int(genes_bitwise)
        genes_allclose_passed += int(genes_close)
        steady_deterministic_passed += int(
            all(variant_records[v]["steady_deterministic"] for v in VARIANTS)
        )

        split_med_ms = variant_records["split_search"]["steady_median_ms"]
        batch_med_ms = variant_records["batched_search"]["steady_median_ms"]
        lr = float(math.log(split_med_ms / batch_med_ms))
        log_ratios.append(lr)

        per_seed.append(
            {
                "seed": seed,
                "execution_order": order,
                "split_steady_ms": variant_records["split_search"]["steady_ms"],
                "batched_steady_ms": variant_records["batched_search"]["steady_ms"],
                "split_median_ms": split_med_ms,
                "batched_median_ms": batch_med_ms,
                "log_ratio": lr,
                "speedup": float(math.exp(lr)),
                "parent_indices_bitwise_equal": parents_eq,
                "final_genes_bitwise_equal": genes_bitwise,
                "final_genes_allclose": genes_close,
                "final_fitness_allclose": fitness_close,
                "best_fitness_split": variant_records["split_search"]["best_fitness"],
                "best_fitness_batched": variant_records["batched_search"]["best_fitness"],
            }
        )

    split_cell_med_ms = float(np.median([s["split_median_ms"] for s in per_seed]))
    batched_cell_med_ms = float(np.median([s["batched_median_ms"] for s in per_seed]))
    paired = _summarize_paired_log_ratios(log_ratios)

    return {
        "task": task,
        "dimension": resolved_dim,
        "pop_size": pop,
        "generations": generations,
        "compile_seconds": compile_seconds,
        "hlo_while_loops": hlo_loops,
        "timing": {
            "split_median_ms": split_cell_med_ms,
            "batched_median_ms": batched_cell_med_ms,
            **paired,
        },
        "parity": {
            "seeds_total": len(seeds),
            "parent_indices_bitwise_passed": parent_passed,
            "final_genomes_bitwise_passed": genes_bitwise_passed,
            "final_genomes_allclose_passed": genes_allclose_passed,
            "steady_deterministic_passed": steady_deterministic_passed,
            "all_passed": (
                parent_passed == len(seeds)
                and (genes_allclose_passed if task == "hopper" else genes_bitwise_passed)
                == len(seeds)
            ),
        },
        "per_seed": per_seed,
    }


def _collect_device_metadata(preset: str) -> dict[str, Any]:
    """Capture JAX backend, device inventory, host platform, and package versions."""
    devices = [
        {
            "id": int(d.id),
            "platform": str(d.platform),
            "device_kind": str(d.device_kind),
        }
        for d in jax.devices()
    ]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "jax_backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "jaxlib_version": _pkg_version("jaxlib"),
        "evosax_version": _pkg_version("evosax"),
        "malthusjax_version": _pkg_version("malthusjax"),
        "devices": devices,
    }


def main() -> None:
    """CLI entrypoint for controlled 1x2P vs 2xP parent-selection batching study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="smoke",
        help="Execution grid preset (default: smoke).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/gpu-smoke-preview/batching_smoke_cpu.json"),
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--use-native-sphere",
        action="store_true",
        help="Use SphereEnv instead of BBOBEnv('sphere') for sphere cells.",
    )
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    metadata = _collect_device_metadata(args.preset)
    metadata["protocol"] = {
        "variants": list(VARIANTS),
        "crossover_rate": 0.3,
        "mutation_strength": 1.0,
        "elitism": 0,
        "warmup_repeats": cfg["warmup_repeats"],
        "steady_repeats": cfg["steady_repeats"],
    }

    cells: list[dict[str, Any]] = []
    for task in cfg["tasks"]:
        for pop in cfg["populations"]:
            print(
                f"[batching] Running {task} P={pop} D={cfg['dim']} G={cfg['generations']} "
                f"seeds={len(cfg['seeds'])}...",
                flush=True,
            )
            cell = _run_cell(
                task=task,
                pop=pop,
                dim=cfg["dim"],
                generations=cfg["generations"],
                seeds=cfg["seeds"],
                warmup_repeats=cfg["warmup_repeats"],
                steady_repeats=cfg["steady_repeats"],
                use_native_sphere=args.use_native_sphere,
            )
            cells.append(cell)
            print(
                f"  split={cell['timing']['split_median_ms']:.2f}ms "
                f"batched={cell['timing']['batched_median_ms']:.2f}ms "
                f"speedup={cell['timing']['geom_mean_speedup']:.3f}x "
                f"HLO_searchsorted={cell['hlo_while_loops']['split_search']['searchsorted_while_loops']}"
                f"->{cell['hlo_while_loops']['batched_search']['searchsorted_while_loops']}",
                flush=True,
            )

    if cfg["include_hopper"]:
        print(
            f"[batching] Running hopper P={cfg['hopper_pop']} G={cfg['hopper_generations']} "
            f"seeds={len(cfg['hopper_seeds'])}...",
            flush=True,
        )
        hopper_cell = _run_cell(
            task="hopper",
            pop=cfg["hopper_pop"],
            dim=0,
            generations=cfg["hopper_generations"],
            seeds=cfg["hopper_seeds"],
            warmup_repeats=cfg["warmup_repeats"],
            steady_repeats=cfg["steady_repeats"],
            hopper_horizon=cfg["hopper_horizon"],
        )
        cells.append(hopper_cell)

    bbob_speedups = [
        c["timing"]["geom_mean_speedup"] for c in cells if c["task"] != "hopper"
    ]
    total_seeds = sum(c["parity"]["seeds_total"] for c in cells)
    total_parent_ok = sum(c["parity"]["parent_indices_bitwise_passed"] for c in cells)
    total_gene_bitwise_ok = sum(c["parity"]["final_genomes_bitwise_passed"] for c in cells)

    payload = {
        "metadata": metadata,
        "cells": cells,
        "summary": {
            "total_cells": len(cells),
            "total_condition_runs": total_seeds * len(VARIANTS),
            "parent_indices_bitwise_passed": f"{total_parent_ok}/{total_seeds}",
            "final_genomes_bitwise_passed": f"{total_gene_bitwise_ok}/{total_seeds}",
            "all_cells_parity_passed": all(c["parity"]["all_passed"] for c in cells),
            "bbob_geom_mean_speedup": (
                float(math.exp(np.mean(np.log(bbob_speedups)))) if bbob_speedups else None
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"[batching] Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
