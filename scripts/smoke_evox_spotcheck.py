#!/usr/bin/env python3
"""Cross-framework SimpleGA spot-check: MalthusJAX Native vs. EvoSAX Adapter vs. EvoX.

Benchmarks matched real-coded GA optimization on D=50 Sphere and Rastrigin
([-5, 5]^D) with isolated AOT/JIT compile time, discarded warmup, and
synchronized steady-state execution repeats. Dynamically probes for ``evox``
via ``importlib.util.find_spec("evox")`` so base JAX environments without
PyTorch/EvoX still execute and compare ``malthusjax_native`` against
``malthusjax_evosax_adapter`` while recording an explicit install hint.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from malthusjax.composer.evosax_adapter import build_evosax_engine
from malthusjax.composer.initial_population import prepare_initial_population
from malthusjax.core.fitness.base import dispatch_evaluate_population
from malthusjax.core.fitness.composable.base import (
    BaseOptimizationEnvironment,
    IdentityTransform,
    ScalarOutput,
)
from malthusjax.core.fitness.composable.environments import SphereEnv
from malthusjax.core.fitness.composable.evaluators import OptimizationEvaluator
from malthusjax.core.fitness.composable.interpreters import IdentityInterpreter
from malthusjax.core.genome.real_genome import RealGenomeConfig
from malthusjax.core.random import create_key
from malthusjax.core.timing import block_until_ready
from malthusjax.operators.crossover.real import UniformCrossover as RealUniformCrossover
from malthusjax.operators.mutation.real import GaussianMutation
from malthusjax.operators.selection.elite_pool import ElitePoolSelection

BOUNDS = (-5.0, 5.0)
ELITE_RATIO = 0.5
CROSSOVER_RATE = 0.3
MUTATION_STD = 0.5

PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "tasks": ["sphere", "rastrigin"],
        "dim": 50,
        "populations": [64, 128],
        "generations": 25,
        "seeds": [2000, 2001, 2002],
        "warmup_repeats": 1,
        "steady_repeats": 3,
    },
    "full": {
        "tasks": ["sphere", "rastrigin"],
        "dim": 50,
        "populations": [128, 512],
        "generations": 150,
        "seeds": list(range(2000, 2020)),
        "warmup_repeats": 1,
        "steady_repeats": 5,
    },
}


@struct.dataclass
class RastriginEnv(BaseOptimizationEnvironment):
    """Canonical unshifted D-dimensional Rastrigin function (minimization, f_opt=0)."""

    def evaluate(self, solution: jax.Array) -> jax.Array:
        """Compute 10*D + sum(x_i^2 - 10*cos(2*pi*x_i))."""
        dim = solution.shape[-1]
        return 10.0 * dim + jnp.sum(
            jnp.square(solution) - 10.0 * jnp.cos(2.0 * jnp.pi * solution)
        )


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _clone_tree(tree: Any) -> Any:
    """Deep-copy JAX arrays so buffer donation does not invalidate initial inputs."""
    return jax.tree_util.tree_map(
        lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x,
        tree,
    )


def _build_evaluator(task: str) -> OptimizationEvaluator:
    """Create canonical Sphere or Rastrigin evaluator (f_opt=0.0, minimization)."""
    env: BaseOptimizationEnvironment = SphereEnv() if task == "sphere" else RastriginEnv()
    return OptimizationEvaluator(
        env=env,
        transform=IdentityTransform(),
        interpreter=IdentityInterpreter(),
        output=ScalarOutput(maximize=False),
    )


def _summarize_paired(numerator_ms: list[float], denominator_ms: list[float]) -> dict[str, Any]:
    """Paired geometric-mean ratio (numerator / denominator) with 95% Student-t CI."""
    n = len(numerator_ms)
    ratios = np.log(np.asarray(numerator_ms, dtype=np.float64) / np.asarray(denominator_ms))
    mean_lr = float(np.mean(ratios))
    geom = float(math.exp(mean_lr))
    if n < 2:
        return {
            "n_seeds": n,
            "geom_mean_speedup": geom,
            "ci95_lower": None,
            "ci95_upper": None,
            "mean_log_ratio": mean_lr,
        }
    sd_lr = float(np.std(ratios, ddof=1))
    half = float(student_t.ppf(0.975, df=n - 1) * sd_lr / math.sqrt(n))
    return {
        "n_seeds": n,
        "geom_mean_speedup": geom,
        "ci95_lower": float(math.exp(mean_lr - half)),
        "ci95_upper": float(math.exp(mean_lr + half)),
        "mean_log_ratio": mean_lr,
    }


def _aggregate_framework(
    compile_seconds: float,
    per_seed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-seed steady timings and final best fitness for one framework."""
    med_ms = [s["steady_median_ms"] for s in per_seed]
    warm_ms = [s["warmup_ms"] for s in per_seed]
    best_vals = [s["best_fitness"] for s in per_seed]
    q75, q25 = np.percentile(med_ms, [75, 25])
    return {
        "status": "ok",
        "compile_seconds": float(compile_seconds),
        "warmup_median_ms": float(np.median(warm_ms)),
        "steady_median_ms": float(np.median(med_ms)),
        "steady_iqr_ms": float(q75 - q25),
        "best_fitness_mean": float(np.mean(best_vals)),
        "best_fitness_std": float(np.std(best_vals, ddof=1)) if len(best_vals) > 1 else 0.0,
        "best_fitness_median": float(np.median(best_vals)),
        "per_seed": per_seed,
    }


def _run_malthusjax_native(
    evaluator: OptimizationEvaluator,
    dim: int,
    pop: int,
    generations: int,
    seeds: list[int],
    initial_pops: dict[int, jax.Array],
    warmup_repeats: int,
    steady_repeats: int,
) -> dict[str, Any]:
    """Run native MalthusJAX SimpleGA-matched pipeline with AOT prepare_run()."""
    seed0 = seeds[0]
    init0 = initial_pops[seed0]
    elite_k = max(2, int(pop * ELITE_RATIO))

    adapter = build_engine(
        evaluator,
        ElitePoolSelection(num_selections=2 * pop, elite_k=elite_k),
        RealUniformCrossover(crossover_rate=CROSSOVER_RATE),
        GaussianMutation(mutation_rate=1.0, mutation_strength=MUTATION_STD),
        genome_config=RealGenomeConfig(shape=(dim,), bounds=BOUNDS),
        pop_size=pop,
        generations=generations,
        elitism=0,
        initial_population=init0,
    )
    engine = adapter.genetic_engine

    def _make_state(seed: int) -> Any:
        key = create_key(seed)
        state = engine.init_state(key)
        pop_obj = prepare_initial_population(initial_pops[seed], adapter.genome_config, pop)
        evaluated = dispatch_evaluate_population(engine.evaluator, pop_obj, key)
        best_idx = int(jnp.argmin(evaluated.fitness))
        state = replace(
            state,
            population=evaluated,
            best_genome=evaluated.genes[best_idx],
            best_fitness=evaluated.fitness[best_idx],
        )
        block_until_ready(state, effects=True)
        return state

    state0 = _make_state(seed0)
    t_c0 = time.perf_counter()
    prepared = engine.prepare_run(state0)
    block_until_ready(state0, effects=True)
    compile_seconds = time.perf_counter() - t_c0

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        state = _make_state(seed)
        warm_times: list[float] = []
        for _ in range(warmup_repeats):
            cs = _clone_tree(state)
            block_until_ready(cs, effects=True)
            t0 = time.perf_counter()
            res = prepared.executable(cs)
            block_until_ready(res, effects=True)
            warm_times.append((time.perf_counter() - t0) * 1000.0)

        steady_times: list[float] = []
        best_fit = float("nan")
        for rep in range(steady_repeats):
            cs = _clone_tree(state)
            block_until_ready(cs, effects=True)
            t0 = time.perf_counter()
            res = prepared.executable(cs)
            block_until_ready(res, effects=True)
            steady_times.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                best_fit = float(res[0].best_fitness)

        per_seed.append(
            {
                "seed": seed,
                "warmup_ms": float(warm_times[-1]),
                "steady_ms": steady_times,
                "steady_median_ms": float(np.median(steady_times)),
                "best_fitness": best_fit,
            }
        )

    return _aggregate_framework(compile_seconds, per_seed)


def _run_malthusjax_evosax_adapter(
    evaluator: OptimizationEvaluator,
    dim: int,
    pop: int,
    generations: int,
    seeds: list[int],
    initial_pops: dict[int, jax.Array],
    warmup_repeats: int,
    steady_repeats: int,
) -> dict[str, Any]:
    """Run EvosaxEngineAdapter(SimpleGA) with isolated JIT lower/compile timing."""
    seed0 = seeds[0]
    init0 = initial_pops[seed0]

    adapter = build_evosax_engine(
        "SimpleGA",
        evaluator=evaluator,
        pop_size=pop,
        generations=generations,
        num_dims=dim,
        bounds=BOUNDS,
        maximize=False,
        seed=seed0,
        strategy_params={
            "crossover_rate": CROSSOVER_RATE,
            "elite_ratio": ELITE_RATIO,
            "mutation_std": MUTATION_STD,
        },
        initial_population=init0,
    )

    engine = adapter.engine

    def _make_inputs(seed: int) -> tuple[Any, Any]:
        key = create_key(seed)
        key_loop, key_init, _ = jax.random.split(key, 3)
        state_init = engine.init_fn(
            engine.framework_obj, key_init, engine.framework_params, initial_pops[seed]
        )
        block_until_ready((key_loop, state_init), effects=True)
        return key_loop, state_init

    k0, st0 = _make_inputs(seed0)
    t_c0 = time.perf_counter()
    compiled_exe = engine._build_jit_loop(collect_history=True).lower(k0, st0).compile()
    block_until_ready((k0, st0), effects=True)
    compile_seconds = time.perf_counter() - t_c0

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        k_loop, st_init = _make_inputs(seed)
        warm_times: list[float] = []
        for _ in range(warmup_repeats):
            ck, cs = _clone_tree((k_loop, st_init))
            block_until_ready((ck, cs), effects=True)
            t0 = time.perf_counter()
            res = compiled_exe(ck, cs)
            block_until_ready(res, effects=True)
            warm_times.append((time.perf_counter() - t0) * 1000.0)

        steady_times: list[float] = []
        best_fit = float("nan")
        for rep in range(steady_repeats):
            ck, cs = _clone_tree((k_loop, st_init))
            block_until_ready((ck, cs), effects=True)
            t0 = time.perf_counter()
            res = compiled_exe(ck, cs)
            block_until_ready(res, effects=True)
            steady_times.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                best_fit = float(res[0].best_fitness)

        per_seed.append(
            {
                "seed": seed,
                "warmup_ms": float(warm_times[-1]),
                "steady_ms": steady_times,
                "steady_median_ms": float(np.median(steady_times)),
                "best_fitness": best_fit,
            }
        )

    return _aggregate_framework(compile_seconds, per_seed)


def _probe_evox() -> dict[str, Any]:
    """Dynamically probe for EvoX and its backing runtime (PyTorch 1.x vs JAX 0.x)."""
    spec = importlib.util.find_spec("evox")
    if spec is None:
        return {
            "installed": False,
            "status": "not_installed_in_env",
            "install_hint": (
                "Create an isolated virtualenv (e.g. `python3 -m venv venv-evox && "
                "source venv-evox/bin/activate && pip install torch evox`) without "
                "modifying the base MalthusJAX environment, then re-run this script."
            ),
        }

    evox_ver = _pkg_version("evox") or "unknown"
    try:
        major = int(evox_ver.split(".", 1)[0])
    except ValueError:
        major = 1
    return {
        "installed": True,
        "status": "available",
        "evox_version": evox_ver,
        "major_version": major,
        "torch_version": _pkg_version("torch"),
    }


def _run_evox_pytorch(
    task: str,
    dim: int,
    pop: int,
    generations: int,
    seeds: list[int],
    initial_pops_np: dict[int, np.ndarray],
    warmup_repeats: int,
    steady_repeats: int,
) -> dict[str, Any]:
    """Run EvoX 1.x PyTorch Workflow + torch.compile with synchronized timing."""
    import torch
    from evox.core import Algorithm, Problem
    from evox.workflows import EvalMonitor, StdWorkflow

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    class _BenchmarkProblem(Problem):
        def __init__(self, task_name: str) -> None:
            super().__init__()
            self.task_name = task_name

        def evaluate(self, pop_tensor: torch.Tensor) -> torch.Tensor:
            if self.task_name == "sphere":
                return torch.sum(pop_tensor * pop_tensor, dim=-1)
            d = pop_tensor.shape[-1]
            return 10.0 * d + torch.sum(
                pop_tensor * pop_tensor - 10.0 * torch.cos(2.0 * math.pi * pop_tensor),
                dim=-1,
            )

    class _MatchedSimpleGA(Algorithm):
        def __init__(self, init_pop_tensor: torch.Tensor) -> None:
            super().__init__()
            self.pop_size = int(init_pop_tensor.shape[0])
            self.dim = int(init_pop_tensor.shape[1])
            self.elite_k = max(2, int(self.pop_size * ELITE_RATIO))
            self.pop = init_pop_tensor.clone()
            self.fit = torch.full((self.pop_size,), float("inf"), device=device)

        def reset(self, init_pop_tensor: torch.Tensor) -> None:
            self.pop.copy_(init_pop_tensor)
            self.fit.fill_(float("inf"))

        def init_step(self) -> None:
            fitness = self.evaluate(self.pop)
            self.fit = fitness

        def step(self) -> None:
            order = torch.argsort(self.fit)
            elites = self.pop[order[: self.elite_k]]
            idx1 = torch.randint(0, self.elite_k, (self.pop_size,), device=device)
            idx2 = torch.randint(0, self.elite_k, (self.pop_size,), device=device)
            p1 = elites[idx1]
            p2 = elites[idx2]
            mask = torch.rand((self.pop_size, self.dim), device=device) < CROSSOVER_RATE
            offspring = torch.where(mask, p2, p1)
            offspring = offspring + MUTATION_STD * torch.randn_like(offspring)
            self.pop = offspring
            self.fit = self.evaluate(offspring)

    init0_t = torch.tensor(initial_pops_np[seeds[0]], dtype=torch.float32, device=device)
    algo = _MatchedSimpleGA(init0_t).to(device)
    prob = _BenchmarkProblem(task).to(device)
    monitor = EvalMonitor().to(device)
    wf = StdWorkflow(algo, prob, monitor=monitor)
    wf.init_step()

    def _reset_workflow(seed: int) -> None:
        torch.manual_seed(seed)
        init_t = torch.tensor(initial_pops_np[seed], dtype=torch.float32, device=device)
        algo.reset(init_t)
        if hasattr(monitor, "reset"):
            monitor.reset()
        elif hasattr(monitor, "topk_fitness"):
            monitor.topk_fitness.fill_(float("inf"))
        wf.init_step()

    compile_mode = "eager"
    try:
        t_c0 = time.perf_counter()
        mode = "reduce-overhead" if device.type == "cuda" else "default"
        step_fn = torch.compile(wf.step, mode=mode)
        step_fn()
        _sync()
        compile_seconds = time.perf_counter() - t_c0
        compile_mode = f"torch.compile({mode})"
    except Exception:
        t_c0 = time.perf_counter()
        step_fn = wf.step
        step_fn()
        _sync()
        compile_seconds = time.perf_counter() - t_c0

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        warm_times: list[float] = []
        for _ in range(warmup_repeats):
            _reset_workflow(seed)
            _sync()
            t0 = time.perf_counter()
            for _ in range(generations):
                step_fn()
            _sync()
            warm_times.append((time.perf_counter() - t0) * 1000.0)

        steady_times: list[float] = []
        best_fit = float("nan")
        for rep in range(steady_repeats):
            _reset_workflow(seed)
            _sync()
            t0 = time.perf_counter()
            for _ in range(generations):
                step_fn()
            _sync()
            steady_times.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                best_fit = float(monitor.get_best_fitness().item())

        per_seed.append(
            {
                "seed": seed,
                "warmup_ms": float(warm_times[-1]),
                "steady_ms": steady_times,
                "steady_median_ms": float(np.median(steady_times)),
                "best_fitness": best_fit,
            }
        )

    out = _aggregate_framework(compile_seconds, per_seed)
    out["backend"] = f"pytorch:{device}"
    out["compile_mode"] = compile_mode
    return out


def _run_evox_jax(
    task: str,
    dim: int,
    pop: int,
    generations: int,
    seeds: list[int],
    initial_pops: dict[int, jax.Array],
    warmup_repeats: int,
    steady_repeats: int,
) -> dict[str, Any]:
    """Run EvoX 0.x JAX StdWorkflow inside a jax.jit loop."""
    import evox

    try:
        from evox.algorithms import SimpleGA as EvoXSimpleGA
        from evox.monitors import EvalMonitor
        from evox.problems.numerical import Rastrigin, Sphere
        from evox.workflows import StdWorkflow
    except Exception as exc:
        return {"status": "error", "error": f"EvoX 0.x import failed: {exc}"}

    problem = Sphere() if task == "sphere" else Rastrigin()
    algo = EvoXSimpleGA(
        lb=jnp.full((dim,), BOUNDS[0]),
        ub=jnp.full((dim,), BOUNDS[1]),
        pop_size=pop,
    )
    monitor = EvalMonitor()
    workflow = StdWorkflow(algorithm=algo, problem=problem, monitor=monitor)

    def _run_scan(state0: Any) -> Any:
        def _body(st: Any, _: Any) -> tuple[Any, None]:
            st, _ = workflow.step(st)
            return st, None

        final_st, _ = jax.lax.scan(_body, state0, None, length=generations)
        return final_st

    state0 = workflow.init(create_key(seeds[0]))
    t_c0 = time.perf_counter()
    exe = jax.jit(_run_scan).lower(state0).compile()
    block_until_ready(state0, effects=True)
    compile_seconds = time.perf_counter() - t_c0

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        st_seed = workflow.init(create_key(seed))
        warm_times: list[float] = []
        for _ in range(warmup_repeats):
            cs = _clone_tree(st_seed)
            block_until_ready(cs, effects=True)
            t0 = time.perf_counter()
            out_st = exe(cs)
            block_until_ready(out_st, effects=True)
            warm_times.append((time.perf_counter() - t0) * 1000.0)

        steady_times: list[float] = []
        best_fit = float("nan")
        for rep in range(steady_repeats):
            cs = _clone_tree(st_seed)
            block_until_ready(cs, effects=True)
            t0 = time.perf_counter()
            out_st = exe(cs)
            block_until_ready(out_st, effects=True)
            steady_times.append((time.perf_counter() - t0) * 1000.0)
            if rep == 0:
                best_fit = float(out_st.get_child_state("monitor").get_best_fitness())

        per_seed.append(
            {
                "seed": seed,
                "warmup_ms": float(warm_times[-1]),
                "steady_ms": steady_times,
                "steady_median_ms": float(np.median(steady_times)),
                "best_fitness": best_fit,
            }
        )

    out = _aggregate_framework(compile_seconds, per_seed)
    out["backend"] = f"jax:{evox.__version__}"
    return out


def _run_cell(
    task: str,
    dim: int,
    pop: int,
    generations: int,
    seeds: list[int],
    warmup_repeats: int,
    steady_repeats: int,
    evox_probe: dict[str, Any],
) -> dict[str, Any]:
    """Run one (task, pop) cell across MalthusJAX Native, EvoSAX Adapter, and EvoX."""
    jax.clear_caches()
    evaluator = _build_evaluator(task)
    initial_pops = {
        seed: jax.random.uniform(
            jax.random.fold_in(create_key(seed), 101),
            (pop, dim),
            minval=BOUNDS[0],
            maxval=BOUNDS[1],
        )
        for seed in seeds
    }

    native_res = _run_malthusjax_native(
        evaluator, dim, pop, generations, seeds, initial_pops, warmup_repeats, steady_repeats
    )
    evosax_res = _run_malthusjax_evosax_adapter(
        evaluator, dim, pop, generations, seeds, initial_pops, warmup_repeats, steady_repeats
    )

    if not evox_probe["installed"]:
        evox_res: dict[str, Any] = {
            "status": evox_probe["status"],
            "install_hint": evox_probe["install_hint"],
        }
    elif evox_probe["major_version"] >= 1:
        initial_pops_np = {s: np.asarray(v) for s, v in initial_pops.items()}
        evox_res = _run_evox_pytorch(
            task, dim, pop, generations, seeds, initial_pops_np, warmup_repeats, steady_repeats
        )
    else:
        evox_res = _run_evox_jax(
            task, dim, pop, generations, seeds, initial_pops, warmup_repeats, steady_repeats
        )

    native_meds = [s["steady_median_ms"] for s in native_res["per_seed"]]
    evosax_meds = [s["steady_median_ms"] for s in evosax_res["per_seed"]]
    native_vs_evosax = _summarize_paired(evosax_meds, native_meds)
    native_vs_evosax["compile_speedup"] = (
        evosax_res["compile_seconds"] / native_res["compile_seconds"]
    )
    native_vs_evosax["best_fitness_diff_native_minus_evosax"] = (
        native_res["best_fitness_mean"] - evosax_res["best_fitness_mean"]
    )

    comparisons: dict[str, Any] = {"native_vs_evosax_adapter": native_vs_evosax}
    if evox_res.get("status") == "ok":
        evox_meds = [s["steady_median_ms"] for s in evox_res["per_seed"]]
        native_vs_evox = _summarize_paired(evox_meds, native_meds)
        native_vs_evox["compile_speedup"] = (
            evox_res["compile_seconds"] / native_res["compile_seconds"]
        )
        comparisons["native_vs_evox"] = native_vs_evox

    return {
        "task": task,
        "dimension": dim,
        "pop_size": pop,
        "generations": generations,
        "frameworks": {
            "malthusjax_native": native_res,
            "malthusjax_evosax_adapter": evosax_res,
            "evox": evox_res,
        },
        "comparisons": comparisons,
    }


def main() -> None:
    """CLI entrypoint for the MalthusJAX vs. EvoSAX Adapter vs. EvoX spot-check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="smoke",
        help="Benchmark grid preset (default: smoke).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/gpu-smoke-preview/evox_spotcheck_smoke_cpu.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    evox_probe = _probe_evox()

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "preset": args.preset,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "jax_backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "jaxlib_version": _pkg_version("jaxlib"),
        "evosax_version": _pkg_version("evosax"),
        "malthusjax_version": _pkg_version("malthusjax"),
        "devices": [
            {"id": int(d.id), "platform": str(d.platform), "device_kind": str(d.device_kind)}
            for d in jax.devices()
        ],
        "evox_probe": evox_probe,
        "matched_hyperparameters": {
            "dimension": cfg["dim"],
            "bounds": list(BOUNDS),
            "elite_ratio": ELITE_RATIO,
            "crossover_rate": CROSSOVER_RATE,
            "mutation_std": MUTATION_STD,
            "elitism": 0,
            "warmup_repeats": cfg["warmup_repeats"],
            "steady_repeats": cfg["steady_repeats"],
            "seeds": cfg["seeds"],
        },
    }

    cells: list[dict[str, Any]] = []
    for task in cfg["tasks"]:
        for pop in cfg["populations"]:
            print(
                f"[spotcheck] Running {task} D={cfg['dim']} P={pop} G={cfg['generations']} "
                f"seeds={len(cfg['seeds'])}...",
                flush=True,
            )
            cell = _run_cell(
                task=task,
                dim=cfg["dim"],
                pop=pop,
                generations=cfg["generations"],
                seeds=cfg["seeds"],
                warmup_repeats=cfg["warmup_repeats"],
                steady_repeats=cfg["steady_repeats"],
                evox_probe=evox_probe,
            )
            cells.append(cell)
            nat = cell["frameworks"]["malthusjax_native"]
            adp = cell["frameworks"]["malthusjax_evosax_adapter"]
            cmp = cell["comparisons"]["native_vs_evosax_adapter"]
            print(
                f"  native={nat['steady_median_ms']:.2f}ms (compile {nat['compile_seconds']:.2f}s, "
                f"fit {nat['best_fitness_mean']:.2f}) | "
                f"evosax_adapter={adp['steady_median_ms']:.2f}ms (compile {adp['compile_seconds']:.2f}s, "
                f"fit {adp['best_fitness_mean']:.2f}) | "
                f"speedup={cmp['geom_mean_speedup']:.3f}x",
                flush=True,
            )

    speedups = [c["comparisons"]["native_vs_evosax_adapter"]["geom_mean_speedup"] for c in cells]
    compile_speedups = [
        c["comparisons"]["native_vs_evosax_adapter"]["compile_speedup"] for c in cells
    ]
    payload = {
        "metadata": metadata,
        "cells": cells,
        "summary": {
            "total_cells": len(cells),
            "evox_status": evox_probe["status"],
            "native_vs_evosax_steady_geom_mean_speedup": float(math.exp(np.mean(np.log(speedups)))),
            "native_vs_evosax_compile_geom_mean_speedup": float(
                math.exp(np.mean(np.log(compile_speedups)))
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"[spotcheck] Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
