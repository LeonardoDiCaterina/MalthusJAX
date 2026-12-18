# %% [markdown]
# # Multi-Objective Evolution with NSGA-II
#
# Welcome to the 5th showcase of MalthusJAX! In this notebook, we explore the **Native Multi-Objective Engine** (`MOEngine`), which implements the NSGA-II paradigm (Non-dominated Sorting Genetic Algorithm II).
#
# MalthusJAX natively supports multi-objective evolution without relying on external adapters like EvoSAX or QDAX. By using the `MOPopulation` data structure, Pareto sorting and crowding distance computations are fused directly into the JAX `vmap` logic, allowing for blazingly fast $\mu+\lambda$ survival selection!
#
# ## 1. Setup & Multi-Objective Evaluator
#
# First, let's implement the classic **ZDT1** benchmark.
# ZDT1 is a bi-objective minimization problem. We will implement it by inheriting from `BaseMOEvaluator`.

# %%
import time

import chex
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from flax import struct

from malthusjax.core.fitness.base import BaseEvaluatorConfig
from malthusjax.core.fitness.mo.evaluator import BaseMOEvaluator
from malthusjax.core.genome.real_genome import RealGenomeConfig
from malthusjax.engine.mo.mo_engine import MOEngine, MOEngineParams
from malthusjax.operators.emitters.genetic import GeneticMutationEmitter
from malthusjax.operators.mutation.real import PolynomialMutation


@struct.dataclass
class ZDT1Config(BaseEvaluatorConfig):
    num_dims: int = 30
    maximize: bool = False


class ZDT1Evaluator(BaseMOEvaluator):
    @classmethod
    def create(cls, config: ZDT1Config) -> "ZDT1Evaluator":
        return cls(config=config, data=None)

    def evaluate(self, genome) -> chex.Array:
        # Extract values and clip to valid domain [0, 1]
        X = getattr(genome, "values", genome)
        X = jnp.clip(X, 0.0, 1.0)

        # ZDT1 equations (bi-objective minimization)
        f1 = X[0]
        g = 1.0 + 9.0 * jnp.sum(X[1:]) / (self.config.num_dims - 1)
        f2 = g * (1.0 - jnp.sqrt(jnp.maximum(f1 / g, 0.0)))

        # MalthusJAX minimizes natively when config.maximize=False (the default)
        return jnp.stack([f1, f2], axis=-1)


# %% [markdown]
# ## 2. Engine and Operator Configuration
#
# We'll use a `GeneticMutationEmitter` for pure variation, and plug it into the `MOEngine`. The `MOEngine` will automatically use non-dominated sorting and crowding distances to prune the population.

# %%
dim = 30
pop_size = 100
generations = 500

# 1. Genome & Engine Parameters
genome_config = RealGenomeConfig(shape=(dim,), bounds=(0.0, 1.0))
params = MOEngineParams(pop_size=pop_size)

# 2. Evaluator
evaluator = ZDT1Evaluator.create(ZDT1Config(num_dims=dim))

# 3. Operators & Emitters
mutation = PolynomialMutation(mutation_rate=1.0 / dim, eta=20.0, clip=True)

emitter = GeneticMutationEmitter(
    mutation=mutation, genome_config=genome_config, _batch_size=pop_size
)

# 4. Engine Assembly
engine = MOEngine(
    emitter=emitter,
    evaluator=evaluator,
    engine_params=params,
)

# %% [markdown]
# ## 3. JIT Compilation and Evolution Loop
#
# We'll manually step the engine using `jax.lax.fori_loop` to keep the evolution on-device and extremely fast!

# %%
key = jax.random.PRNGKey(42)
k_init, k_engine = jax.random.split(key)
initial_pop = genome_config.init_population(k_init, pop_size)

print("JIT Compiling MOEngine Initialization...")
start_t = time.time()
state = jax.jit(engine.init_state)(k_engine, initial_pop)
state.generation.block_until_ready()
print(f"Init took {time.time() - start_t:.2f}s")


@jax.jit
def run_generations(state):
    return jax.lax.fori_loop(0, generations, lambda _, s: engine.step(s)[0], state)


print(
    f"JIT Compiling & Running {generations} Generations ({pop_size * generations:,} evaluations)..."
)
start_t = time.time()
final_state = run_generations(state)
final_state.generation.block_until_ready()
print(f"Evolution took {time.time() - start_t:.2f}s")

# %% [markdown]
# ## 4. Quantifying Convergence & Visualizing the Pareto Front
#
# Because `ZDT1Config.maximize` is `False`, the evolved objective values are already in native minimization coordinates $(f_1, f_2)$. We verify convergence quantitatively against the analytical ZDT1 front $f_2^*(f_1) = 1 - \sqrt{f_1}$ using Inverted Generational Distance (IGD) and 2D hypervolume.

# %%
fitness = np.asarray(final_state.population.fitness)
f1 = fitness[:, 0]
f2 = fitness[:, 1]

# Filter out non-dominated individuals (rank 0)
is_pareto = np.asarray(final_state.population.pareto_rank == 0)
pareto_f1 = f1[is_pareto]
pareto_f2 = f2[is_pareto]
pareto_pts = np.column_stack([pareto_f1, pareto_f2])

# Analytical ZDT1 reference front: f2 = 1 - sqrt(f1), f1 in [0, 1]
ref_f1 = np.linspace(0.0, 1.0, 500)
ref_f2 = 1.0 - np.sqrt(ref_f1)
ref_pts = np.column_stack([ref_f1, ref_f2])

# Inverted Generational Distance (lower is better; 0.0 is exact front)
dists = np.linalg.norm(ref_pts[:, None, :] - pareto_pts[None, :, :], axis=-1)
igd = float(np.mean(np.min(dists, axis=1)))


def hypervolume_2d_min(points: np.ndarray, ref_point: tuple[float, float]) -> float:
    """Exact 2D hypervolume for minimization relative to ``ref_point``."""
    r1, r2 = ref_point
    valid = points[(points[:, 0] < r1) & (points[:, 1] < r2)]
    if len(valid) == 0:
        return 0.0
    order = np.argsort(valid[:, 0])
    sorted_pts = valid[order]
    hv = 0.0
    current_y = r2
    for x, y in sorted_pts:
        if y < current_y:
            hv += (r1 - x) * (current_y - y)
            current_y = y
    return float(hv)


ref_point = (1.1, 1.1)
hv = hypervolume_2d_min(pareto_pts, ref_point)
exact_hv = ref_point[0] * ref_point[1] - 1.0 / 3.0  # 1.21 - 1/3 ≈ 0.8767

print(f"Rank-0 Pareto solutions: {len(pareto_pts)}/{pop_size}")
print(f"IGD vs analytical ZDT1 front: {igd:.4f}")
print(f"Hypervolume @ {ref_point}: {hv:.4f} (analytical optimum: {exact_hv:.4f})")

assert len(pareto_pts) > 0, "Expected non-empty rank-0 Pareto front"
assert igd < 0.05, f"ZDT1 front failed to converge: IGD={igd:.4f}"
assert hv > 0.80, f"ZDT1 hypervolume too low: HV={hv:.4f} (exact={exact_hv:.4f})"

plt.figure(figsize=(10, 6))
plt.plot(ref_f1, ref_f2, "k--", linewidth=1.5, label=r"Analytical ZDT1 Front ($1 - \sqrt{f_1}$)")
plt.scatter(f1, f2, color="lightgray", edgecolors="k", alpha=0.5, label="Dominated")
plt.scatter(
    pareto_f1, pareto_f2, color="red", edgecolors="k", alpha=0.9, label="Pareto Front (Rank 0)"
)

plt.title(f"NSGA-II on ZDT1 (Native MalthusJAX) — IGD={igd:.4f}, HV={hv:.4f}")
plt.xlabel("Objective 1 (f1)")
plt.ylabel("Objective 2 (f2)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)
if matplotlib.get_backend().lower() != "agg":
    plt.show()
plt.close()

# %% [markdown]
# **Notice how beautifully the Red points map out the exact optimal Pareto front for ZDT1**, perfectly balancing both objectives natively on hardware!
