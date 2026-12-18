"""Showcase 1: Framework Dissection (Native Emitter -> Composable Evaluator -> TensorNEAT Problem).

This script demonstrates MalthusJAX's architectural flexibility.
We take a third-party framework's problem and genome representation (TensorNEAT's NEAT XOR),
drive reproduction through MalthusJAX's native `TensorNeatEmitter`, and evaluate it using our
composable `TensorNeatEvaluator` — which internally wraps the original TensorNEAT problem.

We have effectively "broken apart" the framework and rebuilt it, routing execution
through MalthusJAX's standard lower-is-better evaluation protocol.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from qdax.core.containers.mapelites_repertoire import MapElitesRepertoire
from tensorneat.algorithm import NEAT
from tensorneat.common import State
from tensorneat.genome import DefaultGenome
from tensorneat.problem import XOR

# Ensure repository root is importable when invoked as `python examples/showcase_framework_dissection.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from malthusjax.core.fitness.composable.base import ScalarOutput
from malthusjax.core.fitness.composable.environments import TensorNEATProblemWrapper
from malthusjax.core.fitness.composable.evaluators import TensorNeatEvaluator
from malthusjax.core.fitness.composable.interpreters import IdentityInterpreter
from malthusjax.core.genome.tensorneat_genome import TensorNeatGenome, TensorNeatPopulation
from malthusjax.operators.emitters.tensorneat_emitter import TensorNeatEmitter
from plugins.tensor_neat_transform import TensorNeatTransform


def main():
    print("=== MalthusJAX Framework Dissection Showcase ===")
    print("1. Constructing the Composable TensorNeatEvaluator...")

    pop_size = 100
    problem = XOR()
    genome = DefaultGenome(num_inputs=2, num_outputs=1, max_nodes=10, max_conns=20)
    algorithm = NEAT(pop_size=pop_size, species_size=2, genome=genome)

    # 1. Evaluator (MalthusJAX composable wrapper)
    evaluator = TensorNeatEvaluator(
        env=TensorNEATProblemWrapper(problem=problem),
        transform=TensorNeatTransform(algorithm=algorithm),
        interpreter=IdentityInterpreter(),
        output=ScalarOutput(),
        forward_fn=algorithm.forward,
        seed=42,
    )

    print("2. Constructing the Native TensorNeatEmitter...")
    # 2. Emitter (MalthusJAX native operator)
    emitter = TensorNeatEmitter(_batch_size=pop_size, genome=genome)

    print("3. Executing the Rebuilt Evolution Loop in Pure JAX...")

    # 3. Initialize state
    key = jax.random.PRNGKey(42)
    tn_state = State(randkey=key)
    tn_state = algorithm.setup(tn_state)
    pop_values = algorithm.ask(tn_state)

    # Canonical lower-is-better convention: unevaluated genomes start at +inf
    initial_pop = TensorNeatPopulation(
        genes=TensorNeatGenome(values=pop_values),
        fitness=jnp.full(pop_size, jnp.inf),
        config=None,
        info={},
    )

    # Evaluate initial population (TensorNeatEvaluator negates raw XOR score into lower-is-better)
    evaluated_pop = evaluator.evaluate_population(initial_pop)

    # Create a single-cell QDax repertoire; QDax maximizes fitnesses, so pass -fitness
    dummy_descriptors = jnp.zeros((pop_size, 1))
    repertoire = MapElitesRepertoire.init(
        genotypes=getattr(evaluated_pop.genes, "values", evaluated_pop.genes),
        fitnesses=-evaluated_pop.fitness,
        descriptors=dummy_descriptors,
        centroids=jnp.array([[0.0]]),
    )

    emitter_state = emitter.init(key, evaluated_pop, params=None)
    best_fitness = jnp.min(evaluated_pop.fitness)

    print(f"Generation 0 - Best Fitness (minimization): {best_fitness:.4f}")

    # 4. Standard step loop using purely MalthusJAX primitives
    @jax.jit
    def step(carry, _):
        key, em_state, rep, best_fit = carry
        key, ask_key_seed = jax.random.split(key)
        ask_key = jax.random.split(ask_key_seed, emitter.num_keys())

        # ASK (via MalthusJAX Emitter)
        offspring, new_em_state = emitter.ask(em_state, rep, ask_key)

        # EVALUATE (via MalthusJAX Composable Evaluator)
        evaluated = evaluator.evaluate_population(offspring)

        # TELL (via MalthusJAX Emitter)
        new_em_state = emitter.tell(
            new_em_state,
            rep,
            evaluated,
            evaluated.fitness,
            dummy_descriptors,
            key,
        )

        # Update repertoire (QDax maximizes, so negate MalthusJAX minimization fitness)
        new_rep = rep.add(
            getattr(evaluated.genes, "values", evaluated.genes),
            jnp.zeros((pop_size, 1)),
            -evaluated.fitness,
        )

        new_best = jnp.minimum(best_fit, jnp.min(evaluated.fitness))
        return (key, new_em_state, new_rep, new_best), new_best

    carry = (key, emitter_state, repertoire, best_fitness)
    for gen in range(1, 11):
        carry, step_best = step(carry, None)
        if gen % 2 == 0:
            print(f"Generation {gen} - Best Fitness (minimization): {step_best:.4f}")

    print("\nSuccess! We evolved a TensorNEAT genome using the MalthusJAX Emitter,")
    print("and evaluated it exclusively through MalthusJAX's composable Evaluator layer.")

if __name__ == "__main__":
    main()
