"""Showcase 2: Universal Composition (Mix-and-Match Any Axis).

This script demonstrates the 4-axis composable evaluator architecture:
  Evaluator = Problem(Environment x Transform x Interpreter) x Output.

We showcase two cross-paradigm compositions on Brax Ant continuous control:
1. Quality-Diversity (QDax MAP-Elites) with a real 2D behavioral descriptor
   (mean control effort x normalized torso height) over a 5x5 descriptor grid.
2. Continuous Evolution Strategy (EvoSAX CMA-ES) reusing the exact same
   BraxEnv + MLPInterpreter stack with a ScalarOutput.
"""

from functools import partial

import jax
import jax.numpy as jnp
from qdax.core.emitters.mutation_operators import isoline_variation
from qdax.core.emitters.standard_emitters import MixingEmitter
from qdax.core.map_elites import MAPElites
from qdax.utils.metrics import default_qd_metrics

from malthusjax.composer.evosax_adapter import build_evosax_engine
from malthusjax.composer.qdax_adapter import build_qdax_engine
from malthusjax.core.fitness.composable.base import BaseDescriptorFn, QDOutput, ScalarOutput
from malthusjax.core.fitness.composable.environments import BraxEnv
from malthusjax.core.fitness.composable.evaluators import RLEvaluator
from malthusjax.core.fitness.composable.interpreters import MLPInterpreter
from malthusjax.core.random import create_key


class AntBehaviorDescriptor(BaseDescriptorFn):
    """2D behavioral descriptor for Brax Ant rollouts, normalized to [0, 1]^2.

    Dimension 0: mean absolute action magnitude (control effort).
    Dimension 1: normalized mean torso height (obs[0] in Brax Ant).
    """

    def observe_step(self, env_state, obs, action, reward):
        return {
            "abs_action": jnp.mean(jnp.abs(action)),
            "torso_z": obs[0],
        }

    def compute_rl(self, genome, final_state, step_infos):
        mean_effort = jnp.clip(jnp.mean(step_infos["abs_action"]), 0.0, 1.0)
        mean_height = jnp.clip((jnp.mean(step_infos["torso_z"]) - 0.2) / 0.8, 0.0, 1.0)
        return jnp.stack([mean_effort, mean_height], axis=-1)


def showcase_qd_on_brax() -> None:
    print("\n--- 1. Quality-Diversity applied to Deep RL (Brax Ant) ---")
    print("Goal: Evolve a behaviorally diverse archive of Neural Network policies.")
    print("Stack: RealGenome + MAP-Elites + BraxEnv + MLPInterpreter + QDOutput")

    # 1. Create the Environment
    env = BraxEnv.create("ant", auto_reset=True)

    # 2. Create the Interpreter (Neural Network policy)
    interpreter = MLPInterpreter(
        input_dim=env.env.observation_size,
        output_dim=env.env.action_size,
        hidden=[32, 32],
        activation="tanh",
    )

    # 3. Real 2D behavioral descriptor (control effort x torso height)
    output = QDOutput(
        scalar_output=ScalarOutput(maximize=True),
        descriptor_fn=AntBehaviorDescriptor(),
    )

    # 4. Compose the Evaluator
    evaluator = RLEvaluator(
        env=env,
        interpreter=interpreter,
        output=output,
        max_steps=100,
    )

    # 5. Execute with MAP-Elites over a uniform 5x5 descriptor grid in [0, 1]^2
    grid_axis = jnp.linspace(0.1, 0.9, 5)
    gx, gy = jnp.meshgrid(grid_axis, grid_axis)
    centroids = jnp.stack([gx.ravel(), gy.ravel()], axis=-1)

    emitter = MixingEmitter(
        mutation_fn=lambda x, y, key: (x, key),
        variation_fn=lambda x, y, key: isoline_variation(x, y, key, 0.1, 0.1),
        variation_percentage=1.0,
        batch_size=32,
    )

    engine = build_qdax_engine(
        strategy_cls=MAPElites,
        emitter=emitter,
        metrics_function=partial(default_qd_metrics, qd_offset=0.0),
        centroids=centroids,
        init_variables=jax.random.uniform(
            create_key(0), (32, interpreter.num_params), minval=-1.0, maxval=1.0
        ),
        evaluator=evaluator,
        bounds=(-1.0, 1.0),
        pop_size=32,
        generations=3,
        maximize=True,
    )

    key = create_key(42)
    results = engine.run_once(key, compile=True)
    summary = results["summary"]
    coverage = float(summary.get("coverage", 0.0))
    qd_score = float(summary.get("qd_score", float("nan")))
    print(
        f"MAP-Elites (3 gens, {len(centroids)} cells) - "
        f"Best Fitness: {summary['best_fitness']:.4f}, "
        f"Coverage: {coverage:.1f}%, QD-Score: {qd_score:.4f}"
    )
    assert coverage > 100.0 / len(centroids), (
        f"Expected multiple occupied archive cells, got coverage={coverage:.1f}%"
    )


def showcase_evosax_on_brax() -> None:
    """Demonstrates using EvoSAX (CMA-ES) on Brax Ant reusing the same RL stack.

    Stack:
    - Genome: RealGenome (flat weights)
    - Interpreter: MLPInterpreter (continuous -> NN weights)
    - Environment: BraxEnv (Ant)
    - Output: ScalarOutput (fitness only)
    - Strategy: CMA-ES (via EvoSAXAdapter)
    """
    print("\n--- 2. EvoSAX (CMA-ES) applied to Deep RL (Brax Ant) ---")
    print("Goal: Reuse the same BraxEnv + MLPInterpreter stack with CMA-ES.")
    print("Stack: RealGenome + CMA-ES + BraxEnv + MLPInterpreter + ScalarOutput")

    env = BraxEnv.create(env_name="ant")
    interpreter = MLPInterpreter(
        input_dim=env.env.observation_size,
        output_dim=env.env.action_size,
        hidden=[32, 32],
        activation="tanh",
    )
    output = ScalarOutput(maximize=True)
    evaluator = RLEvaluator(
        env=env,
        interpreter=interpreter,
        output=output,
        max_steps=100,
    )

    engine = build_evosax_engine(
        strategy_name="CMA_ES",
        evaluator=evaluator,
        bounds=(-1.0, 1.0),
        pop_size=32,
        generations=3,
        maximize=True,
    )

    key = create_key(123)
    results = engine.run_once(key, compile=True)
    print(f"EvoSAX CMA-ES (3 gens) - Best Fitness: {results['summary']['best_fitness']:.4f}")


def main() -> None:
    print("=== MalthusJAX Universal Composition Showcase ===\n")
    showcase_qd_on_brax()
    showcase_evosax_on_brax()


if __name__ == "__main__":
    main()
