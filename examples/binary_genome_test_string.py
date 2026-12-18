import time

from malthusjax.composer import Composer


def main() -> None:
    print("Testing Composer string configuration for Binary Genome...\n")
    composer = Composer.create_default()

    start_t = time.time()
    result = composer.quick_run(
        experiment_name="binary_sum_test",
        # String spec matching GenomeCatalog (binary_sum minimizes sum of bits -> optimum 0.0)
        genome="binary:length=50",
        fitness="binary_sum",
        selection="tournament:tournament_size=3",
        mutation="bitflip:mutation_rate=0.05",
        crossover="single_point",
        pop_size=100,
        generations=100,
        seeds=(42,),
    )
    end_t = time.time()

    run = result.runs[0]
    if run.status != "success":
        raise RuntimeError(f"Binary genome run failed: {run.error}")

    run_metrics = run.metrics
    best_fit = run_metrics["best_fitness"]
    evals = run_metrics.get("total_evaluations", "N/A")

    print("\n--- TEST DONE ---")
    print(f"Experiment Name    : {result.name}")
    print(f"Global Best Fitness: {float(best_fit):.4f} (minimization; optimum = 0.0)")
    print(f"Total Evaluations  : {evals}")
    print(f"Generations Run    : {len(run.history)}")
    print(f"Execution Time     : {end_t - start_t:.4f}s")

    assert float(best_fit) <= 1.0, f"Expected near-optimal binary_sum fitness, got {best_fit}"


if __name__ == "__main__":
    main()
