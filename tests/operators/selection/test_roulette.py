import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from malthusjax.operators.selection.roulette import RouletteSelection


@pytest.fixture
def setup_roulette_data():
    key = jr.PRNGKey(123)
    # For minimization semantics make index 5 the best (lowest) value
    fitness = jnp.array([5.0, 5.0, 5.0, 5.0, 5.0, 0.1, 5.0, 5.0])

    class MockPop:
        def __init__(self, f):
            self.fitness = f

    return MockPop(fitness), key


class TestRouletteSelection:
    def test_temperature_scaling(self, setup_roulette_data):
        """Verifies that temperature correctly adjusts selection pressure."""
        pop, key = setup_roulette_data
        num_trials = 1000

        # High Temperature -> Near Random (Index 5 should appear ~12.5% of time)
        sel_hot = RouletteSelection(num_selections=num_trials, temperature=100.0)
        parent_hot, _ = sel_hot(key, pop)
        hot_rate = jnp.sum(parent_hot == 5) / num_trials

        # Low Temperature -> Near Deterministic (Index 5 should appear ~100% of time)
        sel_cold = RouletteSelection(num_selections=num_trials, temperature=0.01)
        parent_cold, _ = sel_cold(key, pop)
        cold_rate = jnp.sum(parent_cold == 5) / num_trials

        assert cold_rate > hot_rate
        assert cold_rate > 0.95

    def test_gumbel_trick_toggle(self, setup_roulette_data):
        """Verifies both execution paths (Gumbel vs Categorical) produce valid results."""
        pop, key = setup_roulette_data
        pop_size = len(pop.fitness)

        # Path 1: Gumbel-Max (num_selections == pop_size)
        sel_gumbel = RouletteSelection(num_selections=pop_size, use_gumbel_trick=True)
        parent_gumbel, elite_gumbel = sel_gumbel(key, pop)

        # Path 2: Categorical (Force standard path via flag)
        sel_std = RouletteSelection(num_selections=pop_size, use_gumbel_trick=False)
        parent_std, elite_std = sel_std(key, pop)

        assert parent_gumbel.shape == (pop_size,)
        assert parent_std.shape == (pop_size,)
        # n_elites=0 by default
        assert elite_gumbel.shape == (0,)
        assert elite_std.shape == (0,)

    def test_elite_extraction(self, setup_roulette_data):
        """Verifies elite indices via default get_elite_indices path."""
        pop, key = setup_roulette_data
        sel = RouletteSelection(num_selections=5, temperature=1.0).set_n_elites(2)
        parent_idx, elite_idx = sel(key, pop)
        assert parent_idx.shape == (5,)
        assert elite_idx.shape == (2,)
        # Elite indices must include the overall minimum fitness entry
        elite_fitness = pop.fitness[elite_idx]
        assert float(jnp.min(elite_fitness)) == float(jnp.min(pop.fitness))

    def test_large_population_safety(self):
        """Tests that the operator can be reconfigured for large populations."""
        sel = RouletteSelection(num_selections=10000, use_gumbel_trick=False)
        assert sel.use_gumbel_trick is False

    def test_gumbel_triggers_when_num_selections_is_2p_and_matches_cdf(self):
        """Gumbel-Max must run at num_selections=2*P with 0 searchsorted HLO loops."""
        fitness = jnp.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        pop_size = fitness.shape[0]
        num_sel = 2 * pop_size
        key = jr.PRNGKey(7)

        sel_gumbel = RouletteSelection(
            num_selections=num_sel, temperature=1.0, use_gumbel_trick=True, chunk_size=0
        )
        sel_cdf = RouletteSelection(num_selections=num_sel, temperature=1.0, use_gumbel_trick=False)

        hlo_gumbel = jax.jit(sel_gumbel._select).lower(key, fitness).compile().as_text()
        hlo_cdf = jax.jit(sel_cdf._select).lower(key, fitness).compile().as_text()
        assert "searchsorted" not in hlo_gumbel
        assert "searchsorted" in hlo_cdf

        # Large-sample empirical frequency parity against exact Boltzmann softmax
        n_draws = 20_000
        expected = jax.nn.softmax(-fitness)
        g_idx = RouletteSelection(
            num_selections=n_draws, temperature=1.0, use_gumbel_trick=True, chunk_size=0
        )._select(key, fitness)
        c_idx = RouletteSelection(
            num_selections=n_draws, temperature=1.0, use_gumbel_trick=False
        )._select(key, fitness)
        g_freq = jnp.bincount(g_idx, length=pop_size) / n_draws
        c_freq = jnp.bincount(c_idx, length=pop_size) / n_draws
        assert float(jnp.max(jnp.abs(g_freq - expected))) < 0.02
        assert float(jnp.max(jnp.abs(c_freq - expected))) < 0.02

    def test_gumbel_chunked_path_along_num_selections(self):
        """Positive chunk_size < num_selections chunks cleanly without NaNs."""
        fitness = jnp.arange(8.0)
        sel = RouletteSelection(
            num_selections=40, temperature=1.0, use_gumbel_trick=True, chunk_size=16
        )
        idx = sel._select(jr.PRNGKey(9), fitness)
        assert idx.shape == (40,)
        assert bool(jnp.all((idx >= 0) & (idx < 8)))
