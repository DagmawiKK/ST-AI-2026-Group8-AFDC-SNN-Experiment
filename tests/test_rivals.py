"""The added rivals on a smooth stand-in for a network: energy falls along one direction, accuracy with every move."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afdc_optimizer import AFDCConfig
from rivals import _crowding, _fronts, run_cma_es, run_nsga2, run_one_factor, run_threshold_balancing

DIM = 8
SLOPE = np.array([0.9, 0.1, -0.3, 0.2, 0.5, -0.2, 0.1, 0.3])
HARM = np.array([3.0, 8, 2, 20, 5, 9, 4, 30])


def network(z):
    x = z - 0.5
    rates = 0.15 * np.exp(-x[0::2])
    return 1000, int(5000 * (0.95 - 0.035 * (HARM * x**2).sum())), 1e5 * float(np.exp(-SLOPE @ x)), rates.tolist()


def best_saving(method, seed, **options):
    tries = []

    def evaluate(z):
        tries.append(network(z))
        return tries[-1]

    result = method(evaluate, DIM, 5000, np.random.default_rng(seed), AFDCConfig(), **options)
    allowed = [100 * (1 - sop / 1e5) for _, correct, sop, _ in tries if correct >= 4700]
    return max(allowed), len(tries), result


class TestRivals(unittest.TestCase):
    def test_cma_es_and_nsga2_use_every_try_and_save_energy(self):
        for method, least in ((run_cma_es, 25), (run_nsga2, 15)):
            with self.subTest(method.__name__):
                saving, tries, result = best_saving(method, 0)
                self.assertEqual((tries, result.n_evals, len(result.curve_sop)), (620, 620, 620))
                self.assertGreater(saving, least)
                self.assertEqual(saving, best_saving(method, 0)[0])
                self.assertNotEqual(saving, best_saving(method, 1)[0])

    def test_one_factor_moves_all_thresholds_together_and_no_leak(self):
        saving, tries, result = best_saving(run_one_factor, 0)
        self.assertEqual((tries, result.n_evals), (31, 31))
        self.assertGreater(saving, 10)
        self.assertEqual(len(set(result.z[0::2])), 1)
        self.assertEqual(set(result.z[1::2]), {0.5})

    def test_threshold_balancing_sets_every_threshold_to_the_measured_level(self):
        def potentials(share):
            return np.array([1.0, 2.0, 1.0, 1.0]) * (1.5 - share)

        _, tries, result = best_saving(run_threshold_balancing, 0, theta0=np.array([1.0, 2.0, 1.0, 1.0]), potentials=potentials)
        self.assertLessEqual(tries, 31)
        np.testing.assert_allclose(result.z[0::2], result.z[0])  # level / starting threshold is the same in every layer
        self.assertEqual(set(result.z[1::2]), {0.5})

    def test_fronts_and_crowding(self):
        cost = np.array([[1, 4], [2, 2], [4, 1], [3, 3], [np.inf, np.inf]], dtype=float)
        front = _fronts(cost)
        self.assertEqual(front.tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(_crowding(cost, front)[:3].tolist(), [np.inf, 2.0, np.inf])


if __name__ == "__main__":
    unittest.main()
