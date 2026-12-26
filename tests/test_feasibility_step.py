"""The feasibility-driven step: right answer, limited length, and nothing left behind when it is off."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feasibility_step import FeasibilityStep


def history(rng, bend, tries=60, dim=6, n_val=2000):
    """Scored tries around `best` on a landscape with a known energy slope and accuracy bend."""
    best = np.full(dim, 0.5)
    x = rng.normal(0, 0.08, (tries, dim))
    energy = 1e5 * (1 + x @ rng.normal(0, 1, dim))
    accuracy = 0.9 + x @ rng.normal(0, 0.3, dim) - bend * (x**2).sum(axis=1) / 2
    points = [(round(n_val * a), e) for a, e in zip(accuracy, energy)]
    return SimpleNamespace(points=points, tried=list(best + x), n_val=n_val), best


def predicted_margin(step, point):
    x = point - step.best
    return step.margin + x @ step.slope - step.bend * (x**2).sum(axis=-1) / 2


class TestFeasibilityStep(unittest.TestCase):
    def test_aim_finds_the_least_predicted_energy_that_is_safe_and_within_reach(self):
        rng = np.random.default_rng(0)
        for _ in range(40):
            search, best = history(rng, bend=3.0)
            step = FeasibilityStep(search, best, floor_correct=1790)
            jump = rng.normal(0, 0.05, 6)
            reach = np.linalg.norm(jump)
            target = step.aim(jump)
            self.assertLessEqual(np.linalg.norm(target - best), reach * (1 + 1e-9))
            # No other safe point inside the same ball is predicted to be cheaper.
            around = rng.normal(size=(20000, 6))
            around *= reach * rng.random((20000, 1)) ** (1 / 6) / np.linalg.norm(around, axis=1, keepdims=True)
            safe = around[predicted_margin(step, best + around) >= 0]
            if len(safe):
                self.assertGreaterEqual(predicted_margin(step, target), -1e-9)
                self.assertLessEqual((target - best) @ step.energy, (safe @ step.energy).min() + 1e-9)

    def test_limit_keeps_safe_points_and_brings_the_others_back_the_shortest_way(self):
        rng = np.random.default_rng(1)
        moved = 0
        for bend in (0.0, 3.0):
            for _ in range(40):
                search, best = history(rng, bend)
                step = FeasibilityStep(search, best, floor_correct=1790)
                point, jump = best + rng.normal(0, 0.08, 6), rng.normal(0, 0.05, 6)
                result = step.limit(point, jump)
                if predicted_margin(step, point) >= 0:
                    self.assertIs(result, point)
                    continue
                moved += 1
                distance = np.linalg.norm(result - point)
                self.assertLessEqual(distance, np.linalg.norm(jump) * (1 + 1e-9))
                self.assertGreater(predicted_margin(step, result), predicted_margin(step, point))
                if distance < np.linalg.norm(jump) * (1 - 1e-9):  # it stopped because it arrived
                    # Without a fitted bend the way back follows the straight-line prediction.
                    self.assertAlmostEqual(predicted_margin(step, result), 0, places=9 if step.bend > 1e-9 else 3)
        self.assertGreater(moved, 10)

    def test_without_the_step_or_without_enough_tries_the_equation_is_unchanged(self):
        rng = np.random.default_rng(2)
        point, jump = np.full(6, 0.4), np.full(6, 0.1)
        for part, tries in (("none", 60), ("full", 8)):
            search, best = history(rng, 3.0, tries=tries)
            step = FeasibilityStep(search, best, 1790, part)
            self.assertIs(step.aim(jump), best)
            self.assertIs(step.limit(point, jump), point)
        search, best = history(rng, 3.0)
        step = FeasibilityStep(search, best, 1790, "aim")
        self.assertIsNot(step.aim(jump), best)
        self.assertIs(step.limit(point, jump), point)
        with self.assertRaises(ValueError):
            FeasibilityStep(search, best, 1790, "both")


if __name__ == "__main__":
    unittest.main()
