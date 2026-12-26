"""AFDC with foresight: honest forecasts, the right choice among children, and every try charged once."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afdc_optimizer import AFDCConfig
from feasibility_step import _least_squares
from foresight import (
    Foresight, ForesightSearch, run_afdc, run_pso_foresight, run_random_foresight,
)

CFG = AFDCConfig(n_agents=8, n_generations=4)
DIM, CLIPS, CLASSES = 4, 300, 5


class Landscape:
    """A network stand-in: votes are straight lines in the setting, energy and rates straight lines on a log scale."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.labels = rng.integers(0, CLASSES, CLIPS)
        self.base = rng.normal(0, 1, (CLIPS, CLASSES)) + 2.0 * np.eye(CLASSES)[self.labels]
        self.slopes = rng.normal(0, 1.5, (DIM, CLIPS, CLASSES))
        self.settings = []

    def votes(self, z):
        return (self.base + np.tensordot(np.asarray(z) - 0.5, self.slopes, 1)).astype(np.float32)

    def layer_sop(self, z):
        return np.array([1e5 * np.exp(-1.0 * (z[0] - 0.5) - 0.4 * (z[1] - 0.5)), 0.0])

    def rates(self, z):
        return [0.2 * np.exp(-0.5 * (z[0] - 0.5)), 0.1 * np.exp(-0.5 * (z[2] - 0.5))]

    def correct(self, z):
        return int((self.votes(z).argmax(1) == self.labels).sum())

    def __call__(self, z):
        self.settings.append(np.array(z))
        self.response = self.votes(z), self.layer_sop(z)
        return 100, self.correct(z), self.layer_sop(z).sum(), self.rates(z)

    def options(self):
        return dict(response=lambda: self.response, labels=self.labels)


def remember(land, memory, settings):
    for z in settings:
        memory.add(z, land.correct(z), land.votes(z), land.layer_sop(z), land.rates(z))


class TestForesight(unittest.TestCase):
    def test_forecasts_are_exact_where_the_network_really_behaves_like_the_model(self):
        land, rng = Landscape(), np.random.default_rng(1)
        memory = Foresight(land.labels, ("clips",))
        remember(land, memory, rng.random((12, DIM)))
        new = rng.random((50, DIM))
        self.assertEqual(memory.right_answers(new, new[0])[:, 0].tolist(), [land.correct(z) for z in new])
        sop, rates = memory.limits(new)
        np.testing.assert_allclose(sop, [land.layer_sop(z).sum() for z in new], rtol=1e-6)
        np.testing.assert_allclose(rates, [land.rates(z) for z in new], rtol=1e-6)

    def test_a_left_out_try_does_not_help_to_forecast_itself(self):
        land, rng = Landscape(), np.random.default_rng(2)
        settings = rng.random((12, DIM))
        full, without = Foresight(land.labels), Foresight(land.labels)
        remember(land, full, settings)
        full.votes[3][:] = rng.normal(0, 9, CLIPS * CLASSES)  # a wrong record of try 3 ...
        full.cross = sum(np.outer(np.r_[1, z - 0.5], v) for z, v in zip(settings, full.votes))
        full.correct[3] = 0
        remember(land, without, np.delete(settings, 3, axis=0))
        np.testing.assert_allclose(full.right_answers(settings[3:4], settings[3], leave_out=3),
                                   without.right_answers(settings[3:4], settings[3]), atol=1.0)  # ... changes nothing

    def test_the_cheapest_child_that_is_likely_safe_is_born(self):
        land = Landscape()
        search = ForesightSearch(land, DIM, CLIPS, np.random.default_rng(0), CFG, **land.options())
        best = search.z[search.best]
        dearer, cheaper = best + [-0.05, 0, 0, 0], best + [0.05, 0, 0, 0]
        child = search.birth(np.clip([dearer, cheaper], 0, 1))
        np.testing.assert_allclose(search.z[child], np.clip(cheaper, 0, 1))
        self.assertEqual(len(search.misses), CFG.n_agents + 1)

    def test_survival_follows_debs_rules_on_measured_values(self):
        land = Landscape()
        search = ForesightSearch(land, DIM, CLIPS, np.random.default_rng(0), CFG, **land.options())
        floor = search.floor
        search.scores = [(1, floor, 90.0, []), (1, floor + 5, 80.0, []), (1, floor - 1, 10.0, []), (1, floor - 9, 5.0, []), None]
        self.assertEqual([search.survivor(0, 1), search.survivor(0, 2), search.survivor(3, 2), search.survivor(2, 0)], [1, 0, 2, 0])
        self.assertEqual([search.survivor(3, 4), search.survivor(4, 3), search.survivor(0, 0)], [3, 3, 0])
        search.penalty = True  # the penalty trades one missing answer for much less energy
        self.assertEqual([search.survivor(0, 1), search.survivor(0, 2), search.survivor(3, 4)], [1, 2, 3])

    def test_every_version_spends_exactly_its_tries_and_returns_an_allowed_answer(self):
        versions = [(run, {}) for run in (run_afdc, run_pso_foresight, run_random_foresight)]
        for run, changes in versions + [(run_afdc, dict(paired=False)), (run_afdc, dict(penalty=True))]:
            with self.subTest(run.__name__, **changes):
                land = Landscape()
                result = run(land, DIM, CLIPS, np.random.default_rng(0), CFG, **changes, **land.options())
                self.assertEqual((len(land.settings), result.n_evals, len(result.curve_sop)), (40, 40, 40))
                self.assertTrue(result.acc_floor_held and result.hom_held)
                self.assertLess(result.sop, land.layer_sop([0.5] * DIM).sum())
                self.assertTrue(all((z >= 0).all() and (z <= 1).all() for z in land.settings))
                again = Landscape()
                run(again, DIM, CLIPS, np.random.default_rng(0), CFG, **changes, **again.options())
                np.testing.assert_array_equal(land.settings, again.settings)

    def test_thresholds_only_never_moves_a_leak(self):
        land = Landscape()
        run_afdc(land, DIM, CLIPS, np.random.default_rng(0), CFG, tune_beta=False, **land.options())
        self.assertTrue((np.array(land.settings)[:, 1::2] == 0.5).all())
        self.assertGreater(np.ptp(np.array(land.settings)[:, 0::2]), 0)

    def test_tries_outside_the_firing_band_cost_a_try_but_teach_nothing(self):
        land = Landscape()

        def screened(z):
            answer = land(z)
            return None if z[0] > 0.6 else answer

        search = ForesightSearch(screened, DIM, CLIPS, np.random.default_rng(3), CFG, **land.options())
        known, misses = len(search.foresight.z), None
        for _ in range(3):
            search.birth(np.array([[0.7, 0.5, 0.5, 0.5]]))
            self.assertIn(misses, (None, len(search.misses)))
            misses = len(search.misses)
        self.assertEqual(len(search.foresight.z), known)
        self.assertEqual(search.screen.n_evals, CFG.n_agents + 3)

    def test_identical_tries_give_a_level_forecast_instead_of_a_crash(self):
        fit = _least_squares(np.full(40, 7.0), np.zeros((40, 3)), np.zeros(40))
        self.assertEqual(fit.tolist(), [7.0, 0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
