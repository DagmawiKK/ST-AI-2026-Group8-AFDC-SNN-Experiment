"""Unit tests for AFDC, constraints, baselines, ablations, and Pareto extraction."""

import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from afdc_optimizer import (
    AFDCConfig,
    constraint_violation,
    deb_dominates,
    epsilon_schedule,
    extract_pareto_front,
    homeostasis_violation,
    rate_impossible,
    run_afdc_woa,
    run_bayesian_opt,
    run_penalty_de,
    run_afdc_optimizer,
    run_pso,
    sop_excess,
)


SOLVERS = [
    (run_afdc_optimizer, {}),
    (run_afdc_optimizer, {"step": "none"}),
    (run_afdc_optimizer, {"step": "aim"}),
    (run_afdc_optimizer, {"use_jde": True}),
    (run_afdc_optimizer, {"tune_beta": False}),
    (run_afdc_optimizer, {"paired_crossover": False}),
    (run_afdc_woa, {}),
    (run_penalty_de, {}),
    (run_penalty_de, {"standard_de": True}),
    (run_penalty_de, {"standard_de": True, "step": "full"}),
    (run_pso, {}),
    (run_pso, {"step": "full"}),
    (run_bayesian_opt, {"n_candidates": 64}),
]


def _toy_snn(z):
    """Smooth synthetic 3-layer SNN landscape (D=6) for unit testing."""
    z = np.asarray(z, dtype=np.float64)
    # Higher theta (even) reduces spikes & rates; higher beta (odd) increases them
    thetas = 0.3 + 1.4 * z[0::2]
    betas = 0.4 + 0.55 * z[1::2]
    rates = np.clip(0.22 * (betas / thetas), 0.005, 0.55)
    sop = float(10000.0 * np.sum(rates * np.array([1.0, 0.8, 0.4])))
    spikes = int(round(sop / 10.0))
    # Accuracy peaks near rates ~ 0.12-0.22, drops if too sparse or saturating
    acc = 0.95 - 0.15 * float(np.mean((rates - 0.14) ** 2)) * 10.0
    acc = max(0.1, min(0.99, acc))
    correct = int(round(acc * 1000))
    return spikes, correct, sop, rates.tolist()


class TestAFDCOptimizer(unittest.TestCase):
    def test_epsilon_schedule_and_constraints(self):
        self.assertAlmostEqual(epsilon_schedule(0, 30, 0.25), 0.25, places=9)
        self.assertAlmostEqual(epsilon_schedule(30, 30, 0.25), 0.25 * np.exp(-5.0), places=9)
        self.assertAlmostEqual(sop_excess(120.0, 100.0), 0.20, places=9)
        self.assertAlmostEqual(sop_excess(90.0, 100.0), 0.0, places=9)
        self.assertAlmostEqual(homeostasis_violation([0.05, 0.20, 0.35]), 0.0, places=9)
        self.assertAlmostEqual(homeostasis_violation([0.01, 0.40]), 0.06, places=9)

    def test_deb_dominance(self):
        # Feasible beats infeasible regardless of SOP
        self.assertTrue(deb_dominates(500.0, 940, 0.0, 200.0, 900, 0.1))
        self.assertFalse(deb_dominates(200.0, 900, 0.1, 500.0, 940, 0.0))
        # Among feasible, lower SOP wins
        self.assertTrue(deb_dominates(300.0, 940, 0.0, 350.0, 950, 0.0))
        # Among infeasible, lower violation wins
        self.assertTrue(deb_dominates(500.0, 920, 0.05, 300.0, 910, 0.10))

    def test_screen_only_rejects_irrecoverable_counts(self):
        for spikes in (20, 350):
            self.assertFalse(rate_impossible(spikes, 1000, 1000))
        self.assertFalse(rate_impossible(0, 980, 1000))  # Exactly 20 opportunities left.
        self.assertFalse(rate_impossible(350, 350, 1000))
        self.assertTrue(rate_impossible(0, 981, 1000))
        self.assertTrue(rate_impossible(351, 351, 1000))
        self.assertTrue(rate_impossible(2, 101, 101))  # ceil(2% of 101) = 3.
        for counts in [(0, 0, 0), (5, 4, 10), (0, 11, 10), (1.5, 3, 10)]:
            with self.assertRaises(ValueError):
                rate_impossible(*counts)

    def test_checkpoint_must_pass_every_layer(self):
        for rates in (None, [], [0.1], [0.1, None], [0.1, np.nan], [0.1, 0.019], [0.1, 0.351], [[0.1, 0.1]]):
            def checkpoint(z):
                return None if rates is None else (100, 900, 1000, rates)

            with self.subTest(rates=rates), self.assertRaises(ValueError):
                run_afdc_optimizer(checkpoint, 4, 1000, np.random.default_rng(42))

    def test_rejected_trials_never_rank_and_still_consume_all_620_slots(self):
        cfg = AFDCConfig(sop_budget_ratio=0.75)
        for solver, options in SOLVERS:
            calls = 0

            def evaluate(z):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return 100, 900, 1000, [0.10]
                # Early exit or Table 4 trial Q: previously cheaper than the infeasible parent.
                return None if calls % 2 == 0 else (410, 895, 700, [0.41])

            with self.subTest(solver=solver.__name__, options=options):
                res = solver(evaluate, 2, 1000, np.random.default_rng(42), cfg, **options)
                self.assertEqual((calls, res.n_evals, res.n_rejected), (620, 620, 619))
                np.testing.assert_array_equal(res.z, [0.5, 0.5])
                self.assertEqual(res.curve_sop, [1000.0] * 620)
                self.assertEqual(res.curve_acc, [0.9] * 620)
                self.assertTrue(res.hom_held)
                self.assertFalse(res.feasible)
                self.assertEqual(res.pareto_front, [(0.9, 1000.0)])
                self.assertEqual(res.feasible_pareto_front, [])

    def test_bayesian_search_learns_where_tries_are_rejected(self):
        # The cheapest settings lie in a forbidden half. A search that ignores rejections keeps proposing it.
        def evaluate(z):
            return None if z[0] > 0.6 else (100, 900, 1000 * (1.5 - z[0]), [0.1])

        res = run_bayesian_opt(evaluate, 2, 1000, np.random.default_rng(42), AFDCConfig(n_generations=9))
        self.assertLess(res.n_rejected, 200 * 0.25)
        self.assertGreater(res.z[0], 0.55)

    def test_pso_rejection_keeps_last_valid_position_and_resets_velocity(self):
        # With no social or cognitive pull the only possible movement is inertia.
        cfg = AFDCConfig(n_agents=2, n_generations=2, pso_c1=0.0, pso_c2=0.0)
        proposals = []

        def evaluate(z):
            proposals.append(z.copy())
            return None if len(proposals) == 4 else (100, 900, 1000, [0.1])

        run_pso(evaluate, 2, 1000, np.random.default_rng(42), cfg)
        self.assertFalse(np.array_equal(proposals[3], proposals[1]))
        np.testing.assert_array_equal(proposals[5], proposals[1])

    def test_final_front_uses_accuracy_floor_tight_sop_and_inclusive_rate_limits(self):
        cfg = AFDCConfig(n_agents=4, n_generations=1, sop_budget_ratio=0.75)
        candidates = iter([
            (100, 900, 1000, [0.10, 0.10]),  # Checkpoint.
            (100, 900, 760, [0.10, 0.10]),   # Only fits the initial SOP tolerance.
            (100, 889, 500, [0.10, 0.10]),   # Below accuracy floor.
            (100, 890, 751, [0.02, 0.35]),   # Feasible at both inclusive rate bounds.
            (100, 950, 490, [0.20, 0.36]),   # Would dominate everything if recorded.
        ])
        res = run_afdc_optimizer(lambda z: next(candidates, None), 4, 1000, np.random.default_rng(42), cfg)
        self.assertEqual(res.pareto_front, [(0.889, 500), (0.89, 751), (0.9, 760)])
        self.assertEqual(res.feasible_pareto_front, [(0.89, 751)])
        self.assertEqual(res.n_rejected, 4)
        self.assertTrue(res.feasible)
        with self.assertRaises(ValueError):
            constraint_violation(895, 890, 1000, 700, 750, 0.00225, [0.41], cfg)

    def test_pareto_front(self):
        pts = [(0.90, 100.0), (0.92, 120.0), (0.91, 130.0), (0.95, 150.0), (0.95, 160.0)]
        front = extract_pareto_front(pts)
        self.assertEqual(front, [(0.90, 100.0), (0.92, 120.0), (0.95, 150.0)])

    def test_all_optimizers_exact_budget(self):
        cfg = AFDCConfig(n_agents=8, n_generations=5, sop_budget_ratio=0.75)
        expected_budget = 8 * (5 + 1)

        for solver, options in SOLVERS:
            calls = [0]

            def counted(z):
                calls[0] += 1
                return _toy_snn(z)

            with self.subTest(solver=solver.__name__, options=options):
                res = solver(counted, 6, 1000, np.random.default_rng(42), cfg, **options)
                self.assertEqual(calls[0], expected_budget)
                self.assertEqual(res.n_evals, expected_budget)
                self.assertEqual(len(res.curve_sop), expected_budget)
                self.assertGreaterEqual(len(res.pareto_front), 1)

    def test_direct_bp_spike_penalty_gradient(self):
        """Ensure differentiable spike-count penalty changes dL/dtheta on the same batch."""
        import torch
        import torch.nn.functional as F

        class HardSpike(torch.autograd.Function):
            @staticmethod
            def forward(ctx, mem, theta):
                ctx.save_for_backward(mem, theta)
                return (mem >= theta).to(mem.dtype)

            @staticmethod
            def backward(ctx, grad_out):
                mem, theta = ctx.saved_tensors
                phi = 1.0 / (1.0 + 4.0 * (mem - theta).abs()) ** 2
                return grad_out * phi, -(grad_out * phi).sum().reshape(theta.shape)

        torch.manual_seed(0)
        curr = torch.randn(8, 5, 4)
        labels = torch.randint(0, 4, (8,))
        grads = []
        for lam in (0.0, 1e-2):
            th = torch.nn.Parameter(torch.tensor(0.5))
            mem = torch.zeros(8, 4)
            spikes = []
            for t in range(5):
                mem = 0.8 * mem + curr[:, t]
                s = HardSpike.apply(mem, th)
                mem = mem - s * th
                spikes.append(s)
            s_all = torch.stack(spikes, dim=1)
            logits = s_all.sum(dim=1)
            loss = F.cross_entropy(logits, labels) + lam * (s_all.sum() / 8.0)
            loss.backward()
            grads.append(float(th.grad.item()))
        self.assertGreater(abs(grads[1] - grads[0]), 1e-5)


if __name__ == "__main__":
    unittest.main()
