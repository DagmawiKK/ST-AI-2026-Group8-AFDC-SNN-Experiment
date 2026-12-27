"""Checks of the LIF layers and their gradients, the event encoder, the data split and the paired statistics."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import encode_events, stratified_split  # noqa: E402
from lif import (  # noqa: E402
    adam_train,
    forward_network,
    hard_spike,
    init_weights,
    loss_and_grads,
    neuron_param_grads,
    nll_from_counts,
    predict_chunk,
    smooth_spike,
)
from statsutil import exact_wilcoxon_p_no_ties, holm, wilcoxon_signed_rank  # noqa: E402


class GradientTest(unittest.TestCase):
    def test_smooth_bptt_matches_finite_differences(self):
        rng = np.random.default_rng(2)
        frames = rng.random((4, 3, 3)).astype(np.float32)
        labels = np.array([0, 1, 0, 1])
        weights = init_weights(3, 3, 2, 2, rng, beta=0.7, theta=0.4)
        loss, grads, _ = loss_and_grads(frames, labels, weights, smooth_spike)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-3
        w1 = weights[0]
        numeric = np.zeros_like(w1)
        for index in np.ndindex(w1.shape):
            up = w1.copy()
            down = w1.copy()
            up[index] += eps
            down[index] -= eps
            up_w = (up, *weights[1:])
            down_w = (down, *weights[1:])
            loss_up, _, _ = loss_and_grads(frames, labels, up_w, smooth_spike)
            loss_down, _, _ = loss_and_grads(frames, labels, down_w, smooth_spike)
            numeric[index] = (loss_up - loss_down) / (2 * eps)
        np.testing.assert_allclose(grads[0], numeric, rtol=1e-3, atol=1e-4)

    def test_neuron_param_grads_match_finite_differences(self):
        rng = np.random.default_rng(7)
        frames = rng.random((4, 3, 3)).astype(np.float32)
        labels = np.array([0, 1, 0, 1])
        weights = init_weights(3, 3, 2, 2, rng, beta=0.75, theta=0.5)
        lam = 0.05
        loss, gb, gt = neuron_param_grads(frames, labels, weights, spike_penalty=lam, spike_fn=smooth_spike)
        self.assertTrue(np.isfinite(loss))
        eps = 1e-3
        for ell in range(3):
            b_up = weights[6].copy()
            b_dn = weights[6].copy()
            b_up[ell] += eps
            b_dn[ell] -= eps
            lu, _, _ = neuron_param_grads(frames, labels, (*weights[:6], b_up, weights[7]), lam, smooth_spike)
            ld, _, _ = neuron_param_grads(frames, labels, (*weights[:6], b_dn, weights[7]), lam, smooth_spike)
            self.assertAlmostEqual(float(gb[ell]), (lu - ld) / (2 * eps), places=3)

            t_up = weights[7].copy()
            t_dn = weights[7].copy()
            t_up[ell] += eps
            t_dn[ell] -= eps
            lu, _, _ = neuron_param_grads(frames, labels, (*weights[:7], t_up), lam, smooth_spike)
            ld, _, _ = neuron_param_grads(frames, labels, (*weights[:7], t_dn), lam, smooth_spike)
            self.assertAlmostEqual(float(gt[ell]), (lu - ld) / (2 * eps), places=3)

    def test_hard_network_learns_a_separable_pattern(self):
        rng = np.random.default_rng(3)
        n, steps, din = 64, 4, 2
        frames = np.zeros((n, steps, din), dtype=np.float32)
        labels = np.zeros(n, dtype=np.int64)
        labels[n // 2 :] = 1
        frames[: n // 2, :, 0] = 1.0
        frames[n // 2 :, :, 1] = 1.0
        weights = init_weights(din, 6, 4, 2, rng)
        trained, history = adam_train(frames, labels, weights, steps=15, lr=0.05, rng=rng, batch_size=32)
        self.assertLess(history[-1], history[0])
        _, pred, _, _, _, _ = predict_chunk(frames, trained)
        accuracy = (pred == labels).mean()
        self.assertGreater(accuracy, 0.9)

    def test_nll_gradient_is_softmax_minus_label(self):
        counts = np.array([[2.0, 0.0], [0.0, 3.0]])
        labels = np.array([0, 1])
        _, grad = nll_from_counts(counts, labels)
        self.assertEqual(grad.shape, (2, 2))
        self.assertAlmostEqual(grad.sum(), 0.0, places=5)


class StatsTest(unittest.TestCase):
    def test_exact_signed_rank_for_three_differences(self):
        p = exact_wilcoxon_p_no_ties(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(p, 0.25)

    def test_normal_approximation_detects_a_complete_shift(self):
        x = np.arange(1, 21, dtype=np.float64)
        y = np.zeros(20)
        _, p, n = wilcoxon_signed_rank(x, y)
        self.assertEqual(n, 20)
        self.assertLess(p, 0.001)

    def test_identical_samples_have_p_one(self):
        _, p, n = wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(n, 0)
        self.assertEqual(p, 1.0)

    def test_holm_orders_three_p_values(self):
        adjusted = holm([0.01, 0.04, 0.03])
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


class AccountingTest(unittest.TestCase):
    def test_training_forward_and_evaluation_count_the_same_spikes(self):
        rng = np.random.default_rng(5)
        frames = rng.integers(0, 2, size=(7, 5, 6)).astype(np.float32)
        weights = init_weights(6, 5, 4, 3, rng, beta=0.8, theta=1.0)
        (_, s1, _), (_, s2, _), (_, s3, _) = forward_network(frames, weights, hard_spike)
        spikes, pred, sop, int_sop, lsp, counts = predict_chunk(frames, weights)
        self.assertEqual(spikes, int(s1.sum() + s2.sum() + s3.sum()))
        self.assertEqual(lsp, (int(s1.sum()), int(s2.sum()), int(s3.sum())))
        np.testing.assert_array_equal(pred, counts.argmax(axis=1))
        np.testing.assert_array_equal(counts, s3.sum(axis=1).astype(np.int64))
        active = np.count_nonzero(frames > 0.0, axis=(1, 2))
        expected_int = int(s1.sum() * weights[2].shape[1] + s2.sum() * weights[4].shape[1])
        expected_sop = int(active.sum() * weights[0].shape[1] + expected_int)
        self.assertEqual(int_sop, expected_int)
        self.assertEqual(sop, expected_sop)

    def test_encoder_keeps_only_the_declared_window(self):
        x = np.array([0, 1, 33], dtype=np.int16)
        y = np.array([0, 0, 33], dtype=np.int16)
        p = np.array([0, 1, 0], dtype=np.int16)
        t = np.array([0, 100, 300_000], dtype=np.int64)
        frame, kept, valid = encode_events(x, y, p, t, 34, 34, 2, 10, 30_000)
        self.assertEqual(valid, 3)
        self.assertEqual(kept, 2)
        self.assertEqual(frame.shape, (10, 17 * 17 * 2))
        self.assertEqual(int(frame[0, 0]), 1)
        self.assertEqual(int(frame[0, 1]), 1)
        self.assertEqual(int(frame.sum()), 2)

    def test_split_is_stratified_and_disjoint(self):
        labels = np.repeat(np.arange(10), 100)
        train_idx, val_idx = stratified_split(labels, 0.10, 2026)
        self.assertEqual(len(set(train_idx).intersection(val_idx)), 0)
        self.assertEqual(len(train_idx) + len(val_idx), len(labels))
        for label in range(10):
            self.assertEqual(int(np.sum(labels[val_idx] == label)), 10)

    def test_training_does_not_read_the_held_out_rows(self):
        frames = np.zeros((6, 2, 2), dtype=np.float32)
        frames[:, :, 0] = 1.0
        labels = np.array([0, 0, 0, 1, 1, 1])
        seen = []

        class Recorder:
            def __getitem__(self, idx):
                seen.extend(np.asarray(idx).tolist())
                return frames[idx]

        weights = init_weights(2, 4, 3, 2, np.random.default_rng(0))
        index = np.array([0, 1, 2])
        adam_train(Recorder(), labels, weights, steps=1, lr=0.01, rng=np.random.default_rng(0), batch_size=2, index=index)
        self.assertTrue(set(seen).issubset({0, 1, 2}))
        self.assertGreater(len(seen), 0)


if __name__ == "__main__":
    unittest.main()
