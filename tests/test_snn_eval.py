"""Exercise the screening and counting path without raw datasets."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lif import predict_chunk
from snn_eval import Benchmark, FashionSNN, GestureSNN, NMNIST, STEPS, calibration_clips, digest_tensors, fit_logits


class EvaluationTest(unittest.TestCase):
    def test_saturated_prefix_exits_before_next_layer_but_test_is_never_screened(self):
        model = FashionSNN()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.conv1.weight[:, 0, 1, 1] = 1

        val = torch.ones(2, 1, 28, 28), torch.tensor([0, 1])
        test = torch.zeros(2, 1, 28, 28), torch.tensor([0, 0])
        test[0][:, :, 0, :2] = 1  # Two raw spikes in a single top-left pooling bin.
        theta, beta = np.ones(4), np.full(4, 0.8)
        bench = Benchmark("fmnist", model, theta, beta, val, val, test, batch=1, microbatch=1)
        conv2_calls = []
        model.conv2.register_forward_hook(lambda *args: conv2_calls.append(1))
        metrics, work = bench.evaluate(theta, beta)
        self.assertIsNone(metrics)
        self.assertEqual(work["status"], "RATE_REJECTED")
        self.assertEqual((work["examples"], work["layer_examples"], work["rejected_layer"]), (1, 1, 1))
        self.assertEqual(conv2_calls, [])

        metrics, work = bench.evaluate(theta, beta, test=True)
        self.assertEqual(work["status"], "SCORED")
        self.assertEqual(work["spikes"], [2 * STEPS * 16 * 2, 0, 0, 0])
        self.assertEqual(metrics[1], 2)
        self.assertEqual(metrics[2], STEPS * 16 * 4 * 32)  # Corner fan-out into 32 channels.
        self.assertEqual(metrics[3], [2 / (28 * 28), 0, 0, 0])

    def test_prefix_can_recover_from_silence_or_saturation(self):
        # Identity projections transmit each binary input spike without changing its time.
        model = NMNIST(dict(w1=np.eye(64), b1=np.zeros(64), w2=np.eye(64, 32), b2=np.zeros(32),
                            w3=np.eye(32, 10), b3=np.zeros(10)))
        theta, beta = np.ones(3), np.full(3, 0.8)
        for firing_example in (0, 3):
            with self.subTest(firing_example=firing_example):
                x = torch.zeros(4, STEPS, 64)
                x[firing_example] = 1
                data = x, torch.tensor([0, 0, 1, 1])
                bench = Benchmark("nmnist", model, theta, beta, data, data, data, batch=1, microbatch=1)
                self.assertEqual(bench.val[1].tolist(), [0, 1, 0, 1])
                metrics, work = bench.evaluate(theta, beta)
                self.assertEqual(work["layer_examples"], 4 * 3)
                self.assertEqual(metrics[3], [0.25] * 3)

    def test_cached_and_uncached_nmnist_match_numpy_checkpoint(self):
        x = (np.random.default_rng(1).random((5, STEPS, 578)) < 0.05).astype(np.float32)
        state = torch.load(ROOT / "results/study/networks/nmnist_1200.pt", map_location="cpu", weights_only=True)
        model = NMNIST(state)
        weights = (*(state[k].numpy() for k in ("w1", "b1", "w2", "b2", "w3", "b3")),
                   np.full(3, 0.8, dtype=np.float32), np.ones(3, dtype=np.float32))
        beta, theta = weights[-2:]
        spikes, pred, _, internal_sop, counts, logits = predict_chunk(x, weights)
        data = torch.from_numpy(x), torch.from_numpy(pred)
        bench = Benchmark("nmnist", model, theta, beta, data, data, data, batch=2, microbatch=1)
        metrics, work = bench.evaluate(theta, beta)
        self.assertEqual((metrics, work), bench.evaluate(theta, beta, cached=False))
        self.assertEqual(metrics[:3], (spikes, len(x), internal_sop / len(x)))
        self.assertEqual(work["spikes"], list(counts))
        output = fit_logits(model, data[0], torch.from_numpy(theta), torch.from_numpy(beta))
        np.testing.assert_array_equal(output.numpy(), logits)

    def test_gesture_matches_frozen_conv_network_and_threshold_gradients_survive(self):
        model = GestureSNN()
        state = torch.load(ROOT / "results/study/networks/dvs128_1200.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        theta = torch.stack(list(model.theta)).detach().requires_grad_(True)
        beta = model.retentions().detach()
        frames = (np.random.default_rng(1).random((1, STEPS, 8192)) < 0.03).astype(np.float32)
        x, labels = torch.from_numpy(frames), torch.tensor([0])
        data = (x, labels)
        before = digest_tensors(model.state_dict().values())
        bench = Benchmark("dvs128", model, theta.detach().numpy(), beta.numpy(), data, data, data, 1, 1)
        metrics, work = bench.evaluate(theta, beta)
        self.assertEqual((metrics, work), bench.evaluate(theta, beta, cached=False))
        with torch.no_grad():
            expected, spikes = model(x.reshape(1, STEPS, 64, 64, 2).permute(0, 1, 4, 2, 3).contiguous())
        self.assertEqual(metrics[0], int(spikes.item()))
        self.assertEqual(metrics[1], int(expected.argmax(1).item() == labels.item()))
        logits = fit_logits(model, x, theta, beta)
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        F.cross_entropy(logits, labels).backward()
        self.assertTrue(torch.isfinite(theta.grad).all())
        self.assertGreater(float(theta.grad.abs().sum()), 0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))
        self.assertEqual(digest_tensors(model.state_dict().values()), before)

    def test_calibration_clips_are_all_validation_clips_and_as_many_training_clips(self):
        fit = torch.arange(100, 150).float()[:, None], torch.arange(100, 150)
        val = torch.arange(8).float()[:, None], torch.arange(8)
        x, y = calibration_clips(fit, val)
        self.assertEqual(x[:, 0].tolist(), y.tolist())  # every clip keeps its label
        self.assertEqual(y[:8].tolist(), list(range(8)))
        self.assertEqual((len(set(y.tolist())), int(y[8:].min()) >= 100), (16, True))
        self.assertTrue(torch.equal(y, calibration_clips(fit, val)[1]))


if __name__ == "__main__":
    unittest.main()
