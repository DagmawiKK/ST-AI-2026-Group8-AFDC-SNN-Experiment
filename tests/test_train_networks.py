"""Training, restoring and replacing networks, on random inputs only."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snn_eval import NMNIST, digest_tensors, make_benchmark
from train_networks import RECIPES, get_benchmark, restore, train_network

CPU = torch.device("cpu")
SHAPES = {"fmnist": ((1, 28, 28), 10), "nmnist": ((10, 578), 10), "shd": ((16, 140), 20), "dvs128": ((10, 8192), 11)}


def random_splits(name, clips=12):
    shape, classes = SHAPES[name]
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(clips, *shape, generator=generator) < 0.2).float()
    y = torch.arange(clips) % classes
    return ((x, y),) * 3


class TestTrainNetworks(unittest.TestCase):
    def test_every_network_trains_reproducibly_and_restores_exactly(self):
        for name in SHAPES:
            with self.subTest(name), patch.dict(RECIPES[name], epochs=1, batch=6):
                splits = random_splits(name)
                nets = [train_network(name, splits[0], seed, CPU) for seed in (1, 1, 2)]
                states = [digest_tensors(n.state_dict().values()) for n in nets]
                self.assertEqual(states[0], states[1])
                self.assertNotEqual(states[0], states[2])
                bench = make_benchmark(name, nets[0], splits)
                copy = make_benchmark(name, restore(name, nets[0].state_dict(), CPU), splits)
                self.assertFalse(bench.model.training)
                self.assertEqual(len(bench.beta), len(bench.model.neurons))
                answers = [b.evaluate(b.theta, b.beta, test=True)[0] for b in (bench, copy)]
                self.assertEqual(*answers)

    def test_a_network_outside_the_firing_band_is_replaced_and_a_good_one_is_reused(self):
        splits = random_splits("nmnist")
        trained = []

        def train(name, fit, seed, device):
            trained.append(seed)
            sizes = (578, 64, 32, 10)
            drive = -1.0 if seed == 1200 else 0.25  # silent, or every neuron fires once in ten steps
            state = {f"w{i + 1}": np.zeros(sizes[i:i + 2]) for i in range(3)}
            return NMNIST({**state, **{f"b{i + 1}": np.full(sizes[i + 1], drive) for i in range(3)}})

        with tempfile.TemporaryDirectory() as folder, patch("train_networks.train_network", side_effect=train):
            first, seed = get_benchmark("nmnist", splits, 1200, Path(folder), CPU)
            again, same = get_benchmark("nmnist", splits, 1200, Path(folder), CPU)
        self.assertEqual((seed, same), (2200, 2200))
        self.assertEqual(trained, [1200, 2200])
        self.assertEqual(first.evaluate(first.theta, first.beta), again.evaluate(again.theta, again.beta))


if __name__ == "__main__":
    unittest.main()
