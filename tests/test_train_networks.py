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
from train_networks import RECIPES, STRONGER, _augment, _move, get_benchmark, restore, train_network

CPU = torch.device("cpu")
SHAPES = {"fmnist": ((1, 28, 28), 10), "nmnist": ((10, 578), 10), "shd": ((16, 140), 20), "dvs128": ((10, 8192), 11)}


def random_splits(name, clips=12, steps=None):
    shape, classes = SHAPES[name]
    shape = (steps, *shape[1:]) if steps else shape
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(clips, *shape, generator=generator) < 0.2).float()
    y = torch.arange(clips) % classes
    return ((x, y),) * 3


class TestTrainNetworks(unittest.TestCase):
    def test_every_network_trains_reproducibly_and_restores_exactly(self):
        for name, recipe in (*RECIPES.items(), *STRONGER.items()):
            with self.subTest(name, epochs=recipe["epochs"]), patch.dict(recipe, epochs=1, batch=6):
                splits = random_splits(name, steps=recipe.get("model", {}).get("steps"))
                nets = [train_network(name, splits[0], seed, CPU, recipe) for seed in (1, 1, 2)]
                states = [digest_tensors(n.state_dict().values()) for n in nets]
                self.assertEqual(states[0], states[1])
                self.assertNotEqual(states[0], states[2])
                bench = make_benchmark(name, nets[0], splits)
                copy = make_benchmark(name, restore(name, nets[0].state_dict(), CPU, recipe), splits)
                self.assertFalse(bench.model.training)
                self.assertEqual(len(bench.beta), len(bench.model.neurons))
                answers = [b.evaluate(b.theta, b.beta, test=True)[0] for b in (bench, copy)]
                self.assertEqual(*answers)

    def test_mirrored_gestures_change_the_arm_and_the_direction(self):
        clips = torch.zeros(64, 16, 64, 64, 2)
        clips[:, 3, 30, 10, 1] = 1.0  # one event left of the middle
        x, y = _augment("dvs128", clips.reshape(64, 16, 8192), torch.full((64,), 3), dict(shift=0))  # right hand, clockwise
        x = x.reshape(clips.shape)
        self.assertEqual(set(y.tolist()), {3, 6})  # 6: left hand, counter-clockwise
        for clip, label in zip(x, y):
            self.assertEqual(clip.nonzero().tolist(), [[3, 30, 53 if label == 6 else 10, 1]])
        x, y = _augment("dvs128", clips.reshape(64, 16, 8192), torch.full((64,), 0), dict(shift=6))
        self.assertEqual((float(x.sum()), set(y.tolist())), (64.0, {0}))  # shifted, nothing lost, clapping stays clapping

    def test_a_reversed_recording_changes_direction_and_polarity_but_not_the_arm(self):
        clips = torch.zeros(64, 16, 64, 64, 2)
        clips[:, 3, 30, 32, 1] = 1.0
        x, y = _augment("dvs128", clips.reshape(64, 16, 8192), torch.full((64,), 3), dict(shift=0, reverse=True))
        places = {(int(label), *clip.nonzero()[0].tolist()) for clip, label in zip(x.reshape(clips.shape), y)}
        self.assertEqual(places, {(3, 3, 30, 32, 1), (6, 3, 30, 31, 1), (4, 12, 30, 32, 0), (5, 12, 30, 31, 0)})

    def test_zoom_turn_and_shift_keep_the_clip_when_they_are_zero_and_move_it_otherwise(self):
        images = torch.rand(4, 6, 64, 64)
        self.assertTrue(torch.equal(_move(images, dict(zoom=0.0, turn=0.0, shift=0)), images))
        moved = _move(images, dict(zoom=0.2, turn=10, shift=6))
        self.assertEqual(moved.shape, images.shape)
        self.assertFalse(any(torch.equal(a, b) for a, b in zip(moved, images)))

    def test_a_network_outside_the_firing_band_is_replaced_and_a_good_one_is_reused(self):
        splits = random_splits("nmnist")
        trained = []

        def train(name, fit, seed, device, recipe):
            trained.append(seed)
            sizes = (578, 64, 32, 10)
            drive = -1.0 if seed == 1200 else 0.25  # silent, or every neuron fires once in ten steps
            state = {f"w{i + 1}": np.zeros(sizes[i:i + 2]) for i in range(3)}
            return NMNIST({**state, **{f"b{i + 1}": np.full(sizes[i + 1], drive) for i in range(3)}})

        with tempfile.TemporaryDirectory() as folder, patch("train_networks.train_network", side_effect=train):
            first, seed = get_benchmark("nmnist", splits, 1200, Path(folder), CPU, RECIPES["nmnist"])
            again, same = get_benchmark("nmnist", splits, 1200, Path(folder), CPU, RECIPES["nmnist"])
        self.assertEqual((seed, same), (2200, 2200))
        self.assertEqual(trained, [1200, 2200])
        self.assertEqual(first.evaluate(first.theta, first.beta), again.evaluate(again.theta, again.beta))


if __name__ == "__main__":
    unittest.main()
