"""Spiking models, fixed data splits and the frozen evaluator. Training and screening share the LIF dynamics."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from afdc_optimizer import rate_impossible
from torch_conv import ConvLIFNet, HardSpike, lif_sequence

STEPS = 10
# Clips per forward pass, and per gradient microbatch in the threshold baseline.
BATCHES = {"fmnist": (250, 100), "nmnist": (1500, 1000), "shd": (500, 500), "dvs128": (24, 6)}


def _fanout(size, channels):
    # Number of downstream convolutional accumulates for each active input site.
    return F.conv2d(torch.ones(1, 1, size, size), torch.ones(1, 1, 3, 3), padding=1) * channels


class FashionSNN(nn.Module):
    neurons = (16 * 28 * 28, 32 * 14 * 14, 128, 10)
    classes, steps = 10, STEPS
    input_fanout = None  # Real-valued pixels: the first projection multiplies, it does not count as SOPs.

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.fc1 = nn.Linear(32 * 7 * 7, 128, bias=False)
        self.fc2 = nn.Linear(128, 10, bias=False)
        self.register_buffer("fmap2", _fanout(14, 32))

    def retentions(self):
        return self.conv1.weight.new_full((4,), 0.8)

    def project(self, x):
        return self.conv1(x)

    def layers(self, current, theta, beta):
        # Yield raw firing, downstream activity, and fan-out. Rates are pre-pool.
        n = len(current)
        fired = lif_sequence(current[:, None].expand(-1, STEPS, -1, -1, -1), beta[0], theta[0])
        pooled = F.avg_pool2d(fired.flatten(0, 1), 2)
        yield fired, pooled, self.fmap2
        fired = lif_sequence(self.conv2(pooled).reshape(n, STEPS, 32, 14, 14), beta[1], theta[1])
        pooled = F.avg_pool2d(fired.flatten(0, 1), 2).reshape(n, STEPS, -1)
        yield fired, pooled, 128
        fired = lif_sequence(self.fc1(pooled), beta[2], theta[2])
        yield fired, fired, 10
        yield lif_sequence(self.fc2(fired), beta[3], theta[3]), None, 0


class NMNIST(nn.Module):
    neurons = (64, 32, 10)
    classes, steps = 10, STEPS
    input_fanout = 64

    def __init__(self, checkpoint):
        super().__init__()
        for key in ("w1", "b1", "w2", "b2", "w3", "b3"):
            self.register_buffer(key, torch.as_tensor(checkpoint[key], dtype=torch.float32))

    def retentions(self):
        return self.w1.new_full((3,), 0.8)

    def project(self, x):
        return x @ self.w1 + self.b1

    def layers(self, current, theta, beta):
        fired = lif_sequence(current, beta[0], theta[0])
        yield fired, fired, 32
        fired = lif_sequence(fired @ self.w2 + self.b2, beta[1], theta[1])
        yield fired, fired, 10
        yield lif_sequence(fired @ self.w3 + self.b3, beta[2], theta[2]), None, 0


class SpeechSNN(nn.Module):
    """Spiking Heidelberg Digits: 140 pooled channels, 16 time steps, five output neurons vote per class."""

    neurons = (256, 256, 128, 100)
    classes, steps = 20, 16
    input_fanout = 256

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(a, b, bias=False), nn.BatchNorm1d(b))
            for a, b in zip((140, *self.neurons), self.neurons)
        )
        self.leak_raw = nn.Parameter(torch.full((4,), 1.4))
        self.drop = nn.Dropout(0.3)

    def retentions(self):
        return torch.sigmoid(self.leak_raw)

    def current(self, x, i):
        return self.blocks[i](x.flatten(0, 1)).unflatten(0, x.shape[:2])

    def project(self, x):
        return self.current(x, 0)

    def layers(self, current, theta, beta):
        for i in range(4):
            if i:
                current = self.current(self.drop(fired), i)
            fired = lif_sequence(current, beta[i], theta[i])
            yield fired, fired if i < 3 else None, self.neurons[i + 1] if i < 3 else 0


class GestureSNN(ConvLIFNet):
    """Networks 2 and 3 of the study use more time steps, wider deep layers and several output neurons per class."""

    def __init__(self, steps=STEPS, channels=64, votes=1):
        super().__init__(cin=2, classes=11 * votes, height=64, width=64, channels=channels)
        self.steps, self.outputs, self.classes = steps, 11 * votes, 11
        self.neurons = (*self.neuron_counts()[:-1], self.outputs)
        for i in range(1, 4):
            self.register_buffer(f"fanout{i}", _fanout(64 >> i, self.channels[i]), persistent=False)
        self.input_fanout = _fanout(64, self.channels[0]).reshape(-1, 1).expand(-1, 2).reshape(-1)

    def project(self, x):
        frames = x.reshape(len(x) * self.steps, 64, 64, 2).permute(0, 3, 1, 2).contiguous()
        return self.bns[0](self.convs[0](frames)).unflatten(0, (len(x), self.steps))

    def layers(self, current, theta, beta):
        n = len(current)
        for i in range(4):
            if i:
                current = self.bns[i](self.convs[i](pooled))
                current = current.reshape(n, self.steps, *current.shape[1:])
            fired = lif_sequence(current, beta[i], theta[i])
            pooled = self.pool(fired.flatten(0, 1))
            yield fired, pooled, getattr(self, f"fanout{i+1}") if i < 3 else self.hidden
        fired = lif_sequence(self.fc1(self.drop(pooled.reshape(n, self.steps, -1))), beta[4], theta[4])
        yield fired, fired, self.outputs
        yield lif_sequence(self.fc2(fired), beta[5], theta[5]), None, 0


MODELS = {"fmnist": FashionSNN, "nmnist": NMNIST, "shd": SpeechSNN, "dvs128": GestureSNN}


def class_scores(model, fired):
    """Output spikes summed over time, averaged over the neurons that vote for one class."""
    return fired.sum(dim=1).unflatten(1, (model.classes, -1)).mean(dim=-1)


def fit_logits(model, x, theta, beta):
    """Only network training and the threshold baseline build autograd graphs."""
    for fired, _, _ in model.layers(model.project(x), theta, beta):
        pass
    return class_scores(model, fired)


def _balanced_indices(labels):
    groups = [torch.where(labels == c)[0].tolist() for c in labels.unique()]
    return [i for row in zip_longest(*groups) for i in row if i is not None]


@dataclass
class Benchmark:
    name: str
    model: nn.Module
    theta: np.ndarray
    beta: np.ndarray
    fit: tuple
    val: tuple
    test: tuple
    batch: int
    microbatch: int
    validation_acc: float | None = None  # of the trained network, on the validation clips alone

    def __post_init__(self):
        self.model.eval().requires_grad_(False)
        self.device = next(iter(self.model.state_dict().values())).device
        if len(self.model.neurons) != len(self.theta) or len(self.theta) != len(self.beta):
            raise ValueError("Expected one threshold and retention per layer")
        # Each prefix interleaves classes, even if storage is grouped by label.
        order = _balanced_indices(self.val[1])
        self.val = tuple(t[order] for t in self.val)
        self.n_val = len(order)
        with torch.no_grad():
            parts = (self.model.project(self.inputs(x)) for x in self.val[0].split(self.batch))
            for i, part in enumerate(parts):  # filled in place: on DVS128 a second copy would cost 2 GB of GPU memory
                if i == 0:
                    self.cached = part.new_empty((self.n_val, *part.shape[1:]))
                self.cached[i * self.batch:i * self.batch + len(part)] = part

    def inputs(self, x):
        return x.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def evaluate(self, theta, beta, *, test=False, cached=True, screen=True):
        """Check exact attainability after every layer/batch. Never screen on test data.

        A scored validation run leaves the class votes of every clip and the SOPs of every layer in `response`.
        """
        x, labels = self.test if test else self.val
        n = len(labels)
        th, be = (torch.as_tensor(v, device=self.device, dtype=torch.float32) for v in (theta, beta))
        counts = [0] * len(self.model.neurons)
        layer_sop = [0] * len(self.model.neurons)
        votes = []
        layer_examples = 0
        steps = self.model.steps
        for start in range(0, n, self.batch):
            end = min(start + self.batch, n)
            cur = self.cached[start:end] if cached and not test else self.model.project(self.inputs(x[start:end]))
            for i, (fired, active, fanout) in enumerate(self.model.layers(cur, th, be)):
                layer_examples += end - start
                counts[i] += int(torch.count_nonzero(fired))
                opportunities = steps * self.model.neurons[i]
                if screen and not test and rate_impossible(counts[i], end * opportunities, n * opportunities):
                    return None, dict(examples=end, layer_examples=layer_examples, spikes=counts,
                                      rejected_layer=i + 1, status="RATE_REJECTED")
                # Only sufficient statistics are retained. Positive average-pool bins count once.
                if isinstance(fanout, int):
                    if fanout:
                        layer_sop[i] += int(torch.count_nonzero(active)) * fanout
                else:
                    layer_sop[i] += int(((active > 0) * fanout).sum(dtype=torch.float64))
            votes.append(class_scores(self.model, fired))
        votes, sop = torch.cat(votes), sum(layer_sop)
        correct = int((votes.argmax(dim=1) == labels.to(self.device)).sum())
        if not test:
            self.response = votes.cpu().numpy(), np.array(layer_sop) / n
        rates = [c / (n * steps * neurons) for c, neurons in zip(counts, self.model.neurons)]
        metrics = sum(counts), correct, sop / n, rates
        return metrics, dict(examples=n, layer_examples=layer_examples, spikes=counts, correct=correct,
                             sop=sop / n, status="SCORED")

    @torch.no_grad()
    def potentials(self, clips=1000):
        """Membrane potentials of the trained network on training clips, without their labels.

        Returns a function: for a share, the potential that this share of all neurons and time steps exceeds, per layer.
        """
        chosen = torch.from_numpy(np.random.default_rng(0).permutation(len(self.fit[0]))[:clips])
        theta, beta = (torch.as_tensor(v, device=self.device, dtype=torch.float32) for v in (self.theta, self.beta))
        seen, layers = [], [[] for _ in self.theta]
        HardSpike.watch = lambda v: seen.append(v.flatten()[::max(1, v.numel() // 20_000)].cpu())
        try:
            for part in chosen.split(self.batch):
                current = self.model.project(self.inputs(self.fit[0][part]))
                for i, _ in enumerate(self.model.layers(current, theta, beta)):
                    layers[i] += seen
                    seen.clear()
        finally:
            HardSpike.watch = None
        levels = [torch.cat(values).sort().values.numpy() for values in layers]
        return lambda share: np.array([v[int((1 - share) * (len(v) - 1))] for v in levels], dtype=float)


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = torch.as_tensor(tensor).detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def calibration_clips(fit, val):
    """The clips on which every try is measured: all validation clips and as many training clips, drawn once.

    The trained network knows its training clips, so a setting that damages it shows there first. Validation clips alone
    let gains by luck on some clips hide losses on others.
    """
    drawn = torch.from_numpy(np.random.default_rng(0).permutation(len(fit[0]))[:len(val[0])])
    return tuple(torch.cat([v, f[drawn]]) for v, f in zip(val, fit))


def make_benchmark(name, model, splits):
    """Freeze a trained network at its own starting point: threshold 1 and its trained leak in every layer."""
    beta = model.retentions().detach().cpu().numpy().astype(float)
    return Benchmark(name, model, np.ones(len(beta)), beta, *splits, *BATCHES[name])


def load_splits(name, data_dir, steps=STEPS):
    """Fixed (fit, val, test) tensors. Test labels never reach training or a search. `steps`: time bins of DVS128."""
    folder = Path(data_dir)
    if name == "fmnist":
        x, y, xt, yt = _fashion(folder)
        fit, val = [], []
        rng = np.random.default_rng(2026)
        for cls in range(10):
            indices = rng.permutation(np.flatnonzero(y == cls))
            val.extend(indices[:100])
            fit.extend(indices[600:])
    elif name in ("shd", "dvs128"):
        file = f"{name}.npz" if steps == STEPS else f"{name}_{steps}.npz"
        with np.load(folder / file, allow_pickle=False) as data:
            x, y, part = np.log1p(data["counts"].astype(np.float32)), data["y"], data["part"]
        fit, val, test = (np.flatnonzero(part == p) for p in ("fit", "val", "test"))
        xt, yt = x[test], y[test]
    else:
        x, y, fit, val, xt, yt = (
            np.load(folder / f"nmnist_{part}.npy", allow_pickle=False)
            for part in ("train_frames", "train_labels", "train_idx", "val_idx", "test_frames", "test_labels")
        )
        if not np.array_equal(np.sort(np.r_[fit, val]), np.arange(len(y))):
            raise ValueError("Expected disjoint, exhaustive fit/validation indices")
    expected = {"fmnist": (54000, 1000, 10000, (1, 28, 28)), "nmnist": (54001, 5999, 10000, (STEPS, 578)),
                "shd": (6150, 2006, 1840, (16, 140)), "dvs128": (960, 216, 288, (steps, 8192))}[name]
    if (len(fit), len(val), len(yt), x.shape[1:]) != expected or xt.shape != (len(yt), *expected[-1]):
        raise ValueError(f"Unexpected {name} split sizes or frame dimensions")

    def pair(inputs, labels):
        return torch.from_numpy(inputs), torch.as_tensor(labels, dtype=torch.long)

    return pair(x[fit], y[fit]), pair(x[val], y[val]), pair(xt, yt)


def _fashion(folder):
    from torchvision.datasets import FashionMNIST

    arrays = []
    for train in (True, False):
        data = FashionMNIST(str(folder), train=train, download=True)  # downloads only if missing
        arrays += [data.data.float().unsqueeze(1).numpy() / 255, data.targets.numpy()]
    return arrays
