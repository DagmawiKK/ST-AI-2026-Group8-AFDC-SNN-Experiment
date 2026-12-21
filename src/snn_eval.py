"""frozen forward models. Training and screening use the same LIF dynamics."""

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
from torch_conv import ConvLIFNet, lif_sequence

STEPS = 10


def _fanout(size, channels):
    # Number of downstream convolutional accumulates for each active input site.
    return F.conv2d(torch.ones(1, 1, size, size), torch.ones(1, 1, 3, 3), padding=1) * channels


class FashionSNN(nn.Module):
    neurons = (16 * 28 * 28, 32 * 14 * 14, 128, 10)

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.fc1 = nn.Linear(32 * 7 * 7, 128, bias=False)
        self.fc2 = nn.Linear(128, 10, bias=False)
        self.register_buffer("fmap2", _fanout(14, 32))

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

    def __init__(self, checkpoint):
        super().__init__()
        for key in ("w1", "b1", "w2", "b2", "w3", "b3"):
            self.register_buffer(key, torch.as_tensor(checkpoint[key], dtype=torch.float32))

    def project(self, x):
        return x @ self.w1 + self.b1

    def layers(self, current, theta, beta):
        fired = lif_sequence(current, beta[0], theta[0])
        yield fired, fired, 32
        fired = lif_sequence(fired @ self.w2 + self.b2, beta[1], theta[1])
        yield fired, fired, 10
        yield lif_sequence(fired @ self.w3 + self.b3, beta[2], theta[2]), None, 0


class GestureSNN(ConvLIFNet):
    def __init__(self):
        super().__init__(cin=2, classes=11, height=64, width=64)
        self.neurons = tuple(self.neuron_counts())
        for i in range(1, 4):
            self.register_buffer(f"fanout{i}", _fanout(64 >> i, 64), persistent=False)

    def project(self, x):
        frames = x.reshape(len(x) * STEPS, 64, 64, 2).permute(0, 3, 1, 2).contiguous()
        return self.bns[0](self.convs[0](frames)).reshape(len(x), STEPS, 64, 64, 64)

    def layers(self, current, theta, beta):
        n = len(current)
        for i in range(4):
            if i:
                current = self.bns[i](self.convs[i](pooled))
                current = current.reshape(n, STEPS, *current.shape[1:])
            fired = lif_sequence(current, beta[i], theta[i])
            pooled = self.pool(fired.flatten(0, 1))
            yield fired, pooled, getattr(self, f"fanout{i+1}") if i < 3 else self.hidden
        fired = lif_sequence(self.fc1(pooled.reshape(n, STEPS, -1)), beta[4], theta[4])
        yield fired, fired, self.classes
        yield lif_sequence(self.fc2(fired), beta[5], theta[5]), None, 0


def fit_logits(model, x, theta, beta):
    """Only the threshold baseline and initial Fashion training build autograd graphs."""
    for fired, _, _ in model.layers(model.project(x), theta, beta):
        pass
    return fired.sum(dim=1)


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
            self.cached = torch.cat([self.model.project(self.inputs(x)) for x in self.val[0].split(self.batch)])

    def inputs(self, x):
        return x.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def evaluate(self, theta, beta, *, test=False, cached=True):
        """Check exact attainability after every layer/batch. Never screen on test data."""
        x, labels = self.test if test else self.val
        n = len(labels)
        th, be = (torch.as_tensor(v, device=self.device, dtype=torch.float32) for v in (theta, beta))
        counts = [0] * len(self.model.neurons)
        sop = 0
        predictions = []
        layer_examples = 0
        for start in range(0, n, self.batch):
            end = min(start + self.batch, n)
            cur = self.cached[start:end] if cached and not test else self.model.project(self.inputs(x[start:end]))
            for i, (fired, active, fanout) in enumerate(self.model.layers(cur, th, be)):
                layer_examples += end - start
                counts[i] += int(torch.count_nonzero(fired))
                opportunities = STEPS * self.model.neurons[i]
                if not test and rate_impossible(counts[i], end * opportunities, n * opportunities):
                    return None, dict(examples=end, layer_examples=layer_examples, spikes=counts,
                                      rejected_layer=i + 1, status="RATE_REJECTED")
                # Only sufficient statistics are retained. Positive average-pool bins count once.
                if isinstance(fanout, int):
                    if fanout:
                        sop += int(torch.count_nonzero(active)) * fanout
                else:
                    sop += int(((active > 0) * fanout).sum(dtype=torch.float64))
            predictions.append(fired.sum(dim=1).argmax(dim=1))
        correct = int((torch.cat(predictions) == labels.to(self.device)).sum())
        rates = [c / (n * STEPS * neurons) for c, neurons in zip(counts, self.model.neurons)]
        metrics = sum(counts), correct, sop / n, rates
        return metrics, dict(examples=n, layer_examples=layer_examples, spikes=counts, correct=correct,
                             sop=sop / n, status="SCORED")


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        array = torch.as_tensor(tensor).detach().cpu().contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def load_event(name, data_dir, checkpoint, device):
    """Use the exact fit/validation indices from run_benchmark.py prepare, not test labels."""
    prefix = "dvs" if name == "dvs128" else "nmnist"
    def read(suffix):
        return np.load(Path(data_dir) / f"{prefix}_{suffix}.npy", allow_pickle=False)

    x, y = read("train_frames"), read("train_labels")
    fit, val = read("train_idx"), read("val_idx")
    xt, yt = read("test_frames"), read("test_labels")
    sizes = (967, 110, 264, 8192) if name == "dvs128" else (54001, 5999, 10000, 578)
    if (len(fit), len(val), len(yt), x.shape[-1]) != sizes or x.shape != (len(y), STEPS, sizes[-1]):
        raise ValueError(f"Unexpected {name} split sizes or frame dimensions")
    if not np.array_equal(np.sort(np.r_[fit, val]), np.arange(len(y))) or xt.shape != (len(yt), *x.shape[1:]):
        raise ValueError("Expected disjoint, exhaustive fit/validation indices and compatible test frames")
    if name == "nmnist":
        with np.load(checkpoint, allow_pickle=False) as ck:
            model = NMNIST(ck)
            theta, beta = ck["thetas"], ck["betas"]
        batch, micro = 1500, 1000
    elif name == "dvs128":
        model = GestureSNN()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
        theta = torch.stack(list(model.theta)).detach().numpy()
        beta = model.retentions().detach().numpy()
        batch, micro = 22, 5
    else:
        raise ValueError(name)

    def split(idx):
        return torch.from_numpy(x[idx]), torch.as_tensor(y[idx], dtype=torch.long)

    return Benchmark(name, model.to(device), theta.astype(float), beta.astype(float), split(fit), split(val),
                     (torch.from_numpy(xt), torch.as_tensor(yt, dtype=torch.long)), batch, micro)


def load_fashion(data_dir, checkpoint, device, *, train=False):
    """Explicit one-time training; never overwrite an existing checkpoint during resume."""
    from torchvision.datasets import FashionMNIST

    train_ds = FashionMNIST(str(data_dir), train=True, download=train)
    test_ds = FashionMNIST(str(data_dir), train=False, download=train)
    x = train_ds.data.float().unsqueeze(1) / 255
    y = train_ds.targets
    fit, val = [], []
    rng = np.random.default_rng(2026)
    for cls in range(10):
        indices = rng.permutation(np.flatnonzero(y.numpy() == cls))
        val.extend(indices[:100])
        fit.extend(indices[600:])
    torch.manual_seed(2026)
    model = FashionSNN().to(device)
    if Path(checkpoint).exists():
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    elif train:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        theta, beta = torch.ones(4, device=device), torch.full((4,), 0.8, device=device)
        for _ in range(8):
            for idx in torch.as_tensor(fit)[torch.randperm(len(fit))].split(256):
                opt.zero_grad(set_to_none=True)
                scores = fit_logits(model, x[idx].to(device), theta, beta)
                F.cross_entropy(scores, y[idx].to(device)).backward()
                opt.step()
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    else:
        raise FileNotFoundError(f"Restore {checkpoint} or explicitly enable one-time Fashion training")
    test = (test_ds.data.float().unsqueeze(1) / 255, test_ds.targets)
    return Benchmark("fmnist", model, np.ones(4), np.full(4, 0.8), (x[fit], y[fit]),
                     (x[val], y[val]), test, 250, 100)
