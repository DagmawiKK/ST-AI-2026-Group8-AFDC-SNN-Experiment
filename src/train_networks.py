"""Train one network per seed with a fixed recipe, then hand it over frozen.

The number of epochs is fixed in advance and the last epoch is kept. Neither
validation nor test clips take part in training, so the only thing the search
knows about a network is what it measures itself.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn import functional as F

from lif import adam_train, init_weights
from snn_eval import MODELS, NMNIST, fit_logits, make_benchmark

RECIPES = {
    "fmnist": dict(epochs=8, batch=256, lr=1e-3, decay=1e-4),
    "nmnist": dict(epochs=12, batch=256, lr=2e-3, decay=1e-3),
    "shd": dict(epochs=30, batch=128, lr=4e-3, decay=0.02, smoothing=0.1),
    "dvs128": dict(epochs=60, batch=8, lr=1e-3, decay=1e-4, clip=1.0),
}
FIRST_SEED = 1200  # the study's training seeds are 1200 to 1229; no search ever ran on them before
MAX_REPLACEMENTS = 5


def train_network(name, fit, seed, device):
    recipe = RECIPES[name]
    x, y = fit
    if name == "nmnist":  # the project's own NumPy trainer
        rng = np.random.default_rng(seed)
        weights, _ = adam_train(x.numpy(), y.numpy(), init_weights(578, 64, 32, 10, rng), steps=recipe["epochs"],
                                lr=recipe["lr"], rng=rng, batch_size=recipe["batch"], weight_decay=recipe["decay"])
        return NMNIST(dict(zip(("w1", "b1", "w2", "b2", "w3", "b3"), weights))).to(device)

    torch.manual_seed(seed)
    model = MODELS[name]().to(device).train()
    theta = torch.ones(len(model.neurons), device=device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=[p for p in parameters if p.ndim > 1], weight_decay=recipe["decay"]),
              dict(params=[p for p in parameters if p.ndim <= 1], weight_decay=0.0)]
    batches = -(-len(y) // recipe["batch"])
    if name == "fmnist":
        optimizer, schedule = torch.optim.Adam(groups, lr=recipe["lr"]), None
    elif name == "shd":
        optimizer = torch.optim.AdamW(groups, lr=recipe["lr"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, recipe["lr"], total_steps=recipe["epochs"] * batches, pct_start=0.15)
    else:
        optimizer = torch.optim.AdamW(groups, lr=recipe["lr"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, recipe["epochs"] * batches, eta_min=recipe["lr"] / 100)
    for _ in range(recipe["epochs"]):
        for idx in torch.randperm(len(y)).split(recipe["batch"]):
            inputs = x[idx].to(device, dtype=torch.float32)
            if name == "shd":  # small shifts in pitch and dropped inputs
                inputs = torch.roll(inputs, int(torch.randint(-4, 5, ())), dims=2)
                inputs = inputs * (torch.rand_like(inputs) > 0.1)
            loss = F.cross_entropy(fit_logits(model, inputs, theta, model.retentions()), y[idx].to(device),
                                   label_smoothing=recipe.get("smoothing", 0.0))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if "clip" in recipe:
                torch.nn.utils.clip_grad_norm_(parameters, recipe["clip"])
            optimizer.step()
            if schedule:
                schedule.step()
    return model


def restore(name, state, device):
    model = NMNIST(state) if name == "nmnist" else MODELS[name]()
    model.load_state_dict(state)
    return model.to(device)


def get_benchmark(name, splits, seed, folder, device, first_seed=FIRST_SEED):
    """Load or train the network of one seed and return (frozen benchmark, training seed).

    A network that starts outside the 2-35% firing band has no valid starting
    point for any method. It is replaced by the next training seed before any
    search runs; the training seed that was used is reported.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for attempt in range(MAX_REPLACEMENTS + 1):
        train_seed = first_seed + 1000 * attempt + seed
        path = folder / f"{name}_{train_seed}.pt"
        if path.exists():
            model = restore(name, torch.load(path, map_location="cpu", weights_only=True), device)
        else:
            print(f"{name}: training network {train_seed}", flush=True)
            clock = time.perf_counter()
            model = train_network(name, splits[0], train_seed, device)
            print(f"{name}: trained in {time.perf_counter() - clock:.0f} s", flush=True)
            partial = path.with_suffix(".tmp")
            torch.save(model.state_dict(), partial)
            partial.replace(path)
        bench = make_benchmark(name, model, splits)
        if bench.evaluate(bench.theta, bench.beta)[0] is not None:
            return bench, train_seed
        print(f"{name}: network {train_seed} starts outside the firing band and is replaced")
    raise RuntimeError(f"{name}: no usable network for seed {seed}")
