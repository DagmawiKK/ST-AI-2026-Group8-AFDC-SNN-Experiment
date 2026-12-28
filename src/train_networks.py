"""Train the networks of a dataset with fixed recipes, then hand them over frozen.

The number of epochs is fixed in advance and the last epoch is kept. Neither
validation nor test clips take part in training, so the only thing the search
knows about a network is what it measures itself.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from lif import adam_train, init_weights
from snn_eval import MODELS, NMNIST, calibration_clips, class_scores, make_benchmark

RECIPES = {
    "fmnist": dict(epochs=8, batch=256, lr=1e-3, decay=1e-4),
    "nmnist": dict(epochs=12, batch=256, lr=2e-3, decay=1e-3),
    "shd": dict(epochs=30, batch=128, lr=4e-3, decay=0.02, smoothing=0.1),
    "dvs128": dict(epochs=60, batch=8, lr=1e-3, decay=1e-4, clip=1.0),
}
# Networks 2 and 3. Clips are shifted by a few pixels and mirrored at random, and firing rates near the edge of the
# allowed band cost extra. DVS128 also gets 16 time bins, wider deep layers, ten output neurons per class, and clips that
# are zoomed (up to 20 %), turned (up to 10 degrees) and played backwards. This recipe was the best of five on validation;
# its networks have their own training seeds, 1211 and 1212 (docs/analysis_plan.md).
STRONGER = {
    "fmnist": dict(epochs=40, batch=256, lr=2e-3, decay=1e-3, shift=2, rates=(0.04, 0.30)),
    "dvs128": dict(first_seed=1210, epochs=400, batch=16, lr=1e-3, decay=0.01, clip=1.0, smoothing=0.1, shift=6, zoom=0.2,
                   turn=10, reverse=True, rates=(0.04, 0.30),
                   model=dict(steps=16, channels=[32, 64, 128, 256], votes=10)),
}
TARGET = {"nmnist": 0.90, "fmnist": 0.90}  # least validation accuracy of networks 2 and 3; none for SHD and DVS128
MIRRORED = [0, 2, 1, 6, 5, 4, 3, 7, 8, 9, 10]  # DVS128 gestures in a mirror: left and right arm change places
REVERSED = [0, 1, 2, 4, 3, 6, 5, 7, 8, 9, 10]  # and played backwards: clockwise circles become counter-clockwise
TRAIN_SEED = 1200  # the study's networks (1200, 1201, 1202); no search ever ran on them before
MAX_REPLACEMENTS = 5


def recipe_of(name, network):
    recipe = RECIPES[name] if network == 1 else STRONGER.get(name, RECIPES[name])
    return dict(recipe, first_seed=947) if (name, network) == ("dvs128", 4) else recipe  # training seed 950


def _augment(name, x, y, recipe):
    """Small random changes, so that the network cannot learn the training clips by heart."""
    if name == "shd":  # small shifts in pitch and dropped inputs
        x = torch.roll(x, int(torch.randint(-4, 5, ())), dims=2)
        return x * (torch.rand_like(x) > 0.1), y
    if "shift" not in recipe:
        return x, y
    if name == "dvs128":
        return _augment_gestures(x, y, recipe)
    mirror = torch.rand(len(x), device="cpu") < 0.5
    x = torch.where(mirror.to(x.device).reshape(-1, 1, 1, 1), x.flip(-1), x)
    right, down = torch.randint(-recipe["shift"], recipe["shift"] + 1, (2,)).tolist()
    return F.pad(x, (right, -right, down, -down)), y


def _augment_gestures(x, y, recipe):
    """People differ in size, posture and place: every clip gets its own zoom, turn and shift."""
    images = x.reshape(len(x), -1, 64, 64, 2).movedim(-1, 2)  # clips, time steps, polarities, height, width

    def half_of_them(changed, labels):
        chosen = torch.rand(len(x), device="cpu") < 0.5
        return (torch.where(chosen.to(x.device).reshape(-1, 1, 1, 1, 1), changed, images),
                torch.where(chosen, torch.tensor(labels)[y], y))

    images, y = half_of_them(images.flip(-1), MIRRORED)
    if recipe.get("reverse"):  # backwards in time, brighter becomes darker: the polarities change places
        images, y = half_of_them(images.flip(1, 2), REVERSED)
    turn, zoom, right, down = 2 * torch.rand(4, len(x), device="cpu") - 1
    turn, zoom = turn * math.radians(recipe.get("turn", 0)), 1 + zoom * recipe.get("zoom", 0)
    right, down = (move * recipe["shift"] * 2 / 64 for move in (right, down))  # the sampling grid runs from -1 to 1
    rows = (torch.stack([zoom * turn.cos(), -zoom * turn.sin(), right], dim=1),
            torch.stack([zoom * turn.sin(), zoom * turn.cos(), down], dim=1))
    flat = images.flatten(1, 2)
    grid = F.affine_grid(torch.stack(rows, dim=1).to(x.device), flat.shape, align_corners=False)
    images = F.grid_sample(flat, grid, mode="nearest", align_corners=False).reshape(images.shape)
    return images.movedim(2, -1).reshape(x.shape), y


def train_network(name, fit, seed, device, recipe):
    x, y = fit
    if name == "nmnist":  # the project's own NumPy trainer
        rng = np.random.default_rng(seed)
        weights, _ = adam_train(x.numpy(), y.numpy(), init_weights(578, 64, 32, 10, rng), steps=recipe["epochs"],
                                lr=recipe["lr"], rng=rng, batch_size=recipe["batch"], weight_decay=recipe["decay"])
        return NMNIST(dict(zip(("w1", "b1", "w2", "b2", "w3", "b3"), weights))).to(device)

    torch.manual_seed(seed)
    model = MODELS[name](**recipe.get("model", {})).to(device).train()
    theta = torch.ones(len(model.neurons), device=device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [dict(params=[p for p in parameters if p.ndim > 1], weight_decay=recipe["decay"]),
              dict(params=[p for p in parameters if p.ndim <= 1], weight_decay=0.0)]
    batches = -(-len(y) // recipe["batch"])
    if recipe is RECIPES["fmnist"]:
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
            inputs, labels = _augment(name, x[idx].to(device, dtype=torch.float32), y[idx], recipe)
            fired = [spikes for spikes, _, _ in model.layers(model.project(inputs), theta, model.retentions())]
            loss = F.cross_entropy(class_scores(model, fired[-1]), labels.to(device),
                                   label_smoothing=recipe.get("smoothing", 0.0))
            if "rates" in recipe:
                low, high = recipe["rates"]
                rates = torch.stack([spikes.mean() for spikes in fired])
                loss = loss + 10 * (F.relu(low - rates) + F.relu(rates - high)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if "clip" in recipe:
                torch.nn.utils.clip_grad_norm_(parameters, recipe["clip"])
            optimizer.step()
            if schedule:
                schedule.step()
    return model


def restore(name, state, device, recipe):
    model = NMNIST(state) if name == "nmnist" else MODELS[name](**recipe.get("model", {}))
    model.load_state_dict(state)
    return model.to(device)


def get_benchmark(name, splits, train_seed, folder, device, recipe):
    """Load or train one network of a dataset and return (frozen benchmark, training seed).

    A network that starts outside the 2-35% firing band has no valid starting
    point for any method. It is replaced by the training seed 1000 higher
    before any search runs; the training seed that was used is reported.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for seed in range(train_seed, train_seed + 1000 * (MAX_REPLACEMENTS + 1), 1000):
        path = folder / f"{name}_{seed}.pt"
        if path.exists():
            model = restore(name, torch.load(path, map_location="cpu", weights_only=True), device, recipe)
        else:
            print(f"{name}: training network {seed}", flush=True)
            clock = time.perf_counter()
            model = train_network(name, splits[0], seed, device, recipe)
            print(f"{name}: trained in {time.perf_counter() - clock:.0f} s", flush=True)
            partial = path.with_suffix(".tmp")
            torch.save(model.state_dict(), partial)
            partial.replace(path)
        fit, val, test = splits
        checked = make_benchmark(name, model, splits)
        start = checked.evaluate(checked.theta, checked.beta)[0]
        del checked  # its GPU memory is needed for the calibration clips
        torch.cuda.empty_cache()
        if start is not None:
            bench = make_benchmark(name, model, (fit, calibration_clips(fit, val), test))
            bench.validation_acc = start[1] / len(val[1])
            if bench.evaluate(bench.theta, bench.beta)[0] is not None:
                return bench, seed
        print(f"{name}: network {seed} starts outside the firing band and is replaced")
    raise RuntimeError(f"{name}: no usable network")
