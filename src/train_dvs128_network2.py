"""Train network 2 of DVS128 Gesture, which has a recipe of its own, and save it for the searches.

    python3 src/train_dvs128_network2.py [DATA_FOLDER]

The network sees 16 time bins and trains for 400 epochs. Clips are mirrored, played backwards, zoomed, turned and shifted
at random. The last epoch is kept; validation and test clips take no part.
"""

import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

import train_networks
from run_benchmark import make_repeatable
from snn_eval import load_splits

ROOT = Path(__file__).resolve().parent.parent
SEED = 950
RECIPE = dict(train_networks.STRONGER["dvs128"], epochs=400, reverse=True, zoom=0.2, turn=10)
MIRRORED = train_networks.MIRRORED["dvs128"]
REVERSED = [0, 1, 2, 4, 3, 6, 5, 7, 8, 9, 10]  # played backwards, clockwise circles become counter-clockwise


def augment(name, x, y, recipe):
    """Random changes of every training clip, in place of the smaller ones in train_networks."""
    images = x.reshape(len(x), -1, 64, 64, 2).movedim(-1, 2)  # clips, time steps, polarities, height, width

    def half_of_them(changed, labels):
        chosen = torch.rand(len(x), device="cpu") < 0.5
        return (torch.where(chosen.to(x.device).reshape(-1, 1, 1, 1, 1), changed, images),
                torch.where(chosen, torch.tensor(labels)[y], y))

    images, y = half_of_them(images.flip(-1), MIRRORED)
    images, y = half_of_them(images.flip(1, 2), REVERSED)  # backwards in time, brighter becomes darker
    # People differ in size, posture and place: every clip gets its own zoom, turn and shift.
    turn, zoom, right, down = 2 * torch.rand(4, len(x), device="cpu") - 1
    turn, zoom = turn * recipe["turn"] * math.pi / 180, 1 + zoom * recipe["zoom"]
    right, down = (move * recipe["shift"] * 2 / 64 for move in (right, down))  # the sampling grid runs from -1 to 1
    rows = (torch.stack([zoom * turn.cos(), -zoom * turn.sin(), right], dim=1),
            torch.stack([zoom * turn.sin(), zoom * turn.cos(), down], dim=1))
    flat = images.flatten(1, 2)
    grid = F.affine_grid(torch.stack(rows, dim=1).to(x.device), flat.shape, align_corners=False)
    images = F.grid_sample(flat, grid, mode="nearest", align_corners=False).reshape(images.shape)
    return images.movedim(2, -1).reshape(x.shape), y


def train(fit, device, recipe=RECIPE):
    train_networks._augment = augment
    return train_networks.train_network("dvs128", fit, SEED, device, recipe)


if __name__ == "__main__":
    path = ROOT / "results" / "study" / "networks" / f"dvs128_{SEED}.pt"
    if path.exists():
        raise SystemExit(f"{path} exists. Move it away to train the network again")
    make_repeatable()
    fit, _, _ = load_splits("dvs128", sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "processed", RECIPE["model"]["steps"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(train(fit, torch.device("cuda" if torch.cuda.is_available() else "cpu")).state_dict(), path)
    print("Saved", path)
