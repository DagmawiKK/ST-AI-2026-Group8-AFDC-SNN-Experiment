"""Compare training recipes for networks 2 and 3 of DVS128, on validation people only. No search and no test clips.

    python3 src/try_recipes.py reverse people both
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from run_benchmark import make_repeatable
from snn_eval import load_splits, make_benchmark
from train_networks import STRONGER, train_network

SEED = 950  # outside the study
PEOPLE = dict(zoom=0.2, turn=10)
WIDE = dict(STRONGER["dvs128"]["model"], channels=[64, 128, 256, 256])
TRIALS = {  # what changes in the first recipe, which reached 82.4 and 84.7 %
    "reverse": dict(reverse=True),
    "people": PEOPLE,
    "both": dict(reverse=True, **PEOPLE),
    "both_long": dict(reverse=True, **PEOPLE, epochs=400),
    "both_wide": dict(reverse=True, **PEOPLE, model=WIDE),
    "both_wide_long": dict(reverse=True, **PEOPLE, model=WIDE, epochs=400),
}
GESTURES = ("clap", "right wave", "left wave", "right cw", "right ccw", "left cw", "left ccw", "arm roll", "drums", "guitar",
            "other")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trials", nargs="+", choices=TRIALS)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("results/recipes"))
    args = parser.parse_args()
    make_repeatable()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    fit, val, _ = load_splits("dvs128", args.data_dir, STRONGER["dvs128"]["model"]["steps"])
    for trial in args.trials:
        clock = time.perf_counter()
        model = train_network("dvs128", fit, SEED, device, {**STRONGER["dvs128"], **TRIALS[trial]})
        minutes = (time.perf_counter() - clock) / 60
        torch.save(model.state_dict(), args.output / f"dvs128_{trial}.pt")
        bench = make_benchmark("dvs128", model, (fit, val, fit))  # training clips in place of the test clips
        (_, right, _, rates), _ = bench.evaluate(bench.theta, bench.beta, screen=False)
        votes, labels = bench.response[0], bench.val[1].numpy()
        (_, learned, _, _), _ = bench.evaluate(bench.theta, bench.beta, test=True)
        hits = votes.argmax(axis=1) == labels
        print(f"{trial}: {100 * right / bench.n_val:.1f} % of the validation clips right, {100 * learned / len(fit[1]):.1f} % of "
              f"the training clips, firing rates {np.round(rates, 3).tolist()}, {minutes:.0f} min\n   "
              + ", ".join(f"{name} {100 * hits[labels == i].mean():.0f}" for i, name in enumerate(GESTURES)), flush=True)


if __name__ == "__main__":
    main()
