"""Tables, paired tests and figures of the ten-network benchmark (docs/analysis_plan.md)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from statsutil import holm, wilcoxon_signed_rank

DATASETS = {"nmnist": "N-MNIST", "shd": "SHD", "dvs128": "DVS128 Gesture", "fmnist": "Fashion-MNIST"}
FAMILIES = {
    "Standard methods": ("standard_de", "pso", "bo", "sg_threshold"),
    "Standard methods with our foresight": ("de_foresight", "pso_foresight"),
    "AFDC with one part taken out": ("no_foresight", "no_evolution", "count_only", "clips_only", "theta_only"),
}
LABELS = {
    "afdc": "AFDC", "standard_de": "DE", "pso": "PSO", "bo": "BO", "sg_threshold": "SG threshold",
    "de_foresight": "DE + our foresight", "pso_foresight": "PSO + our foresight",
    "no_foresight": "No foresight (first version)", "no_evolution": "No evolution (random children)",
    "count_only": "Accuracy count only", "clips_only": "Clip votes only", "theta_only": "Thresholds only",
}
TRIES = 620
NEVER = 2 * TRIES  # charged when a run never reaches the goal
ENDPOINTS = (  # (measure, name, sign that favours AFDC)
    ("tries", "Tries to goal", -1),
    ("final", "Saving on validation", 1),
    ("saved", "Saving on unseen clips", 1),
    ("lost", "Accuracy lost on unseen clips", -1),
)


def measure(row, network, goal):
    """Everything the tables need from one run, relative to the network it started from."""
    curve = np.asarray(row["curve_saving"])
    reached = np.flatnonzero(curve >= goal)
    out = dict(
        saved=100 * (1 - row["test_sop_per_sample"] / network["test_sop_per_sample"]),
        lost=100 * (network["test_acc"] - row["test_acc"]),
        final=curve[-1], at100=curve[99], at200=curve[199], average=curve.mean(),
        tries=reached[0] + 1 if len(reached) else NEVER,
        floor=row["acc_floor_held"], feasible=row["feasible"], seconds=row["elapsed_seconds"],
    )
    if "test_total_sop_per_sample" in row:
        out["total"] = 100 * (1 - row["test_total_sop_per_sample"] / network["test_total_sop_per_sample"])
    return out


def collect(name, state):
    """Return {method: {measure: array over seeds}} for the seeds that every method has finished."""
    manifest = state["manifest"]
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest["dataset"] != name or key != state["protocol_id"]:
        raise ValueError(f"{name}: results and protocol do not match")
    rows = {(r["method"], r["seed"]): r for r in state["rows"]}
    if len(rows) != len(state["rows"]):
        raise ValueError(f"{name}: duplicate runs")
    methods = manifest["methods"]
    seeds = [s for s in range(manifest["seeds"]) if all((m, s) in rows for m in methods)]
    results = {m: [] for m in methods}
    for seed in seeds:
        goal = rows["pso", seed]["curve_saving"][-1] - 1.0  # within one point of standard PSO's final saving
        for method in methods:
            row = rows[method, seed]
            if len(row["curve_saving"]) != TRIES or row["n_evals"] != TRIES:
                raise ValueError(f"{name}: {method} seed {seed} did not use {TRIES} tries")
            results[method].append(measure(row, state["networks"][str(seed)], goal))
    return seeds, {m: {k: np.array([r[k] for r in rs]) for k in rs[0]} for m, rs in results.items() if rs}


def compare(results):
    """Paired two-sided Wilcoxon tests of AFDC against every method, Holm-corrected within family and endpoint."""
    tests = {}
    for methods in FAMILIES.values():
        for key, _, sign in ENDPOINTS:
            raw = []
            for method in methods:
                diff = sign * (results["afdc"][key] - results[method][key])
                statistic, p, n = wilcoxon_signed_rank(diff, np.zeros(len(diff)))
                ranks = n * (n + 1) / 2
                raw.append(p)
                tests[method, key] = dict(wtl=(int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())),
                                          effect=1 - 2 * statistic / ranks if n else 0.0)
            for method, p in zip(methods, holm(raw)):
                tests[method, key]["p"] = p
    return tests


def print_report(name, state):
    seeds, results = collect(name, state)
    total = state["manifest"]["seeds"]
    print(f"\n## {DATASETS[name]}: {len(seeds)} of {total} networks complete\n")
    if not seeds:
        return
    networks = [state["networks"][str(s)] for s in seeds]
    print(f"Starting networks: {_mean([100 * n['test_acc'] for n in networks])} % correct on unseen clips; "
          f"training seeds {', '.join(str(n['train_seed']) for n in networks)}.\n")
    print("| Method | Energy saved % | Accuracy lost (points) | Runs losing over 1 point | Average saving during search % "
          "| Tries to goal (median) | Never reached |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for method, r in results.items():
        over = int((r["lost"] > 1 + 1e-9).sum())
        print(f"| {LABELS[method]} | {_mean(r['saved'])} | {_mean(r['lost'], 2)} | {over}/{len(seeds)} | "
              f"{_mean(r['average'])} | {np.median(r['tries']):.0f} | {int((r['tries'] == NEVER).sum())}/{len(seeds)} |")
    print(f"\nMean ± sample SD on unseen clips. Goal: within one point of standard PSO's final validation saving on the "
          f"same network; a run that never gets there is charged {NEVER} tries.\n")
    print("| Method | Saving on validation after 100 / 200 / 620 tries % | Floor held | All limits held | "
          "Worst accuracy loss | Energy saved with input layer % | Seconds per search |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for method, r in results.items():
        early = " / ".join(f"{r[k].mean():.1f}" for k in ("at100", "at200", "final"))
        with_input = _mean(r["total"]) if "total" in r else "not counted"
        print(f"| {LABELS[method]} | {early} | {int(r['floor'].sum())}/{len(seeds)} | {int(r['feasible'].sum())}/{len(seeds)} | "
              f"{r['lost'].max():.2f} | {with_input} | {r['seconds'].mean():.0f} |")
    if len(seeds) < total:
        print("\nNo significance tests until every network is complete.")
        return
    tests = compare(results)
    print("\nAFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1).\n")
    print("| Method | " + " | ".join(label for _, label, _ in ENDPOINTS) + " |")
    print("|---|" + "---:|" * len(ENDPOINTS))
    for family, methods in FAMILIES.items():
        print(f"| *{family}* |" + " |" * len(ENDPOINTS))
        for method in methods:
            cells = (tests[method, key] for key, _, _ in ENDPOINTS)
            print(f"| {LABELS[method]} | " + " | ".join(
                f"{'/'.join(map(str, c['wtl']))}, p={c['p']:.3f}, r={c['effect']:.2f}" for c in cells) + " |")


def _mean(values, digits=1):
    spread = f" ± {np.std(values, ddof=1):.{digits}f}" if len(values) > 1 else ""
    return f"{np.mean(values):.{digits}f}{spread}"


def draw_figures(states, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                         "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "pdf.fonttype": 42})
    looks = {"afdc": ("#257de0", "-", "o"), "pso": ("#f47230", "--", "s"), "standard_de": ("#00b894", ":", "^"),
             "bo": ("#f2a600", "-.", "D"), "sg_threshold": ("#ee7fac", (0, (5, 1)), "P")}
    folder.mkdir(parents=True, exist_ok=True)

    def panels(rows=1):
        return plt.subplots(rows, len(states), figsize=(3.1 * len(states), 2.7 * rows), squeeze=False, layout="constrained")

    def finish(fig, file, legend=None):
        if legend is not None:
            handles, names = legend.get_legend_handles_labels()
            fig.legend(handles, names, loc="outside lower center", ncol=min(len(names), 3 * len(states)), frameon=False)
        fig.savefig(folder / f"{file}.pdf")
        fig.savefig(folder / f"{file}.png", dpi=200)
        plt.close(fig)

    fig, axes = panels()
    for ax, (name, state) in zip(axes[0], states.items()):
        for method, (color, dash, _) in looks.items():
            curves = np.array([r["curve_saving"] for r in state["rows"] if r["method"] == method])
            ax.plot(np.arange(1, TRIES + 1), np.median(curves, axis=0), color=color, linestyle=dash, linewidth=2,
                    label=LABELS[method], zorder=3 if method == "afdc" else 2)
        ax.set(title=DATASETS[name], xlabel="Tries", xlim=(1, TRIES))
    axes[0, 0].set_ylabel("Energy saved on validation (%)\nmedian over networks")
    finish(fig, "saving_by_tries", axes[0, 0])

    fig, axes = panels()
    for ax, (name, state) in zip(axes[0], states.items()):
        _, results = collect(name, state)
        for method in ("afdc", "pso", "standard_de"):
            color, _, marker = looks[method]
            ax.scatter(results[method]["saved"], results[method]["lost"], s=42, color=color, marker=marker,
                       edgecolors="white", linewidths=1.2, label=LABELS[method])
        ax.axhline(1, color="#666666", linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
        ax.annotate("1 point", (1, 1), xycoords=("axes fraction", "data"), ha="right", va="bottom", color="#666666")
        ax.set(title=DATASETS[name], xlabel="Energy saved on unseen clips (%)")
    axes[0, 0].set_ylabel("Accuracy lost on unseen clips (points)\none mark per network")
    finish(fig, "accuracy_by_saving", axes[0, 0])

    fig, axes = panels(2)
    for column, (name, state) in enumerate(states.items()):
        rows = [r for r in state["rows"] if r["method"] == "afdc"]
        for ax, key in zip(axes[:, column], ("theta", "beta")):
            start = np.array([state["networks"][str(r["seed"])][key] for r in rows])
            change = 100 * (np.array([r[key] for r in rows]) / start - 1)
            layers = np.arange(1, change.shape[1] + 1)
            ax.axhline(0, color="#bbbbbb", linewidth=1, zorder=1)
            ax.scatter(np.tile(layers, len(rows)), change.ravel(), s=16, color=looks["afdc"][0], alpha=0.35, linewidths=0)
            ax.scatter(layers, np.median(change, axis=0), s=240, color="#191919", marker="_", linewidths=2, zorder=3)
            ax.set(xticks=layers, xlabel="Layer", xlim=(0.5, len(layers) + 0.5))
        axes[0, column].set_title(DATASETS[name])
    axes[0, 0].set_ylabel("Threshold change (%)")
    axes[1, 0].set_ylabel("Leak factor change (%)")
    finish(fig, "learned_settings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/study"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures/study"))
    args = parser.parse_args()
    states = {}
    for name in DATASETS:
        path = args.results_dir / f"{name}_results.json"
        if path.exists():
            state = json.loads(path.read_text())
            print_report(name, state)
            seeds, _ = collect(name, state)
            if seeds:  # draw finished networks only
                states[name] = dict(state, rows=[r for r in state["rows"] if r["seed"] in seeds])
    if not states:
        raise SystemExit(f"No finished networks in {args.results_dir}")
    draw_figures(states, args.fig_dir)
    print(f"\nFigures: {args.fig_dir}/")


if __name__ == "__main__":
    main()
