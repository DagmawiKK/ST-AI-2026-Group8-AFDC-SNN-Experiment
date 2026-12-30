"""Tables, paired tests and figures of the benchmark."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from statsutil import holm, wilcoxon_signed_rank
from study_plan import DATASETS, DETERMINISTIC, FAMILIES, LABELS, parts

# Fashion-MNIST: the first layer multiplies the pixels by its weights once per image, 82 x 82 x 16 times. One
# multiply-and-add costs 4.6 pJ against 0.9 pJ for one SOP (45 nm; Horowitz 2014, doi:10.1109/ISSCC.2014.6757323).
FASHION_INPUT = 82 * 82 * 16 * 4.6 / 0.9
EARLY = (100, 200)  # tries after which the saving is reported besides the final one
ENDPOINTS = (  # (measure, name, sign that favours AFDC)
    ("tries", "Tries to goal", -1),
    ("final", "Saving on calibration clips", 1),
    ("saved", "Saving on unseen clips", 1),
    ("lost", "Accuracy lost on unseen clips", -1),
)


def load_states(name, folder):
    """The results files that exist for one dataset, by the label of their part."""
    paths = {part.label: folder / f"{part.file(name)}_results.json" for part in parts(name)}
    return {label: json.loads(path.read_text()) for label, path in paths.items() if path.exists()}


def measure(row, network, goal, input_sop):
    """Everything the tables need from one run, relative to the network it started from."""
    curve = np.asarray(row["curve_saving"])
    reached = np.flatnonzero(curve >= goal)
    sop, start = row["test_sop_per_sample"], network["test_sop_per_sample"]
    return dict(
        saved=100 * (1 - sop / start), total=100 * (1 - (sop + input_sop) / (start + input_sop)),
        lost=100 * (network["test_acc"] - row["test_acc"]),
        final=curve[-1], early=[curve[min(t, len(curve)) - 1] for t in EARLY], average=curve.mean(),
        tries=reached[0] + 1 if len(reached) else 2 * len(curve),
        floor=row["acc_floor_held"], feasible=row["feasible"], seconds=row["elapsed_seconds"],
    )


def tries_per_run(state):
    config = state["manifest"]["config"]
    return config["n_agents"] * (config["n_generations"] + 1)


def goals(state):
    """The goal of every seed: within one point of the final saving of standard PSO with the same seed."""
    return {row["seed"]: row["curve_saving"][-1] - 1.0 for row in state["rows"] if row["method"] == "pso"}


def collect(name, state, goal=None):
    """Return {method: {measure: array over seeds}} for the methods that have finished all their planned searches."""
    manifest, network, goal = state["manifest"], state["network"], goal or goals(state)
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest["dataset"] != name or key != state["protocol_id"]:
        raise ValueError(f"{name}: results and protocol do not match")
    rows = {(r["method"], r["seed"]): r for r in state["rows"]}
    if len(rows) != len(state["rows"]):
        raise ValueError(f"{name}: duplicate runs")
    seeds, tries = range(state["planned_seeds"]), tries_per_run(state)
    for method in DETERMINISTIC:
        if (method, 0) in rows:
            rows.update({(method, seed): rows[method, 0] for seed in seeds})
    if not set(seeds) <= set(goal):
        return {}
    input_sop = FASHION_INPUT if name == "fmnist" else network["test_total_sop_per_sample"] - network["test_sop_per_sample"]
    results = {}
    for method in manifest["methods"]:
        runs = [rows[method, seed] for seed in seeds if (method, seed) in rows]
        for row in runs:
            if len(row["curve_saving"]) != tries or (row["n_evals"] != tries and method not in DETERMINISTIC):
                raise ValueError(f"{name}: {method} seed {row['seed']} did not use {tries} tries")
        if len(runs) == len(seeds):
            measured = [measure(row, network, goal[seed], input_sop) for seed, row in zip(seeds, runs)]
            results[method] = {k: np.array([m[k] for m in measured]) for k in measured[0]}
    return results


def compare(results):
    """Paired two-sided Wilcoxon tests of AFDC against every method, Holm-corrected within family and endpoint."""
    tests = {}
    for methods in FAMILIES.values():
        methods = [m for m in methods if m in results]
        for key, _, sign in ENDPOINTS if methods else ():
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


def fitness(results):
    """Fitness of every run: energy left on the calibration clips in % of the start, over tries that keep the limits. Lower is better.

    The true optimum is unknown, so the gap is measured to the best answer of any run of any method.
    """
    left = {method: 100 - r["final"] for method, r in results.items()}
    best = np.min(list(left.values()))
    return left, {method: 100 * (values / best - 1) for method, values in left.items()}


def print_report(name, states):
    """All tables of one dataset. `states` holds the results file of every part, by its label."""
    print(f"\n# {DATASETS[name]}")
    networks = {}
    for part in parts(name):
        if part.limits or part.label not in states:
            continue
        state = states[part.label]
        results = collect(name, state)
        print_comparison(name, part, state, results)
        if results:
            print_details(state, results)
        if "afdc" in results:
            print_tests(results)
        networks[part.network] = results
    if sum(map(bool, networks.values())) > 1:
        print_networks(networks)
    print_limits(name, states)


def print_comparison(name, part, state, results):
    network, runs, tries = state["network"], state["planned_seeds"], tries_per_run(state)
    print(f"\n## {DATASETS[name]}: {part.title}\n")
    if state["manifest"].get("pilot"):
        print("PILOT: short searches on a network outside the study. These numbers say nothing about the methods.\n")
    print(f"Frozen network {part.network} (training seed {network['train_seed']}): {100 * network['val_acc']:.1f} % correct on "
          f"the calibration clips, {100 * network['test_acc']:.1f} % on unseen clips. {runs} searches per method, {tries} tries each.\n")
    missing = [LABELS[m] for m in state["manifest"]["methods"] if m not in results]
    if missing:
        print(f"Not finished yet, so not shown: {', '.join(missing)}.\n")
    if not results:
        return
    print("| Method | Energy saved % | Energy saved with input layer % | Accuracy lost (points) | Runs losing over 1 point "
          "| Average saving during search % | Tries to goal (median) | Never reached |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for method, r in results.items():
        over = int((r["lost"] > 1 + 1e-9).sum())
        print(f"| {LABELS[method]} | {_mean(r['saved'])} | {_mean(r['total'])} | {_mean(r['lost'], 2)} | {over}/{runs} | "
              f"{_mean(r['average'])} | {np.median(r['tries']):.0f} | {int((r['tries'] == 2 * tries).sum())}/{runs} |")
    print(f"\nMean ± sample SD on unseen clips. Goal: within one point of standard PSO's final saving on the calibration clips with "
          f"the same seed; a run that never gets there is charged {2 * tries} tries.")
    if set(DETERMINISTIC) & set(results):
        print(f"{' and '.join(LABELS[m] for m in DETERMINISTIC)} make no random choice: one search stands for every seed.")
    if name == "fmnist":
        print("Input layer: its multiplications are counted as SOPs of the same energy (45 nm estimate, 4.6 against 0.9 pJ).")


def print_details(state, results):
    runs, tries = state["planned_seeds"], tries_per_run(state)
    shown = " / ".join(str(min(t, tries)) for t in (*EARLY, tries))
    print(f"\n| Method | Saving on calibration clips after {shown} tries % | Floor held | All limits held | "
          "Worst accuracy loss | Seconds per search |")
    print("|---|---:|---:|---:|---:|---:|")
    for method, r in results.items():
        early = " / ".join(f"{v:.1f}" for v in (*r["early"].mean(axis=0), r["final"].mean()))
        print(f"| {LABELS[method]} | {early} | {int(r['floor'].sum())}/{runs} | {int(r['feasible'].sum())}/{runs} | "
              f"{r['lost'].max():.2f} | {r['seconds'].mean():.0f} |")
    tests = compare(results) if "afdc" in results else {}
    left, gap = fitness(results)
    print("\n| Method | Mean fitness | Standard deviation | Best fitness | Gap to best known % | Against AFDC % | Wilcoxon p |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for method, values in left.items():
        against, p = "-", "-"
        if method == "afdc":
            against, p = "reference", "reference"
        elif tests:
            against, p = f"{100 * (values.mean() / left['afdc'].mean() - 1):+.2f}", f"{tests[method, 'final']['p']:.4f}"
        spread = f"{np.std(values, ddof=1):.2f}" if runs > 1 else "-"
        print(f"| {LABELS[method]} | {values.mean():.2f} | {spread} | {values.min():.2f} | {gap[method].mean():.2f} | {against} | {p} |")
    print("\nFitness: energy left on the calibration clips in % of the start, counting only tries that keep the accuracy floor and the "
          "firing band; lower is better. Best known: the best answer of any run. + is worse than AFDC. p: paired two-sided "
          "test over search seeds, Holm-corrected.")
    print("Seconds per search are for orientation only: several searches ran at once.")


def print_tests(results):
    tests = compare(results)
    print("\nAFDC against each method: wins/ties/losses, Holm-corrected p, effect size (rank-biserial, 0 to 1). The tests cover "
          "the luck of the search on this one network. They say nothing about other networks.\n")
    print("| Method | " + " | ".join(label for _, label, _ in ENDPOINTS) + " |")
    print("|---|" + "---:|" * len(ENDPOINTS))
    for family, methods in FAMILIES.items():
        methods = [m for m in methods if m in results]
        if methods:
            print(f"| *{family}* |" + " |" * len(ENDPOINTS))
        for method in methods:
            cells = (tests[method, key] for key, _, _ in ENDPOINTS)
            print(f"| {LABELS[method]} | " + " | ".join(
                f"{'/'.join(map(str, c['wtl']))}, p={c['p']:.3f}, r={c['effect']:.2f}" for c in cells) + " |")


def print_networks(networks):
    """The same methods on every network: does the order of the methods repeat?"""
    print("\n## All networks: energy saved % / points of accuracy lost / median tries to goal\n")
    print("| Method | " + " | ".join(f"Network {k}" for k in networks) + " | All searches |")
    print("|---|" + "---:|" * (len(networks) + 1))
    for method in LABELS:
        found = [results.get(method) for results in networks.values()]
        if sum(r is not None for r in found) > 1:
            found.append(None if None in found else {key: np.concatenate([r[key] for r in found]) for key in ("saved", "lost", "tries")})
            print(f"| {LABELS[method]} | " + " | ".join(
                f"{r['saved'].mean():.1f} / {r['lost'].mean():.2f} / {np.median(r['tries']):.0f}" if r else "-" for r in found) + " |")


def print_limits(name, states):
    """Other accuracy limits, other energy budgets and no firing-rate check, all on network 1."""
    changed = [part for part in parts(name) if part.limits and part.label in states]
    if "" not in states or not changed:
        return
    main = states[""]
    seeds = max(states[part.label]["planned_seeds"] for part in changed)
    print(f"\n## {DATASETS[name]}: other limits (network 1, searches 0 to {seeds - 1})\n")
    print("| Limits | Method | Energy saved % | Accuracy lost (points) | Runs over the accuracy limit | Saving on calibration clips % "
          "| Tries to goal (median) | Energy budget met |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    outside = None
    for part in (parts(name)[0], *changed):
        state = states[part.label] if part.limits else dict(main, planned_seeds=min(seeds, main["planned_seeds"]))
        goal = goals(state) or goals(main)
        results = collect(name, state, goal)
        if part.limits and "afdc" not in part.methods:  # the budget does not enter AFDC's search
            same = collect(name, dict(main, planned_seeds=state["planned_seeds"]), goal)
            results = {**{m: r for m, r in same.items() if m == "afdc"}, **results}
        config = state["manifest"]["config"]
        for method in ("afdc", "standard_de", "pso", "bo"):
            if method not in results:
                continue
            r, runs = results[method], state["planned_seeds"]
            over = int((r["lost"] > 100 * config["delta"] + 1e-9).sum())
            met = int((r["final"] >= 100 * (1 - config["sop_budget_ratio"]) - 1e-9).sum())
            print(f"| {part.title if part.limits else 'Usual limits'} | {LABELS[method]} | {_mean(r['saved'])} | {_mean(r['lost'], 2)} | {over}/{runs} | "
                  f"{_mean(r['final'])} | {np.median(r['tries']):.0f} | {met}/{runs} |")
        if part.label == "noband" and results:
            band = main["manifest"]["config"]
            outside = sum(any(not band["r_min"] <= rate <= band["r_max"] for rate in row["val_layer_rates"])
                          for row in state["rows"]), len(state["rows"])
    config = main["manifest"]["config"]
    print(f"\nUsual limits: accuracy limit {100 * config['delta']:g} point, energy budget {config['sop_budget_ratio']:g} of the "
          "start. The goal is set by PSO, under the same limits where it ran.")
    if any("sop_budget_ratio" in part.limits for part in changed):
        print("AFDC does not use the energy budget, so its rows for other budgets are its searches under the usual limits.")
    if outside:
        print(f"Without the firing-rate check, {outside[0]} of {outside[1]} returned answers have a layer outside 2-35 %.")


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
    finished = {name: collect(name, state) for name, state in states.items()}

    def panels(rows=1):
        return plt.subplots(rows, len(states), figsize=(3.1 * len(states), 2.7 * rows), squeeze=False, layout="constrained")

    def finish(fig, file, legend=None):
        if legend is not None:
            handles, names = legend.get_legend_handles_labels()
            fig.legend(handles, names, loc="outside lower center", ncol=min(len(names), 3 * len(states)), frameon=False)
        for kind in ("svg", "pdf", "png"):
            fig.savefig(folder / f"{file}.{kind}", dpi=200)
        plt.close(fig)

    fig, axes = panels()
    for ax, (name, state) in zip(axes[0], states.items()):
        for method, (color, dash, _) in looks.items():
            if method not in finished[name]:
                continue
            curves = np.array([r["curve_saving"] for r in state["rows"] if r["method"] == method])
            ax.plot(np.arange(1, curves.shape[1] + 1), np.median(curves, axis=0), color=color, linestyle=dash, linewidth=2,
                    label=LABELS[method], zorder=3 if method == "afdc" else 2)
        ax.set(title=DATASETS[name], xlabel="Tries", xlim=(1, tries_per_run(state)))
    axes[0, 0].set_ylabel("Energy saved on calibration clips (%)\nmedian over runs")
    finish(fig, "saving_by_tries", axes[0, 0])

    sideways = {"orientation": "horizontal"} if "orientation" in inspect.signature(plt.boxplot).parameters else {"vert": False}
    fig, axes = plt.subplots(1, len(states), figsize=(1.6 + 2.6 * len(states), 3.3), squeeze=False, sharey=True,
                             layout="constrained")
    order = [m for m in LABELS if any(m in results for results in finished.values())][::-1]
    for ax, (name, results) in zip(axes[0], finished.items()):
        methods = [m for m in order if m in results]
        boxes = ax.boxplot([results[m]["final"] for m in methods], positions=[order.index(m) + 1 for m in methods],
                           widths=0.6, patch_artist=True, **sideways,
                           medianprops=dict(color="#191919", linewidth=1.5), flierprops=dict(marker=".", markersize=4))
        for box, method in zip(boxes["boxes"], methods):
            box.set(facecolor=looks["afdc"][0] if method == "afdc" else "#d9d9d9", edgecolor="#666666")
        ax.set(title=DATASETS[name], xlabel="Final energy saved on calibration clips (%)", yticks=range(1, len(order) + 1),
               yticklabels=[LABELS[m] for m in order])
        ax.grid(axis="y", visible=False)
    finish(fig, "final_saving_boxplot")

    fig, axes = panels()
    for ax, (name, results) in zip(axes[0], finished.items()):
        for method in ("afdc", "pso", "standard_de"):
            if method not in results:
                continue
            color, _, marker = looks[method]
            ax.scatter(results[method]["saved"], results[method]["lost"], s=42, color=color, marker=marker,
                       edgecolors="white", linewidths=1.2, label=LABELS[method])
        ax.axhline(1, color="#666666", linewidth=1.2, linestyle=(0, (6, 4)), zorder=1)
        ax.annotate("1 point", (1, 1), xycoords=("axes fraction", "data"), ha="right", va="bottom", color="#666666")
        ax.set(title=DATASETS[name], xlabel="Energy saved on unseen clips (%)")
    axes[0, 0].set_ylabel("Accuracy lost on unseen clips (points)\none mark per run")
    finish(fig, "accuracy_by_saving", axes[0, 0])

    if any("afdc" not in results for results in finished.values()):
        return
    fig, axes = panels(2)
    for column, (name, state) in enumerate(states.items()):
        rows = [r for r in state["rows"] if r["method"] == "afdc"]
        for ax, key in zip(axes[:, column], ("theta", "beta")):
            change = 100 * (np.array([r[key] for r in rows]) / np.array(state["network"][key]) - 1)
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
    found, main_results = False, {}
    for name in DATASETS:
        states = load_states(name, args.results_dir)
        if states:
            found = True
            print_report(name, states)
        if "" in states and collect(name, states[""]):
            main_results[name] = states[""]
    if not found:
        raise SystemExit(f"No results in {args.results_dir}")
    if main_results:  # a machine that only has networks 2 and 3 makes tables, but no figures
        draw_figures(main_results, args.fig_dir)
        print(f"\nFigures: {args.fig_dir}/")


if __name__ == "__main__":
    main()
