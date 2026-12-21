"""Generate publication-quality figures from the verified JSON logs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from afdc_optimizer import extract_pareto_front, floor_correct_count
from benchmark_report import DATASETS, incumbent_at, load_datasets

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "afdc": "#1b6ca8",
    "sg_threshold": "#c43846",
    "pso": "#d95f02",
    "bo": "#1b9e77",
    "standard_de": "#7570b3",
    "penalty_de": "#e7298a",
    "deb_no_pair": "#66a61e",
    "theta_only": "#a6761d",
    "afdc_jde": "#666666",
    "afdc_woa": "#17becf",
}

LABELS = {
    "afdc": "AFDC (Full)",
    "sg_threshold": "SG threshold",
    "pso": "PSO",
    "bo": "BO (GP-CEI)",
    "standard_de": "Standard DE",
    "penalty_de": "Static-Penalty DE",
    "deb_no_pair": "Deb w/o Pair",
    "theta_only": "Threshold-Only",
    "afdc_jde": "AFDC-jDE",
    "afdc_woa": "AFDC-WOA",
}

MARKERS = {
    "afdc": "o",
    "sg_threshold": "P",
    "pso": "s",
    "bo": "^",
    "standard_de": "D",
}


STYLES = [
    ("afdc", "-", 2.0),
    ("pso", "--", 1.3),
    ("bo", "-.", 1.4),
    ("standard_de", ":", 1.3),
    ("theta_only", (0, (3, 1, 1, 1)), 1.2),
    ("sg_threshold", (0, (5, 1)), 1.3),
]


def union_pareto(rows, key):
    # Feasible fronts are archived independently, never filtered out of the overall front.
    front = extract_pareto_front([point for r in rows for point in r[key]])
    return [p[1] for p in front], [p[0] * 100.0 for p in front]


def final_eps(ratio: float) -> float:
    eps0 = max(0.05, (1.0 - ratio) / ratio)
    return eps0 * math.exp(-5.0)


def make_pareto_figure(datasets, fig_dir):
    specs = [
        ("Fashion-MNIST (Static, $D=8$)", "fmnist", 1e6, "SOPs/sample ($\\times 10^6$)", 0.75),
        ("N-MNIST (Event-Driven, $D=6$)", "nmnist", 1e3, "Internal SOPs/sample ($\\times 10^3$)", 0.75),
        ("DVS128 Gesture (Event-Driven, $D=12$)", "dvs128", 1e6, "SOPs/sample ($\\times 10^6$)", 0.80),
    ]
    revised = "sg_threshold" in datasets["fmnist"][1]
    nrows = 3 if revised else 2
    fig, axes = plt.subplots(nrows, 3, figsize=(11.4, 3.1 * nrows), constrained_layout=True)

    for col, (title, code, scale, xlabel, ratio) in enumerate(specs):
        d, by = datasets[code]
        ckpt = d["checkpoint"]

        n_val = DATASETS[code][1]
        ck_val_sop = ckpt["val_sop_per_sample"] / scale
        ck_val_acc = ckpt["val_acc"] * 100.0
        floor_count = floor_correct_count(round(ckpt["val_acc"] * n_val), n_val, 0.01)
        val_floor = 100.0 * floor_count / n_val
        b_sop = ratio * ck_val_sop
        b_sop_tol = b_sop * (1.0 + final_eps(ratio))

        keys = ["pareto_front", "feasible_pareto_front"] if revised else ["pareto_front"]
        for idx, key in enumerate(keys):
            ax_v = axes[idx, col]
            empty = []
            for m, ls, lw in STYLES:
                if m not in by:
                    continue
                xs, ys = union_pareto(by[m], key)
                if not xs:
                    empty.append(LABELS[m])
                    continue
                ax_v.step(np.asarray(xs) / scale, ys, where="post", linestyle=ls, linewidth=lw,
                          marker=".", markersize=3.3, color=COLORS[m], label=LABELS[m], alpha=0.90)
            ax_v.axhline(val_floor, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.8)
            ax_v.axvline(b_sop, color="#2c3e50", linestyle=":", linewidth=1.0, alpha=0.85)
            ax_v.axvline(b_sop_tol, color="#2c3e50", linestyle="-.", linewidth=0.8, alpha=0.65)
            ax_v.set_xlabel(f"Validation {xlabel}")
            ax_v.grid(True, alpha=0.25, linewidth=0.6)
            if idx == 0:
                ax_v.scatter([ck_val_sop], [ck_val_acc], marker="*", s=110, color="#111111", zorder=6, label="Checkpoint")
                ax_v.set_title(title, fontweight="bold")
                ax_v.text(
                    0.98, 0.05,
                    f"Val floor: {val_floor:.2f}%\n$B_{{\\mathrm{{SOP}}}}$: {b_sop:.3f} | tol: {b_sop_tol:.3f}",
                    transform=ax_v.transAxes, ha="right", va="bottom", fontsize=6.9,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.88),
                )
            elif len(empty) == len(STYLES):
                ax_v.text(0.5, 0.5, "No feasible candidates", transform=ax_v.transAxes, ha="center")
            elif empty:
                ax_v.set_title("No feasible points: " + ", ".join(empty), fontsize=7)

        # --- Bottom row: Returned test-split solutions across all seeds (filled = val-feasible) ---
        ax_t = axes[-1, col]
        ck_te_sop = ckpt["test_sop_per_sample"] / scale
        ck_te_acc = ckpt["test_acc"] * 100.0
        te_ref_floor = ck_te_acc - 1.0
        te_ref_sop = ratio * ck_te_sop

        for m in MARKERS:
            if m not in by:
                continue
            rs = by[m]
            feas_x = [r["test_sop_per_sample"] / scale for r in rs if r["feasible"]]
            feas_y = [r["test_acc"] * 100.0 for r in rs if r["feasible"]]
            inf_x = [r["test_sop_per_sample"] / scale for r in rs if not r["feasible"]]
            inf_y = [r["test_acc"] * 100.0 for r in rs if not r["feasible"]]
            if feas_x:
                ax_t.scatter(
                    feas_x, feas_y, marker=MARKERS[m], s=30, color=COLORS[m],
                    edgecolors="#111111", linewidths=0.45, alpha=0.92, zorder=5,
                )
            if inf_x:
                ax_t.scatter(
                    inf_x, inf_y, marker=MARKERS[m], s=28, facecolors="none",
                    edgecolors=COLORS[m], linewidths=0.95, alpha=0.72, zorder=4,
                )

        ax_t.scatter([ck_te_sop], [ck_te_acc], marker="*", s=110, color="#111111", zorder=6)
        ax_t.axhline(te_ref_floor, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.8)
        ax_t.axvline(te_ref_sop, color="#2c3e50", linestyle=":", linewidth=0.95, alpha=0.8)
        ax_t.text(
            0.98, 0.05,
            f"Test $-1$pp ref: {te_ref_floor:.2f}%\nFilled = val-feasible\nHollow = val-infeasible",
            transform=ax_t.transAxes, ha="right", va="bottom", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.88),
        )
        ax_t.set_xlabel(f"Test {xlabel}")
        ax_t.grid(True, alpha=0.25, linewidth=0.6)

    scope = "All seeds" if revised else "Exploratory, seeds 0–4"
    axes[0, 0].set_ylabel(f"Validation accuracy (%)\n({scope})")
    if revised:
        axes[1, 0].set_ylabel("Validation accuracy (%)\n(Final-feasible only)")
    axes[-1, 0].set_ylabel("Held-Out Test Accuracy (%)\n(All Returned Seeds)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), frameon=True, edgecolor="#dddddd")
    fig.savefig(fig_dir / "pareto_fronts.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "pareto_fronts.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_ablation_figure(datasets, fig_dir):
    specs = [
        ("Fashion-MNIST ($D=8$, 15 seeds)", "fmnist", 1e6, "Test SOPs/sample ($\\times 10^6$)", 0.75),
        ("N-MNIST ($D=6$, 30 seeds)", "nmnist", 1e3, "Test Internal SOPs/sample ($\\times 10^3$)", 0.75),
        ("DVS128 Gesture ($D=12$, 15 seeds)", "dvs128", 1e6, "Test SOPs/sample ($\\times 10^6$)", 0.80),
    ]
    abl_order = ["penalty_de", "deb_no_pair", "theta_only", "afdc"]
    abl_short = ["(a) Static-\nPenalty DE", "(b) Deb\nw/o Pair", "(c) $\\vartheta$-Only", "(d) Full\nAFDC"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.75), constrained_layout=True)

    for ax, (title, code, scale, ylabel, ratio) in zip(axes, specs):
        d, by = datasets[code]
        ckpt = d["checkpoint"]
        ck_sop = ckpt["test_sop_per_sample"] / scale
        te_ref = ratio * ck_sop

        data = []
        feas_rates = []
        floor_rates = []
        for m in abl_order:
            rs = by[m]
            data.append([r["test_sop_per_sample"] / scale for r in rs])
            feas_rates.append(100.0 * np.mean([r["feasible"] for r in rs]))
            floor_rates.append(100.0 * np.mean([r["acc_floor_held"] for r in rs]))

        bp = ax.boxplot(
            data,
            positions=np.arange(1, 5),
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111111", linewidth=1.4),
            whiskerprops=dict(linewidth=1.0),
            capprops=dict(linewidth=1.0),
        )
        for patch, m in zip(bp["boxes"], abl_order):
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.32)
            patch.set_edgecolor(COLORS[m])
            patch.set_linewidth(1.2)

        rng = np.random.default_rng(0)
        for idx, (vals, m) in enumerate(zip(data, abl_order), start=1):
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                s=16,
                color=COLORS[m],
                alpha=0.82,
                edgecolors="white",
                linewidths=0.3,
                zorder=4,
            )

        ax.axhline(
            te_ref, color="#2c3e50", linestyle=":", linewidth=1.05,
            label="Test-side ref. ($\\rho E_{\\mathrm{ckpt,test}}$)",
        )
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - 0.04 * span, ymax + 0.24 * span)
        y_top = ymax + 0.04 * span

        for idx, (fr, fl) in enumerate(zip(feas_rates, floor_rates), start=1):
            ax.text(
                idx,
                y_top,
                f"Val Feas {fr:.1f}%\nVal Flr {fl:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#222222",
            )

        ax.set_xticks(np.arange(1, 5))
        ax.set_xticklabels(abl_short)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=1, frameon=True, edgecolor="#dddddd")
    fig.savefig(fig_dir / "ablation_comparison.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_convergence_figure(datasets, fig_dir):
    specs = [
        ("Fashion-MNIST ($D=8$)", "fmnist", 1e6, "Incumbent Val SOPs ($\\times 10^6$)", 0.75),
        ("N-MNIST ($D=6$)", "nmnist", 1e3, "Incumbent Val Int. SOPs ($\\times 10^3$)", 0.75),
        ("DVS128 Gesture ($D=12$)", "dvs128", 1e6, "Incumbent Val SOPs ($\\times 10^6$)", 0.80),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.45), constrained_layout=True)

    for ax, (title, code, scale, ylabel, ratio) in zip(axes, specs):
        d, by = datasets[code]
        ckpt = d["checkpoint"]
        b_sop = ratio * ckpt["val_sop_per_sample"] / scale
        b_sop_tol = b_sop * (1.0 + final_eps(ratio))
        revised = "sg_threshold" in by
        if revised:
            # Stop at the shortest actual run; compare only completed scores.
            cutoff = min(r["forward_units"] for r in d["rows"])
            xs = np.linspace(DATASETS[code][1], cutoff, 620)
        else:
            xs = np.arange(1, 621)

        for m, ls, lw in STYLES:
            if m not in by:
                continue
            curves = [incumbent_at(r, xs) if revised else np.asarray(r["curve_sop"]) for r in by[m] if r.get("curve_sop")]
            if not curves:
                continue
            arr = np.vstack(curves) / scale
            med = np.median(arr, axis=0)
            q25 = np.percentile(arr, 25, axis=0)
            q75 = np.percentile(arr, 75, axis=0)
            ax.plot(xs, med, linestyle=ls, linewidth=lw, color=COLORS[m], label=LABELS[m])
            ax.fill_between(xs, q25, q75, color=COLORS[m], alpha=0.10)

        ax.axhline(b_sop, color="#2c3e50", linestyle=":", linewidth=1.0, label="Nominal $B_{\\mathrm{SOP}}$")
        ax.axhline(b_sop_tol, color="#2c3e50", linestyle="-.", linewidth=0.85, alpha=0.7, label="Final limit $B_{\\mathrm{SOP}}(1+\\varepsilon(T))$")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Forward units (examples)" if revised else "Validation evaluations")
        ax.set_ylabel(ylabel)
        ax.set_xlim(xs[0], xs[-1])
        ax.grid(True, alpha=0.25, linewidth=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, edgecolor="#dddddd")
    fig.savefig(fig_dir / "convergence.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "convergence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmark"))
    parser.add_argument("--fig-dir", type=Path)
    args = parser.parse_args()
    datasets = load_datasets(args.results_dir)
    if args.fig_dir is None:
        args.fig_dir = Path("figures" if "sg_threshold" in datasets["fmnist"][1] else "figures")
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    make_pareto_figure(datasets, args.fig_dir)
    make_ablation_figure(datasets, args.fig_dir)
    make_convergence_figure(datasets, args.fig_dir)
    print(f"Generated updated figures in {args.fig_dir}/.")
