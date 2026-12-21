"""One analysis for notebook summaries and reproducible Markdown tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np

from statsutil import holm, wilcoxon_signed_rank


# Dataset label, validation size, optimizer seed count (one fixed checkpoint per dataset).
DATASETS = {
    "fmnist": ("Fashion-MNIST", 1000, 15),
    "nmnist": ("N-MNIST", 5999, 30),
    "dvs128": ("DVS128 Gesture", 110, 15),
}
FAMILIES = {
    "main": ("standard_de", "pso", "bo", "sg_threshold"),
    "ablation": ("penalty_de", "deb_no_pair", "theta_only"),
    "hybrid": ("afdc_jde", "afdc_woa"),
}


def paired_rows(dataset, rows):
    """Validate before pairing. Missing observations are errors, not dropped pairs."""
    _, n_val, n_seeds = DATASETS[dataset]
    protocols = {r.get("protocol_id") for r in rows}
    if len(protocols) != 1 or "" in protocols:
        raise ValueError(f"{dataset}: empty or mixed protocols")
    revised = protocols != {None}
    methods = ["afdc", *FAMILIES["main"], *FAMILIES["ablation"]]
    if not revised:
        methods.remove("sg_threshold")
    # The original experiments tested WOA on Fashion-MNIST and N-MNIST only.
    present = {r["method"] for r in rows}
    for m in FAMILIES["hybrid"]:
        if m in present or (not revised and (m == "afdc_jde" or dataset != "dvs128")):
            methods.append(m)
    if present != set(methods):
        raise ValueError(f"{dataset}: missing or unexpected methods: {present ^ set(methods)}")

    indexed = {m: {} for m in methods}
    for r in rows:
        method, seed = r["method"], r["seed"]
        if seed in indexed[method]:
            raise ValueError(f"{dataset}: duplicate {method} seed {seed}")
        if r["n_evals"] != 620:
            raise ValueError(f"{dataset}: wrong assigned budget for {method} seed {seed}")
        fields = ("val_acc", "val_sop_per_sample", "test_acc", "test_spikes_per_sample", "test_sop_per_sample", "test_energy_uj")
        if any(r.get(k) is None or not np.isfinite(r[k]) for k in fields):
            raise ValueError(f"{dataset}: nonfinite endpoint for {method} seed {seed}")
        if revised:
            work, sop = np.asarray(r["curve_forward_units"]), np.asarray(r["curve_sop"])
            if (work.shape != (620,) or sop.shape != (620,) or not np.isfinite(sop).all()
                    or work[0] != n_val or not np.all((np.diff(work) > 0) & (np.diff(work) <= n_val))
                    or work[-1] != r["forward_units"] or work[-1] > 620 * n_val):
                raise ValueError(f"{dataset}: invalid work ledger for {method} seed {seed}")
        indexed[method][seed] = r
    for method, values in indexed.items():
        if set(values) != set(range(n_seeds)):
            raise ValueError(f"{dataset}: expected seeds 0–{n_seeds - 1} for {method}, got {sorted(values)}")
    return {m: [values[i] for i in range(n_seeds)] for m, values in indexed.items()}


def load_dataset(results_dir, dataset):
    data = json.loads((results_dir / f"{dataset}_results.json").read_text())
    by = paired_rows(dataset, data["rows"])
    if data.get("protocol_id") != by["afdc"][0].get("protocol_id"):
        raise ValueError(f"{dataset}: manifest and result protocol differ")
    if data.get("protocol_id"):
        manifest = data["manifest"]
        key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if (manifest["dataset"] != dataset or set(manifest["methods"]) != set(by)
                or key != data["protocol_id"]):
            raise ValueError(f"{dataset}: mismatched dataset, cohort or protocol fingerprint")
    return data, by


def load_datasets(results_dir):
    datasets = {code: load_dataset(results_dir, code) for code in DATASETS}
    if len({"sg_threshold" in by for _, by in datasets.values()}) != 1:
        raise ValueError("Do not mix original and revised datasets")
    return datasets


def comparisons(by, cutoff=None):
    """Paired tests on unrounded validation SOP. Pooled Holm is a sensitivity check."""
    def endpoint(rs):
        if cutoff is None:
            return np.array([r["val_sop_per_sample"] for r in rs])
        return np.array([incumbent_at(r, cutoff) for r in rs])

    ref = by["afdc"]
    val = endpoint(ref)
    results = {}
    for family, methods in FAMILIES.items():
        group = []
        for method in methods:
            if method not in by:
                continue
            other = by[method]
            baseline = endpoint(other)
            diff = val - baseline
            _, raw, n = wilcoxon_signed_rank(val, baseline)
            results[method] = {
                "family": family, "raw": raw, "nonzero": n, "median": np.median(diff),
                "wtl": (sum(diff < 0), sum(diff == 0), sum(diff > 0)),
            }
            if cutoff is None:  # Terminal feasibility flags cannot describe an earlier incumbent.
                both = np.array([a["feasible"] and b["feasible"] for a, b in zip(ref, other, strict=True)])
                results[method]["both"] = int(both.sum())
                results[method]["both_median"] = np.median(diff[both]) if both.any() else None
            group.append(results[method])
        for stats, p in zip(group, holm([s["raw"] for s in group])):
            stats["holm"] = p
    for stats, p in zip(results.values(), holm([s["raw"] for s in results.values()])):
        stats["pooled"] = p
    return results


def incumbent_at(row, units):
    """Rightmost completed slot at or below each work cutoff; never interpolate SOP."""
    index = np.searchsorted(row["curve_forward_units"], units, side="right") - 1
    if np.any(index < 0):
        raise ValueError("No completed incumbent at this work cutoff")
    return np.asarray(row["curve_sop"])[index]


def mean_sd(values, digits=2):
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def _p(value):
    return f"{value:.4f}" if value >= 0.0001 else f"{value:.4g}"


def summarize_benchmark(name, ckpt_info, rows, ref_method="afdc"):
    """Print a complete dataset report as Markdown; use one shared set of seed pairs."""
    code = name.lower().replace("-", "").replace("fashion", "f").split()[0]
    by = paired_rows(code, rows)
    if ref_method != "afdc":
        raise ValueError("The comparison families are defined against AFDC")
    _print_summary(code, ckpt_info, by)


def _print_summary(code, ckpt_info, by):
    title, n_val, n = DATASETS[code]
    protocol = by["afdc"][0].get("protocol_id")
    print(f"\n## {title} · {n} paired seeds · {protocol or 'original protocol'}\n")
    print("Mean ± sample SD. SOPs and spikes are per example. Test quantities are descriptive only.")
    if code == "nmnist":
        print("SOPs and savings count internal layers only, except where explicitly marked total.")
    print("\n| Method | Val acc % | Val SOP | Test acc % | Test spikes | Test SOP | Test µJ (est.) | Savings % |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| checkpoint | {ckpt_info['val_acc']*100:.2f} | {ckpt_info['val_sop_per_sample']:.2f} | "
          f"{ckpt_info['test_acc']*100:.2f} | {ckpt_info['test_spikes_per_sample']:.2f} | "
          f"{ckpt_info['test_sop_per_sample']:.2f} | {ckpt_info['test_energy_uj']:.5f} | 0.00 |")
    for method, rs in by.items():
        values = [mean_sd([r[k] * multiplier for r in rs], digits) for k, multiplier, digits in (
            ("val_acc", 100, 2), ("val_sop_per_sample", 1, 2), ("test_acc", 100, 2),
            ("test_spikes_per_sample", 1, 2), ("test_sop_per_sample", 1, 2), ("test_energy_uj", 1, 5))]
        values.append(mean_sd([100 * (1 - r["test_energy_uj"] / ckpt_info["test_energy_uj"]) for r in rs]))
        print(f"| {method} | " + " | ".join(values) + " |")
    if "test_total_sop_per_sample" in ckpt_info:
        total = ckpt_info["test_total_sop_per_sample"]
        reduction = [100 * (1 - r["test_total_sop_per_sample"] / total) for r in by["afdc"]]
        print(f"\nAFDC total test SOP reduction including input: {mean_sd(reduction)}%.")

    print("\n| Method | Val floor | Val rates | Val SOP limit | Val feasible | Test −1 pp floor | Val feasible & test floor |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for method, rs in by.items():
        counts = [sum(r[k] for r in rs) for k in ("acc_floor_held", "hom_held", "sop_budget_held", "feasible")]
        test_ok = [r["test_acc"] + 1e-12 >= ckpt_info["test_acc"] - 0.01 for r in rs]
        counts.extend([sum(test_ok), sum(ok and r["feasible"] for ok, r in zip(test_ok, rs))])
        print(f"| {method} | " + " | ".join(f"{c}/{n} ({100*c/n:.1f}%)" for c in counts) + " |")

    print("\nPaired validation SOP: Δ = AFDC − comparator (negative wins). Two-sided Wilcoxon; "
          "zero differences counted as ties but excluded from ranks. Holm within family; pooled across all comparators for sensitivity.\n")
    print("| Method | Family | W/T/L | Nonzero n | Median Δ | Raw p | Holm p | Pooled Holm p | Both feasible n | Median Δ if both feasible |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method, s in comparisons(by).items():
        wtl = "/".join(map(str, s["wtl"]))
        median = "not estimable" if s["both_median"] is None else f"{s['both_median']:.2f}"
        print(f"| {method} | {s['family']} | {wtl} | {s['nonzero']} | {s['median']:.2f} | "
              f"{s['raw']:.5g} | {_p(s['holm'])} | {_p(s['pooled'])} | {s['both']} | {median} |")
    if code == "dvs128" and not protocol:
        # Original exploratory crossover contrast, not another SOP comparison.
        a = np.array([r["feasible"] for r in by["afdc"]], dtype=bool)
        b = np.array([r["feasible"] for r in by["deb_no_pair"]], dtype=bool)
        left, right = int((a & ~b).sum()), int((b & ~a).sum())
        discordant = left + right
        tail = sum(comb(discordant, k) for k in range(min(left, right) + 1)) / 2**discordant
        print(f"\nExploratory AFDC vs unpaired validation feasibility: {left} vs {right} discordant pairs; "
              f"exact two-sided McNemar p = {min(1, 2*tail):.4g} (unadjusted).")
    if protocol:
        cutoff = min(r["forward_units"] for rs in by.values() for r in rs)
        sensitivity = comparisons(by, cutoff)
        print(f"\nDescriptive sensitivity: last completed incumbent by {cutoff:,} units (allowance {620*n_val:,}). "
              "Separate paired tests at this cutoff, same Holm families. Costs describe full runs.\n")
        print("| Method | Units/seed (min–max) | Rate rejections (total) | Backwards/seed | Search seconds/seed | "
              "Val SOP at common cutoff | Family | W/T/L | Raw p | Holm p |")
        print("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
        for method, rs in by.items():
            units = [r["forward_units"] for r in rs]
            at_cost = [incumbent_at(r, cutoff) for r in rs]
            backwards = mean_sd([r["backward_passes"] for r in rs])
            elapsed = mean_sd([r["elapsed_seconds"] for r in rs])
            tests = "— | — | — | —"
            if method in sensitivity:
                s = sensitivity[method]
                wtl = "/".join(map(str, s["wtl"]))
                tests = f"{s['family']} | {wtl} | {s['raw']:.5g} | {_p(s['holm'])}"
            print(f"| {method} | {min(units)}–{max(units)} | {sum(r['n_rejected'] for r in rs)} | "
                  f"{backwards} | {elapsed} | {mean_sd(at_cost)} | {tests} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()
    for dataset, (data, by) in load_datasets(args.results_dir).items():
        _print_summary(dataset, data["checkpoint"], by)
