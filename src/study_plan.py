"""What the study consists of: datasets, methods, networks, limits and numbers of searches (docs/analysis_plan.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

DATASETS = {"nmnist": "N-MNIST", "shd": "SHD", "dvs128": "DVS128 Gesture", "fmnist": "Fashion-MNIST"}
SEEDS = {"nmnist": 30, "shd": 15, "dvs128": 15, "fmnist": 15}  # searches per method in the main comparison
EXTRA_SEEDS = 10  # searches per method in every other part
BUDGETS = {"nmnist": 0.75, "shd": 0.80, "dvs128": 0.80, "fmnist": 0.75}  # SOP budget / starting SOPs
NETWORKS = (1, 2, 3, 4)  # the fourth only on DVS128: the network with training seed 950
LIMITS_ON = ("nmnist", "fmnist")  # datasets on which other accuracy limits and energy budgets are tried

FAMILIES = {
    "Standard methods": ("standard_de", "pso", "bo", "sg_threshold"),
    "AFDC with one part taken out": ("theta_only", "no_pairing", "penalty", "no_foresight", "no_evolution"),
    "A standard method with our foresight": ("pso_foresight",),
    "Standard methods added later": ("cma_es", "nsga2", "one_factor", "threshold_balancing"),
}
LABELS = {
    "afdc": "AFDC", "standard_de": "DE", "pso": "PSO", "bo": "BO", "sg_threshold": "SG threshold",
    "theta_only": "Thresholds only", "no_pairing": "Threshold and leak not paired",
    "penalty": "Penalty instead of Deb's rules",
    "no_foresight": "No foresight (first version)", "no_evolution": "No evolution (random children)",
    "pso_foresight": "PSO + our foresight",
    "cma_es": "CMA-ES", "nsga2": "NSGA-II", "one_factor": "One factor for all thresholds",
    "threshold_balancing": "Threshold balancing",
}
RIVALS = (*FAMILIES["Standard methods"], *FAMILIES["Standard methods added later"])
DETERMINISTIC = ("one_factor", "threshold_balancing")  # no random choice and few tries: one search stands for every seed


@dataclass(frozen=True)
class Part:
    """One comparison: which network, which limits, which methods, how many searches each. Saved in a file of its own."""

    methods: tuple
    seeds: int = EXTRA_SEEDS
    label: str = ""  # added to the file name
    title: str = "Main comparison"
    network: int = 1
    limits: dict = field(default_factory=dict)  # settings that differ from the main comparison

    def file(self, name):
        return f"{name}_{self.label}" if self.label else name


def parts(name):
    """All comparisons on one dataset, the most important first."""
    main = Part(("afdc", *(m for methods in FAMILIES.values() for m in methods)), SEEDS[name])
    compared = ("afdc", *(m for m in RIVALS if m != "sg_threshold"))  # the slowest method, and it saved least on network 1
    networks = [Part(compared, label=f"net{k}", title=f"Network {k}", network=k)
                for k in ((2, 3, 4) if name == "dvs128" else (2, 3))]
    floors = [Part(("afdc", "standard_de", "pso", "bo"), label=f"floor{points}", title=f"Accuracy limit {points} points",
                   limits=dict(delta=points / 100)) for points in (0.5, 2)]
    # The energy budget does not enter AFDC's search, so its searches of the main comparison count here as well.
    budgets = [Part(("standard_de", "pso", "bo"), label=f"budget{share}", title=f"Energy budget {share}",
                    limits=dict(sop_budget_ratio=share)) for share in (0.6, 0.9)]
    no_band = Part(("afdc",), label="noband", title="No firing-rate check", limits=dict(r_min=0.0, r_max=1.0))
    return [main, *networks, *(floors + budgets if name in LIMITS_ON else []), no_band]
