"""First version of AFDC (current version: foresight.py), with an optional
feasibility-driven mutation step, decaying epsilon-constraint SOP budgets, layer-wise firing-rate
homeostasis bounds, baselines (Standard DE, PSO, Constrained Bayesian
Optimization), component ablations (no step, aim only, static penalty, no
layer-paired crossover, threshold only), and optional nature-inspired hybrids
(AFDC-jDE, AFDC-WOA).

`step` selects the parts of the feasibility-driven step ("full", "aim" or
"none"). It is on by default in AFDC and off by default in the baselines.

All solvers have the same N * (T + 1) proposal slots (620 by default).
Early rate rejections consume a slot but need not simulate the full split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from feasibility_step import FeasibilityStep


@dataclass(frozen=True)
class AFDCConfig:
    delta: float = 0.01
    eta_theta: float = 0.85
    eta_beta: float = 0.45
    theta_lo: float = 1e-3
    beta_lo: float = 0.05
    beta_hi: float = 0.99
    n_agents: int = 20
    n_generations: int = 30
    f_max: float = 0.90
    f_min: float = 0.40
    cr: float = 0.90
    alpha: float = 0.50
    sigma: float = 0.08
    # mandatory constraints
    r_min: float = 0.02
    r_max: float = 0.35
    eps_decay: float = 5.0
    sop_budget_ratio: float = 0.80
    # 45 nm CMOS AC energy per SOP (Horowitz 2014) in pJ
    e_ac_pj: float = 0.9
    # PSO hyperparameters
    pso_w_max: float = 0.72
    pso_w_min: float = 0.40
    pso_c1: float = 1.50
    pso_c2: float = 1.50
    pso_vmax: float = 0.25
    # jDE self-adaptation parameters (Brest et al. 2006)
    jde_tau1: float = 0.10
    jde_tau2: float = 0.10
    jde_f_lo: float = 0.10
    jde_f_hi: float = 1.00
    # Static penalty weights for Penalty-DE & Standard DE baselines
    penalty_acc: float = 25.0
    penalty_sop: float = 5.0


def decode(z: np.ndarray, theta0: np.ndarray, beta0: np.ndarray, cfg: AFDCConfig):
    z = np.asarray(z, dtype=np.float64)
    theta0 = np.asarray(theta0, dtype=np.float64)
    beta0 = np.asarray(beta0, dtype=np.float64)
    n_layers = theta0.shape[0]
    theta = np.empty(n_layers, dtype=np.float64)
    beta = np.empty(n_layers, dtype=np.float64)
    for ell in range(n_layers):
        theta[ell] = max(
            cfg.theta_lo,
            theta0[ell] * (1.0 + cfg.eta_theta * (2.0 * z[2 * ell] - 1.0)),
        )
        raw_beta = beta0[ell] * (1.0 + cfg.eta_beta * (2.0 * z[2 * ell + 1] - 1.0))
        beta[ell] = min(cfg.beta_hi, max(cfg.beta_lo, raw_beta))
    return theta, beta


def scale_factor(t: int, n_generations: int, f_max: float, f_min: float) -> float:
    return f_max - (f_max - f_min) * (t / n_generations)


def epsilon_schedule(t: int, n_generations: int, eps0: float, decay: float = 5.0) -> float:
    """Eq. (1): exponentially decaying SOP budget tolerance eps(t) = eps0 * exp(-5t/T)."""
    return float(eps0 * math.exp(-decay * (t / n_generations)))


def sop_excess(sop: float, b_sop: float) -> float:
    """Eq. (1): g(theta) = max(0, (SOP(theta) - B_SOP) / B_SOP)."""
    if not math.isfinite(b_sop) or b_sop <= 0.0:
        raise ValueError("SOP budget must be positive and finite")
    return max(0.0, (float(sop) - float(b_sop)) / float(b_sop))


def rate_impossible(spikes: int, processed: int, total: int) -> bool:
    """Return True only when no remaining spikes can restore the inclusive 2–35% band."""
    counts = spikes, processed, total
    if not all(math.isfinite(x) and x == int(x) for x in counts):
        raise ValueError("Spike counts and opportunities must be finite integers")
    spikes, processed, total = map(int, counts)
    if total <= 0 or not 0 <= spikes <= processed <= total:
        raise ValueError("Expected 0 <= spikes <= processed <= total and total > 0")
    # Integer cross-products avoid rounding away either admissible endpoint.
    return 100 * spikes > 35 * total or 100 * (spikes + total - processed) < 2 * total


def homeostasis_violation(layer_rates, r_min: float = 0.02, r_max: float = 0.35) -> float:
    """Eq. (2): sum of layer-wise violations outside [r_min, r_max]."""
    layer_rates = np.asarray(layer_rates, dtype=np.float64)
    if layer_rates.ndim != 1 or len(layer_rates) == 0:
        raise ValueError("Expected a nonempty vector of layer firing rates")
    viol = 0.0
    for r in layer_rates:
        rf = float(r)
        if not 0.0 <= rf <= 1.0:
            raise ValueError("Each layer firing rate must be finite and in [0, 1]")
        if rf < r_min:
            viol += r_min - rf
        elif rf > r_max:
            viol += rf - r_max
    return float(viol)


def floor_correct_count(correct_ckpt: int, n_examples: int, delta: float) -> int:
    threshold = correct_ckpt - delta * n_examples
    nearest = round(threshold)
    if abs(threshold - nearest) < 1e-6:
        threshold = float(nearest)
    count = int(np.ceil(threshold - 1e-9))
    return max(0, min(n_examples, count))


def constraint_violation(
    correct: int,
    floor_correct: int,
    n_val: int,
    sop: float,
    b_sop: float,
    eps_t: float,
    layer_rates,
    cfg: AFDCConfig,
) -> float:
    if homeostasis_violation(layer_rates, cfg.r_min, cfg.r_max):
        raise ValueError("Rate-rejected proposals must not enter Deb ranking")
    v_acc = max(0.0, (floor_correct - int(correct)) / max(1, int(n_val)))
    v_sop = max(0.0, sop_excess(sop, b_sop) - eps_t)
    return float(10.0 * v_acc + v_sop)


def deb_dominates(
    sop_y: float,
    correct_y: int,
    viol_y: float,
    sop_z: float,
    correct_z: int,
    viol_z: float,
) -> bool:
    """Deb's feasibility selection rules with epsilon-constraint SOP & homeostasis."""
    y_ok = viol_y <= 1e-12
    z_ok = viol_z <= 1e-12
    if y_ok and not z_ok:
        return True
    if not y_ok and z_ok:
        return False
    if y_ok and z_ok:
        if sop_y < sop_z - 1e-9:
            return True
        if abs(sop_y - sop_z) <= 1e-9 and correct_y > correct_z:
            return True
        return False
    if viol_y < viol_z - 1e-12:
        return True
    if abs(viol_y - viol_z) <= 1e-12 and sop_y < sop_z:
        return True
    return False


def _final_flags(correct, floor_correct, sop, b_sop, eps_final, layer_rates, cfg):
    acc_ok = int(correct) >= int(floor_correct)
    hom_ok = homeostasis_violation(layer_rates, cfg.r_min, cfg.r_max) == 0.0
    sop_ok = sop_excess(sop, b_sop) - eps_final <= 1e-12
    return acc_ok, hom_ok, sop_ok


def is_final_feasible(
    correct: int,
    floor_correct: int,
    sop: float,
    b_sop: float,
    eps_final: float,
    layer_rates,
    cfg: AFDCConfig,
) -> bool:
    return all(_final_flags(correct, floor_correct, sop, b_sop, eps_final, layer_rates, cfg))


def _crossover(parent, mutant, uniforms, forced, cr: float, paired: bool) -> np.ndarray:
    child = parent.copy()
    if paired:
        n_layers = parent.shape[0] // 2
        for ell in range(n_layers):
            if uniforms[ell] <= cr or ell == forced:
                child[2 * ell : 2 * ell + 2] = mutant[2 * ell : 2 * ell + 2]
    else:
        for d in range(parent.shape[0]):
            if uniforms[d] <= cr or d == forced:
                child[d] = mutant[d]
    return child


def _repair(candidate, anchor, alpha: float) -> np.ndarray:
    repaired = candidate.copy()
    for d in range(candidate.shape[0]):
        if candidate[d] < 0.0 or candidate[d] > 1.0:
            clipped = min(1.0, max(0.0, float(candidate[d])))
            repaired[d] = (1.0 - alpha) * clipped + alpha * anchor[d]
    return repaired


def extract_pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Extract non-dominated (accuracy, sop) Pareto front: maximize acc, minimize sop."""
    if not points:
        return []
    # Sort by accuracy descending, then sop ascending
    pts = sorted(points, key=lambda p: (-p[0], p[1]))
    front = []
    min_sop = float("inf")
    for acc, sop in pts:
        if sop < min_sop - 1e-9:
            front.append((float(acc), float(sop)))
            min_sop = sop
    return sorted(front, key=lambda p: p[1])


class Phase2Result:
    def __init__(
        self,
        z: np.ndarray,
        correct: int,
        spikes: int,
        sop: float,
        layer_rates: list[float],
        feasible: bool,
        acc_floor_held: bool,
        hom_held: bool,
        sop_budget_held: bool,
        b_sop: float,
        eps_final: float,
        curve_sop: list[float],
        curve_acc: list[float],
        pareto_front: list[tuple[float, float]],
        n_evals: int,
        feasible_pareto_front: list[tuple[float, float]],
        n_rejected: int,
    ):
        self.z = z
        self.correct = int(correct)
        self.spikes = int(spikes)
        self.sop = float(sop)
        self.layer_rates = [float(r) for r in layer_rates]
        self.feasible = bool(feasible)
        self.acc_floor_held = bool(acc_floor_held)
        self.hom_held = bool(hom_held)
        self.sop_budget_held = bool(sop_budget_held)
        self.b_sop = float(b_sop)
        self.eps_final = float(eps_final)
        self.curve_sop = curve_sop
        self.curve_acc = curve_acc
        self.pareto_front = pareto_front
        self.n_evals = int(n_evals)
        self.feasible_pareto_front = feasible_pareto_front
        self.n_rejected = int(n_rejected)


class _ScreenedSearch:
    """Charge every proposal. Only rate-valid outputs have objective values."""

    def __init__(self, evaluate, n_val, cfg):
        if n_val <= 0:
            raise ValueError("Validation set must contain at least one example")
        self.evaluate = evaluate
        self.n_val = n_val
        self.cfg = cfg
        self.n_evals = 0
        self.points: list[tuple[int, float]] = []
        self.tried: list[np.ndarray] = []  # the setting behind each scored point
        self.curve_sop: list[float] = []
        self.curve_acc: list[float] = []

    def score(self, z):
        """A staged evaluator returns None on early rejection; recheck complete results too."""
        self.n_evals += 1
        result = self.evaluate(z)
        if result is not None:
            sp, corr, sop, rates = result
            if len(z) % 2 or np.shape(rates) != (len(z) // 2,):
                raise ValueError("Expected one firing rate per threshold/leak pair")
            if not homeostasis_violation(rates, self.cfg.r_min, self.cfg.r_max):
                if not math.isfinite(sp) or sp < 0 or sp != int(sp):
                    raise ValueError("Expected a non-negative spike count")
                if not 0 <= corr <= self.n_val or corr != int(corr):
                    raise ValueError("Invalid count of correct validation predictions")
                if not math.isfinite(sop) or sop < 0:
                    raise ValueError("Expected finite non-negative SOPs")
                self.points.append((int(corr), float(sop)))
                self.tried.append(np.array(z, dtype=np.float64))
                return int(sp), int(corr), float(sop), [float(r) for r in rates]

        if not self.points:
            raise ValueError("Checkpoint fails the firing-rate screen")
        # A failed slot consumes budget without a new observation or incumbent.
        self.curve_sop.append(self.curve_sop[-1])
        self.curve_acc.append(self.curve_acc[-1])
        return None

    def record_best(self, sop, correct):
        self.curve_sop.append(float(sop))
        self.curve_acc.append(float(correct) / self.n_val)


def _make_result(
    z_best,
    c_best,
    s_best,
    e_best,
    r_best,
    floor_correct,
    b_sop,
    eps_final,
    cfg,
    search,
):
    acc_ok, hom_ok, sop_ok = _final_flags(c_best, floor_correct, e_best, b_sop, eps_final, r_best, cfg)
    feas = acc_ok and hom_ok and sop_ok
    # Only rate-valid points were recorded. Apply the final constraints before dominance.
    points = [(c / search.n_val, e) for c, e in search.points]
    feasible_points = [
        (c / search.n_val, e) for c, e in search.points
        if c >= floor_correct and sop_excess(e, b_sop) - eps_final <= 1e-12
    ]
    return Phase2Result(
        z=z_best.copy(),
        correct=c_best,
        spikes=s_best,
        sop=e_best,
        layer_rates=r_best,
        feasible=feas,
        acc_floor_held=acc_ok,
        hom_held=hom_ok,
        sop_budget_held=sop_ok,
        b_sop=b_sop,
        eps_final=eps_final,
        curve_sop=search.curve_sop,
        curve_acc=search.curve_acc,
        pareto_front=extract_pareto_front(points),
        feasible_pareto_front=extract_pareto_front(feasible_points),
        n_evals=search.n_evals,
        n_rejected=search.n_evals - len(search.points),
    )


def run_afdc_optimizer(
    evaluate,
    dim: int,
    n_val: int,
    rng: np.random.Generator,
    cfg: AFDCConfig | None = None,
    *,
    step: str = "full",
    paired_crossover: bool = True,
    tune_theta: bool = True,
    tune_beta: bool = True,
    use_jde: bool = False,
    b_sop: float | None = None,
) -> Phase2Result:
    """AFDC (and ablations: step parts, scalar crossover, theta-only, AFDC-jDE)."""
    cfg = cfg or AFDCConfig()
    n = cfg.n_agents
    t_max = cfg.n_generations
    z = np.empty((n, dim), dtype=np.float64)
    z[0] = 0.5
    if n > 1:
        z[1:] = np.clip(0.5 + rng.normal(0.0, cfg.sigma, size=(n - 1, dim)), 0.0, 1.0)
        if not tune_theta:
            z[1:, 0::2] = 0.5
        if not tune_beta:
            z[1:, 1::2] = 0.5

    # Per-individual self-adaptive F and CR for jDE
    f_ind = np.full(n, 0.5, dtype=np.float64)
    cr_ind = np.full(n, cfg.cr, dtype=np.float64)

    spikes = np.empty(n, dtype=np.int64)
    correct = np.empty(n, dtype=np.int64)
    sop = np.empty(n, dtype=np.float64)
    rates = [None] * n
    search = _ScreenedSearch(evaluate, n_val, cfg)

    # Evaluate checkpoint first
    checkpoint = search.score(z[0])
    spikes[0], correct[0], sop[0], rates[0] = checkpoint
    floor_c = floor_correct_count(int(correct[0]), n_val, cfg.delta)
    if b_sop is None:
        b_sop = cfg.sop_budget_ratio * sop[0]
    eps0 = max(0.05, sop_excess(sop[0], b_sop))
    eps_final = epsilon_schedule(t_max, t_max, eps0, cfg.eps_decay)

    best_s, best_c, best_e, best_r = spikes[0], correct[0], sop[0], rates[0]
    best_z = z[0].copy()

    def track(s_i, c_i, e_i, r_i, z_i, eps_t):
        nonlocal best_s, best_c, best_e, best_r, best_z
        v_i = constraint_violation(c_i, floor_c, n_val, e_i, b_sop, eps_t, r_i, cfg)
        v_b = constraint_violation(best_c, floor_c, n_val, best_e, b_sop, eps_t, best_r, cfg)
        if deb_dominates(e_i, c_i, v_i, best_e, best_c, v_b):
            best_s, best_c, best_e, best_r, best_z = s_i, c_i, e_i, r_i, z_i.copy()
        search.record_best(best_e, best_c)

    track(spikes[0], correct[0], sop[0], rates[0], z[0], eps0)
    for i in range(1, n):
        result = search.score(z[i])
        if result is None:
            z[i] = z[0]
            spikes[i], correct[i], sop[i], rates[i] = checkpoint
            continue
        spikes[i], correct[i], sop[i], rates[i] = result
        track(spikes[i], correct[i], sop[i], rates[i], z[i], eps0)

    def pick_best(eps_t):
        idx = 0
        v_idx = constraint_violation(correct[0], floor_c, n_val, sop[0], b_sop, eps_t, rates[0], cfg)
        for j in range(1, n):
            v_j = constraint_violation(correct[j], floor_c, n_val, sop[j], b_sop, eps_t, rates[j], cfg)
            if deb_dominates(sop[j], correct[j], v_j, sop[idx], correct[idx], v_idx):
                idx, v_idx = j, v_j
        return idx

    for t in range(1, t_max + 1):
        eps_t = epsilon_schedule(t, t_max, eps0, cfg.eps_decay)
        best_idx = pick_best(eps_t)
        anchor = z[best_idx].copy()
        f_gen = scale_factor(t, t_max, cfg.f_max, cfg.f_min)

        trials = np.empty_like(z)
        t_s = np.empty(n, dtype=np.int64)
        t_c = np.empty(n, dtype=np.int64)
        t_e = np.empty(n, dtype=np.float64)
        t_r = [None] * n
        t_f = np.empty(n, dtype=np.float64)
        t_cr = np.empty(n, dtype=np.float64)

        for i in range(n):
            if use_jde:
                fi = (
                    cfg.jde_f_lo + rng.random() * (cfg.jde_f_hi - cfg.jde_f_lo)
                    if rng.random() < cfg.jde_tau1
                    else f_ind[i]
                )
                cri = rng.random() if rng.random() < cfg.jde_tau2 else cr_ind[i]
            else:
                fi = f_gen
                cri = cfg.cr
            t_f[i], t_cr[i] = fi, cri

            pool = [j for j in range(n) if j != i]
            d_idx = rng.choice(n - 1, size=2, replace=False)
            r1, r2 = pool[int(d_idx[0])], pool[int(d_idx[1])]
            jump = fi * (z[r1] - z[r2])
            near = FeasibilityStep(search, anchor, floor_c, step)
            mutant = near.limit(z[i] + fi * (near.aim(jump) - z[i]) + jump, jump)
            if paired_crossover:
                u = rng.random(dim // 2)
                forced = int(rng.integers(0, dim // 2))
            else:
                u = rng.random(dim)
                forced = int(rng.integers(0, dim))
            child = _crossover(z[i], mutant, u, forced, cri, paired_crossover)
            repaired = _repair(child, anchor, cfg.alpha)
            if not tune_theta:
                repaired[0::2] = 0.5
            if not tune_beta:
                repaired[1::2] = 0.5
            result = search.score(repaired)
            if result is None:
                continue
            trials[i] = repaired
            t_s[i], t_c[i], t_e[i], t_r[i] = result
            track(t_s[i], t_c[i], t_e[i], t_r[i], repaired, eps_t)

        for i in range(n):
            if t_r[i] is None:
                continue
            v_tr = constraint_violation(t_c[i], floor_c, n_val, t_e[i], b_sop, eps_t, t_r[i], cfg)
            v_pa = constraint_violation(correct[i], floor_c, n_val, sop[i], b_sop, eps_t, rates[i], cfg)
            if deb_dominates(t_e[i], t_c[i], v_tr, sop[i], correct[i], v_pa):
                z[i] = trials[i]
                spikes[i], correct[i], sop[i], rates[i] = t_s[i], t_c[i], t_e[i], t_r[i]
                f_ind[i], cr_ind[i] = t_f[i], t_cr[i]

    # Pick final best under eps_final across population + tracked best
    final_idx = pick_best(eps_final)
    v_pop = constraint_violation(
        correct[final_idx], floor_c, n_val, sop[final_idx], b_sop, eps_final, rates[final_idx], cfg
    )
    v_trb = constraint_violation(best_c, floor_c, n_val, best_e, b_sop, eps_final, best_r, cfg)
    if deb_dominates(sop[final_idx], correct[final_idx], v_pop, best_e, best_c, v_trb):
        best_z, best_c, best_s, best_e, best_r = (
            z[final_idx],
            correct[final_idx],
            spikes[final_idx],
            sop[final_idx],
            rates[final_idx],
        )

    return _make_result(
        best_z,
        best_c,
        best_s,
        best_e,
        best_r,
        floor_c,
        b_sop,
        eps_final,
        cfg,
        search,
    )


def run_afdc_woa(
    evaluate,
    dim: int,
    n_val: int,
    rng: np.random.Generator,
    cfg: AFDCConfig | None = None,
    *,
    b_sop: float | None = None,
) -> Phase2Result:
    """Optional hybrid: Whale Optimization Algorithm + AFDC feasibility rules."""
    cfg = cfg or AFDCConfig()
    n = cfg.n_agents
    t_max = cfg.n_generations
    z = np.empty((n, dim), dtype=np.float64)
    z[0] = 0.5
    if n > 1:
        z[1:] = np.clip(0.5 + rng.normal(0.0, cfg.sigma, size=(n - 1, dim)), 0.0, 1.0)

    spikes = np.empty(n, dtype=np.int64)
    correct = np.empty(n, dtype=np.int64)
    sop = np.empty(n, dtype=np.float64)
    rates = [None] * n
    search = _ScreenedSearch(evaluate, n_val, cfg)

    checkpoint = search.score(z[0])
    spikes[0], correct[0], sop[0], rates[0] = checkpoint
    floor_c = floor_correct_count(int(correct[0]), n_val, cfg.delta)
    if b_sop is None:
        b_sop = cfg.sop_budget_ratio * sop[0]
    eps0 = max(0.05, sop_excess(sop[0], b_sop))
    eps_final = epsilon_schedule(t_max, t_max, eps0, cfg.eps_decay)

    best_s, best_c, best_e, best_r, best_z = spikes[0], correct[0], sop[0], rates[0], z[0].copy()

    def track(s_i, c_i, e_i, r_i, z_i, eps_t):
        nonlocal best_s, best_c, best_e, best_r, best_z
        v_i = constraint_violation(c_i, floor_c, n_val, e_i, b_sop, eps_t, r_i, cfg)
        v_b = constraint_violation(best_c, floor_c, n_val, best_e, b_sop, eps_t, best_r, cfg)
        if deb_dominates(e_i, c_i, v_i, best_e, best_c, v_b):
            best_s, best_c, best_e, best_r, best_z = s_i, c_i, e_i, r_i, z_i.copy()
        search.record_best(best_e, best_c)

    track(spikes[0], correct[0], sop[0], rates[0], z[0], eps0)
    for i in range(1, n):
        result = search.score(z[i])
        if result is None:
            z[i] = z[0]
            spikes[i], correct[i], sop[i], rates[i] = checkpoint
            continue
        spikes[i], correct[i], sop[i], rates[i] = result
        track(spikes[i], correct[i], sop[i], rates[i], z[i], eps0)

    def pick_best(eps_t):
        idx = 0
        v_idx = constraint_violation(correct[0], floor_c, n_val, sop[0], b_sop, eps_t, rates[0], cfg)
        for j in range(1, n):
            v_j = constraint_violation(correct[j], floor_c, n_val, sop[j], b_sop, eps_t, rates[j], cfg)
            if deb_dominates(sop[j], correct[j], v_j, sop[idx], correct[idx], v_idx):
                idx, v_idx = j, v_j
        return idx

    for t in range(1, t_max + 1):
        eps_t = epsilon_schedule(t, t_max, eps0, cfg.eps_decay)
        best_idx = pick_best(eps_t)
        anchor = z[best_idx].copy()
        a_param = 2.0 * (1.0 - t / t_max)

        trials = np.empty_like(z)
        t_s = np.empty(n, dtype=np.int64)
        t_c = np.empty(n, dtype=np.int64)
        t_e = np.empty(n, dtype=np.float64)
        t_r = [None] * n

        for i in range(n):
            p = rng.random()
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            A_vec = 2.0 * a_param * r1 - a_param
            C_vec = 2.0 * r2
            if p < 0.5:
                if np.linalg.norm(A_vec) / math.sqrt(dim) < 1.0:
                    D_vec = np.abs(C_vec * anchor - z[i])
                    cand = anchor - A_vec * D_vec
                else:
                    rand_j = int(rng.integers(0, n))
                    D_vec = np.abs(C_vec * z[rand_j] - z[i])
                    cand = z[rand_j] - A_vec * D_vec
            else:
                l_val = rng.uniform(-1.0, 1.0)
                D_vec = np.abs(anchor - z[i])
                cand = D_vec * math.exp(1.0 * l_val) * math.cos(2.0 * math.pi * l_val) + anchor

            repaired = _repair(cand, anchor, cfg.alpha)
            result = search.score(repaired)
            if result is None:
                continue
            trials[i] = repaired
            t_s[i], t_c[i], t_e[i], t_r[i] = result
            track(t_s[i], t_c[i], t_e[i], t_r[i], repaired, eps_t)

        for i in range(n):
            if t_r[i] is None:
                continue
            v_tr = constraint_violation(t_c[i], floor_c, n_val, t_e[i], b_sop, eps_t, t_r[i], cfg)
            v_pa = constraint_violation(correct[i], floor_c, n_val, sop[i], b_sop, eps_t, rates[i], cfg)
            if deb_dominates(t_e[i], t_c[i], v_tr, sop[i], correct[i], v_pa):
                z[i] = trials[i]
                spikes[i], correct[i], sop[i], rates[i] = t_s[i], t_c[i], t_e[i], t_r[i]

    final_idx = pick_best(eps_final)
    v_pop = constraint_violation(
        correct[final_idx], floor_c, n_val, sop[final_idx], b_sop, eps_final, rates[final_idx], cfg
    )
    v_trb = constraint_violation(best_c, floor_c, n_val, best_e, b_sop, eps_final, best_r, cfg)
    if deb_dominates(sop[final_idx], correct[final_idx], v_pop, best_e, best_c, v_trb):
        best_z, best_c, best_s, best_e, best_r = (
            z[final_idx],
            correct[final_idx],
            spikes[final_idx],
            sop[final_idx],
            rates[final_idx],
        )

    return _make_result(
        best_z,
        best_c,
        best_s,
        best_e,
        best_r,
        floor_c,
        b_sop,
        eps_final,
        cfg,
        search,
    )


def _penalty_score(
    correct: int,
    floor_c: int,
    n_val: int,
    sop: float,
    sop_ckpt: float,
    b_sop: float,
    cfg: AFDCConfig,
) -> float:
    v_acc = max(0.0, (floor_c - int(correct)) / max(1, int(n_val)))
    v_sop = sop_excess(sop, b_sop)
    return float(sop / max(1.0, sop_ckpt) + cfg.penalty_acc * v_acc + cfg.penalty_sop * v_sop)


def run_penalty_de(
    evaluate,
    dim: int,
    n_val: int,
    rng: np.random.Generator,
    cfg: AFDCConfig | None = None,
    *,
    standard_de: bool = False,
    step: str = "none",
    b_sop: float | None = None,
) -> Phase2Result:
    """Static-penalty AFDC (standard_de=False) or DE/rand/1/bin (standard_de=True), with or without the step."""
    cfg = cfg or AFDCConfig()
    n = cfg.n_agents
    t_max = cfg.n_generations
    z = np.empty((n, dim), dtype=np.float64)
    z[0] = 0.5
    if n > 1:
        if standard_de:
            z[1:] = rng.random((n - 1, dim))
        else:
            z[1:] = np.clip(0.5 + rng.normal(0.0, cfg.sigma, size=(n - 1, dim)), 0.0, 1.0)

    spikes = np.empty(n, dtype=np.int64)
    correct = np.empty(n, dtype=np.int64)
    sop = np.empty(n, dtype=np.float64)
    rates = [None] * n
    scores = np.empty(n, dtype=np.float64)
    search = _ScreenedSearch(evaluate, n_val, cfg)

    checkpoint = search.score(z[0])
    spikes[0], correct[0], sop[0], rates[0] = checkpoint
    sop_ckpt = float(sop[0])
    floor_c = floor_correct_count(int(correct[0]), n_val, cfg.delta)
    if b_sop is None:
        b_sop = cfg.sop_budget_ratio * sop_ckpt
    eps0 = max(0.05, sop_excess(sop_ckpt, b_sop))
    eps_final = epsilon_schedule(t_max, t_max, eps0, cfg.eps_decay)

    scores[0] = _penalty_score(correct[0], floor_c, n_val, sop[0], sop_ckpt, b_sop, cfg)
    best_sc = scores[0]
    best_s, best_c, best_e, best_r, best_z = spikes[0], correct[0], sop[0], rates[0], z[0].copy()

    def track(s_i, c_i, e_i, r_i, z_i, sc_i):
        nonlocal best_sc, best_s, best_c, best_e, best_r, best_z
        if sc_i < best_sc:
            best_sc, best_s, best_c, best_e, best_r, best_z = sc_i, s_i, c_i, e_i, r_i, z_i.copy()
        search.record_best(best_e, best_c)

    track(spikes[0], correct[0], sop[0], rates[0], z[0], scores[0])
    for i in range(1, n):
        result = search.score(z[i])
        if result is None:
            z[i] = z[0]
            spikes[i], correct[i], sop[i], rates[i] = checkpoint
            scores[i] = scores[0]
            continue
        spikes[i], correct[i], sop[i], rates[i] = result
        scores[i] = _penalty_score(correct[i], floor_c, n_val, sop[i], sop_ckpt, b_sop, cfg)
        track(spikes[i], correct[i], sop[i], rates[i], z[i], scores[i])

    for t in range(1, t_max + 1):
        best_idx = int(np.argmin(scores))
        anchor = z[best_idx].copy()
        f_val = 0.5 if standard_de else scale_factor(t, t_max, cfg.f_max, cfg.f_min)

        trials = np.empty_like(z)
        t_s = np.empty(n, dtype=np.int64)
        t_c = np.empty(n, dtype=np.int64)
        t_e = np.empty(n, dtype=np.float64)
        t_r = [None] * n
        t_sc = np.empty(n, dtype=np.float64)

        for i in range(n):
            pool = [j for j in range(n) if j != i]
            if standard_de:
                d_idx = rng.choice(n - 1, size=3, replace=False)
                r1, r2, r3 = pool[int(d_idx[0])], pool[int(d_idx[1])], pool[int(d_idx[2])]
                jump = f_val * (z[r2] - z[r3])
                near = FeasibilityStep(search, anchor, floor_c, step)
                shift = near.aim(jump) - anchor  # rand/1 has no pull towards the best to redirect
                mutant = near.limit(z[r1] + shift + jump, jump)
                u = rng.random(dim)
                forced = int(rng.integers(0, dim))
                child = _crossover(z[i], mutant, u, forced, cfg.cr, paired=False)
                repaired = np.clip(child, 0.0, 1.0)
            else:
                d_idx = rng.choice(n - 1, size=2, replace=False)
                r1, r2 = pool[int(d_idx[0])], pool[int(d_idx[1])]
                jump = f_val * (z[r1] - z[r2])
                near = FeasibilityStep(search, anchor, floor_c, step)
                mutant = near.limit(z[i] + f_val * (near.aim(jump) - z[i]) + jump, jump)
                u = rng.random(dim // 2)
                forced = int(rng.integers(0, dim // 2))
                child = _crossover(z[i], mutant, u, forced, cfg.cr, paired=True)
                repaired = _repair(child, anchor, cfg.alpha)

            result = search.score(repaired)
            if result is None:
                continue
            trials[i] = repaired
            t_s[i], t_c[i], t_e[i], t_r[i] = result
            t_sc[i] = _penalty_score(t_c[i], floor_c, n_val, t_e[i], sop_ckpt, b_sop, cfg)
            track(t_s[i], t_c[i], t_e[i], t_r[i], repaired, t_sc[i])

        for i in range(n):
            if t_r[i] is not None and t_sc[i] < scores[i]:
                z[i] = trials[i]
                spikes[i], correct[i], sop[i], rates[i], scores[i] = (
                    t_s[i],
                    t_c[i],
                    t_e[i],
                    t_r[i],
                    t_sc[i],
                )

    return _make_result(
        best_z,
        best_c,
        best_s,
        best_e,
        best_r,
        floor_c,
        b_sop,
        eps_final,
        cfg,
        search,
    )


def run_pso(
    evaluate,
    dim: int,
    n_val: int,
    rng: np.random.Generator,
    cfg: AFDCConfig | None = None,
    *,
    step: str = "none",
    b_sop: float | None = None,
) -> Phase2Result:
    """Synchronous PSO under the same proposal budget and static-budget Deb rules, with or without the step."""
    cfg = cfg or AFDCConfig()
    n = cfg.n_agents
    t_max = cfg.n_generations
    x = np.empty((n, dim), dtype=np.float64)
    v = np.zeros((n, dim), dtype=np.float64)
    x[0] = 0.5
    if n > 1:
        x[1:] = rng.random((n - 1, dim))
        v[1:] = rng.uniform(-cfg.pso_vmax, cfg.pso_vmax, size=(n - 1, dim))

    pbest_x = x.copy()
    pbest_s = np.empty(n, dtype=np.int64)
    pbest_c = np.empty(n, dtype=np.int64)
    pbest_e = np.empty(n, dtype=np.float64)
    pbest_r = [None] * n
    search = _ScreenedSearch(evaluate, n_val, cfg)

    checkpoint = search.score(x[0])
    pbest_s[0], pbest_c[0], pbest_e[0], pbest_r[0] = checkpoint
    floor_c = floor_correct_count(int(pbest_c[0]), n_val, cfg.delta)
    if b_sop is None:
        b_sop = cfg.sop_budget_ratio * pbest_e[0]
    eps0 = max(0.05, sop_excess(pbest_e[0], b_sop))
    eps_final = epsilon_schedule(t_max, t_max, eps0, cfg.eps_decay)

    best_s, best_c, best_e, best_r, best_z = (
        pbest_s[0],
        pbest_c[0],
        pbest_e[0],
        pbest_r[0],
        x[0].copy(),
    )

    def track(s_i, c_i, e_i, r_i, z_i):
        nonlocal best_s, best_c, best_e, best_r, best_z
        v_i = constraint_violation(c_i, floor_c, n_val, e_i, b_sop, eps_final, r_i, cfg)
        v_b = constraint_violation(best_c, floor_c, n_val, best_e, b_sop, eps_final, best_r, cfg)
        if deb_dominates(e_i, c_i, v_i, best_e, best_c, v_b):
            best_s, best_c, best_e, best_r, best_z = s_i, c_i, e_i, r_i, z_i.copy()
        search.record_best(best_e, best_c)

    track(pbest_s[0], pbest_c[0], pbest_e[0], pbest_r[0], x[0])
    for i in range(1, n):
        result = search.score(x[i])
        if result is None:
            x[i] = pbest_x[i] = x[0]
            v[i] = 0.0
            pbest_s[i], pbest_c[i], pbest_e[i], pbest_r[i] = checkpoint
            continue
        pbest_s[i], pbest_c[i], pbest_e[i], pbest_r[i] = result
        track(pbest_s[i], pbest_c[i], pbest_e[i], pbest_r[i], x[i])

    def pick_gbest():
        idx = 0
        v_idx = constraint_violation(pbest_c[0], floor_c, n_val, pbest_e[0], b_sop, eps_final, pbest_r[0], cfg)
        for j in range(1, n):
            v_j = constraint_violation(pbest_c[j], floor_c, n_val, pbest_e[j], b_sop, eps_final, pbest_r[j], cfg)
            if deb_dominates(pbest_e[j], pbest_c[j], v_j, pbest_e[idx], pbest_c[idx], v_idx):
                idx, v_idx = j, v_j
        return idx

    gbest = pick_gbest()
    for t in range(1, t_max + 1):
        w_t = cfg.pso_w_max - (cfg.pso_w_max - cfg.pso_w_min) * (t / t_max)
        g_pos = pbest_x[gbest].copy()
        for i in range(n):
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            own = w_t * v[i] + cfg.pso_c1 * r1 * (pbest_x[i] - x[i])
            near = FeasibilityStep(search, g_pos, floor_c, step)
            vel = own + cfg.pso_c2 * r2 * (near.aim(own) - x[i])
            vel = np.clip(vel, -cfg.pso_vmax, cfg.pso_vmax)
            free = x[i] + vel
            raw_x = near.limit(free, own)
            vel = vel + (raw_x - free)
            proposal = np.clip(raw_x, 0.0, 1.0)
            result = search.score(proposal)
            if result is None:
                v[i] = 0.0
                continue
            v[i] = np.where((raw_x < 0.0) | (raw_x > 1.0), 0.0, vel)
            x[i] = proposal
            ts, tc, te, tr = result
            track(ts, tc, te, tr, x[i])
            v_tr = constraint_violation(tc, floor_c, n_val, te, b_sop, eps_final, tr, cfg)
            v_pb = constraint_violation(pbest_c[i], floor_c, n_val, pbest_e[i], b_sop, eps_final, pbest_r[i], cfg)
            if deb_dominates(te, tc, v_tr, pbest_e[i], pbest_c[i], v_pb):
                pbest_x[i] = x[i].copy()
                pbest_s[i], pbest_c[i], pbest_e[i], pbest_r[i] = ts, tc, te, tr
        gbest = pick_gbest()

    return _make_result(
        best_z,
        best_c,
        best_s,
        best_e,
        best_r,
        floor_c,
        b_sop,
        eps_final,
        cfg,
        search,
    )


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _matern52_kernel(X1: np.ndarray, X2: np.ndarray, lengthscale: float) -> np.ndarray:
    diff = X1[:, None, :] - X2[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12) / lengthscale
    s5 = math.sqrt(5.0) * r
    return (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)


def _fit_gp(X, y, lengthscale, noise=1e-4):
    """Gaussian process on standardized targets. Returns predict(points) -> (mean, sd), and the target mean and sd."""
    y_mean, y_std = float(y.mean()), float(y.std()) + 1e-6
    K = _matern52_kernel(X, X, lengthscale) + noise * np.eye(len(X))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(K + 1e-3 * np.eye(len(X)))
    weights = np.linalg.solve(L.T, np.linalg.solve(L, (y - y_mean) / y_std))

    def predict(points):
        K_star = _matern52_kernel(points, X, lengthscale)
        V = np.linalg.solve(L, K_star.T)
        return K_star @ weights, np.sqrt(np.maximum(1e-9, 1.0 - np.sum(V * V, axis=0)))

    return predict, y_mean, y_std


def run_bayesian_opt(
    evaluate,
    dim: int,
    n_val: int,
    rng: np.random.Generator,
    cfg: AFDCConfig | None = None,
    *,
    b_sop: float | None = None,
    n_candidates: int = 256,
) -> Phase2Result:
    """Constrained Bayesian Optimization (Matérn-5/2 GP + Constrained Expected Improvement)
    under the same proposal budget.
    """
    cfg = cfg or AFDCConfig()
    budget = cfg.n_agents * (cfg.n_generations + 1)
    n_init = min(max(2 * dim, 16), budget)

    X = np.empty((budget, dim), dtype=np.float64)
    y_sop = np.empty(budget, dtype=np.float64)
    y_viol = np.empty(budget, dtype=np.float64)
    search = _ScreenedSearch(evaluate, n_val, cfg)

    # Eval 0: checkpoint
    X[0] = 0.5
    s0, c0, e0, r0 = search.score(X[0])
    sop_ckpt = float(e0)
    floor_c = floor_correct_count(c0, n_val, cfg.delta)
    if b_sop is None:
        b_sop = cfg.sop_budget_ratio * sop_ckpt
    eps0 = max(0.05, sop_excess(sop_ckpt, b_sop))
    eps_final = epsilon_schedule(cfg.n_generations, cfg.n_generations, eps0, cfg.eps_decay)

    y_sop[0] = e0 / max(1.0, sop_ckpt)
    y_viol[0] = constraint_violation(c0, floor_c, n_val, e0, b_sop, eps_final, r0, cfg)
    best_s, best_c, best_e, best_r, best_z = s0, c0, e0, r0, X[0].copy()
    best_v = y_viol[0]
    search.record_best(best_e, best_c)

    rejected: list[np.ndarray] = []

    def observe(zk):
        nonlocal best_s, best_c, best_e, best_r, best_z, best_v
        # X holds scored tries only; rejected ones have no energy or accuracy and are kept apart.
        k = len(search.points)
        result = search.score(zk)
        if result is None:
            rejected.append(zk.copy())
            return
        X[k] = zk
        sk, ck, ek, rk = result
        vk = constraint_violation(ck, floor_c, n_val, ek, b_sop, eps_final, rk, cfg)
        y_sop[k] = ek / max(1.0, sop_ckpt)
        y_viol[k] = vk
        if deb_dominates(ek, ck, vk, best_e, best_c, best_v):
            best_s, best_c, best_e, best_r, best_z, best_v = sk, ck, ek, rk, zk.copy(), vk
        search.record_best(best_e, best_c)

    # Initial design: half local Gaussian, half uniform box
    for k in range(1, n_init):
        if k <= n_init // 2:
            zk = np.clip(0.5 + rng.normal(0.0, cfg.sigma, size=dim), 0.0, 1.0)
        else:
            zk = rng.random(dim)
        observe(zk)

    lengthscale = 0.35 * math.sqrt(dim)

    # Sequential GP-CEI loop (refit every step; cap GP window to last 200 + best points for speed)
    for _ in range(n_init, budget):
        k = len(search.points)
        if k < 2:
            # Only the checkpoint survived. Spend the next slot on a local proposal.
            observe(np.clip(best_z + rng.normal(0.0, cfg.sigma, size=dim), 0.0, 1.0))
            continue
        if k <= 200:
            idx = np.arange(k)
        else:
            # Keep top 80 lowest-violation/SOP points + 120 most recent
            order = np.argsort(y_viol[:k] * 100.0 + y_sop[:k])[:80]
            recent = np.arange(k - 120, k)
            idx = np.unique(np.concatenate([order, recent]))

        energy, ys_mean, ys_std = _fit_gp(X[idx], y_sop[idx], lengthscale)
        # The limit model also learns from rejected tries. Each counts as the worst violation seen so far.
        banned = rejected[-200:]
        worst = max(0.05, float(y_viol[:k].max()))
        limits, yv_mean, yv_std = _fit_gp(
            np.vstack([X[idx], *banned]), np.concatenate([y_viol[idx], np.full(len(banned), worst)]), lengthscale)

        # Mix global uniform + local perturbations around best_z
        n_loc = n_candidates // 2
        C_loc = np.clip(best_z + rng.normal(0.0, 0.12, size=(n_loc, dim)), 0.0, 1.0)
        C_glb = rng.random((n_candidates - n_loc, dim))
        C = np.vstack([C_loc, C_glb])

        mu_s, std = energy(C)
        mu_v, std_v = limits(C)

        # Probability of feasibility P(v <= 0)
        z_feas = (0.0 - (mu_v * yv_std + yv_mean)) / (std_v * yv_std + 1e-9)
        p_feas = _norm_cdf(z_feas)

        # Expected improvement on SOP among feasible or overall best
        feas_mask = y_viol[:k] <= 1e-12
        if np.any(feas_mask):
            f_best = (float(np.min(y_sop[:k][feas_mask])) - ys_mean) / ys_std
            imp = f_best - mu_s
            z_ei = imp / (std + 1e-9)
            ei = np.maximum(0.0, imp * _norm_cdf(z_ei) + std * _norm_pdf(z_ei))
            acq = ei * p_feas + 1e-6 * p_feas
        else:
            # Minimize violation first
            v_best = (float(np.min(y_viol[:k])) - yv_mean) / yv_std
            imp = v_best - mu_v
            z_ei = imp / (std_v + 1e-9)
            acq = np.maximum(0.0, imp * _norm_cdf(z_ei) + std_v * _norm_pdf(z_ei))

        zk = C[int(np.argmax(acq))]
        observe(zk)

    return _make_result(
        best_z,
        best_c,
        best_s,
        best_e,
        best_r,
        floor_c,
        b_sop,
        eps_final,
        cfg,
        search,
    )
