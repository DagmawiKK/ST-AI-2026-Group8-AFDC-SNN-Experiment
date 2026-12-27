"""Further rivals: CMA-ES, NSGA-II, and two rules that tune one number instead of every threshold and leak.

They start from the trained network, count every try, and leave the choice of the returned answer to the runner, like all
other methods.
"""

from __future__ import annotations

import numpy as np

from afdc_optimizer import (
    AFDCConfig, _make_result, _ScreenedSearch, constraint_violation, epsilon_schedule, floor_correct_count, sop_excess,
)


class _Tries:
    """Scores settings and ranks them by the same rules as PSO: missed limits first, then energy."""

    def __init__(self, evaluate, dim, n_val, cfg):
        self.cfg, self.n_val, self.budget = cfg, n_val, cfg.n_agents * (cfg.n_generations + 1)
        self.search = _ScreenedSearch(evaluate, n_val, cfg)
        self.start = np.full(dim, 0.5)
        _, correct, sop, _ = first = self.search.score(self.start)
        self.floor, self.limit = floor_correct_count(correct, n_val, cfg.delta), cfg.sop_budget_ratio * sop
        eps0 = max(0.05, sop_excess(sop, self.limit))
        self.eps = epsilon_schedule(cfg.n_generations, cfg.n_generations, eps0, cfg.eps_decay)
        self.best, self.best_rank = (self.start, first), self.rank(first)
        self.search.record_best(sop, correct)

    @property
    def left(self):
        return self.budget - self.search.n_evals

    def rank(self, score):
        if score is None:  # outside the firing band
            return np.inf, np.inf
        _, correct, sop, rates = score
        return constraint_violation(correct, self.floor, self.n_val, sop, self.limit, self.eps, rates, self.cfg), sop

    def test(self, z):
        score = self.search.score(z)
        if score is not None:
            if self.rank(score) < self.best_rank:
                self.best, self.best_rank = (np.array(z), score), self.rank(score)
            self.search.record_best(self.best[1][2], self.best[1][1])
        return score

    def result(self):
        z, (spikes, correct, sop, rates) = self.best
        return _make_result(z, correct, spikes, sop, rates, self.floor, self.limit, self.eps, self.cfg, self.search)


def run_cma_es(evaluate, dim, n_val, rng, cfg=None, sigma=0.2):
    """CMA-ES (Hansen, arXiv:1604.00772) with its default settings: rank-one and rank-mu update, step-size control.

    Samples outside the box are moved to its edge. When a run has converged, it restarts from the best setting so far.
    """
    cfg = cfg or AFDCConfig()
    tries, start_sigma = _Tries(evaluate, dim, n_val, cfg), sigma
    size = 4 + int(3 * np.log(dim))
    weights = np.log((size + 1) / 2) - np.log(np.arange(1, size // 2 + 1))
    weights /= weights.sum()
    mu = 1 / (weights**2).sum()
    c_sigma = (mu + 2) / (dim + mu + 5)
    damping = 1 + 2 * max(0.0, np.sqrt((mu - 1) / (dim + 1)) - 1) + c_sigma
    c_path = (4 + mu / dim) / (dim + 4 + 2 * mu / dim)
    c_one = 2 / ((dim + 1.3) ** 2 + mu)
    c_mu = min(1 - c_one, 2 * (mu - 2 + 1 / mu) / ((dim + 2) ** 2 + mu))
    expected = np.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))  # mean length of a standard normal vector

    while tries.left:
        mean, sigma, shape = tries.best[0].copy(), start_sigma, np.eye(dim)
        path_sigma = path = np.zeros(dim)
        generation = 0
        while tries.left and sigma > 1e-3:
            generation += 1
            values, axes = np.linalg.eigh(shape)
            scale = np.sqrt(np.maximum(values, 1e-12))
            z = np.clip(mean + sigma * (rng.normal(size=(min(size, tries.left), dim)) * scale) @ axes.T, 0.0, 1.0)
            ranks = [tries.rank(tries.test(setting)) for setting in z]
            if len(z) < size:
                break
            steps = (z[sorted(range(size), key=ranks.__getitem__)[:len(weights)]] - mean) / sigma
            step = weights @ steps
            mean = mean + sigma * step
            path_sigma = ((1 - c_sigma) * path_sigma
                          + np.sqrt(c_sigma * (2 - c_sigma) * mu) * axes @ ((axes.T @ step) / scale))
            length = np.linalg.norm(path_sigma)
            steady = length / np.sqrt(1 - (1 - c_sigma) ** (2 * generation)) < (1.4 + 2 / (dim + 1)) * expected
            path = (1 - c_path) * path + steady * np.sqrt(c_path * (2 - c_path) * mu) * step
            shape = ((1 - c_one - c_mu + (not steady) * c_one * c_path * (2 - c_path)) * shape
                     + c_one * np.outer(path, path) + c_mu * (steps.T * weights) @ steps)
            sigma = min(sigma * np.exp(c_sigma / damping * (length / expected - 1)), 0.5)
    return tries.result()


def _fronts(cost):
    """Front number of every row (0: no other row is at least as good in both columns and better in one)."""
    better = (cost[:, None] <= cost[None]).all(axis=2) & (cost[:, None] < cost[None]).any(axis=2)
    front, level = np.full(len(cost), -1), 0
    while (front < 0).any():
        open_ = front < 0
        front[open_ & ~better[open_].any(axis=0)] = level
        level += 1
    return front


def _crowding(cost, front):
    distance = np.zeros(len(cost))
    for level in range(front.max() + 1):
        members = np.flatnonzero(front == level)
        for column in cost.T:
            order = members[np.argsort(column[members], kind="stable")]
            values = column[order]
            distance[order[[0, -1]]] = np.inf
            if len(order) > 2 and np.isfinite(values).all() and values[-1] > values[0]:
                distance[order[1:-1]] += (values[2:] - values[:-2]) / (values[-1] - values[0])
    return distance


def run_nsga2(evaluate, dim, n_val, rng, cfg=None, crossover=0.9, eta_c=15.0, eta_m=20.0):
    """NSGA-II (Deb et al. 2002): energy and wrong answers as two goals; settings outside the firing band rank last."""
    cfg = cfg or AFDCConfig()
    tries, n = _Tries(evaluate, dim, n_val, cfg), cfg.n_agents

    def cost(score):
        return (np.inf, np.inf) if score is None else (score[2], n_val - score[1])

    z = np.vstack([tries.start, rng.random((n - 1, dim))])
    costs = np.array([cost(tries.best[1]), *(cost(tries.test(row)) for row in z[1:])])
    for _ in range(cfg.n_generations):
        front = _fronts(costs)
        order = np.lexsort((-_crowding(costs, front), front))
        place = np.empty(n, dtype=int)
        place[order] = np.arange(n)
        pairs = rng.integers(0, n, (n + n % 2, 2))
        parents = z[np.where(place[pairs[:, 0]] <= place[pairs[:, 1]], pairs[:, 0], pairs[:, 1])]  # binary tournaments
        first, second = parents[0::2], parents[1::2]
        u = rng.random(first.shape)
        spread = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
        spread = np.where((rng.random((len(first), 1)) <= crossover) & (rng.random(first.shape) <= 0.5), spread, 1.0)
        middle, half = (first + second) / 2, spread * (first - second) / 2
        children = np.vstack([middle + half, middle - half])[:n]
        u = rng.random(children.shape)
        change = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
        children = np.clip(children + (rng.random(children.shape) < 1 / dim) * change, 0.0, 1.0)
        z = np.vstack([z, children])
        costs = np.vstack([costs, [cost(tries.test(row)) for row in children]])
        front = _fronts(costs)
        keep = np.lexsort((-_crowding(costs, front), front))[:n]
        z, costs = z[keep], costs[keep]
    return tries.result()


def _tune_one_number(tries, setting, first, last, coarse=20, fine=10):
    """Try 20 even values from `first` to `last`, then close in on the limit beyond the cheapest allowed one."""
    def allowed(value):
        score = tries.test(setting(value))
        return score is not None and score[1] >= tries.floor, np.inf if score is None else score[2]

    coarse = min(coarse, tries.left)
    values = np.linspace(first, last, coarse)
    outcomes = [allowed(value) for value in values]
    good = [i for i, (ok, _) in enumerate(outcomes) if ok]
    if good:
        i = min(good, key=lambda i: outcomes[i][1])
        inside, outside = values[i], values[min(i + 1, coarse - 1)]
        for _ in range(min(fine, tries.left) if i + 1 < coarse else 0):
            middle = (inside + outside) / 2
            inside, outside = (middle, outside) if allowed(middle)[0] else (inside, middle)
    return tries.result()


def run_one_factor(evaluate, dim, n_val, rng, cfg=None):
    """No search over layers: all thresholds are raised by the same factor, as far as the limits allow."""
    cfg = cfg or AFDCConfig()

    def setting(z):
        return np.where(np.arange(dim) % 2, 0.5, z)

    return _tune_one_number(_Tries(evaluate, dim, n_val, cfg), setting, 0.5 + 0.5 / 20, 1.0)


def run_threshold_balancing(evaluate, dim, n_val, rng, cfg=None, *, theta0, potentials):
    """Percentile threshold balancing (Diehl et al. 2015; Rueckauer et al. 2017), applied to a trained spiking network.

    Every threshold becomes the same percentile of its layer's membrane potentials, which are measured once in the
    trained network, on training clips. The percentile is the only number tuned. `potentials(share)` returns, for every
    layer, the potential that this share of all neurons and time steps exceeds.
    """
    cfg = cfg or AFDCConfig()

    def setting(share):
        z = np.full(dim, 0.5)
        z[0::2] = np.clip(0.5 + (potentials(share) / theta0 - 1) / (2 * cfg.eta_theta), 0.0, 1.0)
        return z

    return _tune_one_number(_Tries(evaluate, dim, n_val, cfg), setting, cfg.r_max, cfg.r_min)
