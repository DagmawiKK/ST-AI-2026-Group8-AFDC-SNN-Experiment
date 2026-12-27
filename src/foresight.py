"""AFDC with foresight: differential evolution that forecasts its children and tests only the most promising one.

Every agent forms the children that mutation and layer-paired crossover give it with every pair of other agents. What the
tries so far measured is enough to forecast how each child would do, so one network run is spent on the best forecast
only. No gradient, no weight change and no extra network run is involved.

The same foresight can choose among moves made by PSO or at random. Those versions are the controls that show what the
evolution contributes and what the foresight contributes.
"""

from __future__ import annotations

import numpy as np
import torch

from afdc_optimizer import (
    AFDCConfig, _make_result, _norm_cdf, _penalty_score, _ScreenedSearch, epsilon_schedule, floor_correct_count,
    scale_factor, sop_excess,
)
from feasibility_step import NEAREST, _least_squares

MEMORIES = ("clips", "count")
TINY = 1e-9


def _basis(z):
    return np.column_stack([np.ones(len(z)), z - 0.5])


class Foresight:
    """Forecasts for settings that have not been tried, from everything the tries of one search measured.

    Two memories forecast the number of right answers. "clips" adds up the class votes of all tries, clip by clip, with
    the least-squares weights that reproduce the new setting. "count" fits a line with one bend to the counts of the 40
    nearest tries. Each memory is corrected by its mean miss on the last children and trusted as much as it was exact on them.
    """

    def __init__(self, labels, memories=MEMORIES):
        if not memories or not set(memories) <= set(MEMORIES):
            raise ValueError(f"Unknown memories: {memories}")
        self.labels, self.memories = np.asarray(labels), memories
        self.z, self.correct, self.votes, self.layer_sop, self.rates = [], [], [], [], []
        self.gram = self.cross = 0.0

    def add(self, z, correct, votes, layer_sop, rates):
        """Remember one scored try."""
        self.z.append(z)
        self.correct.append(correct)
        self.votes.append(votes.ravel())
        self.layer_sop.append(np.log(np.maximum(layer_sop[:-1], TINY)))  # output spikes drive no further synapse
        self.rates.append(np.log(np.maximum(rates, TINY)))
        row = _basis(z[None])[0]
        self.gram = self.gram + np.outer(row, row)
        self.cross = self.cross + np.outer(row, self.votes[-1]).astype(np.float32)

    def limits(self, z):
        """Forecast energy (SOPs per clip) and firing rate of every layer: straight lines on a log scale."""
        inverse = np.linalg.pinv(self.gram, hermitian=True) @ _basis(np.array(self.z)).T
        rows = _basis(z)
        return np.exp(rows @ (inverse @ np.array(self.layer_sop))).sum(axis=1), np.exp(rows @ (inverse @ np.array(self.rates)))

    def right_answers(self, z, near, leave_out=None):
        """One column per memory, not yet corrected. `leave_out` hides one try, to measure how well it would be forecast."""
        columns = []
        if "clips" in self.memories:
            gram, cross = self.gram, self.cross
            if leave_out is not None:
                row = _basis(self.z[leave_out][None])[0]
                gram, cross = gram - np.outer(row, row), cross - np.outer(row, self.votes[leave_out])
            weights = (np.linalg.pinv(gram, hermitian=True) @ cross).astype(np.float32)
            votes = (_basis(z).astype(np.float32) @ weights).reshape(len(z), len(self.labels), -1)
            answers = torch.from_numpy(votes).argmax(dim=2).numpy()  # same as NumPy's argmax, several times faster
            columns.append((answers == self.labels).sum(axis=1).astype(float))
        if "count" in self.memories:
            keep = [i for i in range(len(self.z)) if i != leave_out]
            x = np.array(self.z)[keep] - near
            square = (x**2).sum(axis=1)
            nearest = np.argsort(square, kind="stable")[:NEAREST]
            fit = _least_squares(np.array(self.correct, dtype=float)[keep][nearest], x[nearest], -square[nearest] / 2)
            step = z - near
            columns.append(fit[0] + step @ fit[1:-1] - fit[-1] * (step**2).sum(axis=1) / 2)
        return np.column_stack(columns)


class ForesightSearch:
    """One search: scores tries, keeps the best allowed one and lets the forecast decide which candidate is tried next."""

    def __init__(self, evaluate, dim, n_val, rng, cfg, response, labels, memories=MEMORIES, tune_beta=True, penalty=False):
        self.cfg, self.n, self.n_val, self.response = cfg, cfg.n_agents, n_val, response
        self.tune_beta, self.penalty = tune_beta, penalty
        self.screen = _ScreenedSearch(evaluate, n_val, cfg)
        self.foresight = Foresight(labels, memories)
        self.z, self.scores, self.misses, self.best = [], [], None, 0
        start = np.vstack([np.full(dim, 0.5), np.clip(0.5 + rng.normal(0.0, cfg.sigma, (self.n - 1, dim)), 0.0, 1.0)])
        self.start = [self.test(z) for z in start]

    def test(self, z):
        """Spend one try. Returns its index; a try outside the firing band has no score."""
        z = np.array(z, dtype=np.float64)
        if not self.tune_beta:
            z[1::2] = 0.5
        score = self.screen.score(z)
        self.z.append(z)
        self.scores.append(score)
        if score is not None:
            _, correct, sop, rates = score
            if len(self.scores) == 1:
                self.floor = floor_correct_count(correct, self.n_val, self.cfg.delta)
            votes, layer_sop = self.response()
            self.foresight.add(z, correct, votes, layer_sop, rates)
            if correct >= self.floor and sop < self.scores[self.best][2]:
                self.best = len(self.scores) - 1
            self.screen.record_best(self.scores[self.best][2], self.scores[self.best][1])
        return len(self.scores) - 1

    def birth(self, candidates):
        """Try the candidate with the largest forecast energy saving times its chance to hold the accuracy floor."""
        memory, cfg = self.foresight, self.cfg
        if not self.tune_beta:
            candidates[:, 1::2] = 0.5
        if self.misses is None:  # first child: each starting try is forecast from the others
            self.misses = [memory.right_answers(z[None], z, leave_out=i)[0] - memory.correct[i]
                           for i, z in enumerate(memory.z)]
        last = np.array(self.misses[-self.n:])
        bias, variance = last.mean(axis=0), np.maximum(last.var(axis=0, ddof=1), 1.0)
        trust = (1 / variance) / (1 / variance).sum()
        spread = max(float(((last - bias) @ trust).std(ddof=1)), 1.0)

        sop, rates = memory.limits(candidates)
        start_sop = self.scores[0][2]
        in_band = ((rates >= cfg.r_min) & (rates <= cfg.r_max)).all(axis=1)
        saving = np.maximum(self.scores[self.best][2] / start_sop - sop / start_sop, 0.0)
        hopeful = np.flatnonzero(saving * in_band)  # nothing else can have a gain, so nothing else needs a forecast
        gain = np.zeros(1)
        if len(hopeful):
            raw = memory.right_answers(candidates[hopeful], self.z[self.best])
            gain = saving[hopeful] * _norm_cdf(((raw - bias) @ trust - self.floor + 0.5) / spread)
        if gain.max() > 0:
            pick, forecast = hopeful[np.argmax(gain)], raw[np.argmax(gain)]
        else:  # nothing cheaper is in sight: Deb's rules on the forecasts
            raw = memory.right_answers(candidates, self.z[self.best])
            correct = (raw - bias) @ trust
            violation = (10 * np.maximum(0, self.floor - correct) / self.n_val
                         + np.maximum(0, cfg.r_min - rates).sum(axis=1) + np.maximum(0, rates - cfg.r_max).sum(axis=1))
            pick = np.argmin(np.where(violation <= 0, sop / start_sop, 10 + violation))
            forecast = raw[pick]
        child = self.test(candidates[pick])
        if self.scores[child] is not None:
            self.misses.append(forecast - self.scores[child][1])
        return child

    def survivor(self, parent, child):
        """Deb's rules on measured values: fewer missing right answers first, then less energy.

        `penalty` replaces them by the paper's static penalty, which adds energy and missed limits up to one number.
        """
        def rank(i):
            if self.scores[i] is None:
                return np.inf, 0.0
            _, correct, sop, _ = self.scores[i]
            if self.penalty:
                start = self.scores[0][2]
                return _penalty_score(correct, self.floor, self.n_val, sop, start, self.cfg.sop_budget_ratio * start, self.cfg), 0.0
            return max(0, self.floor - correct), sop
        return child if rank(child) < rank(parent) else parent

    def result(self):
        spikes, correct, sop, rates = self.scores[self.best]
        start_sop, cfg = self.scores[0][2], self.cfg
        budget = cfg.sop_budget_ratio * start_sop
        eps = epsilon_schedule(cfg.n_generations, cfg.n_generations, max(0.05, sop_excess(start_sop, budget)), cfg.eps_decay)
        return _make_result(self.z[self.best], correct, spikes, sop, rates, self.floor, budget, eps, cfg, self.screen)


def _forced_genes(rng, crossed, genes):
    """Every child takes at least one gene from its mutant."""
    crossed[np.arange(len(crossed)), rng.integers(0, genes, len(crossed))] = True
    return crossed


def run_afdc(evaluate, dim, n_val, rng, cfg=None, paired=True, **options):
    """AFDC: m = z + F (best - z) + F (a - b) for every pair (a, b) of other agents, and layer-paired crossover."""
    cfg = cfg or AFDCConfig()
    search = ForesightSearch(evaluate, dim, n_val, rng, cfg, **options)
    n, agents = cfg.n_agents, search.start
    first, second = np.array([(a, b) for a in range(n) for b in range(n) if a != b]).T
    together = 2 if paired else 1  # a layer's threshold and leak are inherited together, or each on its own
    for t in range(1, cfg.n_generations + 1):
        f = scale_factor(t, cfg.n_generations, cfg.f_max, cfg.f_min)
        z = np.array([search.z[i] for i in agents])
        children = []
        for i in range(n):
            others = (first != i) & (second != i)
            best = search.z[search.best]
            mutants = z[i] + f * (best - z[i]) + f * (z[first[others]] - z[second[others]])
            genes = dim // together
            crossed = _forced_genes(rng, rng.random((len(mutants), genes)) <= cfg.cr, genes)
            offspring = np.where(np.repeat(crossed, together, axis=1), mutants, z[i])
            outside = (offspring < 0.0) | (offspring > 1.0)
            repaired = (1 - cfg.alpha) * np.clip(offspring, 0.0, 1.0) + cfg.alpha * best
            children.append(search.birth(np.where(outside, repaired, offspring)))
        agents = [search.survivor(parent, child) for parent, child in zip(agents, children)]
    return search.result()


def _pairs(cfg):
    return (cfg.n_agents - 1) * (cfg.n_agents - 2)  # children per agent in AFDC, so every version chooses among as many


def run_pso_foresight(evaluate, dim, n_val, rng, cfg=None, **options):
    """PSO with AFDC's start and foresight: each particle draws many velocities and flies the most promising one."""
    cfg = cfg or AFDCConfig()
    search = ForesightSearch(evaluate, dim, n_val, rng, cfg, **options)
    n, count, own = cfg.n_agents, _pairs(cfg), list(search.start)
    x = np.array([search.z[i] for i in own])
    v = rng.normal(0.0, cfg.sigma, (n, dim))
    v[0] = 0.0
    for t in range(1, cfg.n_generations + 1):
        inertia = scale_factor(t, cfg.n_generations, cfg.pso_w_max, cfg.pso_w_min)
        for i in range(n):
            best = search.z[search.best]
            speeds = (inertia * v[i] + cfg.pso_c1 * rng.random((count, dim)) * (search.z[own[i]] - x[i])
                      + cfg.pso_c2 * rng.random((count, dim)) * (best - x[i]))
            child = search.birth(np.clip(x[i] + np.clip(speeds, -cfg.pso_vmax, cfg.pso_vmax), 0.0, 1.0))
            v[i], x[i] = search.z[child] - x[i], search.z[child]
            own[i] = search.survivor(own[i], child)
    return search.result()


def run_random_foresight(evaluate, dim, n_val, rng, cfg=None, **options):
    """No evolution: foresight chooses among random settings around the best one."""
    cfg = cfg or AFDCConfig()
    search = ForesightSearch(evaluate, dim, n_val, rng, cfg, **options)
    for _ in range(cfg.n_agents * cfg.n_generations):
        search.birth(np.clip(search.z[search.best] + rng.normal(0.0, cfg.sigma, (_pairs(cfg), dim)), 0.0, 1.0))
    return search.result()
