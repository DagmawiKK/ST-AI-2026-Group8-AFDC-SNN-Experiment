"""The feasibility-driven step of AFDC.

With b the best agent and J = F (z_r1 - z_r2) the difference jump, AFDC mutates by

    m = z + F (b + d - z) + J                      (aim)
    m <- nearest point predicted to hold the floor (limit)

Both parts read two predictions, fitted by least squares to the scored tries
nearest to b, with x = z - b:

    energy(x)   ~ E0 + e.x
    accuracy(x) ~ A0 + a.x - k |x|^2 / 2

d leads from b to the least predicted energy that still holds the accuracy
floor. Neither part moves farther than |J|, so the step shrinks with the
population. The tries are already paid for: no extra network run is used.
"""

from __future__ import annotations

import math

import numpy as np

NEAREST = 40  # tries used for one prediction
RIDGE = 1e-3  # relative to the mean curvature of the slope terms
TINY = 1e-12
PARTS = ("full", "aim", "none")


def _least_squares(target, x, *extra):
    """Coefficients of target ~ [1, x, *extra]. Only the slopes on x are shrunk."""
    dim = x.shape[1]
    if not x.any():  # every try is the same setting: there is no slope to fit, only a level
        return np.concatenate([[target.mean()], np.zeros(dim + len(extra))])
    columns = np.column_stack([np.ones(len(x)), x, *extra])
    gram = columns.T @ columns
    gram[1:dim + 1, 1:dim + 1] += RIDGE * np.trace(gram[1:dim + 1, 1:dim + 1]) / dim * np.eye(dim)
    return np.linalg.solve(gram, columns.T @ target)


def _shorten(vector, reach):
    return vector * min(1.0, reach / max(np.linalg.norm(vector), TINY))


def _across(energy, unit):
    """Unit direction of falling energy among the directions perpendicular to `unit`."""
    side = -(energy - (energy @ unit) * unit)
    return side / max(np.linalg.norm(side), TINY)


class FeasibilityStep:
    """Predictions around the best agent, from the tries a search has scored so far."""

    def __init__(self, search, best, floor_correct, part="full"):
        if part not in PARTS:
            raise ValueError(f"Unknown step: {part}")
        self.best, self.part = best, part
        if len(search.points) < len(best) + 3:
            self.part = "none"
        if self.part == "none":
            return
        x = np.asarray(search.tried) - best
        square = (x**2).sum(axis=1)
        near = np.argsort(square, kind="stable")[:NEAREST]
        correct, sop = np.asarray(search.points, dtype=np.float64)[near].T
        self.x, self.accuracy = x[near], correct / search.n_val
        self.floor = floor_correct / search.n_val
        self.energy = _least_squares(sop / search.points[0][1], self.x)[1:]
        fit = _least_squares(self.accuracy, self.x, -square[near] / 2)
        self.margin, self.slope, self.bend = fit[0] - self.floor, fit[1:-1], fit[-1]

    def aim(self, jump):
        """b + d: least predicted energy among the predicted-safe points at most |J| from b."""
        reach = float(np.linalg.norm(jump))
        steep = 0.0 if self.part == "none" else float(np.linalg.norm(self.energy))
        if reach <= 0.0 or steep < TINY:
            return self.best
        if self.bend <= 1e-9:
            return self.best + self._aim_straight(reach, steep)
        # Predicted-safe points form a ball around the most accurate point.
        centre = self.slope / self.bend
        inside = self.slope @ self.slope + 2 * self.bend * self.margin
        if inside <= 0.0:  # nothing predicted safe: head for the most accurate point
            return self.best + _shorten(centre, reach)
        radius = math.sqrt(inside) / self.bend
        downhill = -self.energy / steep
        away = float(np.linalg.norm(centre))
        lowest = centre + radius * downhill
        if np.linalg.norm(lowest) <= reach:
            return self.best + lowest
        if np.linalg.norm(reach * downhill - centre) <= radius:
            return self.best + reach * downhill
        if away >= reach + radius:
            return self.best + centre / away * reach
        # Otherwise the answer lies where the two spheres meet.
        unit = centre / max(away, TINY)
        along = (away**2 + reach**2 - radius**2) / (2 * max(away, TINY))
        return self.best + along * unit + math.sqrt(max(0.0, reach**2 - along**2)) * _across(self.energy, unit)

    def _aim_straight(self, reach, steep):
        """The same step when the tries show no bend: accuracy is then a straight line."""
        fit = _least_squares(self.accuracy, self.x)
        margin, slope = fit[0] - self.floor, fit[1:]
        size = float(np.linalg.norm(slope))
        step = -reach * self.energy / steep
        if size < TINY:
            return np.zeros_like(step)
        if margin + slope @ step >= 0.0:
            return step
        unit, along = slope / size, -margin / size
        if abs(along) >= reach:
            return math.copysign(reach, along) * unit
        return along * unit + math.sqrt(reach**2 - along**2) * _across(self.energy, unit)

    def limit(self, point, jump):
        """Leave a predicted-safe point alone; move any other to the nearest safe one, at most |J|."""
        reach = float(np.linalg.norm(jump))
        if self.part != "full" or reach <= 0.0:
            return point
        x = point - self.best
        margin = self.margin + self.slope @ x - self.bend * (x @ x) / 2
        if margin >= 0.0:
            return point
        if self.bend <= 1e-9:
            back = -(self.margin + self.slope @ x) * self.slope / max(self.slope @ self.slope, 1e-18)
        else:
            to_centre = self.slope / self.bend - x
            radius = math.sqrt(max(0.0, self.slope @ self.slope + 2 * self.bend * self.margin)) / self.bend
            back = to_centre * (1.0 - radius / max(np.linalg.norm(to_centre), TINY))
        return point + _shorten(back, reach)
