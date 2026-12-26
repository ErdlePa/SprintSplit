"""Homographies: 3×3 matrices that take the points of one plane to those of another."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

type Matrix = NDArray[np.float64]


def map_points(matrix: Matrix, points: Matrix) -> Matrix:
    """`points` ((n, 2)) through the homography `matrix`."""
    mapped = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return np.asarray(mapped[:, :2] / mapped[:, 2:])


def _normalising(points: Matrix) -> Matrix:
    """Hartley: centroid to the origin, mean distance √2."""
    centre = points.mean(axis=0)
    scale = math.sqrt(2) / max(float(np.linalg.norm(points - centre, axis=1).mean()), 1e-12)
    return np.array([[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]])


def solve(a: Matrix, b: Matrix, flattest: float = 0.0) -> Matrix | None:
    """The homography taking `a` to `b` (both (n, 2), n ≥ 4) by the normalised DLT, of any scale; `None` if
    they do not determine one, or one that squeezes the plane to less than the share `flattest` across."""
    t, u = _normalising(a), _normalising(b)
    rows = []
    for (x, y), (p, q) in zip(map_points(t, a), map_points(u, b), strict=True):
        rows += [[-x, -y, -1, 0, 0, 0, p * x, p * y, p], [0, 0, 0, -x, -y, -1, q * x, q * y, q]]
    _, singular, vt = np.linalg.svd(np.array(rows))
    # A unique solution needs eight independent equations.
    if singular[7] < 1e-8 * singular[0]:
        return None
    solution = vt[-1].reshape(3, 3)
    if flattest:  # with three points on a line the equations may be solved by one that flattens the plane
        shares = np.linalg.svd(solution, compute_uv=False)
        if shares[2] < flattest * shares[0]:
            return None
    return np.asarray(np.linalg.inv(u) @ solution @ t)
