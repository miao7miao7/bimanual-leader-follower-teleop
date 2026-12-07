"""Validate rigid transforms and project nearly-SO(3) matrices via pure NumPy."""
from __future__ import annotations

import numpy as np


def _det3(r: np.ndarray) -> float:
    return float(
        r[0, 0] * (r[1, 1] * r[2, 2] - r[1, 2] * r[2, 1])
        - r[0, 1] * (r[1, 0] * r[2, 2] - r[1, 2] * r[2, 0])
        + r[0, 2] * (r[1, 0] * r[2, 1] - r[1, 1] * r[2, 0])
    )


def _mm3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,jk->ik", a, b, optimize=False)


def _project_so3(r: np.ndarray) -> np.ndarray:
    eye3 = np.eye(3, dtype=float)
    q = r.copy()
    for _ in range(3):
        qtq = np.einsum("ki,kj->ij", q, q, optimize=False)
        q = 0.5 * _mm3(q, 3.0 * eye3 - qtq)
    return q


def rigid_pose(value) -> np.ndarray:
    matrix = np.array(value, dtype=float, copy=True)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Invalid pose: expected a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    rtr = np.einsum("ki,kj->ij", rotation, rotation, optimize=False)
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-4)
        or not np.allclose(rtr, np.eye(3), atol=0.005)
        or not np.isclose(_det3(rotation), 1.0, atol=0.005)
    ):
        raise ValueError("Invalid rigid transform")
    matrix[:3, :3] = _project_so3(rotation)
    matrix[3] = [0, 0, 0, 1]
    return matrix
