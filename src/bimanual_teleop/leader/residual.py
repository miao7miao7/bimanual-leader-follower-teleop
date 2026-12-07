"""Static residual correction on top of rigid-body gravity model."""
from __future__ import annotations

import numpy as np

VARS = (0, 1, 3)


def basis(q, lo, hi):
    a, c, e = np.clip(np.asarray(q)[list(VARS)], lo, hi)
    return np.array([x * y * z for x in (1, a, a * a) for y in (1, c, c * c) for z in (1, e)])


def quad_features(z):
    f = [1.0] + list(z) + list(z * z)
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            f.append(z[i] * z[j])
    return np.array(f)


class Residual:
    """kind 'q9_10_12' or 'quad'."""

    def __init__(self, d):
        self.C = np.array(d["C"])
        self.lo, self.hi = np.array(d["q_lo"]), np.array(d["q_hi"])
        self.cap = float(d["cap_nm"])
        self.kind = d.get("kind", "q9_10_12")
        self.vars = list(d.get("vars", VARS))

    def __call__(self, q):
        if self.kind == "quad":
            z = np.clip(np.asarray(q)[self.vars], self.lo, self.hi)
            return np.clip(quad_features(z) @ self.C, -self.cap, self.cap)
        return np.clip(self.C @ basis(q, self.lo, self.hi), -self.cap, self.cap)
