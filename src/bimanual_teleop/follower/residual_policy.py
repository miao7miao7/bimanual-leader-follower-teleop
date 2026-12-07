"""Zero-dependency NumPy residual PPO policy loader for YZ-HM follower."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

OBS_CLIP = 10.0


def _apply_activation(x: np.ndarray, name: str) -> np.ndarray:
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "elu":
        return np.where(x > 0.0, x, np.expm1(x))
    raise ValueError(f"Unsupported activation {name!r}")


def build_hm_observation(
    q: np.ndarray,
    dq: np.ndarray,
    q_des: np.ndarray,
    dq_des: np.ndarray,
    comfort_q: np.ndarray,
    last_action: np.ndarray,
    second_last_action: np.ndarray,
) -> np.ndarray:
    obs = np.concatenate((
        np.asarray(q, dtype=float) - np.asarray(comfort_q, dtype=float),
        np.asarray(dq, dtype=float) / 3.0,
        (np.asarray(q_des, dtype=float) - np.asarray(q, dtype=float)) * 8.0,
        np.asarray(dq_des, dtype=float) / 3.0,
        np.asarray(last_action, dtype=float),
        np.asarray(second_last_action, dtype=float),
    ))
    return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)


class NumpyResidualPolicy:
    """Pure NumPy residual policy wrapper."""

    def __init__(self, path: str | Path, *, residual_scale: float = 1.0):
        src = Path(path)
        json_path = src.with_suffix(".json") if src.suffix == ".npz" else src
        if not json_path.is_file():
            raise FileNotFoundError(f"Residual policy manifest not found: {json_path}")
        manifest = json.loads(json_path.read_text(encoding="utf-8"))
        npz_path = json_path.parent / manifest["npz_file"]
        if not npz_path.is_file():
            raise FileNotFoundError(f"Residual policy weights not found: {npz_path}")

        self.manifest = manifest
        self.path = str(npz_path)
        meta = manifest.get("metadata") or {}
        raw_side = meta.get("side")
        self.side: str | None = str(raw_side) if raw_side in ("left", "right") else None
        self.obs_dim = int(manifest["obs_dim"])
        self.act_dim = int(manifest["act_dim"])
        self.residual_limit = np.asarray(manifest["residual_limit"], dtype=float).reshape(self.act_dim)
        self.comfort_q = np.asarray(manifest["comfort_q"], dtype=float).reshape(self.act_dim)
        self.residual_scale = float(np.clip(residual_scale, 0.0, 1.0))

        archive = np.load(npz_path)
        self._weights: list[tuple[np.ndarray, np.ndarray, str]] = []
        for idx, spec in enumerate(manifest["layers"]):
            w = np.asarray(archive[f"W{idx}"], dtype=np.float32)
            b = np.asarray(archive[f"b{idx}"], dtype=np.float32)
            self._weights.append((w, b, str(spec["activation"])))

        self._arm_state: dict[str, dict[str, np.ndarray]] = {}

    def set_residual_scale(self, scale: float) -> None:
        self.residual_scale = float(np.clip(scale, 0.0, 1.0))

    def reset(self, arm_side: str | None = None) -> None:
        if arm_side is None:
            self._arm_state.clear()
        else:
            self._arm_state.pop(arm_side, None)

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "side": self.side,
            "residual_scale": self.residual_scale,
        }

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        for w, b, act in self._weights:
            x = w @ x + b
            if act != "identity":
                x = _apply_activation(x, act)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def __call__(
        self,
        arm_side: str,
        state_arm: dict[str, Any],
        q_des: np.ndarray,
        dq_des: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if self.residual_scale <= 0.0:
            return {"delta_q": np.zeros(self.act_dim, dtype=float)}

        key = arm_side or "default"
        hist = self._arm_state.get(key)
        if hist is None:
            hist = {
                "last_action": np.zeros(self.act_dim, dtype=float),
                "second_last_action": np.zeros(self.act_dim, dtype=float),
            }
            self._arm_state[key] = hist

        obs = build_hm_observation(
            state_arm["q"],
            state_arm["dq"],
            q_des,
            dq_des,
            self.comfort_q,
            hist["last_action"],
            hist["second_last_action"],
        )
        action = self.predict_action(obs).astype(float)
        hist["second_last_action"] = hist["last_action"]
        hist["last_action"] = action.copy()
        delta_q = self.residual_scale * self.residual_limit * action
        return {"delta_q": delta_q, "action": action}


class BimanualResidualPolicy:
    """Dispatch per-side residual policies cleanly."""

    def __init__(self, policies: dict[str, NumpyResidualPolicy]):
        if not policies:
            raise ValueError("BimanualResidualPolicy requires at least one side policy")
        self.policies: dict[str, NumpyResidualPolicy] = {}
        for side, policy in policies.items():
            if side not in ("left", "right"):
                raise ValueError(f"Unsupported arm side {side!r}")
            if policy.side is not None and policy.side != side:
                raise ValueError(f"残差策略 {policy.path} 为 {policy.side} 臂权重，不能挂载到 {side} 臂")
            self.policies[side] = policy

    def set_residual_scale(self, scale: float) -> None:
        for policy in self.policies.values():
            policy.set_residual_scale(scale)

    def reset(self, arm_side: str | None = None) -> None:
        if arm_side is None:
            for policy in self.policies.values():
                policy.reset(None)
        elif arm_side in self.policies:
            self.policies[arm_side].reset(arm_side)

    def describe(self) -> dict[str, dict[str, Any]]:
        return {side: policy.describe() for side, policy in self.policies.items()}

    def __call__(
        self,
        arm_side: str,
        state_arm: dict[str, Any],
        q_des: np.ndarray,
        dq_des: np.ndarray,
    ) -> dict[str, np.ndarray]:
        policy = self.policies.get(arm_side)
        if policy is None:
            return {"delta_q": np.zeros(7, dtype=float)}
        return policy(arm_side, state_arm, q_des, dq_des)


def load_bimanual_residual_policy(
    arms: tuple[str, ...] | list[str],
    *,
    left_policy_path: str | Path | None = None,
    right_policy_path: str | Path | None = None,
    residual_scale: float = 0.0,
) -> BimanualResidualPolicy | None:
    policies: dict[str, NumpyResidualPolicy] = {}
    for side in arms:
        chosen = left_policy_path if side == "left" else right_policy_path
        if chosen:
            policies[side] = NumpyResidualPolicy(chosen, residual_scale=residual_scale)
    return BimanualResidualPolicy(policies) if policies else None
