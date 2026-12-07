"""Lightweight zero-dependency CSV + metadata recorder for teleoperation runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _cols(prefix: str, n: int = 7) -> list[str]:
    return [f"{prefix}_{i}" for i in range(n)]


CSV_HEADER = (
    ["t_s", "dt_s", "mode", "state", "side"]
    + _cols("l_q")
    + _cols("l_dq")
    + _cols("l_tau_fb")
    + _cols("l_tau_cmd")
    + ["l_grip_norm"]
    + _cols("f_q")
    + _cols("f_dq")
    + _cols("f_tau_fb")
    + _cols("f_tau_ff")
    + _cols("f_q_des")
    + _cols("f_dq_des")
    + _cols("f_res_dq")
    + ["f_grip_width_m", "f_grip_target_m", "ik_pos_err_m", "ik_rot_err_rad"]
)


def _fmt_vec(arr: np.ndarray | None, n: int = 7) -> list[str]:
    if arr is None:
        return ["0.0"] * n
    a = np.asarray(arr, dtype=float).reshape(n)
    return [f"{float(x):.6f}" for x in a]


def _fmt_opt(val: float | None) -> str:
    if val is None or not np.isfinite(val):
        return ""
    return f"{float(val):.6f}"


class CsvRecorder:
    """Streams per-arm teleoperation telemetry to log.csv and writes meta.json."""

    def __init__(self, run_dir: Path, meta: dict[str, Any]):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "log.csv"
        self.meta_path = self.run_dir / "meta.json"
        self.meta = dict(meta)
        self.meta_path.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        self._fh = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(CSV_HEADER)
        self.rows_written = 0

    def record_tick(
        self,
        *,
        t_s: float,
        dt_s: float,
        mode: str,
        state: str,
        side: str,
        leader_q: np.ndarray,
        leader_dq: np.ndarray,
        leader_tau_fb: np.ndarray,
        leader_tau_cmd: np.ndarray,
        leader_grip_norm: float | None,
        follower_q: np.ndarray,
        follower_dq: np.ndarray,
        follower_tau_fb: np.ndarray,
        follower_tau_ff: np.ndarray,
        follower_q_des: np.ndarray,
        follower_dq_des: np.ndarray,
        residual_delta_q: np.ndarray,
        follower_grip_width_m: float | None,
        follower_grip_target_m: float | None,
        ik_pos_err_m: float | None,
        ik_rot_err_rad: float | None,
    ) -> None:
        row = (
            [f"{t_s:.6f}", f"{dt_s:.6f}", mode, state, side]
            + _fmt_vec(leader_q)
            + _fmt_vec(leader_dq)
            + _fmt_vec(leader_tau_fb)
            + _fmt_vec(leader_tau_cmd)
            + [_fmt_opt(leader_grip_norm)]
            + _fmt_vec(follower_q)
            + _fmt_vec(follower_dq)
            + _fmt_vec(follower_tau_fb)
            + _fmt_vec(follower_tau_ff)
            + _fmt_vec(follower_q_des)
            + _fmt_vec(follower_dq_des)
            + _fmt_vec(residual_delta_q)
            + [
                _fmt_opt(follower_grip_width_m),
                _fmt_opt(follower_grip_target_m),
                _fmt_opt(ik_pos_err_m),
                _fmt_opt(ik_rot_err_rad),
            ]
        )
        self._writer.writerow(row)
        self.rows_written += 1
        if self.rows_written % 100 == 0:
            self._fh.flush()

    def close(self, extra_meta: dict[str, Any] | None = None) -> None:
        if extra_meta:
            self.meta.update(extra_meta)
        self.meta["rows_written"] = self.rows_written
        self.meta_path.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
