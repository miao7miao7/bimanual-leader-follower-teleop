"""Export recorded teleoperation runs to 50 Hz LeRobot v2.1 datasets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from bimanual_teleop.follower.kinematics import ArmKinematics
from .replay import load_run_series

FPS = 50
STATE_NAMES = (
    [f"left_joint{i}" for i in range(1, 8)]
    + ["left_gripper_width_m"]
    + [f"right_joint{i}" for i in range(1, 8)]
    + ["right_gripper_width_m"]
)
ACTION_NAMES = list(STATE_NAMES)
VEL_NAMES = [f"left_vel{i}" for i in range(1, 8)] + [f"right_vel{i}" for i in range(1, 8)]
EFFORT_NAMES = [f"left_tau{i}" for i in range(1, 8)] + [f"right_tau{i}" for i in range(1, 8)]
EE_NAMES = [
    "left_x", "left_y", "left_z", "left_qx", "left_qy", "left_qz", "left_qw",
    "right_x", "right_y", "right_z", "right_qx", "right_qy", "right_qz", "right_qw",
]


def _resample_arm(arm_data: dict[str, Any], t_grid: np.ndarray) -> dict[str, np.ndarray]:
    t_raw = arm_data["t_s"]
    out: dict[str, np.ndarray] = {}
    for key in ("l_q", "l_dq", "f_q", "f_dq", "f_tau_fb", "f_q_des", "f_dq_des"):
        mat = arm_data[key]
        res = np.zeros((len(t_grid), 7), dtype=np.float32)
        for j in range(7):
            res[:, j] = np.interp(t_grid, t_raw, mat[:, j]).astype(np.float32)
        out[key] = res
    for key in ("l_grip_norm", "f_grip_width_m", "f_grip_target_m"):
        out[key] = np.interp(t_grid, t_raw, arm_data[key]).astype(np.float32)
    return out


def _ee_pose_7d(kin: ArmKinematics, q_seq: np.ndarray) -> np.ndarray:
    out = np.zeros((len(q_seq), 7), dtype=np.float32)
    for i, q in enumerate(q_seq):
        T = kin.world_fk(q)
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()
        out[i, :3] = T[:3, 3]
        out[i, 3:] = quat
    return out


def _build_episode_arrays(run_dir: Path) -> dict[str, Any]:
    series = load_run_series(run_dir)
    arms_data = series["arms"]
    kin_left = ArmKinematics("left")
    kin_right = ArmKinematics("right")

    # Determine common active time span across available arms
    t_starts, t_ends = [], []
    filtered: dict[str, dict[str, Any]] = {}
    for side, ad in arms_data.items():
        states = ad["states"]
        idx = np.array([i for i, st in enumerate(states) if st == "ACTIVE"], dtype=int)
        if len(idx) < 2:
            idx = np.arange(len(states), dtype=int)
        sub = {
            k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx])
            for k, v in ad.items()
        }
        # Shift so active segment starts at 0.0
        sub["t_s"] = sub["t_s"] - sub["t_s"][0]
        filtered[side] = sub
        t_starts.append(float(sub["t_s"][0]))
        t_ends.append(float(sub["t_s"][-1]))

    t_max = min(t_ends) if t_ends else 0.0
    if t_max <= 0.0:
        t_grid = np.array([0.0], dtype=float)
    else:
        t_grid = np.arange(0.0, t_max + 1e-9, 1.0 / FPS, dtype=float)

    n = len(t_grid)
    zeros7 = np.zeros((n, 7), dtype=np.float32)
    zeros1 = np.zeros(n, dtype=np.float32)

    if "left" in filtered:
        l_res = _resample_arm(filtered["left"], t_grid)
        l_ee = _ee_pose_7d(kin_left, l_res["f_q"])
    else:
        l_res = {k: zeros7 for k in ("l_q", "l_dq", "f_q", "f_dq", "f_tau_fb", "f_q_des", "f_dq_des")}
        l_res.update({k: zeros1 for k in ("l_grip_norm", "f_grip_width_m", "f_grip_target_m")})
        l_ee = zeros7

    if "right" in filtered:
        r_res = _resample_arm(filtered["right"], t_grid)
        r_ee = _ee_pose_7d(kin_right, r_res["f_q"])
    else:
        r_res = {k: zeros7 for k in ("l_q", "l_dq", "f_q", "f_dq", "f_tau_fb", "f_q_des", "f_dq_des")}
        r_res.update({k: zeros1 for k in ("l_grip_norm", "f_grip_width_m", "f_grip_target_m")})
        r_ee = zeros7

    obs_state = np.column_stack([l_res["f_q"], l_res["f_grip_width_m"], r_res["f_q"], r_res["f_grip_width_m"]]).astype(np.float32)
    action = np.column_stack([l_res["f_q_des"], l_res["f_grip_target_m"], r_res["f_q_des"], r_res["f_grip_target_m"]]).astype(np.float32)
    leader_state = np.column_stack([l_res["l_q"], l_res["l_grip_norm"], r_res["l_q"], r_res["l_grip_norm"]]).astype(np.float32)
    obs_vel = np.hstack([l_res["f_dq"], r_res["f_dq"]]).astype(np.float32)
    obs_effort = np.hstack([l_res["f_tau_fb"], r_res["f_tau_fb"]]).astype(np.float32)
    obs_ee = np.hstack([l_ee, r_ee]).astype(np.float32)

    return {
        "timestamps": t_grid.astype(np.float32),
        "observation.state": obs_state,
        "action": action,
        "observation.leader_state": leader_state,
        "observation.velocity": obs_vel,
        "observation.effort": obs_effort,
        "observation.ee_pose": obs_ee,
    }


def _vector_stats(arr: np.ndarray) -> dict[str, Any]:
    return {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(len(arr))],
    }


def export_lerobot_v21(
    run_dirs: list[Path],
    output_dir: Path,
    *,
    task: str = "bimanual_teleop",
    fps: int = FPS,
) -> Path:
    """Export one or more teleoperation runs to a 50 Hz LeRobot v2.1 dataset."""
    if not run_dirs:
        raise ValueError("至少需要一个录制目录")
    out = Path(output_dir)
    data_chunk = out / "data" / "chunk-000"
    meta_dir = out / "meta"
    data_chunk.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    episodes_meta = []
    episodes_stats = []
    all_vecs: dict[str, list[np.ndarray]] = {
        "observation.state": [],
        "action": [],
        "observation.leader_state": [],
        "observation.velocity": [],
        "observation.effort": [],
        "observation.ee_pose": [],
    }
    global_index = 0

    for ep_idx, rdir in enumerate(run_dirs):
        ep = _build_episode_arrays(Path(rdir))
        length = len(ep["timestamps"])
        frame_idx = np.arange(length, dtype=np.int64)
        ep_col = np.full(length, ep_idx, dtype=np.int64)
        idx_col = np.arange(global_index, global_index + length, dtype=np.int64)
        task_col = np.zeros(length, dtype=np.int64)
        global_index += length

        table = pa.table({
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(ep["observation.state"].reshape(-1), type=pa.float32()), 16),
            "action": pa.FixedSizeListArray.from_arrays(pa.array(ep["action"].reshape(-1), type=pa.float32()), 16),
            "observation.leader_state": pa.FixedSizeListArray.from_arrays(pa.array(ep["observation.leader_state"].reshape(-1), type=pa.float32()), 16),
            "observation.velocity": pa.FixedSizeListArray.from_arrays(pa.array(ep["observation.velocity"].reshape(-1), type=pa.float32()), 14),
            "observation.effort": pa.FixedSizeListArray.from_arrays(pa.array(ep["observation.effort"].reshape(-1), type=pa.float32()), 14),
            "observation.ee_pose": pa.FixedSizeListArray.from_arrays(pa.array(ep["observation.ee_pose"].reshape(-1), type=pa.float32()), 14),
            "timestamp": pa.array(ep["timestamps"], type=pa.float32()),
            "frame_index": pa.array(frame_idx, type=pa.int64()),
            "episode_index": pa.array(ep_col, type=pa.int64()),
            "index": pa.array(idx_col, type=pa.int64()),
            "task_index": pa.array(task_col, type=pa.int64()),
        })
        pq.write_table(table, data_chunk / f"episode_{ep_idx:06d}.parquet")

        episodes_meta.append({
            "episode_index": ep_idx,
            "tasks": [task],
            "length": length,
        })
        ep_stats = {k: _vector_stats(ep[k]) for k in all_vecs}
        episodes_stats.append({"episode_index": ep_idx, "stats": ep_stats})
        for k in all_vecs:
            all_vecs[k].append(ep[k])

    info = {
        "codebase_version": "v2.1",
        "robot_type": "openarm_v10_yz_hm_bimanual",
        "total_episodes": len(run_dirs),
        "total_frames": global_index,
        "total_tasks": 1,
        "total_videos": 0,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(run_dirs)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [16], "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": [16], "names": ACTION_NAMES},
            "observation.leader_state": {"dtype": "float32", "shape": [16], "names": STATE_NAMES},
            "observation.velocity": {"dtype": "float32", "shape": [14], "names": VEL_NAMES},
            "observation.effort": {"dtype": "float32", "shape": [14], "names": EFFORT_NAMES},
            "observation.ee_pose": {"dtype": "float32", "shape": [14], "names": EE_NAMES},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_meta) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes_stats.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_stats) + "\n",
        encoding="utf-8",
    )
    global_stats = {k: _vector_stats(np.vstack(v)) for k, v in all_vecs.items()}
    (meta_dir / "stats.json").write_text(json.dumps(global_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
