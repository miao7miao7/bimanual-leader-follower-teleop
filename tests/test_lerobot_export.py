"""Tests for exporting recorded runs to 50 Hz LeRobot v2.1 datasets."""
from __future__ import annotations

import json
import numpy as np
import pyarrow.parquet as pq

from bimanual_teleop.recording.csv_recorder import CsvRecorder
from bimanual_teleop.recording.lerobot_export import export_lerobot_v21


def test_export_lerobot_v21_from_csv(tmp_path):
    run_dir = tmp_path / "teleop_20261205_000001"
    rec = CsvRecorder(run_dir, {"arms": ["left", "right"], "mode": "ee_ik"})
    for k in range(30):
        t = k * 0.01
        for side in ("left", "right"):
            rec.record_tick(
                t_s=t,
                dt_s=0.01,
                mode="ee_ik",
                state="ACTIVE",
                side=side,
                leader_q=np.zeros(7),
                leader_dq=np.zeros(7),
                leader_tau_fb=np.zeros(7),
                leader_tau_cmd=np.zeros(7),
                leader_grip_norm=0.5,
                follower_q=np.full(7, 0.1 * np.sin(t)),
                follower_dq=np.zeros(7),
                follower_tau_fb=np.full(7, 0.2),
                follower_tau_ff=np.full(7, 0.2),
                follower_q_des=np.full(7, 0.1 * np.sin(t) + 0.01),
                follower_dq_des=np.zeros(7),
                residual_delta_q=np.zeros(7),
                follower_grip_width_m=0.044,
                follower_grip_target_m=0.044,
                ik_pos_err_m=0.002,
                ik_rot_err_rad=0.01,
            )
    rec.close()

    ds_dir = tmp_path / "lerobot_ds"
    export_lerobot_v21([run_dir], ds_dir, task="test_pick_place")

    info = json.loads((ds_dir / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert info["fps"] == 50
    assert info["total_episodes"] == 1
    assert info["features"]["observation.state"]["shape"] == [16]
    assert info["features"]["action"]["shape"] == [16]

    table = pq.read_table(ds_dir / "data/chunk-000/episode_000000.parquet")
    assert table.num_rows == info["total_frames"]
    assert table.num_rows >= 14  # 0.29s @ 50Hz -> 15 frames
    obs0 = np.array(table["observation.state"][0].as_py())
    assert obs0.shape == (16,)
    assert np.isclose(obs0[7], 0.044, atol=1e-5)
    assert np.isclose(obs0[15], 0.044, atol=1e-5)
