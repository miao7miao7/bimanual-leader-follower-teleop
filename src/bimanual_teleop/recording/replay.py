"""Load recorded runs (log.csv or rosbag2) and replay in MuJoCo 3D viewer or MP4."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_teleop.follower.artifacts import HM_MUJOCO_XML
from bimanual_teleop.leader.artifacts import FULL_URDF, LEADER_ROOT
from bimanual_teleop.teleop.config import load_teleop_config


def _load_from_csv(run_dir: Path) -> dict[str, Any]:
    csv_path = run_dir / "log.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到录制文件: {csv_path}")
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    per_side: dict[str, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            side = row["side"]
            per_side.setdefault(side, []).append(row)

    if not per_side:
        raise ValueError(f"{csv_path} 中没有有效控制数据")

    series: dict[str, Any] = {"meta": meta, "arms": {}}
    for side, rows in per_side.items():
        def _mat(prefix: str) -> np.ndarray:
            return np.array([[float(r[f"{prefix}_{i}"]) for i in range(7)] for r in rows], dtype=float)

        def _opt_vec(col: str, default: float = 0.0) -> np.ndarray:
            return np.array(
                [float(r[col]) if r.get(col, "") != "" else default for r in rows],
                dtype=float,
            )

        series["arms"][side] = {
            "t_s": np.array([float(r["t_s"]) for r in rows], dtype=float),
            "mode": [r["mode"] for r in rows],
            "states": [r["state"] for r in rows],
            "l_q": _mat("l_q"),
            "l_dq": _mat("l_dq"),
            "l_tau_fb": _mat("l_tau_fb"),
            "l_tau_cmd": _mat("l_tau_cmd"),
            "l_grip_norm": _opt_vec("l_grip_norm", 0.0),
            "f_q": _mat("f_q"),
            "f_dq": _mat("f_dq"),
            "f_tau_fb": _mat("f_tau_fb"),
            "f_tau_ff": _mat("f_tau_ff"),
            "f_q_des": _mat("f_q_des"),
            "f_dq_des": _mat("f_dq_des"),
            "f_res_dq": _mat("f_res_dq"),
            "f_grip_width_m": _opt_vec("f_grip_width_m", 0.0),
            "f_grip_target_m": _opt_vec("f_grip_target_m", 0.0),
        }
    return series


def _load_from_rosbag(run_dir: Path) -> dict[str, Any]:
    bag_dir = run_dir / "rosbag2"
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from std_msgs.msg import String
    except ImportError as exc:
        raise RuntimeError("读取 rosbag2 需要先 source /opt/ros/humble/setup.bash") from exc

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(),
    )
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    per_side: dict[str, list[dict[str, Any]]] = {}
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic != "/teleop/state":
            continue
        msg = deserialize_message(raw, String)
        payload = json.loads(msg.data)
        for side, arm_d in (payload.get("arms") or {}).items():
            rec = dict(arm_d)
            rec["t_s"] = float(payload["t_s"])
            rec["mode"] = str(payload.get("mode", "ee_ik"))
            rec["state"] = str(payload.get("state", "ACTIVE"))
            per_side.setdefault(side, []).append(rec)

    if not per_side:
        raise ValueError(f"{bag_dir} 中没有 /teleop/state 数据")

    series: dict[str, Any] = {"meta": meta, "arms": {}}
    for side, rows in per_side.items():
        series["arms"][side] = {
            "t_s": np.array([r["t_s"] for r in rows], dtype=float),
            "mode": [r["mode"] for r in rows],
            "states": [r["state"] for r in rows],
            "l_q": np.array([r["l_q"] for r in rows], dtype=float),
            "l_dq": np.array([r["l_dq"] for r in rows], dtype=float),
            "l_tau_fb": np.array([r.get("l_tau_fb", [0.0] * 7) for r in rows], dtype=float),
            "l_tau_cmd": np.array([r.get("l_tau_cmd", [0.0] * 7) for r in rows], dtype=float),
            "l_grip_norm": np.array([r.get("l_grip_norm") or 0.0 for r in rows], dtype=float),
            "f_q": np.array([r["f_q"] for r in rows], dtype=float),
            "f_dq": np.array([r["f_dq"] for r in rows], dtype=float),
            "f_tau_fb": np.array([r["f_tau_fb"] for r in rows], dtype=float),
            "f_tau_ff": np.array([r["f_tau_ff"] for r in rows], dtype=float),
            "f_q_des": np.array([r["f_q_des"] for r in rows], dtype=float),
            "f_dq_des": np.array([r.get("f_dq_des", [0.0] * 7) for r in rows], dtype=float),
            "f_res_dq": np.array([r.get("f_res_dq", [0.0] * 7) for r in rows], dtype=float),
            "f_grip_width_m": np.array([r.get("f_grip_width_m") or 0.0 for r in rows], dtype=float),
            "f_grip_target_m": np.array([r.get("f_grip_target_m") or 0.0 for r in rows], dtype=float),
        }
    return series


def load_run_series(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    if (run_dir / "log.csv").is_file():
        return _load_from_csv(run_dir)
    if (run_dir / "rosbag2").is_dir():
        return _load_from_rosbag(run_dir)
    raise FileNotFoundError(f"运行目录中未找到 log.csv 或 rosbag2: {run_dir}")


def _namespace_follower_subtree(elem: ET.Element, side: str) -> None:
    if elem.tag == "body":
        name = elem.get("name", "")
        if name:
            elem.set("name", f"follower_{side}_{name}" if name == "payload" else f"follower_{name}")
    elif elem.tag == "joint":
        name = elem.get("name", "")
        if name:
            elem.set("name", f"follower_{name}")
    elif elem.tag == "site":
        name = elem.get("name", "")
        if name == "tcp":
            elem.set("name", f"follower_{side}_tcp")
            elem.set("rgba", ".18 .92 .62 1")
        elif name:
            elem.set("name", f"follower_{side}_{name}")
    for child in elem:
        _namespace_follower_subtree(child, side)


def _rpy_to_mj_quat(rpy_text: str | None) -> str:
    vals = [float(x) for x in (rpy_text or "0 0 0").split()]
    q_xyzw = Rotation.from_euler("xyz", vals).as_quat()
    return f"{q_xyzw[3]:.8f} {q_xyzw[0]:.8f} {q_xyzw[1]:.8f} {q_xyzw[2]:.8f}"


def _append_leader_v11_from_urdf(
    leader_root: ET.Element,
    asset_el: ET.Element,
    sides: list[str],
) -> None:
    """Append MiniOpenArm v11 body & arms parsed from miniopenarm_robot.urdf + leader STL meshes."""
    urdf_root = ET.parse(FULL_URDF).getroot()
    links = {l.get("name"): l for l in urdf_root.findall("link")}
    joints = urdf_root.findall("joint")
    children_by_parent: dict[str, list[ET.Element]] = {}
    for j in joints:
        children_by_parent.setdefault(j.find("parent").get("link"), []).append(j)

    mesh_dir = (LEADER_ROOT / "meshes").resolve()
    mesh_registry: dict[tuple[str, str], str] = {}

    def _register_link_geom(parent_body: ET.Element, link_name: str, rgba: str) -> None:
        link_el = links.get(link_name)
        if link_el is None:
            return
        geom_node = link_el.find("collision") or link_el.find("visual")
        if geom_node is None:
            return
        mesh_el = geom_node.find("geometry/mesh")
        if mesh_el is None:
            return
        stl_name = Path(mesh_el.get("filename", "")).stem
        if not stl_name.endswith("_symp") and stl_name not in ("hand", "finger"):
            stl_name = f"{stl_name}_symp"
        stl_path = mesh_dir / f"{stl_name}.stl"
        scale_str = mesh_el.get("scale", "1.0 1.0 1.0")
        key = (str(stl_path), scale_str)
        if key not in mesh_registry:
            mname = f"leader_mesh_{len(mesh_registry)}_{stl_name}"
            mesh_registry[key] = mname
            ET.SubElement(
                asset_el,
                "mesh",
                {"name": mname, "file": str(stl_path), "scale": scale_str},
            )
        orig = geom_node.find("origin")
        pos = orig.get("xyz", "0 0 0") if orig is not None else "0 0 0"
        quat = _rpy_to_mj_quat(orig.get("rpy") if orig is not None else None)
        ET.SubElement(
            parent_body,
            "geom",
            {"type": "mesh", "mesh": mesh_registry[key], "pos": pos, "quat": quat, "rgba": rgba},
        )

    _register_link_geom(leader_root, "openarm_body_link0", ".40 .30 .16 1")

    def _build_arm_subtree(parent_body: ET.Element, link_name: str, side: str) -> None:
        if any(s in link_name for s in ("link0", "link2", "link4", "link6", "_hand")):
            rgba = ".46 .35 .18 1"
        else:
            rgba = ".95 .76 .34 1"
        _register_link_geom(parent_body, link_name, rgba)
        if link_name == f"openarm_{side}_hand":
            ET.SubElement(
                parent_body,
                "site",
                {"name": f"leader_{side}_tcp", "pos": "0 0 0.08", "size": ".009", "rgba": ".18 .72 .95 1"},
            )
        for j in children_by_parent.get(link_name, []):
            child_link = j.find("child").get("link")
            if child_link == f"openarm_{side}_hand_tcp":
                continue
            orig = j.find("origin")
            pos = orig.get("xyz", "0 0 0") if orig is not None else "0 0 0"
            quat = _rpy_to_mj_quat(orig.get("rpy") if orig is not None else None)
            child_body = ET.SubElement(
                parent_body,
                "body",
                {"name": f"leader_{child_link}", "pos": pos, "quat": quat},
            )
            if j.get("type") == "revolute":
                ax = j.find("axis")
                ET.SubElement(
                    child_body,
                    "joint",
                    {
                        "name": f"leader_{j.get('name')}",
                        "type": "hinge",
                        "axis": ax.get("xyz", "0 0 1") if ax is not None else "0 0 1",
                    },
                )
            _build_arm_subtree(child_body, child_link, side)

    for j in children_by_parent.get("openarm_body_link0", []):
        child_link = j.find("child").get("link")
        for side in sides:
            if child_link == f"openarm_{side}_link0":
                orig = j.find("origin")
                pos = orig.get("xyz", "0 0 0") if orig is not None else "0 0 0"
                quat = _rpy_to_mj_quat(orig.get("rpy") if orig is not None else None)
                arm_body = ET.SubElement(
                    leader_root,
                    "body",
                    {"name": f"leader_{child_link}", "pos": pos, "quat": quat},
                )
                _build_arm_subtree(arm_body, child_link, side)


def _build_dual_bimanual_model(
    sides: list[str],
) -> tuple[mujoco.MjModel, dict[str, list[int]], dict[str, list[int]], dict[str, int]]:
    """Compose a single MuJoCo scene with MiniOpenArm v11 Leader (amber) and OpenArm1 Follower (silver)."""
    root = ET.Element("mujoco", {"model": "OpenArm Dual Leader-Follower Replay"})
    ET.SubElement(root, "compiler", {"angle": "radian", "eulerseq": "XYZ"})
    ET.SubElement(root, "option", {"timestep": "0.004", "integrator": "implicitfast"})
    default_el = ET.SubElement(root, "default")
    ET.SubElement(default_el, "geom", {"contype": "0", "conaffinity": "0"})

    asset_el = ET.SubElement(root, "asset")
    ET.SubElement(
        asset_el,
        "texture",
        {"name": "floor", "type": "2d", "builtin": "checker", "rgb1": ".17 .20 .24", "rgb2": ".22 .25 .29", "width": "128", "height": "128"},
    )
    ET.SubElement(asset_el, "material", {"name": "floor", "texture": "floor", "texrepeat": "6 6"})

    seen_meshes: set[str] = set()
    follower_arms: dict[str, ET.Element] = {}
    for side in sides:
        xml_path = HM_MUJOCO_XML[side]
        src_root = ET.parse(xml_path).getroot()
        src_asset = src_root.find("asset")
        if src_asset is not None:
            for mesh in src_asset.findall("mesh"):
                mname = mesh.get("name", "")
                if mname and mname not in seen_meshes:
                    seen_meshes.add(mname)
                    mcopy = copy.deepcopy(mesh)
                    fpath = mcopy.get("file", "")
                    if fpath:
                        mcopy.set("file", str((xml_path.parent / fpath).resolve()))
                    asset_el.append(mcopy)
        src_wb = src_root.find("worldbody")
        arm_body = src_wb.find(f"body[@name='openarm_{side}_link0']")
        if arm_body is None:
            raise ValueError(f"XML 中找不到 openarm_{side}_link0")
        follower_arms[side] = arm_body

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": ".6 -1.6 2.5", "directional": "false"})
    ET.SubElement(worldbody, "light", {"pos": "-.8 1.4 2.2", "directional": "false"})
    ET.SubElement(worldbody, "geom", {"type": "plane", "size": "3 3 .1", "material": "floor"})

    for side in sides:
        ET.SubElement(
            worldbody,
            "site",
            {"name": f"target_{side}", "type": "sphere", "size": ".014", "rgba": "1 .45 .10 .92"},
        )

    leader_root = ET.SubElement(worldbody, "body", {"name": "leader_root", "pos": "0 -0.50 0"})
    _append_leader_v11_from_urdf(leader_root, asset_el, sides)

    follower_root = ET.SubElement(worldbody, "body", {"name": "follower_root", "pos": "0 0.50 0"})
    ET.SubElement(
        follower_root,
        "geom",
        {"type": "mesh", "mesh": "mesh_openarm_body_link0", "pos": "0 0 0", "euler": "0 0 0", "rgba": ".18 .21 .25 1"},
    )
    for side in sides:
        cloned = copy.deepcopy(follower_arms[side])
        _namespace_follower_subtree(cloned, side)
        follower_root.append(cloned)

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)
    leader_qpos_idx: dict[str, list[int]] = {}
    follower_qpos_idx: dict[str, list[int]] = {}
    target_site_ids: dict[str, int] = {}
    for side in sides:
        leader_qpos_idx[side] = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"leader_openarm_{side}_joint{j}")])
            for j in range(1, 8)
        ]
        follower_qpos_idx[side] = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"follower_openarm_{side}_joint{j}")])
            for j in range(1, 8)
        ]
        target_site_ids[side] = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"target_{side}"))
    return model, leader_qpos_idx, follower_qpos_idx, target_site_ids


def _apply_dual_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    series_arms: dict[str, dict[str, Any]],
    sides: list[str],
    t_query: float,
    leader_qpos_idx: dict[str, list[int]],
    follower_qpos_idx: dict[str, list[int]],
    target_site_ids: dict[str, int],
    leader_zero_offset_rad: dict[str, np.ndarray],
) -> None:
    """Populate synchronized timestamp-aligned Leader (l_q + zero_offset) and Follower (f_q, f_q_des target)."""
    idx_by_side: dict[str, int] = {}
    for side in sides:
        times = series_arms[side]["t_s"]
        idx = int(np.searchsorted(times, t_query, side="right") - 1)
        idx_by_side[side] = max(0, min(len(times) - 1, idx))
        data.qpos[follower_qpos_idx[side]] = series_arms[side]["f_q_des"][idx_by_side[side]]
        data.qpos[leader_qpos_idx[side]] = series_arms[side]["l_q"][idx_by_side[side]] + leader_zero_offset_rad[side]

    mujoco.mj_fwdPosition(model, data)
    for side in sides:
        tgt_pos = data.site(f"follower_{side}_tcp").xpos.copy()
        model.site_pos[target_site_ids[side]] = tgt_pos
        data.qpos[follower_qpos_idx[side]] = series_arms[side]["f_q"][idx_by_side[side]]
    mujoco.mj_fwdPosition(model, data)


def replay_run(
    run_dir: Path,
    *,
    arm: str | None = None,
    speed: float = 1.0,
    video_path: Path | None = None,
) -> None:
    """Replay timestamp-aligned MiniOpenArm v11 Leader + OpenArm1 Follower trajectories in MuJoCo 3D viewer or MP4."""
    import time

    series = load_run_series(run_dir)
    arms = list(series["arms"].keys())
    if not arms:
        raise ValueError(f"录制目录 {run_dir} 中无任何机械臂轨迹")
    sides = [arm] if arm in arms else [s for s in ("left", "right") if s in arms] or sorted(arms)

    z_deg_cfg = (series.get("meta") or {}).get("leader_zero_offset_deg") or load_teleop_config().get("leader_zero_offset_deg", {})
    leader_zero_offset_rad = {
        s: np.deg2rad(np.asarray(z_deg_cfg.get(s, [0.0] * 7), dtype=float).reshape(7))
        for s in sides
    }

    model, leader_qpos_idx, follower_qpos_idx, target_site_ids = _build_dual_bimanual_model(sides)
    data = mujoco.MjData(model)

    t_min = min(float(series["arms"][s]["t_s"][0]) for s in sides)
    t_max = max(float(series["arms"][s]["t_s"][-1]) for s in sides)

    if video_path is not None:
        import imageio.v2 as imageio

        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 960)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), 720)
        renderer = mujoco.Renderer(model, height=720, width=960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.22, 0.0, 0.52]
        cam.distance = 2.15
        cam.azimuth = 135.0
        cam.elevation = -20.0

        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fps = 50.0
        t_grid = np.arange(t_min, t_max, 1.0 / fps) if t_max > t_min else np.array([t_min])
        with imageio.get_writer(str(video_path), fps=fps) as writer:
            for t in t_grid:
                _apply_dual_frame(
                    model, data, series["arms"], sides, float(t),
                    leader_qpos_idx, follower_qpos_idx, target_site_ids, leader_zero_offset_rad,
                )
                renderer.update_scene(data, camera=cam)
                writer.append_data(renderer.render())
        renderer.close()
        return

    from mujoco import viewer as mj_viewer

    active_starts = [
        float(series["arms"][s]["t_s"][i])
        for s in sides
        for i, st in enumerate(series["arms"][s].get("states", []))
        if st == "ACTIVE"
    ]
    t_play_start = min(active_starts) if active_starts else t_min
    if t_play_start >= t_max:
        t_play_start = t_min
    span = max(0.05, t_max - t_play_start)

    play_state = {"paused": False, "cursor": 0.0}
    play_speed = max(0.1, float(speed))

    def _on_key(keycode: int) -> None:
        if keycode == 32:  # Space
            play_state["paused"] = not play_state["paused"]
        elif keycode in (82, 259):  # R / Backspace
            play_state["cursor"] = 0.0
        elif keycode == 263:  # Left
            play_state["cursor"] = max(0.0, play_state["cursor"] - 5.0)
        elif keycode == 262:  # Right
            play_state["cursor"] = min(span, play_state["cursor"] + 5.0)

    with mj_viewer.launch_passive(model, data, key_callback=_on_key) as viewer:
        viewer.cam.lookat[:] = [0.22, 0.0, 0.52]
        viewer.cam.distance = 2.15
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
        last_t = time.monotonic()
        while viewer.is_running():
            now_t = time.monotonic()
            dt_wall = max(0.0, now_t - last_t)
            last_t = now_t
            if not play_state["paused"]:
                play_state["cursor"] = (play_state["cursor"] + dt_wall * play_speed) % span
            t_query = t_play_start + play_state["cursor"]
            _apply_dual_frame(
                model, data, series["arms"], sides, t_query,
                leader_qpos_idx, follower_qpos_idx, target_site_ids, leader_zero_offset_rad,
            )
            viewer.sync()
            time.sleep(0.008)
