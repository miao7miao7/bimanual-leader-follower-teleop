"""Unified CLI for bimanual_teleop (scan-can, teleop, gui, replay, export-lerobot)."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import select
import signal
import sys
import termios
import threading
import time
import tty

from bimanual_teleop import CONFIGS_DIR, RUNS_DIR
from bimanual_teleop.can.scanner import (
    DEFAULT_TOPOLOGY_PATH,
    infer_topology,
    load_topology,
    save_topology,
    scan_all_interfaces,
)
from bimanual_teleop.recording.lerobot_export import export_lerobot_v21
from bimanual_teleop.recording.replay import replay_run
from bimanual_teleop.teleop.config import DEFAULT_TELEOP_CONFIG_PATH, load_teleop_config
from bimanual_teleop.teleop.session import TeleopSession


def _cmd_scan_can(args) -> int:
    results = scan_all_interfaces(duration_s=args.duration)
    if not results:
        print("未发现 SocketCAN 接口 (/sys/class/net/can*)")
        return 1
    print(f"{'接口':<8} {'状态':<6} {'驱动':<10} {'DrEmpower IDs':<18} {'YZ-HM IDs':<18} {'识别角色'}")
    print("-" * 80)
    for r in results:
        dr = ",".join(map(str, r.drempower_ids)) or "-"
        hm = ",".join(map(str, r.hm_ids)) or "-"
        err = f" ({r.error})" if r.error else ""
        print(f"{r.interface:<8} {r.state:<6} {r.driver or '-':<10} {dr:<18} {hm:<18} {r.role}{err}")

    if args.save:
        topo = infer_topology(results, load_topology(DEFAULT_TOPOLOGY_PATH))
        out = save_topology(topo, DEFAULT_TOPOLOGY_PATH)
        print(f"\n已保存 CAN 拓扑至 {out}: {topo}")
    return 0


def _keyboard_loop(session: TeleopSession, stop_evt: threading.Event) -> None:
    if not sys.stdin.isatty():
        return
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_evt.is_set():
            rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not rlist:
                continue
            ch = sys.stdin.read(1)
            if ch in ("e", " "):
                print("\n[按键] 离合跟随 (ACTIVE)", flush=True)
                session.request_engage()
            elif ch == "p":
                print("\n[按键] 暂停保持 (PAUSED)", flush=True)
                session.request_pause()
            elif ch == "h":
                print("\n[按键] 回舒适位 (GO_HOME)", flush=True)
                session.request_go_home()
            elif ch == "r":
                print("\n[按键] 回下垂位 (GO_REST)", flush=True)
                session.request_go_rest()
            elif ch == "q":
                print("\n[按键] 安全停止...", flush=True)
                session.request_stop("按键退出")
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _cmd_teleop(args) -> int:
    cfg = copy.deepcopy(load_teleop_config(args.config))
    topo = load_topology(args.topology)
    if args.mode:
        cfg["mode"] = args.mode
    if args.arms:
        cfg["arms"] = args.arms
    if args.no_gripper:
        cfg["gripper_enabled"] = False
    if args.kp_scale is not None:
        cfg["kp_scale"] = float(args.kp_scale)
    if args.kd_scale is not None:
        cfg["kd_scale"] = float(args.kd_scale)
    if args.position_scale is not None:
        cfg["ee_ik"]["position_scale"] = float(args.position_scale)
    if args.residual_scale is not None:
        s = float(args.residual_scale)
        cfg["residual_rl"]["enabled"] = s > 0.0
        cfg["residual_rl"]["scale"] = s
    elif args.enable_residual:
        cfg["residual_rl"]["enabled"] = True
        cfg["residual_rl"]["scale"] = float(cfg["residual_rl"].get("scale") or 1.0)
    if args.task:
        cfg["recording"]["task"] = args.task

    if args.leader_iface:
        topo["leader"] = args.leader_iface
    if args.follower_left_iface:
        topo["follower_left"] = args.follower_left_iface
    if args.follower_right_iface:
        topo["follower_right"] = args.follower_right_iface

    session = TeleopSession(
        cfg,
        topo,
        arms=cfg["arms"],
        execute=args.execute,
        go_home=args.go_home,
        record_csv=not args.no_csv,
        record_bag=args.record_bag,
        leader_enable_feedback=args.leader_enable_feedback,
    )

    def _on_sig(signum, _frame):
        session.request_stop(f"信号 {signum}")

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    stop_kbd = threading.Event()
    kbd_thread = threading.Thread(target=_keyboard_loop, args=(session, stop_kbd), daemon=True)

    print(
        f"启动遥操: mode={cfg['mode']}, arms={cfg['arms']}, execute={args.execute}, "
        f"leader={topo['leader']}, follower=({topo['follower_left']}, {topo['follower_right']}), "
        f"run_dir={session.run_dir}",
        flush=True,
    )
    if args.execute:
        print("键盘控制: [e/Space] 离合跟随 | [p] 暂停保持 | [h] 回舒适位 | [r] 回下垂位 | [q/Ctrl+C] 安全退出", flush=True)
    else:
        print("只读预览模式 (不会发送力矩/阻抗指令)。按 [q] 或 Ctrl+C 退出。", flush=True)

    try:
        session.open()
        kbd_thread.start()
        if args.duration and args.duration > 0:
            def _timer():
                time.sleep(args.duration)
                session.request_stop("定时结束")
            threading.Thread(target=_timer, daemon=True).start()
        session.run_loop()
    finally:
        stop_kbd.set()
        session.close()
        print(f"遥操已安全退出，记录目录: {session.run_dir}", flush=True)
    return 0


def _cmd_gui(_args) -> int:
    from bimanual_teleop.gui.main_window import launch_gui
    launch_gui()
    return 0


def _cmd_replay(args) -> int:
    replay_run(
        Path(args.run_dir),
        arm=args.arm,
        speed=args.speed,
        video_path=Path(args.video) if args.video else None,
    )
    return 0


def _cmd_export_lerobot(args) -> int:
    out = export_lerobot_v21(
        [Path(p) for p in args.run_dirs],
        Path(args.output),
        task=args.task,
        fps=args.fps,
    )
    print(f"已导出 50 Hz LeRobot v2.1 数据集至: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bimanual-teleop",
        description="MiniArm v11 -> OpenArm1 YZ-HM V1.0 双臂主从遥操系统",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan-can", help="只读扫描 SocketCAN 接口上的 DrEmpower 与 YZ-HM 电机")
    p_scan.add_argument("--duration", type=float, default=0.45)
    p_scan.add_argument("--save", action="store_true", help="将识别出的 CAN 拓扑写入 configs/can_topology.json")
    p_scan.set_defaults(func=_cmd_scan_can)

    p_tel = sub.add_parser("teleop", help="运行主从遥操（默认只读预览，加 --execute 才发控制帧）")
    p_tel.add_argument("--config", type=Path, default=DEFAULT_TELEOP_CONFIG_PATH)
    p_tel.add_argument("--topology", type=Path, default=DEFAULT_TOPOLOGY_PATH)
    p_tel.add_argument("--mode", choices=("ee_ik", "joint"))
    p_tel.add_argument("--arms", choices=("both", "left", "right"))
    p_tel.add_argument("--execute", action="store_true", help="真正向主从臂下发控制帧")
    p_tel.add_argument("--go-home", action="store_true", help="启动时平滑将从臂抬至舒适工作位")
    p_tel.add_argument("--no-gripper", action="store_true", help="关闭夹爪遥操")
    p_tel.add_argument("--enable-residual", action="store_true", help="启用 Phase 2 残差 PPO")
    p_tel.add_argument("--residual-scale", type=float, help="残差 PPO 缩放比例 (0.0–1.0)")
    p_tel.add_argument("--kp-scale", type=float)
    p_tel.add_argument("--kd-scale", type=float)
    p_tel.add_argument("--position-scale", type=float)
    p_tel.add_argument("--record-bag", action="store_true", help="同步录制 ROS 2 rosbag2（需 source ROS 2 Humble）")
    p_tel.add_argument("--no-csv", action="store_true", help="禁用 log.csv 录制")
    p_tel.add_argument("--leader-iface", type=str)
    p_tel.add_argument("--follower-left-iface", type=str)
    p_tel.add_argument("--follower-right-iface", type=str)
    p_tel.add_argument("--leader-enable-feedback", dest="leader_enable_feedback", action="store_true", default=True, help="自动向主臂电机开启 0x1E 反馈（默认开启）")
    p_tel.add_argument("--no-leader-enable-feedback", dest="leader_enable_feedback", action="store_false", help="不主动发送 0x1E 开启指令，仅监听已有反馈")
    p_tel.add_argument("--duration", type=float, default=0.0)
    p_tel.add_argument("--task", type=str)
    p_tel.set_defaults(func=_cmd_teleop)

    p_gui = sub.add_parser("gui", help="启动图形界面上位机")
    p_gui.set_defaults(func=_cmd_gui)

    p_rep = sub.add_parser("replay", help="使用 MuJoCo 3D 回放录制轨迹或导出 MP4")
    p_rep.add_argument("run_dir", type=Path)
    p_rep.add_argument("--arm", choices=("left", "right"))
    p_rep.add_argument("--speed", type=float, default=1.0)
    p_rep.add_argument("--video", type=Path, help="导出 MP4 视频路径")
    p_rep.set_defaults(func=_cmd_replay)

    p_exp = sub.add_parser("export-lerobot", help="将录制目录导出为 50 Hz LeRobot v2.1 数据集")
    p_exp.add_argument("run_dirs", nargs="+", type=Path)
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--task", type=str, default="bimanual_teleop")
    p_exp.add_argument("--fps", type=int, default=50)
    p_exp.set_defaults(func=_cmd_export_lerobot)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
