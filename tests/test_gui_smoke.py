"""Smoke tests for CLI parser, namespace isolation, and GUI construction."""
from __future__ import annotations

import os
from pathlib import Path
import tkinter as tk

import pytest

from bimanual_teleop import PACKAGE_ROOT
from bimanual_teleop.cli import build_parser
from bimanual_teleop.gui.main_window import TeleopMainWindow


def test_zero_legacy_imports():
    for py_file in PACKAGE_ROOT.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "import openarm" not in text, f"Legacy import found in {py_file}"
        assert "from openarm" not in text, f"Legacy import found in {py_file}"
        assert "import natural_motion" not in text, f"Legacy import found in {py_file}"
        assert "from natural_motion" not in text, f"Legacy import found in {py_file}"


def test_cli_subcommands_parse():
    parser = build_parser()
    a1 = parser.parse_args(["scan-can", "--save"])
    assert a1.command == "scan-can" and a1.save is True

    a2 = parser.parse_args(["teleop", "--mode", "ee_ik", "--arms", "both", "--residual-scale", "0.5"])
    assert a2.command == "teleop" and a2.mode == "ee_ik" and a2.residual_scale == 0.5

    a3 = parser.parse_args(["export-lerobot", "runs/r1", "--output", "datasets/out"])
    assert a3.command == "export-lerobot"


def test_gui_window_builds():
    if not os.environ.get("DISPLAY"):
        pytest.skip("No DISPLAY available for Tkinter GUI smoke test")
    import numpy as np

    root = tk.Tk()
    try:
        win = TeleopMainWindow(root)
        assert len(win.pages) == 4
        for idx in range(4):
            win.select_tab(idx)
            assert win._active_tab == idx
        win.select_tab(1)
        win.render_telemetry({
            "t_s": 1.2,
            "hz": 100.0,
            "state": "ACTIVE",
            "mode": "ee_ik",
            "leader_retries": 0,
            "follower_retries": 0,
            "arms": {
                "left": {
                    "leader_q_deg": np.zeros(7),
                    "follower_q_deg": np.zeros(7),
                    "target_q_deg": np.ones(7) * 5.0,
                    "leader_grip_norm": 0.5,
                    "follower_grip_width_m": 0.044,
                    "ik_pos_err_mm": 1.2,
                    "limit_margin_deg": 25.0,
                },
                "right": {
                    "leader_q_deg": np.zeros(7),
                    "follower_q_deg": np.zeros(7),
                    "target_q_deg": np.ones(7) * -5.0,
                    "leader_grip_norm": 0.8,
                    "follower_grip_width_m": 0.070,
                    "ik_pos_err_mm": 0.9,
                    "limit_margin_deg": 8.0,
                },
            },
        })
        root.update_idletasks()
    finally:
        root.destroy()
