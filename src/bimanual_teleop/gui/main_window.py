"""Google Material 3 inspired Tkinter GUI for bimanual leader-follower teleoperation."""
from __future__ import annotations

import copy
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk
from typing import Any

import numpy as np

from bimanual_teleop import PROJECT_ROOT, RUNS_DIR
from bimanual_teleop.can.scanner import (
    DEFAULT_TOPOLOGY_PATH,
    infer_topology,
    load_topology,
    save_topology,
    scan_all_interfaces,
)
from bimanual_teleop.follower.canbus import MultiBus
from bimanual_teleop.follower.kinematics import ArmKinematics
try:
    from bimanual_teleop.follower.profiles import list_robot_profiles
except ImportError:
    def list_robot_profiles() -> list[str]:
        return ["openarm_hm"]
from bimanual_teleop.follower.protocol import load_motor_specs
from bimanual_teleop.recording.lerobot_export import export_lerobot_v21
from bimanual_teleop.teleop.config import DEFAULT_TELEOP_CONFIG_PATH, load_teleop_config, save_teleop_config
from bimanual_teleop.teleop.session import TeleopSession

# Google Material Design 3 Light Palette
PALETTE = {
    "bg": "#F8F9FA",
    "surface": "#FFFFFF",
    "surface_alt": "#F1F3F4",
    "border": "#DADCE0",
    "text": "#202124",
    "text_muted": "#5F6368",
    "blue": "#1A73E8",
    "blue_hover": "#1557B0",
    "blue_tonal": "#E8F0FE",
    "blue_tonal_text": "#1967D2",
    "green": "#1E8E3E",
    "green_tonal": "#E6F4EA",
    "green_tonal_text": "#137333",
    "amber": "#F9AB00",
    "amber_tonal": "#FEF7E0",
    "amber_tonal_text": "#B06000",
    "red": "#D93025",
    "red_hover": "#B31412",
    "red_tonal": "#FCE8E6",
    "red_tonal_text": "#C5221F",
    "track": "#E8EAED",
}


def _pick_font(families: tuple[str, ...], candidates: tuple[str, ...], fallback: str) -> str:
    lower_map = {f.lower(): f for f in families}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return fallback


class ArmGaugePanel(tk.Frame):
    """Real-time Google-styled visual telemetry card for a single 7-DoF arm + gripper."""

    def __init__(self, parent, side: str, lower: np.ndarray, upper: np.ndarray, fonts: dict[str, tuple]):
        super().__init__(
            parent,
            bg=PALETTE["surface"],
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            padx=14,
            pady=12,
        )
        self.side = side
        self.lower_deg = np.rad2deg(lower)
        self.upper_deg = np.rad2deg(upper)
        self.fonts = fonts

        header = tk.Frame(self, bg=PALETTE["surface"])
        header.pack(fill=tk.X, pady=(0, 8))
        title_txt = "左臂 Left Arm (ID 9–16)" if side == "left" else "右臂 Right Arm (ID 1–8)"
        tk.Label(
            header,
            text=title_txt,
            font=fonts["h2"],
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).pack(side=tk.LEFT)

        self.margin_badge = tk.Label(
            header,
            text="限位裕度 --",
            font=fonts["badge"],
            bg=PALETTE["surface_alt"],
            fg=PALETTE["text_muted"],
            padx=10,
            pady=3,
        )
        self.margin_badge.pack(side=tk.RIGHT)

        self.ik_lbl = tk.Label(
            header,
            text="IK 误差 --",
            font=fonts["mono_sm"],
            bg=PALETTE["surface"],
            fg=PALETTE["text_muted"],
        )
        self.ik_lbl.pack(side=tk.RIGHT, padx=12)

        self.canvas = tk.Canvas(
            self,
            bg=PALETTE["surface"],
            highlightthickness=0,
            height=305,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.render(self._last_data))
        self._last_data: dict[str, Any] | None = None
        self.render(None)

    def render(self, arm_data: dict[str, Any] | None) -> None:
        self._last_data = arm_data
        c = self.canvas
        c.delete("all")
        w = max(420, c.winfo_width() or 540)
        h = max(295, c.winfo_height() or 305)

        row_h = 33
        bar_x0 = 42
        bar_w = max(100, w - 375)
        txt_x = bar_x0 + bar_w + 12

        for j in range(7):
            cy = 18 + j * row_h
            lo = float(self.lower_deg[j])
            hi = float(self.upper_deg[j])
            span = max(1.0, hi - lo)

            c.create_text(
                10,
                cy,
                text=f"J{j+1}",
                anchor=tk.W,
                font=self.fonts["bold"],
                fill=PALETTE["text"],
            )

            # Track background
            c.create_rectangle(
                bar_x0,
                cy - 7,
                bar_x0 + bar_w,
                cy + 7,
                fill=PALETTE["track"],
                outline="",
            )

            if arm_data is not None:
                l_deg = float(arm_data["leader_q_deg"][j])
                f_deg = float(arm_data["follower_q_deg"][j])
                t_deg = float(arm_data["target_q_deg"][j])

                frac_f = float(np.clip((f_deg - lo) / span, 0.0, 1.0))
                frac_t = float(np.clip((t_deg - lo) / span, 0.0, 1.0))
                margin = min(f_deg - lo, hi - f_deg)
                if margin < 5.0:
                    fill_col = PALETTE["red"]
                elif margin < 10.0:
                    fill_col = PALETTE["amber"]
                else:
                    fill_col = PALETTE["blue"]

                # Zero-angle reference notch
                frac_zero = float(np.clip((0.0 - lo) / span, 0.0, 1.0))
                zx = bar_x0 + frac_zero * bar_w
                c.create_line(zx, cy - 9, zx, cy + 9, fill="#BDC1C6", width=1)

                # Follower progress fill from zero or left
                fx = bar_x0 + frac_f * bar_w
                x_a, x_b = min(zx, fx), max(zx, fx)
                if x_b - x_a < 3.0:
                    x_a, x_b = fx - 2, fx + 2
                c.create_rectangle(x_a, cy - 6, x_b, cy + 6, fill=fill_col, outline="")

                # Target tick
                tx = bar_x0 + frac_t * bar_w
                c.create_line(tx, cy - 10, tx, cy + 10, fill=PALETTE["text"], width=2)

                readout = f"L:{l_deg:+5.1f}° F:{f_deg:+5.1f}°→{t_deg:+5.1f}°"
            else:
                readout = f"范围 [{lo:+.0f}°, {hi:+.0f}°]   等待反馈..."

            c.create_text(
                txt_x,
                cy,
                text=readout,
                anchor=tk.W,
                font=self.fonts["mono_sm"],
                fill=PALETTE["text"] if arm_data is not None else PALETTE["text_muted"],
            )

        # Gripper row
        gy = 18 + 7 * row_h + 10
        c.create_line(8, gy - 16, w - 8, gy - 16, fill=PALETTE["border"])
        c.create_text(10, gy, text="夹爪", anchor=tk.W, font=self.fonts["bold"], fill=PALETTE["text"])
        c.create_rectangle(bar_x0, gy - 8, bar_x0 + bar_w, gy + 8, fill=PALETTE["track"], outline="")

        if arm_data is not None:
            lg = arm_data.get("leader_grip_norm")
            fg = arm_data.get("follower_grip_width_m")
            if lg is not None:
                c.create_rectangle(
                    bar_x0,
                    gy - 7,
                    bar_x0 + float(np.clip(lg, 0.0, 1.0)) * bar_w,
                    gy + 7,
                    fill=PALETTE["green"],
                    outline="",
                )
            lg_txt = f"{lg * 100:5.1f}%" if lg is not None else "  -- "
            fg_txt = f"{fg * 1000:5.1f}mm" if fg is not None else "  --  "
            c.create_text(
                txt_x,
                gy,
                text=f"主:{lg_txt}   从:{fg_txt}",
                anchor=tk.W,
                font=self.fonts["mono_sm"],
                fill=PALETTE["text"],
            )

            margin_deg = float(arm_data.get("limit_margin_deg", 0.0))
            if margin_deg < 5.0:
                bg, fg_c = PALETTE["red_tonal"], PALETTE["red_tonal_text"]
            elif margin_deg < 10.0:
                bg, fg_c = PALETTE["amber_tonal"], PALETTE["amber_tonal_text"]
            else:
                bg, fg_c = PALETTE["green_tonal"], PALETTE["green_tonal_text"]
            self.margin_badge.configure(text=f"最小裕度 {margin_deg:.1f}°", bg=bg, fg=fg_c)

            ik_err = arm_data.get("ik_pos_err_mm")
            self.ik_lbl.configure(text=f"IK 误差 {ik_err:.1f} mm" if ik_err is not None else "Joint 模式")
        else:
            c.create_text(
                txt_x,
                gy,
                text="主: --     从: --",
                anchor=tk.W,
                font=self.fonts["mono_sm"],
                fill=PALETTE["text_muted"],
            )
            self.margin_badge.configure(text="限位裕度 --", bg=PALETTE["surface_alt"], fg=PALETTE["text_muted"])
            self.ik_lbl.configure(text="IK 误差 --")


class TeleopMainWindow:
    """Google Material 3 desktop UI for CAN scan, teleop control, alignment tuning, and replay/export."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("OpenArm 双臂主从遥操上位机")
        self.root.geometry("1360x880")
        self.root.minsize(1140, 740)
        self.root.configure(bg=PALETTE["bg"])

        self.config: dict[str, Any] = load_teleop_config(DEFAULT_TELEOP_CONFIG_PATH)
        self.topology: dict[str, Any] = load_topology(DEFAULT_TOPOLOGY_PATH)
        self.session: TeleopSession | None = None
        self._last_scan_results = []
        self._active_tab = 0

        self._init_fonts_and_styles()
        self._build_top_bar()
        self._build_tab_bar()

        self.page_container = tk.Frame(self.root, bg=PALETTE["bg"])
        self.page_container.pack(fill=tk.BOTH, expand=True, padx=18, pady=(8, 16))

        self.pages: list[tk.Frame] = [
            tk.Frame(self.page_container, bg=PALETTE["bg"]),
            tk.Frame(self.page_container, bg=PALETTE["bg"]),
            tk.Frame(self.page_container, bg=PALETTE["bg"]),
            tk.Frame(self.page_container, bg=PALETTE["bg"]),
        ]
        self._build_can_page(self.pages[0])
        self._build_teleop_page(self.pages[1])
        self._build_align_page(self.pages[2])
        self._build_record_page(self.pages[3])
        self.select_tab(0)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(120, self._poll_telemetry)

    def _init_fonts_and_styles(self) -> None:
        families = tkfont.families(self.root)
        ui = _pick_font(families, ("Noto Sans CJK SC", "WenQuanYi Micro Hei", "Ubuntu", "DejaVu Sans"), "DejaVu Sans")
        mono = _pick_font(families, ("DejaVu Sans Mono", "Noto Mono", "WenQuanYi Micro Hei Mono"), "DejaVu Sans Mono")

        self.fonts = {
            "title": (ui, 16, "bold"),
            "subtitle": (ui, 10),
            "h2": (ui, 12, "bold"),
            "body": (ui, 11),
            "bold": (ui, 11, "bold"),
            "small": (ui, 10),
            "badge": (ui, 10, "bold"),
            "mono": (mono, 11),
            "mono_sm": (mono, 10),
        }
        self.root.option_add("*Font", self.fonts["body"])
        for name in (
            "TkDefaultFont",
            "TkTextFont",
            "TkMenuFont",
            "TkHeadingFont",
            "TkCaptionFont",
            "TkSmallCaptionFont",
            "TkIconFont",
            "TkTooltipFont",
        ):
            try:
                tkfont.nametofont(name).configure(family=ui, size=11)
            except tk.TclError:
                pass
        try:
            tkfont.nametofont("TkFixedFont").configure(family=mono, size=11)
        except tk.TclError:
            pass

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=self.fonts["body"], background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["surface"])
        style.configure("TLabel", background=PALETTE["surface"], foreground=PALETTE["text"], font=self.fonts["body"])
        style.configure("Muted.TLabel", background=PALETTE["surface"], foreground=PALETTE["text_muted"], font=self.fonts["small"])
        style.configure(
            "TRadiobutton",
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            font=self.fonts["body"],
            padding=(4, 4),
        )
        style.configure(
            "TCheckbutton",
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            font=self.fonts["body"],
            padding=(4, 4),
        )
        style.configure(
            "TEntry",
            fieldbackground=PALETTE["surface"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            padding=5,
        )
        style.configure(
            "TCombobox",
            fieldbackground=PALETTE["surface"],
            foreground=PALETTE["text"],
            padding=5,
        )
        style.configure(
            "Treeview",
            font=self.fonts["body"],
            rowheight=34,
            background=PALETTE["surface"],
            fieldbackground=PALETTE["surface"],
            foreground=PALETTE["text"],
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            font=self.fonts["bold"],
            background=PALETTE["surface_alt"],
            foreground=PALETTE["text"],
            relief="flat",
            padding=(8, 8),
        )
        style.map("Treeview", background=[("selected", PALETTE["blue_tonal"])], foreground=[("selected", PALETTE["blue_tonal_text"])])

        # Google Material Button Styles
        style.configure(
            "Primary.TButton",
            font=self.fonts["bold"],
            background=PALETTE["blue"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(16, 9),
        )
        style.map("Primary.TButton", background=[("active", PALETTE["blue_hover"]), ("disabled", "#BDC1C6")])

        style.configure(
            "Tonal.TButton",
            font=self.fonts["bold"],
            background=PALETTE["blue_tonal"],
            foreground=PALETTE["blue_tonal_text"],
            borderwidth=0,
            padding=(14, 9),
        )
        style.map("Tonal.TButton", background=[("active", "#D2E3FC")])

        style.configure(
            "Success.TButton",
            font=self.fonts["bold"],
            background=PALETTE["green"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(16, 9),
        )
        style.map("Success.TButton", background=[("active", "#137333")])

        style.configure(
            "Outlined.TButton",
            font=self.fonts["body"],
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            borderwidth=1,
            padding=(14, 8),
        )
        style.map("Outlined.TButton", background=[("active", PALETTE["surface_alt"])])

        style.configure(
            "Danger.TButton",
            font=self.fonts["bold"],
            background=PALETTE["red"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(16, 9),
        )
        style.map("Danger.TButton", background=[("active", PALETTE["red_hover"])])

    def _make_card(self, parent, title: str | None = None, *, padx: int = 16, pady: int = 14) -> tk.Frame:
        card = tk.Frame(
            parent,
            bg=PALETTE["surface"],
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            padx=padx,
            pady=pady,
        )
        if title:
            tk.Label(
                card,
                text=title,
                font=self.fonts["h2"],
                bg=PALETTE["surface"],
                fg=PALETTE["text"],
            ).pack(anchor=tk.W, pady=(0, 10))
        return card

    # ---- Top App Bar & Material Flat Tab Bar --------------------------
    def _build_top_bar(self) -> None:
        bar = tk.Frame(
            self.root,
            bg=PALETTE["surface"],
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            padx=20,
            pady=12,
        )
        bar.pack(fill=tk.X)

        left = tk.Frame(bar, bg=PALETTE["surface"])
        left.pack(side=tk.LEFT)
        tk.Label(
            left,
            text="OpenArm 双臂主从遥操控制台",
            font=self.fonts["title"],
            bg=PALETTE["surface"],
            fg=PALETTE["text"],
        ).pack(anchor=tk.W)
        tk.Label(
            left,
            text="MiniArm v11 (DrEmpower 直接力矩零力拖动)  →  OpenArm1 YZ-HM V1.0 (Mink CBF IK + Residual PPO)",
            font=self.fonts["subtitle"],
            bg=PALETTE["surface"],
            fg=PALETTE["text_muted"],
        ).pack(anchor=tk.W, pady=(2, 0))

        right = tk.Frame(bar, bg=PALETTE["surface"])
        right.pack(side=tk.RIGHT)

        self.status_pill = tk.Label(
            right,
            text="● 未启动",
            font=self.fonts["badge"],
            bg=PALETTE["surface_alt"],
            fg=PALETTE["text_muted"],
            padx=12,
            pady=6,
        )
        self.status_pill.pack(side=tk.LEFT, padx=(0, 10))

        self.metrics_pill = tk.Label(
            right,
            text="0.0 Hz · ENOBUFS 0/0",
            font=self.fonts["mono_sm"],
            bg=PALETTE["surface_alt"],
            fg=PALETTE["text"],
            padx=12,
            pady=6,
        )
        self.metrics_pill.pack(side=tk.LEFT, padx=(0, 14))

        ttk.Button(right, text="安全急停 STOP", style="Danger.TButton", command=self._cmd_stop).pack(side=tk.LEFT)

    def _build_tab_bar(self) -> None:
        wrapper = tk.Frame(self.root, bg=PALETTE["surface"], padx=18)
        wrapper.pack(fill=tk.X)
        tk.Frame(self.root, bg=PALETTE["border"], height=1).pack(fill=tk.X)

        self._tab_buttons: list[tk.Button] = []
        self._tab_indicators: list[tk.Frame] = []
        titles = [
            "1. CAN 扫描与拓扑",
            "2. 主从遥操控制",
            "3. 对齐与参数",
            "4. 录制回放与导出",
        ]
        for idx, title in enumerate(titles):
            col = tk.Frame(wrapper, bg=PALETTE["surface"])
            col.pack(side=tk.LEFT, padx=(0, 6))
            btn = tk.Button(
                col,
                text=title,
                font=self.fonts["bold"],
                relief="flat",
                bd=0,
                padx=18,
                pady=10,
                cursor="hand2",
                command=lambda i=idx: self.select_tab(i),
            )
            btn.pack()
            ind = tk.Frame(col, height=3, bg=PALETTE["surface"])
            ind.pack(fill=tk.X)
            self._tab_buttons.append(btn)
            self._tab_indicators.append(ind)

    def select_tab(self, index: int) -> None:
        self._active_tab = index
        for i, page in enumerate(self.pages):
            if i == index:
                page.pack(fill=tk.BOTH, expand=True)
                self._tab_buttons[i].configure(
                    bg=PALETTE["blue_tonal"],
                    fg=PALETTE["blue_tonal_text"],
                    activebackground=PALETTE["blue_tonal"],
                )
                self._tab_indicators[i].configure(bg=PALETTE["blue"])
            else:
                page.pack_forget()
                self._tab_buttons[i].configure(
                    bg=PALETTE["surface"],
                    fg=PALETTE["text_muted"],
                    activebackground=PALETTE["surface_alt"],
                )
                self._tab_indicators[i].configure(bg=PALETTE["surface"])

    # ---- Page 1: CAN Scanner & Topology -------------------------------
    def _build_can_page(self, parent: tk.Frame) -> None:
        card = self._make_card(parent, "SocketCAN 只读总线扫描")
        card.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        toolbar = tk.Frame(card, bg=PALETTE["surface"])
        toolbar.pack(fill=tk.X, pady=(0, 10))
        self.btn_scan = ttk.Button(toolbar, text="扫描在线电机 (只读)", style="Primary.TButton", command=self._on_scan_can)
        self.btn_scan.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_bringup = ttk.Button(toolbar, text="开启 CAN 总线 (1M)", style="Success.TButton", command=self._on_bringup_can)
        self.btn_bringup.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="应用自动识别结果", style="Tonal.TButton", command=self._apply_scan_topology).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="保存 CAN 拓扑", style="Outlined.TButton", command=self._save_topology).pack(side=tk.LEFT, padx=(0, 12))
        self.scan_status_var = tk.StringVar(value="就绪：仅发送只读查询帧，不会使能或驱动电机")
        tk.Label(toolbar, textvariable=self.scan_status_var, font=self.fonts["body"], bg=PALETTE["surface"], fg=PALETTE["text_muted"]).pack(side=tk.LEFT)

        cols = ("iface", "state", "driver", "drempower", "hm", "role", "error")
        self.can_tree = ttk.Treeview(card, columns=cols, show="headings", height=7)
        for c, label, w in [
            ("iface", "CAN 接口", 100),
            ("state", "链路状态", 95),
            ("driver", "内核驱动", 120),
            ("drempower", "DrEmpower 在线 ID", 240),
            ("hm", "YZ-HM 在线 ID", 240),
            ("role", "识别角色", 150),
            ("error", "备注", 260),
        ]:
            self.can_tree.heading(c, text=label)
            self.can_tree.column(c, width=w, anchor=tk.W)
        self.can_tree.tag_configure("up_ok", foreground=PALETTE["green_tonal_text"], background=PALETTE["green_tonal"])
        self.can_tree.tag_configure("down", foreground=PALETTE["text_muted"])
        self.can_tree.tag_configure("err", foreground=PALETTE["red_tonal_text"], background=PALETTE["red_tonal"])
        self.can_tree.pack(fill=tk.BOTH, expand=True)

        bind_row = tk.Frame(parent, bg=PALETTE["bg"])
        bind_row.pack(fill=tk.X)
        self.var_leader_iface = tk.StringVar(value=str(self.topology.get("leader", "can0")))
        self.var_follower_left_iface = tk.StringVar(value=str(self.topology.get("follower_left", "can2")))
        self.var_follower_right_iface = tk.StringVar(value=str(self.topology.get("follower_right", "can3")))
        iface_choices = [f"can{i}" for i in range(8)]

        for idx, (title, sub, var) in enumerate([
            ("主端 MiniArm (Leader)", "DrEmpower 双臂 + 夹爪共用总线", self.var_leader_iface),
            ("从端左臂 (Follower Left)", "YZ-HM ID 9–15 + 夹爪 ID 16", self.var_follower_left_iface),
            ("从端右臂 (Follower Right)", "YZ-HM ID 1–7 + 夹爪 ID 8", self.var_follower_right_iface),
        ]):
            bcard = self._make_card(bind_row, title)
            bcard.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0 if idx == 0 else 8, 0))
            tk.Label(bcard, text=sub, font=self.fonts["small"], bg=PALETTE["surface"], fg=PALETTE["text_muted"]).pack(anchor=tk.W, pady=(0, 8))
            ttk.Combobox(bcard, textvariable=var, values=iface_choices, width=16, font=self.fonts["mono"]).pack(anchor=tk.W)

    def _on_scan_can(self) -> None:
        self.btn_scan.configure(state=tk.DISABLED)
        self.scan_status_var.set("正在只读扫描 SocketCAN 总线...")

        def _worker():
            results = scan_all_interfaces(duration_s=0.45)
            self.root.after(0, lambda: self._finish_scan(results))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_scan(self, results) -> None:
        self._last_scan_results = results
        for item in self.can_tree.get_children():
            self.can_tree.delete(item)
        for r in results:
            tag = "down"
            if r.error:
                tag = "err"
            elif r.role in ("leader", "follower_left", "follower_right"):
                tag = "up_ok"
            self.can_tree.insert(
                "",
                tk.END,
                values=(
                    r.interface,
                    r.state,
                    r.driver or "-",
                    ",".join(map(str, r.drempower_ids)) or "-",
                    ",".join(map(str, r.hm_ids)) or "-",
                    r.role,
                    r.error or "",
                ),
                tags=(tag,),
            )
        self.scan_status_var.set(f"扫描完成，共检测 {len(results)} 个接口")
        self.btn_scan.configure(state=tk.NORMAL)

    def _discover_down_can_ifaces(self) -> list[str]:
        if self._last_scan_results:
            return [r.interface for r in self._last_scan_results if str(r.state).upper() != "UP"]
        down: list[str] = []
        net_dir = Path("/sys/class/net")
        if net_dir.is_dir():
            for p in sorted(net_dir.glob("can[0-9]*")):
                op_file = p / "operstate"
                op = op_file.read_text(encoding="utf-8").strip().lower() if op_file.is_file() else ""
                if op != "up":
                    down.append(p.name)
        return down

    def _on_bringup_can(self) -> None:
        selected = [
            str(self.can_tree.item(i, "values")[0])
            for i in self.can_tree.selection()
            if self.can_tree.item(i, "values")
        ]
        raw_targets = selected if selected else self._discover_down_can_ifaces()
        targets = [t for t in raw_targets if re.fullmatch(r"can[0-9]+", t)]
        if not targets:
            messagebox.showinfo("提示", "所有 CAN 接口均已处于 UP 状态；如需重启某接口，请先在列表中选中该行。")
            return

        script = str(PROJECT_ROOT / "scripts" / "can_start.sh")
        is_root = hasattr(os, "geteuid") and os.geteuid() == 0
        use_pkexec = not is_root
        if use_pkexec and not shutil.which("pkexec"):
            messagebox.showerror("缺少授权工具", "未找到 pkexec，请在终端运行:\nsudo bash scripts/can_start.sh native " + targets[0] + " 8")
            return

        runner = (
            'script="$1"; shift; for iface in "$@"; do bash "$script" native "$iface" 8; done'
        )
        cmd = (["pkexec"] if use_pkexec else []) + ["bash", "-c", runner, "_", script, *targets]

        self.btn_bringup.configure(state=tk.DISABLED)
        self.btn_scan.configure(state=tk.DISABLED)
        self.scan_status_var.set(f"正在开启 CAN 接口: {', '.join(targets)} (需系统授权)...")

        def _worker() -> None:
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
            self.root.after(0, lambda: self._finish_bringup(targets, proc, used_pkexec=use_pkexec))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_bringup(self, targets: list[str], proc: subprocess.CompletedProcess[str], *, used_pkexec: bool) -> None:
        self.btn_bringup.configure(state=tk.NORMAL)
        self.btn_scan.configure(state=tk.NORMAL)
        if proc.returncode == 0:
            self.scan_status_var.set(f"已开启: {', '.join(targets)}，正在刷新扫描...")
            self._on_scan_can()
            return
        if used_pkexec and proc.returncode in (126, 127):
            self.scan_status_var.set("已取消 CAN 开启授权")
            return
        self.scan_status_var.set("CAN 开启失败")
        err_msg = (proc.stderr or proc.stdout or f"退出码 {proc.returncode}").strip()
        messagebox.showerror("CAN 开启失败", err_msg)

    def _apply_scan_topology(self) -> None:
        if not self._last_scan_results:
            messagebox.showinfo("提示", "请先执行一次 CAN 扫描")
            return
        topo = infer_topology(self._last_scan_results, self.topology)
        self.var_leader_iface.set(topo.get("leader", self.var_leader_iface.get()))
        self.var_follower_left_iface.set(topo.get("follower_left", self.var_follower_left_iface.get()))
        self.var_follower_right_iface.set(topo.get("follower_right", self.var_follower_right_iface.get()))
        self.scan_status_var.set("已应用扫描结果，请点击“保存 CAN 拓扑”持久化")

    def _save_topology(self) -> None:
        self.topology["leader"] = self.var_leader_iface.get().strip()
        self.topology["follower_left"] = self.var_follower_left_iface.get().strip()
        self.topology["follower_right"] = self.var_follower_right_iface.get().strip()
        path = save_topology(self.topology, DEFAULT_TOPOLOGY_PATH)
        self.scan_status_var.set(f"已保存拓扑配置至 {path.name}")

    # ---- Page 2: Teleop Control & Dual-Arm Visual Telemetry -----------
    def _build_teleop_page(self, parent: tk.Frame) -> None:
        ctrl = self._make_card(parent)
        ctrl.pack(fill=tk.X, pady=(4, 12))

        self.var_mode = tk.StringVar(value=str(self.config.get("mode", "ee_ik")))
        self.var_arms = tk.StringVar(value=str(self.config.get("arms", "both")))
        self.var_robot_profile = tk.StringVar(value=str(self.config.get("robot_profile", "openarm_hm")))
        self.var_gripper = tk.BooleanVar(value=bool(self.config.get("gripper_enabled", True)))
        self.var_go_home = tk.BooleanVar(value=True)
        self.var_record_bag = tk.BooleanVar(value=bool(self.config.get("recording", {}).get("record_bag", False)))
        self.var_leader_fb = tk.BooleanVar(value=True)

        rl_cfg = self.config.get("residual_rl", {})
        self.var_rl_enabled = tk.BooleanVar(value=bool(rl_cfg.get("enabled", False)))
        self.var_rl_scale = tk.DoubleVar(value=float(rl_cfg.get("scale", 0.0)))
        self.var_kp_scale = tk.DoubleVar(value=float(self.config.get("kp_scale", 0.8)))
        self.var_kd_scale = tk.DoubleVar(value=float(self.config.get("kd_scale", 1.0)))
        self.var_pos_scale = tk.DoubleVar(value=float(self.config.get("ee_ik", {}).get("position_scale", 1.15)))

        row1 = tk.Frame(ctrl, bg=PALETTE["surface"])
        row1.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row1, text="映射模式:", font=self.fonts["bold"]).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(row1, text="末端位姿 + Mink CBF IK (ee_ik)", variable=self.var_mode, value="ee_ik").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(row1, text="关节空间直连 (joint)", variable=self.var_mode, value="joint").pack(side=tk.LEFT, padx=(0, 14))
        ttk.Label(row1, text="控制臂:", font=self.fonts["bold"]).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(row1, textvariable=self.var_arms, values=("both", "left", "right"), width=8, state="readonly").pack(side=tk.LEFT, padx=(0, 14))
        ttk.Label(row1, text="从臂机型:", font=self.fonts["bold"]).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(
            row1,
            textvariable=self.var_robot_profile,
            values=list_robot_profiles() or ["openarm_hm"],
            width=14,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(row1, text="Kp:", font=self.fonts["bold"]).pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_kp_scale, width=5, font=self.fonts["mono"]).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row1, text="Kd:", font=self.fonts["bold"]).pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_kd_scale, width=5, font=self.fonts["mono"]).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(row1, text="EE比例:", font=self.fonts["bold"]).pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_pos_scale, width=5, font=self.fonts["mono"]).pack(side=tk.LEFT, padx=(4, 0))

        row2 = tk.Frame(ctrl, bg=PALETTE["surface"])
        row2.pack(fill=tk.X, pady=(0, 10))
        ttk.Checkbutton(row2, text="启用夹爪遥操", variable=self.var_gripper).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(row2, text="启动回舒适位 (go_home)", variable=self.var_go_home).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(row2, text="同步录 rosbag2", variable=self.var_record_bag).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(row2, text="自动开启主臂 0x1E 反馈", variable=self.var_leader_fb).pack(side=tk.LEFT, padx=(0, 18))

        ttk.Checkbutton(row2, text="Phase 2 残差 PPO", variable=self.var_rl_enabled, command=self._on_rl_scale_move).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Scale(row2, from_=0.0, to=1.0, variable=self.var_rl_scale, command=self._on_rl_scale_move, length=160).pack(side=tk.LEFT, padx=(0, 6))
        self.lbl_rl_scale = tk.Label(row2, text=f"scale={self.var_rl_scale.get():.2f}", font=self.fonts["mono_sm"], bg=PALETTE["surface"], fg=PALETTE["blue_tonal_text"])
        self.lbl_rl_scale.pack(side=tk.LEFT)

        row3 = tk.Frame(ctrl, bg=PALETTE["surface"])
        row3.pack(fill=tk.X)
        ttk.Button(row3, text="只读预览 (Preview)", style="Outlined.TButton", command=lambda: self._start_session(execute=False)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row3, text="启动执行 (上电零力+跟随)", style="Primary.TButton", command=lambda: self._start_session(execute=True)).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(row3, text="回舒适位 (Go Home)", style="Tonal.TButton", command=self._cmd_go_home).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row3, text="回下垂位 (Go Rest)", style="Tonal.TButton", command=self._cmd_go_rest).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row3, text="离合跟随 (Engage)", style="Success.TButton", command=self._cmd_engage).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row3, text="暂停保持 (Pause)", style="Tonal.TButton", command=self._cmd_pause).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(row3, text="安全停止", style="Outlined.TButton", command=self._cmd_stop).pack(side=tk.LEFT)
        self.btn_clear_fault = ttk.Button(row3, text="从臂清错 (0xFB)", style="Outlined.TButton", command=self._cmd_clear_follower_faults)
        self.btn_clear_fault.pack(side=tk.LEFT, padx=(8, 0))

        # Dual-arm live visual gauge panels
        gauges_row = tk.Frame(parent, bg=PALETTE["bg"])
        gauges_row.pack(fill=tk.BOTH, expand=True)
        kin_l = ArmKinematics("left")
        kin_r = ArmKinematics("right")
        self.arm_panels: dict[str, ArmGaugePanel] = {
            "left": ArmGaugePanel(gauges_row, "left", kin_l.lower, kin_l.upper, self.fonts),
            "right": ArmGaugePanel(gauges_row, "right", kin_r.lower, kin_r.upper, self.fonts),
        }
        self.arm_panels["left"].pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        self.arm_panels["right"].pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

    def _on_rl_scale_move(self, _val=None) -> None:
        s = float(self.var_rl_scale.get())
        self.lbl_rl_scale.configure(text=f"scale={s:.2f}")
        if self.session is not None:
            self.session.set_residual_scale(s if self.var_rl_enabled.get() else 0.0)

    def _collect_runtime_config(self) -> dict[str, Any]:
        cfg = copy.deepcopy(self.config)
        cfg["mode"] = self.var_mode.get()
        cfg["arms"] = self.var_arms.get()
        cfg["robot_profile"] = self.var_robot_profile.get()
        cfg["gripper_enabled"] = bool(self.var_gripper.get())
        cfg["kp_scale"] = float(self.var_kp_scale.get())
        cfg["kd_scale"] = float(self.var_kd_scale.get())
        cfg["ee_ik"]["position_scale"] = float(self.var_pos_scale.get())
        cfg["residual_rl"]["enabled"] = bool(self.var_rl_enabled.get())
        cfg["residual_rl"]["scale"] = float(self.var_rl_scale.get())
        cfg["recording"]["record_bag"] = bool(self.var_record_bag.get())
        self._apply_align_vars_to_config(cfg)
        return cfg

    def _update_status_pill(self, state: str, error: str | None = None, hint: str | None = None) -> None:
        mapping = {
            "PREVIEW": ("● 只读预览", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "PAUSED": (f"● {hint}" if hint else "● 暂停保持", PALETTE["amber_tonal"], PALETTE["amber_tonal_text"]),
            "GO_HOME": ("● 平滑回位中", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "GO_REST": ("● 平滑下放中", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "ALIGN_HOME": ("● 归位舒适区中", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "ALIGN_TARGET": ("● 向目标平滑对齐中", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "ALIGN_LEADER": ("● 向主臂微调对齐中", PALETTE["blue_tonal"], PALETTE["blue_tonal_text"]),
            "ACTIVE": ("● 离合跟随中", PALETTE["green_tonal"], PALETTE["green_tonal_text"]),
            "STOPPING": ("● 安全淡出中", PALETTE["amber_tonal"], PALETTE["amber_tonal_text"]),
            "FAULT": (f"● 故障: {error or ''}", PALETTE["red_tonal"], PALETTE["red_tonal_text"]),
        }
        txt, bg, fg = mapping.get(state, (f"● {state}", PALETTE["surface_alt"], PALETTE["text_muted"]))
        self.status_pill.configure(text=txt, bg=bg, fg=fg)

    def _start_session(self, *, execute: bool) -> None:
        if self.session is not None:
            messagebox.showwarning("警告", "当前已有会话在运行，请先安全停止")
            return
        try:
            self.topology["leader"] = self.var_leader_iface.get().strip()
            self.topology["follower_left"] = self.var_follower_left_iface.get().strip()
            self.topology["follower_right"] = self.var_follower_right_iface.get().strip()
            cfg = self._collect_runtime_config()
            sess = TeleopSession(
                cfg,
                self.topology,
                arms=cfg["arms"],
                execute=execute,
                go_home=bool(self.var_go_home.get()) if execute else False,
                record_csv=True,
                record_bag=bool(self.var_record_bag.get()),
                leader_enable_feedback=bool(self.var_leader_fb.get()),
            )
            sess.start_background()
            self.session = sess
            self._update_status_pill("GO_HOME" if (execute and self.var_go_home.get()) else ("PAUSED" if execute else "PREVIEW"))
        except Exception as exc:
            messagebox.showerror("启动失败", str(exc))
            self._update_status_pill("FAULT", str(exc))

    def _cmd_go_home(self) -> None:
        if self.session is not None:
            self.session.request_go_home()

    def _cmd_go_rest(self) -> None:
        if self.session is not None:
            self.session.request_go_rest()

    def _cmd_engage(self) -> None:
        if self.session is not None:
            self.session.request_engage()

    def _cmd_pause(self) -> None:
        if self.session is not None:
            self.session.request_pause()

    def _cmd_stop(self) -> None:
        if self.session is not None:
            self.session.stop_background("GUI 停止")
            self.session = None
        self._update_status_pill("未启动")
        self.metrics_pill.configure(text="0.0 Hz · ENOBUFS 0/0")
        self._refresh_runs()

    def _cmd_clear_follower_faults(self) -> None:
        if self.session is not None:
            messagebox.showwarning("提示", "请先点击“安全停止”，再执行从臂清错。")
            return
        arms_sel = self.var_arms.get()
        sides = ("left", "right") if arms_sel == "both" else (arms_sel,)
        overrides = {
            "left": self.var_follower_left_iface.get().strip(),
            "right": self.var_follower_right_iface.get().strip(),
        }
        self.btn_clear_fault.configure(state=tk.DISABLED)

        def _worker() -> None:
            bus = None
            try:
                id_map, master_map = load_motor_specs(include_grippers=True, interface_overrides=overrides)
                allowed_ids: set[int] = set()
                if "left" in sides:
                    allowed_ids.update(range(9, 17))
                if "right" in sides:
                    allowed_ids.update(range(1, 9))
                target_ids = sorted(i for i in allowed_ids if i in id_map)
                ifaces = sorted({id_map[i].interface for i in target_ids})
                bus = MultiBus(ifaces, specs=(id_map, master_map)).start()
                bus.clear_error(target_ids)
                time.sleep(0.08)
                bus.poll_status(target_ids)
                time.sleep(0.15)
                remaining = bus.check_faults(target_ids)
                online = sum(1 for v in bus.snapshot(target_ids).values() if v is not None)
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._finish_clear_faults(error=e))
                return
            finally:
                if bus is not None:
                    bus.close()
            self.root.after(
                0,
                lambda rem=remaining, on=online, tot=len(target_ids): self._finish_clear_faults(
                    remaining=rem, online=on, total=tot
                ),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_clear_faults(
        self,
        *,
        remaining: dict[int, str] | None = None,
        online: int = 0,
        total: int = 0,
        error: str | None = None,
    ) -> None:
        self.btn_clear_fault.configure(state=tk.NORMAL)
        if error:
            messagebox.showerror("清错失败", error)
            return
        if remaining:
            messagebox.showwarning("仍有故障", f"已发送清错 (0xFB)，但以下电机仍报故障:\n{remaining}")
            return
        self._update_status_pill("未启动")
        messagebox.showinfo("清错完成", f"从臂清错 (0xFB) 成功，在线反馈 {online}/{total}。")

    def render_telemetry(self, tel: dict[str, Any]) -> None:
        self._update_status_pill(str(tel.get("state", "")), tel.get("error"), tel.get("status_hint"))
        self.metrics_pill.configure(
            text=f"{tel.get('hz', 0.0):.1f} Hz · {tel.get('mode', '')} · ENOBUFS {tel.get('leader_retries', 0)}/{tel.get('follower_retries', 0)}"
        )
        arms_tel = tel.get("arms", {})
        for side, panel in self.arm_panels.items():
            panel.render(arms_tel.get(side))

    def _poll_telemetry(self) -> None:
        if self.session is not None:
            tel = self.session.get_telemetry()
            if tel:
                self.render_telemetry(tel)
        self.root.after(100, self._poll_telemetry)

    # ---- Page 3: Alignment & Parameters -------------------------------
    def _build_align_page(self, parent: tk.Frame) -> None:
        cards_row = tk.Frame(parent, bg=PALETTE["bg"])
        cards_row.pack(fill=tk.X, pady=(4, 12))

        self.joint_vars: dict[str, dict[str, list[tk.StringVar]]] = {}
        for idx, side in enumerate(("left", "right")):
            card = self._make_card(cards_row, f"{'左臂' if side == 'left' else '右臂'}关节映射参数 (joint 模式)")
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0 if idx == 0 else 8, 0))
            grid = tk.Frame(card, bg=PALETTE["surface"])
            grid.pack(fill=tk.X)
            for c, lbl in enumerate(("轴", "方向 (±1)", "零偏 (deg)", "比例")):
                tk.Label(grid, text=lbl, font=self.fonts["bold"], bg=PALETTE["surface"], fg=PALETTE["text_muted"]).grid(row=0, column=c, padx=8, pady=4)
            self.joint_vars[side] = {"signs": [], "offset_deg": [], "scale": []}
            j_cfg = self.config["joint"][side]
            for j in range(7):
                tk.Label(grid, text=f"J{j+1}", font=self.fonts["bold"], bg=PALETTE["surface"], fg=PALETTE["text"]).grid(row=j + 1, column=0, padx=8, pady=4)
                sv = tk.StringVar(value=str(j_cfg["signs"][j]))
                ov = tk.StringVar(value=str(j_cfg["offset_deg"][j]))
                scv = tk.StringVar(value=str(j_cfg["scale"][j]))
                ttk.Entry(grid, textvariable=sv, width=8, font=self.fonts["mono"]).grid(row=j + 1, column=1, padx=6, pady=3)
                ttk.Entry(grid, textvariable=ov, width=10, font=self.fonts["mono"]).grid(row=j + 1, column=2, padx=6, pady=3)
                ttk.Entry(grid, textvariable=scv, width=9, font=self.fonts["mono"]).grid(row=j + 1, column=3, padx=6, pady=3)
                self.joint_vars[side]["signs"].append(sv)
                self.joint_vars[side]["offset_deg"].append(ov)
                self.joint_vars[side]["scale"].append(scv)

        gcard = self._make_card(parent, "主端夹爪标定 (DrEmpower 角度映射)")
        gcard.pack(fill=tk.X, pady=(0, 12))
        ggrid = tk.Frame(gcard, bg=PALETTE["surface"])
        ggrid.pack(fill=tk.X)
        self.grip_vars: dict[str, dict[str, tk.StringVar]] = {}
        for idx, side in enumerate(("left", "right")):
            lg = self.config["leader_grippers"][side]
            self.grip_vars[side] = {
                "id": tk.StringVar(value=str(lg["id"])),
                "sign": tk.StringVar(value=str(lg["sign"])),
                "close_deg": tk.StringVar(value=str(lg["close_deg"])),
                "open_deg": tk.StringVar(value=str(lg["open_deg"])),
            }
            tk.Label(ggrid, text=f"{'左夹爪' if side == 'left' else '右夹爪'} ID:", font=self.fonts["bold"], bg=PALETTE["surface"]).grid(row=idx, column=0, padx=6, pady=6)
            ttk.Entry(ggrid, textvariable=self.grip_vars[side]["id"], width=6, font=self.fonts["mono"]).grid(row=idx, column=1, padx=4)
            tk.Label(ggrid, text="sign:", bg=PALETTE["surface"]).grid(row=idx, column=2, padx=6)
            ttk.Entry(ggrid, textvariable=self.grip_vars[side]["sign"], width=6, font=self.fonts["mono"]).grid(row=idx, column=3, padx=4)
            tk.Label(ggrid, text="闭合(deg):", bg=PALETTE["surface"]).grid(row=idx, column=4, padx=6)
            ttk.Entry(ggrid, textvariable=self.grip_vars[side]["close_deg"], width=9, font=self.fonts["mono"]).grid(row=idx, column=5, padx=4)
            tk.Label(ggrid, text="张开(deg):", bg=PALETTE["surface"]).grid(row=idx, column=6, padx=6)
            ttk.Entry(ggrid, textvariable=self.grip_vars[side]["open_deg"], width=9, font=self.fonts["mono"]).grid(row=idx, column=7, padx=4)
            ttk.Button(ggrid, text="捕获闭合位", style="Outlined.TButton", command=lambda s=side: self._capture_gripper(s, "close_deg")).grid(row=idx, column=8, padx=6)
            ttk.Button(ggrid, text="捕获张开位", style="Outlined.TButton", command=lambda s=side: self._capture_gripper(s, "open_deg")).grid(row=idx, column=9, padx=6)

        ttk.Button(parent, text="保存全部参数到 configs/teleop.json", style="Primary.TButton", command=self._save_teleop_cfg).pack(anchor=tk.W)

    def _capture_gripper(self, side: str, field: str) -> None:
        if self.session is None:
            messagebox.showinfo("提示", "请先启动遥操或只读预览以读取主端夹爪角度")
            return
        tel = self.session.get_telemetry()
        deg = (tel.get("arms", {}).get(side) or {}).get("leader_grip_deg")
        if deg is None:
            messagebox.showwarning("提示", f"未收到 {side} 主端夹爪反馈")
            return
        self.grip_vars[side][field].set(f"{float(deg):.2f}")

    def _apply_align_vars_to_config(self, cfg: dict[str, Any]) -> None:
        for side in ("left", "right"):
            cfg["joint"][side]["signs"] = [int(v.get()) for v in self.joint_vars[side]["signs"]]
            cfg["joint"][side]["offset_deg"] = [float(v.get()) for v in self.joint_vars[side]["offset_deg"]]
            cfg["joint"][side]["scale"] = [float(v.get()) for v in self.joint_vars[side]["scale"]]
            cfg["leader_grippers"][side]["id"] = int(self.grip_vars[side]["id"].get())
            cfg["leader_grippers"][side]["sign"] = int(self.grip_vars[side]["sign"].get())
            cfg["leader_grippers"][side]["close_deg"] = float(self.grip_vars[side]["close_deg"].get())
            cfg["leader_grippers"][side]["open_deg"] = float(self.grip_vars[side]["open_deg"].get())

    def _save_teleop_cfg(self) -> None:
        try:
            cfg = self._collect_runtime_config()
            path = save_teleop_config(cfg, DEFAULT_TELEOP_CONFIG_PATH)
            self.config = cfg
            messagebox.showinfo("已保存", f"参数已保存至 {path}")
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))

    # ---- Page 4: Recording Replay & LeRobot v2.1 Export ---------------
    def _build_record_page(self, parent: tk.Frame) -> None:
        card = self._make_card(parent, "历史录制列表 (runs/teleop_*)")
        card.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        toolbar = tk.Frame(card, bg=PALETTE["surface"])
        toolbar.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(toolbar, text="刷新列表", style="Outlined.TButton", command=self._refresh_runs).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="MuJoCo 3D 回放", style="Primary.TButton", command=self._on_replay_3d).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="导出 MP4 视频", style="Tonal.TButton", command=self._on_export_mp4).pack(side=tk.LEFT)

        r_cols = ("name", "mode", "arms", "formats")
        self.runs_tree = ttk.Treeview(card, columns=r_cols, show="headings", height=10, selectmode="extended")
        for col, lbl, w in [
            ("name", "录制目录", 320),
            ("mode", "模式", 120),
            ("arms", "控制臂", 160),
            ("formats", "可用格式", 220),
        ]:
            self.runs_tree.heading(col, text=lbl)
            self.runs_tree.column(col, width=w, anchor=tk.W)
        self.runs_tree.pack(fill=tk.BOTH, expand=True)

        exp = self._make_card(parent, "导出 50 Hz LeRobot v2.1 数据集 (用于 PI0.5 / ACT / 离线 RL)")
        exp.pack(fill=tk.X)
        egrid = tk.Frame(exp, bg=PALETTE["surface"])
        egrid.pack(fill=tk.X)
        self.var_export_task = tk.StringVar(value="bimanual_teleop")
        self.var_export_dir = tk.StringVar(
            value=str(PROJECT_ROOT / "datasets" / datetime.now().strftime("openarm_teleop_%Y%m%d_%H%M"))
        )
        tk.Label(egrid, text="任务名称:", font=self.fonts["bold"], bg=PALETTE["surface"]).grid(row=0, column=0, sticky=tk.W, padx=6, pady=6)
        ttk.Entry(egrid, textvariable=self.var_export_task, width=34).grid(row=0, column=1, sticky=tk.W, padx=6)
        tk.Label(egrid, text="输出目录:", font=self.fonts["bold"], bg=PALETTE["surface"]).grid(row=1, column=0, sticky=tk.W, padx=6, pady=6)
        ttk.Entry(egrid, textvariable=self.var_export_dir, width=62, font=self.fonts["mono_sm"]).grid(row=1, column=1, sticky=tk.W, padx=6)
        ttk.Button(egrid, text="导出选中录制", style="Success.TButton", command=self._on_export_lerobot).grid(row=1, column=2, padx=12)

        self._refresh_runs()

    def _refresh_runs(self) -> None:
        for item in self.runs_tree.get_children():
            self.runs_tree.delete(item)
        if not RUNS_DIR.exists():
            return
        for p in sorted(RUNS_DIR.glob("teleop_*"), reverse=True):
            if not p.is_dir():
                continue
            meta_p = p / "meta.json"
            mode, arms = "-", "-"
            if meta_p.is_file():
                try:
                    m = json.loads(meta_p.read_text(encoding="utf-8"))
                    mode = str(m.get("mode", "-"))
                    arms = ",".join(m.get("arms", [])) or "-"
                except Exception:
                    pass
            fmts = []
            if (p / "log.csv").is_file():
                fmts.append("CSV")
            if (p / "rosbag2").is_dir():
                fmts.append("ROS2 Bag")
            self.runs_tree.insert("", tk.END, values=(p.name, mode, arms, " + ".join(fmts) or "空"))

    def _selected_run_paths(self) -> list[Path]:
        return [RUNS_DIR / self.runs_tree.item(i, "values")[0] for i in self.runs_tree.selection()]

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        src_dir = str(PROJECT_ROOT / "src")
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}:{prev}" if prev else src_dir
        return env

    def _on_replay_3d(self) -> None:
        sel = self._selected_run_paths()
        if not sel:
            messagebox.showinfo("提示", "请先选择一个录制目录")
            return
        try:
            subprocess.Popen(
                [sys.executable, "-m", "bimanual_teleop.cli", "replay", str(sel[0])],
                env=self._subprocess_env(),
                cwd=str(PROJECT_ROOT),
            )
        except Exception as exc:
            messagebox.showerror("回放失败", str(exc))

    def _on_export_mp4(self) -> None:
        sel = self._selected_run_paths()
        if not sel:
            messagebox.showinfo("提示", "请先选择一个录制目录")
            return
        out = filedialog.asksaveasfilename(
            title="导出 MP4 回放视频",
            initialdir=str(sel[0]),
            initialfile=f"{sel[0].name}.mp4",
            defaultextension=".mp4",
            filetypes=[("MP4 视频", "*.mp4")],
        )
        if not out:
            return
        run_dir = sel[0]
        env = self._subprocess_env()

        def _worker() -> None:
            proc = subprocess.run(
                [sys.executable, "-m", "bimanual_teleop.cli", "replay", str(run_dir), "--video", str(out)],
                capture_output=True,
                text=True,
                env=env,
                cwd=str(PROJECT_ROOT),
            )
            if proc.returncode == 0:
                self.root.after(0, lambda: messagebox.showinfo("导出成功", f"MP4 已导出至:\n{out}"))
            else:
                err_msg = (proc.stderr or proc.stdout or f"退出码 {proc.returncode}").strip()
                self.root.after(0, lambda m=err_msg: messagebox.showerror("导出失败", m))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_export_lerobot(self) -> None:
        sel = self._selected_run_paths()
        if not sel:
            messagebox.showinfo("提示", "请先在上方列表中选择一个或多个录制目录")
            return
        try:
            out = export_lerobot_v21(sel, Path(self.var_export_dir.get()), task=self.var_export_task.get())
            messagebox.showinfo("导出成功", f"已导出至:\n{out}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _on_close(self) -> None:
        if self.session is not None:
            self.session.stop_background("窗口关闭")
        self.root.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    TeleopMainWindow(root)
    root.mainloop()
