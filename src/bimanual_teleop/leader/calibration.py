"""Calibration verification against leader URDF models."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .artifacts import IDENTIFIED_URDF, LEADER_ROOT


@dataclass(frozen=True)
class Calibration:
    arm: str
    motor_ids: tuple[int, ...]
    feedback_sign: tuple[int, ...]
    feedback_offset_deg: tuple[float, ...]
    torque_sign: tuple[int, ...]
    natural_hang_deg: tuple[float, ...]
    validated: bool = False
    source: str = ""
    urdf_sha256: str = ""

    @classmethod
    def from_dict(cls, d):
        motors = d.get("motors", [])
        ids = tuple(int(x["id"]) for x in motors) if motors else tuple(d.get("motor_ids", ()))
        signs = tuple(int(x.get("sign", x.get("feedback_sign", 1))) for x in motors) if motors else tuple(d.get("feedback_sign", ()))
        offs = tuple(float(x.get("offset_deg", x.get("feedback_offset_deg", 0))) for x in motors) if motors else tuple(d.get("feedback_offset_deg", ()))
        tq = tuple(int(x.get("torque_sign", x.get("sign", 1))) for x in motors) if motors else tuple(d.get("torque_sign", ()))
        hang = tuple(float(x) for x in d.get("natural_hang_deg", d.get("angle_deg", ())))
        return cls(
            d.get("arm", ""),
            ids,
            signs,
            offs,
            tq,
            hang,
            d.get("validated") is True,
            d.get("source", ""),
            d.get("urdf_sha256", ""),
        )


def load_calibration(path: str | Path) -> Calibration:
    return Calibration.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_calibration(c: Calibration) -> bool:
    expected = {"left": tuple(range(9, 16)), "right": tuple(range(1, 8))}
    if c.arm not in expected or c.motor_ids != expected[c.arm] or any(
        len(x) != 7 for x in (c.feedback_sign, c.feedback_offset_deg, c.torque_sign, c.natural_hang_deg)
    ):
        raise ValueError("标定文件字段数量、机械臂名称或电机顺序无效")
    if any(s not in (-1, 1) for s in c.feedback_sign + c.torque_sign):
        raise ValueError("方向必须为 ±1")
    if not all(math.isfinite(x) for x in c.feedback_offset_deg + c.natural_hang_deg):
        raise ValueError("角度必须为有限数")
    return True


def check_left_model(c: Calibration, urdf: Path) -> None:
    root = ET.parse(urdf).getroot()
    for i, (mid, sign, offset, torque) in enumerate(
        zip(c.motor_ids, c.feedback_sign, c.feedback_offset_deg, c.torque_sign), 1
    ):
        joint = root.find(f"joint[@name='openarm_left_joint{i}']/openarm_motor")
        if (
            joint is None
            or int(joint.get("id")) != mid
            or int(joint.get("feedback_sign")) != sign
            or not math.isclose(float(joint.get("feedback_offset_deg")), offset, abs_tol=1e-9)
        ):
            raise ValueError(f"电机 {mid} 的标定映射与控制器 URDF 不一致")
        if torque != sign:
            raise ValueError(f"电机 {mid} 的力矩方向与控制器实现不一致")


class CalibrationWorkflow:
    def __init__(self, leader_root: str | Path = LEADER_ROOT):
        self.root = Path(leader_root)

    def load(self, arm: str) -> Calibration:
        c = load_calibration(self.root / "calibration" / f"{arm}.json")
        validate_calibration(c)
        return c

    def check_execution(self, arm: str, urdf: Path | None = None) -> tuple[bool, str]:
        try:
            c = self.load(arm)
            if not c.validated and arm == "right":
                return False, f"{arm} 标定尚未完成逐关节验收"
            if arm == "left":
                path = Path(urdf or IDENTIFIED_URDF)
                check_left_model(c, path)
                if c.urdf_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != c.urdf_sha256:
                    return False, "标定验收绑定的 URDF 与控制器模型不一致"
            return True, ""
        except (OSError, ValueError, TypeError, KeyError, ET.ParseError) as exc:
            return False, f"标定检查失败: {exc}"
