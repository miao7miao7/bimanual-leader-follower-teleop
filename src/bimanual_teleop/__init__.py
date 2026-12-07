"""Leader-Follower Teleoperation package (MiniArm v11 -> OpenArm1 YZ-HM V1.0)."""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
CONFIGS_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "runs"

__all__ = [
    "ASSETS_DIR",
    "CONFIGS_DIR",
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "RUNS_DIR",
]
