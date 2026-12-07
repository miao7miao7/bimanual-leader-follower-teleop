"""Shared configuration and artifact metadata validation for leader."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

SCHEMA_VERSION = 1


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class ArtifactMeta:
    schema_version: int = SCHEMA_VERSION
    kind: str = ""
    source: str = ""
    created_at: str = ""
    urdf_sha256: str = ""

    def as_dict(self):
        return asdict(self)


def load_json(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def validate_params(data, *, urdf: Path | None = None, ids=None):
    if ids is not None and tuple(data.get("ids", ())) != tuple(ids):
        raise ValueError("参数与模型电机顺序不一致")
    if urdf is not None and data.get("urdf_sha256") and sha256(urdf) != data["urdf_sha256"]:
        raise ValueError("URDF 与参数文件记录的哈希不一致")
    for key in ("ids", "phi", "friction"):
        if key not in data:
            raise ValueError(f"参数文件缺少字段: {key}")
    return data
