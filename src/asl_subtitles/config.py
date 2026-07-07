"""App settings, persisted as JSON in the user's config directory."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path


def user_data_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home()))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    d = base / "asl-live-subtitles"
    d.mkdir(parents=True, exist_ok=True)
    return d


CONFIG_PATH = user_data_dir() / "config.json"
CALIBRATION_PATH = user_data_dir() / "calibration.json"
SIGNS_PATH = user_data_dir() / "signs.json"


@dataclass
class AppConfig:
    camera_index: int = 0
    mirror: bool = True
    width: int = 1280
    height: int = 720
    fps: int = 24
    max_hands: int = 1
    show_skeleton: bool = True
    virtual_camera: bool = True
    subtitle_font_scale: float = 1.0
    subtitle_position: str = "bottom"
    hold_frames: int = 10
    space_frames: int = 20
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "AppConfig":
        if CONFIG_PATH.exists():
            try:
                data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
                return cls(**known)
            except Exception:
                pass
        return cls()

    def save(self) -> None:
        CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
