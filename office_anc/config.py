"""Settings and calibration results, stored as JSON next to where you run it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .dsp import PathModel

DEFAULT_PATH = Path("anc_config.json")


@dataclass
class Config:
    input_device: str | None = None
    output_device: str | None = None
    fs: int = 48000
    decim: int = 24
    block: int = 96
    f_lo: float = 40.0
    f_hi: float = 400.0
    exclusive: bool = True
    latency: float | str = "low"
    gain: float = 1.0
    trim: int = 0
    loop: dict | None = None
    loop_quality: float = 0.0
    feedback: dict | None = None
    feedback_quality: float = 0.0
    # Round trip of the sound card stream (ms) while each path was measured.
    # It changes a little every time the stream is opened, so `run` measures
    # it again and moves the stored responses by the difference.
    loop_latency: float | None = None
    feedback_latency: float | None = None
    mic_distance_cm: float = 10.0  # ear cup to microphone when worn
    last_latency: float | None = None  # last round trip `run` measured, as a fallback
    mask_level_db: float = 26.0  # masking noise re. the room at the microphone
    mask_tilt_db: float = -3.0  # dB per octave, negative = darker
    mask_shape: list | None = None  # the room's spectrum as `mask` learned it
    mask_room_db: float | None = None  # ... and its level at the microphone

    @property
    def fs_d(self) -> float:
        return self.fs / self.decim

    def loop_model(self) -> PathModel | None:
        return PathModel.from_dict(self.loop) if self.loop else None

    def feedback_model(self) -> PathModel | None:
        return PathModel.from_dict(self.feedback) if self.feedback else None

    def same_audio_setup(self, other: "Config") -> bool:
        keys = ["input_device", "output_device", "fs", "decim", "f_lo", "f_hi", "exclusive"]
        if self.loop_latency is None and self.feedback_latency is None:
            keys += ["block", "latency"]  # old calibration without a latency reference
        return all(getattr(self, k) == getattr(other, k) for k in keys)

    def save(self, path: Path = DEFAULT_PATH) -> None:
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Config":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
