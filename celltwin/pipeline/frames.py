"""Acquisition record. RGB arrays are memory-only; references are public-relative."""
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FrameSet:
    run_id: str
    trigger_id: str
    cell_id: str
    camera_ids: list[str]
    images: dict[str, np.ndarray]
    image_refs: dict[str, str]
    exposure_mid_ns: dict[str, int]
    acquired_ns: int
    missing: list[str]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value['images'] = {k: v.tolist() for k, v in self.images.items()}
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> 'FrameSet':
        value = dict(value)
        value['images'] = {k: np.asarray(v, dtype=np.uint8)
                           for k, v in value['images'].items()}
        return cls(**value)
