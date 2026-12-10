"""Run manifest types and the truth-isolating ``PublicRun`` reader.

Contracts: ``docs/contracts/messages.md`` §1 (run manifest),
``docs/contracts/data_layout.md`` §2 (truth isolation),
``docs/contracts/python_interfaces.md`` §2 (signatures).

``PublicRun`` is constructed from ``<run_dir>/public`` only. It resolves paths
inside ``public/`` and raises :class:`TruthAccessError` for anything that
escapes it (absolute paths, ``..``, a ``truth`` component, symlink escape).
The inference path must use this reader; only evaluation code may open
``truth/`` directly.
"""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0"
SCHEMA_MAJOR = "1"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CAMERA_ID_RE = re.compile(r"^cam[0-9]+$")

try:  # pragma: no cover - environment dependent
    import cv2  # type: ignore

    _HAVE_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore
    _HAVE_CV2 = False

try:  # pragma: no cover - environment dependent
    from PIL import Image  # type: ignore

    _HAVE_PIL = True
except ImportError:  # pragma: no cover
    Image = None  # type: ignore
    _HAVE_PIL = False


class TruthAccessError(ValueError):
    """Raised when a public-run path escapes ``public/`` or names ``truth``."""


def _check_schema_version(value: Any) -> None:
    if not isinstance(value, str) or not value.startswith(SCHEMA_MAJOR + "."):
        raise ValueError(
            f"unsupported schema_version {value!r}: major version {SCHEMA_MAJOR} required"
        )


def _check_id(value: Any, what: str) -> None:
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError(f"invalid {what}: {value!r}")


def _check_relpath(rel_path: Any) -> str:
    """Validate a manifest-relative path. Returns the normalized POSIX path.

    Raises TruthAccessError for absolute paths, ``..`` components and any
    ``truth`` path component; ValueError for other malformed values.
    """
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"invalid relative path: {rel_path!r}")
    if "\\" in rel_path or posixpath.isabs(rel_path):
        raise TruthAccessError(f"path escapes public/: {rel_path!r}")
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise TruthAccessError(f"path escapes public/: {rel_path!r}")
    if "truth" in parts:
        raise TruthAccessError(f"path references truth/: {rel_path!r}")
    return rel_path


@dataclass(frozen=True)
class RunManifest:
    """In-process form of ``public/manifest.json`` (messages.md §1)."""

    run_id: str
    seed: int
    units: dict[str, str] = field(default_factory=lambda: {"length": "mm", "time": "ns"})
    nominal: dict[str, float] = field(
        default_factory=lambda: {"diameter_mm": 46.0, "height_mm": 80.0}
    )
    cameras: tuple[dict[str, Any], ...] = ()
    board: dict[str, Any] = field(default_factory=dict)
    calibration_captures: tuple[dict[str, Any], ...] = ()
    backgrounds: dict[str, str] = field(default_factory=dict)
    cells: tuple[dict[str, Any], ...] = ()
    created_utc: str | None = None
    generator: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seed": self.seed,
            "units": dict(self.units),
            "nominal": dict(self.nominal),
            "cameras": [dict(c) for c in self.cameras],
            "board": dict(self.board),
            "calibration_captures": [dict(c) for c in self.calibration_captures],
            "backgrounds": dict(self.backgrounds),
            "cells": [dict(c) for c in self.cells],
        }
        if self.created_utc is not None:
            d["created_utc"] = self.created_utc
        if self.generator:
            d["generator"] = dict(self.generator)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunManifest":
        if not isinstance(d, dict):
            raise ValueError("manifest must be a JSON object")
        _check_schema_version(d.get("schema_version"))
        for key in (
            "run_id",
            "seed",
            "units",
            "nominal",
            "cameras",
            "board",
            "calibration_captures",
            "backgrounds",
            "cells",
        ):
            if key not in d:
                raise ValueError(f"manifest missing required key: {key}")
        _check_id(d["run_id"], "run_id")
        if not isinstance(d["seed"], int) or isinstance(d["seed"], bool):
            raise ValueError(f"invalid seed: {d['seed']!r}")
        if d["units"] != {"length": "mm", "time": "ns"}:
            raise ValueError(f"invalid units: {d['units']!r}")
        cameras = d["cameras"]
        if not isinstance(cameras, list) or not cameras:
            raise ValueError("manifest needs at least one camera")
        for cam in cameras:
            if not isinstance(cam.get("camera_id"), str) or not _CAMERA_ID_RE.match(
                cam["camera_id"]
            ):
                raise ValueError(f"invalid camera_id: {cam!r}")
            size = cam.get("image_size_px")
            if (
                not isinstance(size, list)
                or len(size) != 2
                or any(not isinstance(v, int) or v < 1 for v in size)
            ):
                raise ValueError(f"invalid image_size_px: {cam!r}")
        captures = d["calibration_captures"]
        if not isinstance(captures, list) or not captures:
            raise ValueError("manifest needs at least one calibration capture")
        n_reference = 0
        for cap in captures:
            _check_id(cap.get("capture_id"), "capture_id")
            images = cap.get("images")
            if not isinstance(images, dict) or not images:
                raise ValueError(f"capture has no images: {cap.get('capture_id')!r}")
            for cam_id, rel in images.items():
                if not _CAMERA_ID_RE.match(cam_id):
                    raise ValueError(f"invalid camera_id in capture: {cam_id!r}")
                _check_relpath(rel)
            if "T_world_from_board" in cap:
                n_reference += 1
                t = cap["T_world_from_board"]
                _check_transform(t, "T_world_from_board")
        if n_reference != 1:
            raise ValueError(
                f"manifest must carry exactly one reference capture with "
                f"T_world_from_board, found {n_reference}"
            )
        backgrounds = d["backgrounds"]
        if not isinstance(backgrounds, dict) or not backgrounds:
            raise ValueError("manifest needs backgrounds for every camera")
        for cam_id, rel in backgrounds.items():
            if not _CAMERA_ID_RE.match(cam_id):
                raise ValueError(f"invalid camera_id in backgrounds: {cam_id!r}")
            _check_relpath(rel)
        cells = d["cells"]
        if not isinstance(cells, list):
            raise ValueError("invalid cells list")
        for cell in cells:
            _check_id(cell.get("cell_id"), "cell_id")
            if not isinstance(cell.get("t_offset_ns"), int) or cell["t_offset_ns"] < 0:
                raise ValueError(f"invalid t_offset_ns: {cell!r}")
            frames = cell.get("frames")
            if not isinstance(frames, dict) or not frames:
                raise ValueError(f"cell has no frames: {cell.get('cell_id')!r}")
            for cam_id, fr in frames.items():
                if not _CAMERA_ID_RE.match(cam_id):
                    raise ValueError(f"invalid camera_id in frames: {cam_id!r}")
                if not isinstance(fr.get("exposure_offset_ns"), int):
                    raise ValueError(f"invalid exposure_offset_ns: {cell!r}")
                _check_relpath(fr.get("path"))
        return cls(
            run_id=d["run_id"],
            seed=d["seed"],
            units=dict(d["units"]),
            nominal=dict(d["nominal"]),
            cameras=tuple(dict(c) for c in cameras),
            board=dict(d["board"]),
            calibration_captures=tuple(dict(c) for c in captures),
            backgrounds=dict(backgrounds),
            cells=tuple(dict(c) for c in cells),
            created_utc=d.get("created_utc"),
            generator=dict(d.get("generator", {})),
        )


def _check_transform(t: Any, what: str) -> None:
    if not isinstance(t, dict):
        raise ValueError(f"invalid {what}: {t!r}")
    R = t.get("R")
    tm = t.get("t_mm")
    if (
        not isinstance(R, list)
        or len(R) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in R)
    ):
        raise ValueError(f"invalid {what}.R: {R!r}")
    if not isinstance(tm, list) or len(tm) != 3:
        raise ValueError(f"invalid {what}.t_mm: {tm!r}")
    Rm = np.asarray(R, dtype=float)
    if abs(float(np.linalg.det(Rm)) - 1.0) > 1e-6:
        raise ValueError(f"invalid {what}: det(R) != +1")
    if float(np.linalg.norm(Rm.T @ Rm - np.eye(3))) > 1e-6:
        raise ValueError(f"invalid {what}: R not orthonormal")


@dataclass(frozen=True)
class PublicRun:
    """Truth-isolated reader for ``<run_dir>/public`` (data_layout.md §2)."""

    root: Path  # <run_dir>/public, resolved absolute
    manifest: RunManifest

    @classmethod
    def open(cls, public_dir: str | Path) -> "PublicRun":
        root = Path(public_dir).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"no manifest.json in {root}")
        manifest = RunManifest.from_dict(json.loads(manifest_path.read_text()))
        run = cls(root=root, manifest=manifest)
        # Every referenced file must exist inside public/.
        for cap in manifest.calibration_captures:
            for rel in cap["images"].values():
                run._require_file(rel)
        for rel in manifest.backgrounds.values():
            run._require_file(rel)
        for cell in manifest.cells:
            for fr in cell["frames"].values():
                run._require_file(fr["path"])
        return run

    def _require_file(self, rel_path: str) -> Path:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise ValueError(f"manifest references missing file: {rel_path!r}")
        return path

    def resolve(self, rel_path: str) -> Path:
        """Resolve a manifest-relative path inside ``public/``.

        Raises :class:`TruthAccessError` for absolute paths, ``..``,
        ``truth`` components and symlink escapes; ValueError otherwise.
        """
        rel = _check_relpath(rel_path)
        resolved = (self.root / rel).resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise TruthAccessError(f"path escapes public/: {rel_path!r}")
        return resolved

    def load_rgb(self, rel_path: str) -> np.ndarray:
        """Load a public PNG as ``(H, W, 3)`` uint8 RGB (conventions §2.4)."""
        path = self.resolve(rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"public file not found: {rel_path!r}")
        if _HAVE_CV2:
            img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"unreadable image: {rel_path!r}")
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        elif _HAVE_PIL:
            with Image.open(path) as pil:
                img = np.asarray(pil.convert("RGB"))
        else:  # pragma: no cover - PIL is a declared test dependency
            raise ImportError("need opencv-python or Pillow to load PNG images")
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError(f"bad image array for {rel_path!r}: {img.shape} {img.dtype}")
        return np.ascontiguousarray(img)

    @property
    def camera_ids(self) -> list[str]:
        return sorted(c["camera_id"] for c in self.manifest.cameras)

    @property
    def cell_ids(self) -> list[str]:
        return [c["cell_id"] for c in self.manifest.cells]
