"""Strict startup configuration; distances in mm, durations in ns."""
from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from typing import Any

from celltwin.metrology import Criterion
from vision.reconstruction import ReconstructionConfig


@dataclass(frozen=True)
class PipelineConfig:
    inspection_budget_ns: int = 1_000_000_000
    sync_tolerance_ns: int = 1_000_000
    queue_maxsize: int = 8
    min_views: int = 3
    min_coverage: float = 0.8
    max_reprojection_rms_px: float = 1.0
    voxel_size_mm: float = 0.5
    use_native: bool = False
    estimator: str = 'v1'
    criteria: dict[str, Criterion] = field(default_factory=lambda: {
        'diameter_mm': Criterion(46., .15), 'height_mm': Criterion(80., .15)})
    _source_json: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ('inspection_budget_ns', 'sync_tolerance_ns', 'queue_maxsize', 'min_views'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('min_coverage', 'max_reprojection_rms_px', 'voxel_size_mm'):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not isfinite(value)
                    or value < 0 or (name != 'min_coverage' and value == 0)):
                raise ValueError(f'invalid {name}')
        if self.min_coverage > 1 or type(self.use_native) is not bool:
            raise ValueError('invalid coverage or native option')
        if self.estimator not in ('v1', 'v2'):
            raise ValueError("estimator must be 'v1' or 'v2'")
        if not isinstance(self.criteria, dict) or not self.criteria:
            raise ValueError('criteria required')
        for key, criterion in self.criteria.items():
            if (not isinstance(key, str) or not isinstance(criterion, Criterion)
                    or any(type(v) not in (float, int) or not isfinite(v)
                           for v in (criterion.nominal, criterion.tolerance))
                    or criterion.nominal < 0 or criterion.tolerance <= 0):
                raise ValueError('invalid criterion')
        self.reconstruction_config()

    def reconstruction_config(self) -> ReconstructionConfig:
        if self.estimator == 'v2':
            from vision.reconstruction_v2 import ReconstructionV2Config
            return ReconstructionV2Config(voxel_size_mm=self.voxel_size_mm,
                min_views=self.min_views, sync_tolerance_ns=self.sync_tolerance_ns)
        return ReconstructionConfig(voxel_size_mm=self.voxel_size_mm,
            min_views=self.min_views, sync_tolerance_ns=self.sync_tolerance_ns)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop('_source_json')
        return value

    @property
    def config_json(self) -> str:
        """Original supplied JSON object, or complete defaults for direct construction."""
        return self._source_json or json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> 'PipelineConfig':
        original = json.dumps(value, sort_keys=True, allow_nan=False)
        value = dict(value)
        if 'criteria' in value:
            value['criteria'] = {k: Criterion(**v) for k, v in value['criteria'].items()}
        config = cls(**value)
        object.__setattr__(config, '_source_json', original)
        return config
