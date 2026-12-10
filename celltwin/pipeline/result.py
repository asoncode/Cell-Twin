"""Versioned inspection envelope; JSON carries mm values and absolute ns times."""
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class InspectionResult:
    run_id: str
    result_id: str
    trigger_id: str
    cell_id: str
    decision: str
    reason_codes: list[str]
    criteria: dict[str, Any]
    min_coverage: float
    measurement: dict[str, Any] | None
    inputs: dict[str, Any]
    timing_ns: dict[str, int | None]
    deadline_ns: int
    software: dict[str, Any]
    schema_version: str = '1.0'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> 'InspectionResult':
        return cls(**value)
