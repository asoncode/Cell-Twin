"""Illustrative decision policy; not a validated production specification."""
from dataclasses import dataclass
from math import isfinite
from enum import Enum

class Decision(str, Enum):
    PASS = 'pass'
    FAIL = 'fail'
    INCONCLUSIVE = 'inconclusive'

@dataclass(frozen=True)
class Measurement:
    diameter_mm: float
    height_mm: float
    uncertainty_mm: float
    coverage: float = 1.0

def inspect(m: Measurement, diameter=46., height=80., tolerance=.15, min_coverage=.8):
    """Conservative uncertainty interval policy, with no automatic pass on ambiguity."""
    if not all(isfinite(x) for x in (m.diameter_mm,m.height_mm,m.uncertainty_mm,m.coverage,diameter,height,tolerance,min_coverage)):
        return Decision.INCONCLUSIVE
    if (m.uncertainty_mm < 0 or tolerance <= 0 or not 0 <= min_coverage <= 1 or
        not min_coverage <= m.coverage <= 1 or min(m.diameter_mm,m.height_mm,diameter,height) <= 0):
        return Decision.INCONCLUSIVE
    errors = [abs(m.diameter_mm-diameter),abs(m.height_mm-height)]
    if any(e-m.uncertainty_mm > tolerance for e in errors):
        return Decision.FAIL
    if all(e+m.uncertainty_mm <= tolerance for e in errors):
        return Decision.PASS
    return Decision.INCONCLUSIVE
