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


@dataclass(frozen=True)
class Criterion:
    """Nominal value (mm) and symmetric tolerance (mm) for one quantity.

    Ovality uses nominal 0.0: fitted values are non-negative by construction,
    so the standard two-sided rule implements the one-sided check without a
    special case.
    """
    nominal: float
    tolerance: float


# Illustrative synthetic defaults (mm), not validated requirements. Treat as
# read-only; callers that add criteria pass their own dict.
DEFAULT_CRITERIA: dict = {
    'diameter_mm': Criterion(46.0, 0.15),
    'height_mm': Criterion(80.0, 0.15),
}
OVALITY_CRITERION: dict = {
    'ovality_mm': Criterion(0.0, 0.15),
}
# v2 local-defect criterion (mm), same illustrative tolerance. The bulge
# feature reads the debiased max outward wall deviation (nominal 0.0);
# dev separation is null <= 0.05 vs defect >= 0.24 (STUDY2.md).
BULGE_CRITERION: dict = {
    'bulge_max_mm': Criterion(0.0, 0.15),
}

_QUANTITIES = ('diameter_mm', 'height_mm', 'ovality_mm')


def _criterion_pair(criterion):
    nominal = getattr(criterion, 'nominal', None)
    tolerance = getattr(criterion, 'tolerance', None)
    if (isinstance(nominal, bool) or isinstance(tolerance, bool)
            or not isinstance(nominal, (int, float)) or not isinstance(tolerance, (int, float))):
        return None
    return (nominal, tolerance)


def _feature_field(feature, key):
    if isinstance(feature, dict):
        return feature.get(key)
    return getattr(feature, key, None)


def _dedup(codes):
    return list(dict.fromkeys(codes))


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def inspect_detailed(measurement, criteria=None, min_coverage=0.8):
    """Uncertainty-aware pass/fail/inconclusive decision with reason codes.

    measurement is a MeasurementResult (or the seed Measurement): quantities in
    mm, uncertainties as k=2 half-widths in mm, coverage in [0, 1]. criteria
    maps quantity or feature names to Criterion; None selects DEFAULT_CRITERIA.
    Returns (Decision, reason_codes); inconclusive always carries a code.

    Validity checks run first: invalid input gives inconclusive even when a
    criterion would fail. Otherwise fail wins over straddling criteria, and a
    configured but unobservable quantity or feature can never pass.
    """
    if criteria is None:
        criteria = DEFAULT_CRITERIA
    if (measurement is None or not isinstance(criteria, dict) or not criteria
            or any(not isinstance(k, str) for k in criteria)):
        return (Decision.INCONCLUSIVE, ['SCHEMA_INVALID'])
    if not _is_number(min_coverage) or not isfinite(min_coverage) or not 0 <= min_coverage <= 1:
        return (Decision.INCONCLUSIVE, ['SCHEMA_INVALID'])
    status = getattr(measurement, 'status', None)
    if status == 'failed':
        codes = [c for c in (getattr(measurement, 'reason_codes', None) or [])
                 if isinstance(c, str)]
        return (Decision.INCONCLUSIVE, _dedup(codes) or ['SCHEMA_INVALID'])
    if status not in (None, 'ok'):
        return (Decision.INCONCLUSIVE, ['SCHEMA_INVALID'])
    validity = []

    def flag(code):
        if code not in validity:
            validity.append(code)

    coverage = getattr(measurement, 'coverage', 'MISSING')
    if coverage == 'MISSING' or (coverage is not None and not _is_number(coverage)):
        flag('SCHEMA_INVALID')
    elif coverage is None or not isfinite(coverage):
        flag('NON_FINITE')
    elif not 0 <= coverage <= 1:
        flag('SCHEMA_INVALID')
    elif coverage < min_coverage:
        flag('LOW_COVERAGE')
    per_quantity = getattr(measurement, 'per_quantity_uncertainty_mm', None)
    if per_quantity is not None and not isinstance(per_quantity, dict):
        flag('SCHEMA_INVALID')
        per_quantity = None
    if per_quantity is not None:
        for key, value in per_quantity.items():
            if value is None:
                continue
            if not _is_number(value):
                flag('SCHEMA_INVALID')
            elif not isfinite(value):
                flag('NON_FINITE')
            elif value < 0:
                flag('SCHEMA_INVALID')
    scalar = getattr(measurement, 'uncertainty_mm', 'MISSING')
    if scalar != 'MISSING':
        if scalar is None or not _is_number(scalar):
            flag('SCHEMA_INVALID')
        elif not isfinite(scalar):
            flag('NON_FINITE')
        elif scalar < 0:
            flag('SCHEMA_INVALID')
    if not validity and per_quantity and scalar != 'MISSING' and _is_number(scalar):
        present = [v for v in per_quantity.values() if v is not None]
        if present and scalar != max(present):
            flag('SCHEMA_INVALID')
    features = getattr(measurement, 'features', None)
    if features is None:
        features = []
    if not isinstance(features, list):
        flag('SCHEMA_INVALID')
        features = []
    evaluations = []
    for name, criterion in criteria.items():
        pair = _criterion_pair(criterion)
        if pair is None:
            flag('SCHEMA_INVALID')
            continue
        nominal, tolerance = pair
        if not isfinite(nominal) or not isfinite(tolerance):
            flag('NON_FINITE')
            continue
        if tolerance <= 0:
            flag('SCHEMA_INVALID')
            continue
        if name in _QUANTITIES:
            value = getattr(measurement, name, 'MISSING')
            if value == 'MISSING' or value is None:
                # Configured but not computed: never passes, never masks a fail.
                evaluations.append((False, True, 'NOT_OBSERVABLE'))
                continue
            if not _is_number(value):
                flag('SCHEMA_INVALID')
                continue
            if not isfinite(value):
                flag('NON_FINITE')
                continue
            if value < 0 or (value == 0 and name != 'ovality_mm'):
                flag('SCHEMA_INVALID')
                continue
            if per_quantity is not None:
                if name not in per_quantity:
                    flag('SCHEMA_INVALID')
                    continue
                width = per_quantity[name]
            else:
                width = scalar
            if width == 'MISSING' or width is None or not _is_number(width):
                flag('SCHEMA_INVALID')
                continue
            if not isfinite(width) or width < 0:
                flag('NON_FINITE' if not isfinite(width) else 'SCHEMA_INVALID')
                continue
        else:
            feature = next((f for f in features if _feature_field(f, 'name') == name), None)
            if feature is None:
                flag('SCHEMA_INVALID')
                continue
            if _feature_field(feature, 'observable') is not True:
                evaluations.append((False, True, 'NOT_OBSERVABLE'))
                continue
            value = _feature_field(feature, 'value')
            width = _feature_field(feature, 'uncertainty_mm')
            if value is None:
                evaluations.append((False, True, 'NOT_OBSERVABLE'))
                continue
            if not _is_number(value) or width == 'MISSING' or not _is_number(width):
                flag('SCHEMA_INVALID')
                continue
            if not isfinite(value) or not isfinite(width):
                flag('NON_FINITE')
                continue
            if width < 0:
                flag('SCHEMA_INVALID')
                continue
        deviation = abs(value - nominal)
        if deviation + width <= tolerance:
            evaluations.append((False, False, None))
        elif deviation - width > tolerance:
            evaluations.append((True, False, None))
        else:
            evaluations.append((False, True, 'UNCERTAIN'))
    if validity:
        return (Decision.INCONCLUSIVE, validity)
    if any(failed for failed, _, _ in evaluations):
        return (Decision.FAIL, _dedup(code for _, waiting, code in evaluations if waiting))
    if any(waiting for _, waiting, _ in evaluations):
        return (Decision.INCONCLUSIVE,
                _dedup(code for _, waiting, code in evaluations if waiting))
    return (Decision.PASS, [])
