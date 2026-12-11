# QA: adversarial reliability and contract acceptance

QA owns no product code. It injects reproducible failures, asserts the
pipeline degrades to safe holds (never silent passes), pins integration
contracts, and files unresolved implementation defects explicitly instead
of relaxing checks. Simulation only; no physical validation is claimed.

## What QA covers

| Area | Gate | Notes |
|---|---|---|
| Dropped frames | `tests/test_qa.py::DroppedFrameTests` | min-views boundary, missing flags, cross-cell isolation |
| Calibration drift | `...::CalibrationDriftTests` | rigid hull shift, safe failure, RMS boundaries |
| Invalid IDs | `...::InvalidIdTests` | malformed/duplicate/unknown IDs, case rules |
| Ambiguous geometry | `...::AmbiguousGeometryTests` | tolerance boundaries, coverage, unobservable features, NaN |
| Late decisions | `...::LateDecisionTests` | ±1 ns deadline edges, expiry traceability, shutdown |
| Reproducibility | `...::ReproducibilityTests` | byte determinism, stable decisions, provenance |
| Exactly-once | `...::ExactlyOnceTests` | seeded controller fuzz, mixed-run terminal actions |
| Acceptance | `...::ContractAcceptanceTests` | envelope schema, timing order, vocabulary, UI reads |
| Truth isolation | `...::StaticIsolationTests`, `...::DynamicIsolationTests` | static literal scan, full-real-vision run-without-truth identity |

Details: [failure_injection.md](failure_injection.md),
[acceptance.md](acceptance.md), [defects.md](defects.md).

## How to run

```sh
# QA suite only (fast, no OpenCV/SciPy needed)
python -m unittest tests.test_qa -v

# Human-readable scenario matrix (temporary dirs only, exits 1 on mismatch)
python scripts/qa/run_matrix.py [--seed 7]

# Full repository gate (QA must not break or weaken existing tests)
python -m unittest discover -s tests
```

All QA tests pass on both validated interpreters: the default Python 3.14
(without OpenCV/SciPy) and a full vision-stack interpreter (with
OpenCV 5.1/SciPy; see `requirements.txt`). The one jsonschema assertion
skips cleanly where the library is absent; a hand-rolled structural check
runs everywhere.

## Rules for QA changes

- Gating tests are deterministic. Anything scheduling-dependent (see
  QA-001) is a filed defect with a repro script, never a gate.
- Mocks are labeled and minimal: mocked stages bypass observation checks,
  so sync/shape tests use the real `reconstruct` (see failure_injection.md).
- Never weaken an existing test to make QA pass. If QA disagrees with
  implementation behavior, file a defect in [defects.md](defects.md).
- QA tooling under `scripts/qa/` and `tests/test_qa.py` may name `truth/`
  to prove the inference path ignores it. The static gate forbids that
  literal only in inference modules (`vision/`, `celltwin/pipeline/`,
  `celltwin/metrology.py`, `celltwin/controls.py`, plus `controls/`).
