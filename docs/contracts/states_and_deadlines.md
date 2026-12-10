# Result states, lifecycle and deadline semantics (v1.0)

## 1. Inspection decision

`Decision` is the existing enum in `celltwin/metrology.py`, and its values are fixed:

| Value | Meaning |
|---|---|
| `pass` | Every evaluated criterion's uncertainty interval lies inside tolerance, and all inputs were valid. |
| `fail` | At least one criterion's uncertainty interval lies entirely outside tolerance, and inputs were valid. |
| `inconclusive` | Anything else: an interval straddles a limit, input is invalid or missing, coverage is too low, or a value is non-finite or not computable. |

Decision rule for a measured quantity `x` with expanded uncertainty `U` (see §1.1) against a
nominal `n` with symmetric tolerance `tol`:
- `|x − n| + U <= tol` → this criterion conforms.
- `|x − n| − U > tol` → this criterion does not conform.
- Otherwise → this criterion is indeterminate.

The overall result is `fail` if any criterion does not conform, even when another criterion is
indeterminate. This matches the seed implementation, where a confirmed out-of-tolerance
quantity is a reject regardless of the others. The result is `pass` only if all criteria
conform and every validity check passed. Otherwise it is `inconclusive`. **Validity checks run
first**: if inputs are invalid the result is `inconclusive`, even if a criterion would fail.
The physical part might be bad, but invalid data cannot support a `fail` claim, and
`inconclusive` already produces `hold`, which is just as safe.

### 1.1 Uncertainty
`uncertainty_mm` is the **expanded uncertainty half-width with coverage factor k = 2**
(roughly a 95% interval under a Gaussian assumption). Metrology must document how it computes
this value. An uncertainty of `0` is legal but suspicious, and metrology should not produce it
from real estimators.

### 1.2 Coverage
`coverage` is in [0, 1]. It is the fraction of the cell's nominal lateral surface, divided into
`N_sectors` equal azimuth sectors (default 36), that has silhouette support from at least
**two** calibrated cameras. Metrology may refine this definition in `docs/metrology/` but must
keep the range and the meaning "higher means more observed". A result with
`coverage < min_coverage` (default `0.8`) is `inconclusive` (`LOW_COVERAGE`).

### 1.3 Default (illustrative) criteria
| Criterion | Nominal | Tolerance | Notes |
|---|---|---|---|
| `diameter_mm` | 46.0 | ±0.15 | Mean diameter from the fitted cross-sections |
| `height_mm` | 80.0 | ±0.15 | Bottom to top face along the fitted axis |
| `ovality_mm` | 0.0 | ≤ 0.15 (one-sided) | `max_diameter − min_diameter` over sections. Optional in the MVP. If it is configured but not computed, the result is `inconclusive`. |

These defaults are synthetic experiment settings and are **not validated requirements**.
Concavities such as dents are not observable by silhouettes. They are reported with
`observable: false` and never count as passing a dent criterion (see messages.md).

## 2. Reason codes

Every `inconclusive` result, and every rejected message, carries at least one reason code.
`pass` and `fail` may carry informational codes. Codes are uppercase strings. New codes are a
MINOR contract change.

| Code | Raised by | Meaning |
|---|---|---|
| `MISSING_VIEW` | pipeline / reconstruction | A required camera frame is absent, or fewer than `min_views` (default 3) are usable |
| `SYNC_VIOLATION` | pipeline | The frame set's exposure spread exceeds `sync_tolerance_ns` |
| `INVALID_IMAGE` | pipeline / reconstruction | Unreadable file, wrong shape or dtype, or wrong image size for the calibrated camera |
| `CALIBRATION_INVALID` | calibration / any consumer | Calibration failed, is missing for a camera, has an invalid rotation, or its reprojection RMS exceeds the limit |
| `SEGMENTATION_FAILED` | reconstruction | No usable silhouette (empty mask, touches the image border, multiple blobs) |
| `RECONSTRUCTION_FAILED` | reconstruction | The hull is empty, degenerate or outside the inspection volume |
| `FIT_FAILED` | metrology | The geometric fit did not converge or is degenerate |
| `LOW_COVERAGE` | metrology | `coverage < min_coverage` |
| `NON_FINITE` | metrology / decision | NaN or inf in any input or output value |
| `UNCERTAIN` | decision | An uncertainty interval straddles a tolerance limit |
| `NOT_OBSERVABLE` | metrology | A configured criterion cannot be measured with this method (for example, dent depth from silhouettes) |
| `SCHEMA_INVALID` | any | Unknown MAJOR schema version, a missing required field, or a wrong type |
| `QUEUE_OVERFLOW` | pipeline | The bounded queue was full when the trigger arrived |
| `DEADLINE_EXCEEDED` | controls | A result arrived after `deadline_ns`, or no result arrived |
| `DUPLICATE_ID` | controls / pipeline | A trigger or result reuses a pending or completed ID |
| `UNKNOWN_ID` / `ID_MISMATCH` | controls | A result references no pending trigger, or the wrong cell |
| `INTERNAL_ERROR` | pipeline | An unexpected exception in a stage. It is caught, logged and converted to inconclusive. |

## 3. Controller action

| Action | When |
|---|---|
| `continue` | Decision `pass` **and** `decided_ns <= deadline_ns`, and the result was accepted |
| `reject` | Decision `fail` **and** `decided_ns <= deadline_ns`, and the result was accepted |
| `hold` | Every other case: `inconclusive`, a late result, a missing result (expiry), or a queue overflow |

`hold` means the part is diverted to a manual-review lane. It is not passed. No code path
may map timeout, an error or an unknown state to `continue`.

## 4. Deadline semantics

- When the virtual photo-eye fires, controls assigns
  `deadline_ns = trigger_ns + inspection_budget_ns`. The default budget is `1_000_000_000` ns
  (1 s), an illustrative and configurable value. `deadline_ns` is **absolute** on the station
  monotonic clock.
- The pipeline must stamp `decided_ns` with the shared clock when it produces the decision.
  Controls compares against its own `now_ns` **at delivery**, and the result is on time iff
  `now_ns <= deadline_ns` (inclusive). The seed `Controller` already applies "late iff
  `now > deadline`".
- Controls checks deadlines with `expire(now_ns)`. Every pending trigger with
  `now_ns > deadline_ns` completes as `hold` / `DEADLINE_EXCEEDED`. The pipeline calls
  `expire` on every loop iteration and at shutdown. At shutdown, every still-pending trigger
  also completes as `hold` / `DEADLINE_EXCEEDED`, so no cell is left without an action.
- A result arriving after its cell expired is rejected with `UNKNOWN_ID` (already completed).
  It is still persisted as a late result for traceability, but it never changes the action.
- The pipeline should stop work on a cell whose deadline has already passed (cooperative
  cancellation between stages). It must still record the stages it completed.
- Each cell gets **exactly one** terminal action. That is the safety invariant tested by
  controls and QA.

## 5. Cell lifecycle

```
            trigger accepted
 (none) ──────────────────────▶ TRIGGERED ──frames complete──▶ ACQUIRED ──▶ RECONSTRUCTED ──▶ MEASURED ──▶ DECIDED
                                   │                              │               │                │            │
                                   │  queue full / invalid input / stage error / deadline passed   │            │
                                   ▼──────────────────────────────▼───────────────▼────────────────▼            ▼
                                                    ACTIONED(hold | continue | reject)   ◀── controller ────────┘
```

- `ACTIONED` is the only terminal state. Persist each transition as a row in
  `state_transitions` (see data_layout.md) with `from_state`, `to_state`, `at_ns`,
  `reason_codes`.
- Transitions are monotonic. A cell never goes back to an earlier state.
- A failure at any stage skips directly to `DECIDED(inconclusive)` and then to
  `ACTIONED(hold)`, unless the deadline has already expired, in which case it goes straight to
  `ACTIONED(hold)`.
