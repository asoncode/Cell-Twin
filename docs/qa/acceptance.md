# QA acceptance mapping

How the QA suite covers the project release gates
(`docs/PROJECT_SPEC.md`) and the standing QA inbox asks. Every item names
the asserting test; nothing here is claimed without a gate.

## Release gates

1. **Reproducible demo.** QA does not own the demo, but pins its inputs:
   same-seed `public/` trees are byte-identical, truth geometry (rig,
   cells, masks) is identical, and single-cell pipeline records are
   identical across replays (`ReproducibilityTests`). Multi-cell stage
   timestamps are excluded by filed defect QA-001.
2. **Environment and seed recorded.** `meta` rows carry
   `schema_version`, `run_id`, `seed`, `config_json` and
   `effective_config_json` (`test_meta_records_provenance`); the QA
   environment matrix is in [README.md](README.md).
3. **Truth inaccessible by design.** Static AST scan forbids the `truth`
   path literal in all inference modules, excluding docstrings/comments
   (`test_no_truth_path_literal_in_inference_modules`, plus a detector
   self-test); the full pipeline with real reconstruction *and* real
   metrology produces identical persisted evidence with `truth/` removed
   or corrupted (`test_pipeline_identical_without_truth_real_vision`,
   `test_pipeline_identical_with_corrupted_truth_real_vision`, each
   guarded by call-through counters plus a measured-geometry check, so a
   revert to mocks fails); `vision/__init__.py` stays absent;
   first-party import layering is pinned
   (`test_inference_import_layering`). Generated IDs never encode defect
   kinds (`test_generated_ids_never_encode_truth`). The older mocked
   `test_pipeline_identical_without_truth` /
   `test_pipeline_identical_with_corrupted_truth` remain as harness-level
   determinism pins only, not release-gate evidence.
4. **ID/deadline safety and invalid observations.** Malformed, duplicate
   and unknown IDs are rejected before acquisition with no database
   created (`InvalidIdTests`); deadlines are inclusive with 1 ns edges
   both sides (`LateDecisionTests`); missing/corrupt/skewed observations
   hold with the contract codes (`DroppedFrameTests`, matrix runner).
5. **No false claims.** The matrix runner reports only observed outcomes;
   mocks are labeled (see failure_injection.md); `render_ms` is measured
   wall time, excluded from the determinism assertion and documented
   (QA-003); untested combinations are listed below, not implied.
6. **No automatic publication.** QA writes only `tests/`, `docs/qa/` and
   `scripts/qa/`, commits nothing, and leaves no artifacts in the repo
   (all runs use temporary directories).
7. **Python-first.** `test_inference_import_layering` forbids native-only
   dependencies in inference modules; the whole QA suite runs with no
   compiler and no OpenCV/SciPy.

## Inbox asks (architect → QA)

- Static `truth`-literal check: `StaticIsolationTests` (done).
- Dynamic remove-`truth/` identity test: `DynamicIsolationTests` (done,
  plus a corrupted-truth variant; both release-gate variants run the
  full real-vision pipeline with stage-exercised guards).
- Exactly-once action invariant: seeded controller fuzz plus mixed-run
  terminal-action audit (`ExactlyOnceTests`), and UI-visible history join
  (`test_ui_data_reads_qa_database`).

## Contract pins

- `PipelineConfig`/`ReconstructionConfig`/`MetrologyConfig` defaults equal
  the contract table, including 46/80 ± 0.15 mm criteria
  (`test_config_defaults_match_contracts`).
- Every persisted reason code in a mixed-fault run belongs to the §2
  vocabulary (`test_reason_code_vocabulary`).
- Every persisted result satisfies the v1 envelope shape: required keys,
  integer (non-bool) nanosecond fields, decision-gated reason codes, and
  strict `native_used` booleans — checked by hand everywhere and by
  `jsonschema` where installed (`ContractAcceptanceTests`).
- Per-cell stage timestamps are monotonic; persistence contains no NaN or
  Infinity tokens.

## Explicitly not covered by QA

- Real calibration estimation accuracy (owned by `test_calibration.py`).
- Real-vision measurement accuracy on rendered cells (owned by metrology
  and research tasks; QA uses analytic fixtures and labeled mocks).
- OPC UA live-server interop (adapter tested in-memory only).
- Load/soak behavior beyond the bounded-queue tests in
  `tests/test_pipeline.py`.
- Browser rendering of the dashboard (QA exercises `ui.data` against
  real QA databases; Streamlit AppTest coverage stays in `test_ui.py`).
