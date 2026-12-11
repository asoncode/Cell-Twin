# Public release checklist

> Historical checklist from the v1.0 release (before the website and the protocol 2.0
> study). Since then the website vendors Three.js and two fonts, and the v2 estimators
> separate pass from fail; see the [README](../../README.md) and [LICENSES.md](LICENSES.md)
> for the current state.

Status at release-task time. The owner must confirm the owner-only items;
nothing here publishes, pushes, or deploys anything automatically.

## Verified by the release task

- [x] One-command demo reproduces: `python scripts/demo/run_demo.py
      --data-root artifacts/runs/<fresh>` (worker-executed exit 0: 3
      inspected, 3 held, UNCERTAIN / SEGMENTATION_FAILED / UNCERTAIN;
      full output in [EVIDENCE.md](EVIDENCE.md)).
- [x] `run_demo.py --check-only` reports the environment honestly on both an
      interpreter with the vision stack (exit 0) and one without (exit 2).
- [x] Dependency-gate defect repaired: Pillow is now required by the gate
      (generation writes PNGs via Pillow), with a missing-Pillow regression
      test (`scripts/demo/test_demo_gate.py`, 3/3 on both interpreters) and
      docs (`README.md`, `docs/demo/README.md`, `LICENSES.md`) aligned.
- [x] Demo artifacts cleaned after verification; `artifacts/` untracked.
- [x] Test counts corrected per interpreter (no overstated passes; skip
      reasons itemized in [EVIDENCE.md](EVIDENCE.md)).
- [x] Secrets review: case-insensitive scan for password/secret/api-key/token
      hits only benign matches (truth-isolation test fixtures, orchestrator
      credential filtering, placeholder-template code). No credentials,
      tokens, or private paths are tracked. `.celltwin/` local state is
      untracked and must stay private.
- [x] Binary-asset review: zero tracked files with binary extensions; no
      datasets, images, fonts, weights, or compiled objects.
- [x] License inventory written: [LICENSES.md](LICENSES.md). No copyleft
      runtime dependency; no vendored third-party code.
- [x] No-affiliation statement written: [ATTRIBUTION.md](ATTRIBUTION.md).
- [x] Architecture and demo docs written: `docs/demo/README.md`,
      `docs/demo/ARCHITECTURE.md`. Known limitations stated in each.
- [x] No test weakened; no source file outside the release paths modified.
- [x] No publish, push, deploy, or external change performed.

## Owner-only before public publication

- [ ] Choose and add a repository `LICENSE` file (see LICENSES.md).
- [ ] Owner review of the release branch (project-spec gate 6).
- [ ] Decide whether `.celltwin/` harness logs stay out of the public mirror
      (recommended: keep private; they may contain model output).
- [ ] Run `git push` / publication manually; the harness never does this.

## Known limitations carried into the release

- Blender rendering path unvalidated; analytic renderer is the validated path.
- UI needs Streamlit/Plotly; full-suite skips are explicit when absent.
- All observed decisions are inconclusive under the conservative policy; no
  pass/fail separation demonstrated.
- Benchmarks are single-host simulation measurements, not ratings.
- `docs/research/results.json` environment omits SciPy/Pillow versions
  (noted as future work; README-cited values match the installed packages).
