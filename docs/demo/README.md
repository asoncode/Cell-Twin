# CellTwin demo guide (simulation only)

One command reproduces the small end-to-end inspection demo on a CPU-only
machine. No cameras, PLCs, GPUs, Blender, or C++ compiler are required.
All dimensions are millimeters; all station timestamps are integer nanoseconds.

## 1. Prerequisites

- Python 3.10+ (3.11+ recommended) with the packages in
  [`requirements.txt`](../../requirements.txt). NumPy, SciPy, OpenCV-Python,
  and Pillow are required: scene generation writes PNGs via Pillow, and
  calibration estimation plus image loading need OpenCV (the headless
  wheel is sufficient).

```sh
pip install -r requirements.txt
```

Check your interpreter before running:

```sh
python scripts/demo/run_demo.py --check-only
```

This prints versions and exits 0 only when the demo can run. It needs no
network access beyond the install step above.

## 2. The demo

```sh
python scripts/demo/run_demo.py --data-root artifacts/runs/release-demo
```

What it does:

1. Generates a deterministic seed-7 analytic scene (nominal, bulged, dented
   cells, four 320x240 cameras, checkerboard captures) under the data root.
2. Estimates calibration from the public checkerboard RGB only.
3. Replays the three cells through the Python inspection pipeline with the
   documented demo settings (`docs/platform/demo.json`: 10 s inspection
   budget, 1 mm voxels).
4. Prints a per-cell summary read from SQLite through the read-only API.

Expected honest outcome (verified on Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1,
OpenCV 5.1.0, macOS arm64):

| Trigger | Cell kind | Decision | Reasons | Note |
|---|---|---|---|---|
| trg-000001 | nominal | inconclusive | UNCERTAIN | measured, wide uncertainty |
| trg-000002 | bulge | inconclusive | SEGMENTATION_FAILED | no measurement |
| trg-000003 | dent | inconclusive | UNCERTAIN | measured; dent itself unobservable |

All three cells are held. Holds are expected safe outputs, never passes.
Silhouettes cannot measure hidden dents, and the demo asserts no physical
accuracy or manufacturer tolerance. Rendering and calibration finish before
the inspection clock starts, so per-cell timings exclude them.

Use a fresh `--data-root` for every invocation; the script refuses to reuse
an existing directory, and the pipeline refuses to overwrite databases.

The equivalent direct commands (what the script wraps) are documented in
[docs/platform/README.md](../platform/README.md).

## 3. Operator dashboard (optional)

The dashboard needs Streamlit and Plotly in addition to the demo stack
(both are in [`requirements.txt`](../../requirements.txt)):

```sh
python scripts/demo/run_demo.py --data-root artifacts/runs/ui-demo
streamlit run ui/app.py
```

Open the printed local URL in a browser. The sidebar defaults to
`artifacts/runs/platform-demo`; point it at your run directory holding
`results/celltwin.sqlite`, then press **Refresh**. The app is read-only over
real pipeline data. Full guide: [docs/ui/README.md](../ui/README.md).

## 4. Benchmarks and the optional native leaf (optional)

```sh
python -m benchmarks.pipeline --repeats 5 --out /tmp/baseline.json
```

This reruns the measured latency/throughput workload (five replays of the
demo scene) and writes a raw JSON log. Measured reference results are in
[docs/benchmarks/README.md](../benchmarks/README.md). Do not overwrite the
checked-in logs; write yours to a temporary path and compare.

The optional C++ carving leaf is a standalone benchmark, never a runtime
dependency. The core pipeline stays Python/NumPy with `native_used=false`
even when the extension is built:

```sh
python native/build.py                                   # needs a C++ compiler
PYTHONPATH=native/build python -m benchmarks.leaf --out /tmp/leaf.json
```

Without a compiler, run the same commands minus the build: native tests skip
cleanly and the leaf benchmark reports the Python reference with explicit
null native measurements. Details: [native/README.md](../../native/README.md).

## 5. Synthetic evaluation study (optional)

```sh
python -m benchmarks.experiments.study --out /tmp/results.json
python -m unittest benchmarks.experiments.test_study -v
```

This reruns the 84-attempt synthetic geometry study (all inconclusive by
design of the conservative policy; reference diameter/height MAE 0.158/2.060
mm conditional on successful segmentation). It is a software
consistency check in a simplified analytic domain, not a real-world accuracy
estimate. Full discussion: [docs/research/README.md](../research/README.md).

## 6. Tests

```sh
python -m unittest discover -s tests
python -m unittest benchmarks.experiments.test_study -v   # separate gate
```

The experiment tests live outside `tests/` by design, so the second command
is a required separate gate. The demo wrapper has its own small gate test:

```sh
python scripts/demo/test_demo_gate.py -v   # 3 tests: Pillow required, missing-Pillow fails
```

On a full-stack interpreter (`pip install -r requirements.txt`) the public
suite runs 371 tests with 367 passed and 4 skipped (3 need the unbuilt
optional native extension, 1 needs OpenCV absent), 0 failures. The
experiment gate reports 5/5 (4 passed plus 1 explicit skip without
OpenCV) and the demo gate 3/3. Skips are explicit
missing-dependency markers, never silent passes; without Plotly, the 16
plotly-gated UI checks skip instead of erroring. Interpreters without
SciPy cannot run the pipeline-dependent suites (SciPy is required, not
optional). Earlier split-interpreter runs are logged in
[evidence](../release/EVIDENCE.md).

## 7. What is not demonstrated

- No real images, sensors, lenses, motion, or physical metrology.
- No Blender rendering (installed Blender proceeds down an unvalidated path;
  see [docs/simulation/blender.md](../simulation/blender.md)).
- No real-time guarantees: cancellation is cooperative and the runtime is a
  virtual replay harness.
- No pass/fail separation: every demo and study decision observed so far is
  inconclusive under the conservative policy.
