# Measured simulation benchmark

These are local CPU measurements, not physical validation, real-time guarantees,
or manufacturer tolerances. Reproduce with the commands in
[the harness guide](../../benchmarks/README.md) and
[the native guide](../../native/README.md). The checked-in JSON files are measured
logs with raw timings and full effective pipeline configuration.

## Environment and workload

Execution used a full-stack interpreter (`pip install -r requirements.txt`): Python 3.14.4, NumPy 2.5.5,
SciPy 1.18.1, OpenCV 5.1.0, SQLite 3.50.4, macOS 15.3.1 arm64, 10 logical CPUs,
and 10 OpenCV threads. No thread environment limits were set. The sandbox did
not expose CPU brand or installed RAM through sysctl; those fields are null.
The recorded Git revision identifies the baseline checkout; the harness and
optional leaf are the accompanying uncommitted task changes.

Seed 7 generates four 320×240 RGB cameras, nominal/bulge/dent cells, no truth
masks, 2-second cell spacing, 1 mm world-frame voxels over
X/Y = [-40,40) mm, Z = [0,90) mm, and a 10-second budget. No Blender or physical
hardware was used. All inference consumes public RGB and estimated calibration.

## Actual pipeline

[baseline.json](baseline.json) records five independent replay runs, 15 terminal
records. All decisions are inconclusive: 10 UNCERTAIN measurements and five
SEGMENTATION_FAILED reconstructions. Failed stages have missing timestamps,
not zero latency. There are 10 measurement/decision samples and 15 samples for
the other stages. The profiler runs separately on synchronous vision calls;
its overhead is excluded from the following replay distributions.

| Stage | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| Acquisition | 8.227 | 11.838 | 11.847 |
| Reconstruction (includes queue/transition overhead) | 189.238 | 219.303 | 225.999 |
| Measurement (includes reconstruction persistence) | 35.487 | 40.678 | 40.943 |
| Decision | 0.119 | 0.140 | 0.142 |
| Controller action | 0.028 | 0.076 | 0.090 |
| Trigger to action | 229.985 | 262.300 | 269.629 |

Wall throughput is **0.704 terminal cells/s**, including schedule waits, I/O and
thread lifecycle. This is the scheduled three-cell replay rate, not saturation
throughput or a successful-measurement rate. Process lifetime peak RSS is
**203,390,976 bytes**, including generation, calibration and profiling.

Rendering is measured separately under generation profiling:

| Render function | Calls | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| Cell RGB view | 12 | 17.881 | 21.731 | 21.902 |
| Board RGB view | 24 | 8.225 | 8.448 | 8.511 |
| Background RGB view | 4 | 6.161 | 6.234 | 6.244 |

Total generation including I/O/profiling took 479.266 ms; observation-based
calibration took 285.225 ms (one sample; no calibration tail estimate).
Neither is included in replay latency/throughput.

The separate vision profile measured 0.511 s cumulative reconstruction across
three cells, including 0.301 s segmentation (nine calls) and 0.182 s voxel
projection/mask testing (72 chunk/view calls). Measurement took 0.074 s across
two reconstructable cells. Cumulative times are nested and must not be summed.
Segmentation is the largest profiled CPU cost; an OpenCV/SciPy connected-components
experiment remains a possible follow-up, with current failure semantics preserved.
No such change was made in this task.

## Optional leaf comparison

[leaf.json](leaf.json) compares one stateless pinhole carving primitive on the
full 576,000-point grid and four observation-derived silhouettes, yielding
154,284 occupied points. This uses an estimated zero-distortion calibration;
it does not use truth geometry. Each path warms up once, then 30 timed calls
alternate order, with exact boolean parity checked after every call.

| Path | p50 ms | p95 ms | p99 ms | Points/s |
|---|---:|---:|---:|---:|
| NumPy reference | 115.461 | 118.126 | 119.010 | 4,979,221 |
| Optional C++ | 3.594 | 3.649 | 3.766 | 160,609,906 |

Build succeeded using Apple Clang 17.0.0 with `-O3 -ffp-contract=off
-fno-fast-math`; exact command/compiler metadata is in the log. Combined process
peak RSS was 238,419,968 bytes. Separate per-path memory was not measured.
The leaf short-circuits rejected points, while the reference performs all-view
vectorized operations. Its workload omits the core's distortion computation and
uses a full grid rather than runtime chunk sizes. These numbers establish only
this standalone comparison, not an end-to-end pipeline improvement. The core
remains Python/NumPy and compiler-free, with `native_used=false`.

## Verification and limitations

Executed:

```sh
python -m unittest discover -s tests -p test_native.py -v
python native/build.py
PYTHONPATH=native/build python -m unittest discover -s tests -p test_native.py -v
python -m unittest discover -s tests -p test_pipeline.py -v
python -m unittest discover -s tests -v
```

Reference/default: 8 tests, five passed and three native tests skipped.
Built extension: all 8 tests passed. Pipeline: all 15 tests passed.
Full discovery: 397 tests attempted, one import error (`test_ui` requires absent
Plotly), six skipped. The full gate therefore did **not** pass. No tests were
weakened and no package installation or network access was needed.

The two benchmark commands also completed successfully. GPU memory, power,
production-resolution performance, 0.5 mm voxel performance, saturation load,
long-duration jitter, Windows builds, physical accuracy, isolated stage memory,
and calibration distributions remain unmeasured. Fifteen replay observations
are insufficient for reliable rare-tail claims; p95/p99 are empirical quantiles
of this small workload. Rendering measurements include profiler overhead.
