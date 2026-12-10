# Simulation-only performance harness

Run from the repository root using Python with NumPy and OpenCV:

```sh
python -m benchmarks.pipeline --repeats 5 --out docs/benchmarks/baseline.json
```

This runs generation and calibration once, an additional synchronous vision profile, then
five unprofiled real `InspectionPipeline` replays. Each replay gets a fresh
controller and SQLite store. Temporary images, truth and databases are deleted.
Inference receives only `PublicRun`, never generation truth. Setup/runtime failures abort the command; per-cell failures and inconclusive
decisions remain visible in the raw report.

The default seed is 7, four cameras at 320×240, three cells (nominal, bulge, dent),
1 mm voxels and a 10 second inspection budget. This is the platform demo workload,
not the default 0.5 mm reconstruction workload or a production-resolution test.
Configuration, interpreter/library versions, hardware, thread environment, raw
samples and synchronous vision cProfile totals are included in the JSON.
Profiled vision calls are excluded from the reported distributions.

Stage p50/p95/p99 use NumPy's linear empirical percentiles, in milliseconds.
The small sample count cannot establish tail guarantees. Acquisition is scheduled
trigger to acquired; reconstruction includes queue wait and state-transition
persistence; measurement includes reconstruction persistence; decision includes
measurement conversion and transition persistence; action includes controller
handling but excludes final SQLite/event writes. Trigger-to-action includes these
stages; replay wall throughput includes final persistence, scheduling waits and
thread startup/shutdown. Throughput counts terminal records, including failed
reconstructions, and is not the rate of successful geometry measurements.
Missing timestamps are counted explicitly, never replaced with zero.

Rendering function cumulative times come from a separate generation cProfile;
generation wall time also includes board/background generation, PNG/JSON I/O and
profiling overhead. Calibration wall time is separate from inspection. Neither
rendering nor calibration is included in replay throughput. Peak RSS is the
process lifetime high-water mark (bytes), including generation, calibration and
profiling; it is not an isolated inspection allocation measurement. GPU memory,
power, isolated per-stage RSS and physical equipment are not measured.

The report key `worker_profile` contains synchronous reconstruction/metrology
calls on actual replay frames, outside worker threads. This keeps scheduler waits
out of CPU attribution; these extra calls are excluded from the replay samples.
Rendering also has raw per-call nanosecond samples and empirical distributions,
measured while generation is profiled. Calibration has one wall sample only;
calibration tail distributions are not measured. CPU model and physical RAM may
be null when the host does not expose the macOS sysctl metadata used here.

For the optional leaf experiment, see [native instructions](../native/README.md).
`benchmarks.leaf` generates one nominal seed-7 public observation set, estimates
calibration and segments RGB, then compares the full 576,000-voxel public search
grid at 1 mm in four views. It requires zero estimated distortion. Preparation
and rendering are excluded from leaf timing. Each path gets an untimed warm-up;
30 timed calls alternate Python/native order and assert bit-exact output after
every call. Native unavailability is reported explicitly with null quantiles.
Its RSS includes preparation and both paths; separate native/Python peak memory
is not measured. See [measured results](../docs/benchmarks/README.md).
