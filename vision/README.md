# vision

Observation-only vision code: it reads public RGB frames and estimated
calibration, never simulator truth.

| Module | Content |
|---|---|
| `calibration/` | OpenCV checkerboard calibration (v1) |
| `reconstruction/` | silhouette segmentation and visual-hull carving (v1) |
| `metrology/` | cylinder fit, k=2 uncertainty, coverage (v1) |
| `*_v2.py` | protocol 2.0 estimators (additive; v1 kept as the frozen baseline) |
| `runtime/` | re-exports the pipeline entry points from `celltwin.pipeline` |
