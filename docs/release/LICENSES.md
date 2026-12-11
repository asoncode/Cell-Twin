# Dependency and asset license inventory

Reviewed at release time from installed package metadata (`importlib.metadata`)
and the tracked file list. Third-party code and fonts vendored for the website
carry their license texts next to them (see "Vendored website assets").

## Runtime and test dependencies

| Package | Role | Version observed | License (from package metadata) |
|---|---|---|---|
| Python | interpreter | 3.14.4 | PSF license |
| NumPy | geometry, vision math | 2.5.5 / 2.4.4 | BSD-3-Clause family (see metadata expression) |
| SciPy | fitting, optimization | 1.18.1 | BSD-3-Clause (bundles OpenBLAS/LAPACK BSD terms and a GCC runtime exception; see SciPy metadata) |
| opencv-python-headless | calibration, image I/O | 5.1.0 | Apache 2.0 |
| Pillow | PNG read/write (required: demo scene generation) | 13.0.0 / 12.2.0 | MIT-CMU (HPND-style) |
| Streamlit | operator UI only | 1.68.0 / 1.57.0 | Apache-2.0 |
| Plotly | UI figures only | 7.2.0 / 6.7.0 | MIT |

All of the above are permissive licenses compatible with a portfolio release.
No copyleft (GPL/AGPL) dependency is required to run the demo, tests,
benchmarks, study, or UI.

## Optional tools (not required, not vendored)

| Tool | Role | License note |
|---|---|---|
| Blender | Optional alternate renderer | GPL-licensed application used headless, if installed. Rendering with Blender does not make this repository's code GPL; images it produces are the user's own output. This path is unvalidated (see `docs/simulation/blender.md`). |
| C++ compiler (e.g. Apple Clang, GCC) | Optional native-leaf experiment only | Toolchain license applies to the toolchain, not to this repository. The leaf is ~150 lines of original code with no third-party native dependency (no pybind11, no vendored headers). |

## Vendored website assets

| Asset | Path | License | License text |
|---|---|---|---|
| Three.js r160 (minified ES module) | `web/static/vendor/`, copied to `docs/assets/vendor/` | MIT, Copyright 2010-2023 three.js authors | `LICENSE-three.txt` in the same folder |
| Figtree (variable, latin subset) | `web/static/fonts/figtree.woff2` | SIL OFL 1.1, Copyright 2022 The Figtree Project Authors | `OFL.txt` in the same folder |
| DM Mono 400/500 (latin subset) | `web/static/fonts/dmmono-*.woff2` | SIL OFL 1.1, Copyright 2020 The DM Mono Project Authors | `OFL.txt` in the same folder |

## Assets

- Images and data tracked for the website are CellTwin's own output:
  `docs/data/` holds PNG frames, masks, point previews and JSON records
  exported by `web/export_static.py` from three recorded simulation runs
  (public/derived/results only, never `truth/`), and `docs/images/` holds
  screenshots of the website. No third-party images, datasets, point clouds,
  or compiled objects are tracked; `artifacts/` stays untracked.
- All other images are generated at runtime by the analytic renderer from
  seeded parameters.
- Checkerboard targets are generated procedurally; no third-party target
  artwork is included.
- No model weights or pretrained artifacts are used anywhere.

## Repository license

This repository is released under the MIT License; see the top-level
[`LICENSE`](../../LICENSE) file (Copyright (c) 2026 asoncode). The
permissive dependency set above is compatible with that choice.
Third-party libraries, vendored website assets and fonts keep their own
licenses and copyright notices as listed here. Do not treat this
inventory as legal advice.
