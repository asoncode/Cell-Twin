# Dependency and asset license inventory

Reviewed at release time from installed package metadata (`importlib.metadata`)
and the tracked file list. No license texts are vendored in this repository.

## Runtime and test dependencies

| Package | Role | Version observed | License (from package metadata) |
|---|---|---|---|
| Python | interpreter | 3.14.4 | PSF license |
| NumPy | geometry, vision math | 2.5.5 / 2.4.4 | BSD-3-Clause family (see metadata expression) |
| SciPy | fitting, optimization | 1.18.1 | BSD-3-Clause (bundles OpenBLAS/LAPACK BSD terms and a GCC runtime exception; see SciPy metadata) |
| opencv-python-headless | calibration, image I/O | 5.1.0 | Apache 2.0 |
| Pillow | PNG read/write (required: demo scene generation) | 13.0.0 / 12.2.0 | MIT-CMU (HPND-style) |
| Streamlit | operator UI only | 1.57.0 | Apache-2.0 |
| Plotly | UI figures only | 6.7.0 | MIT |

All of the above are permissive licenses compatible with a portfolio release.
No copyleft (GPL/AGPL) dependency is required to run the demo, tests,
benchmarks, study, or UI.

## Optional tools (not required, not vendored)

| Tool | Role | License note |
|---|---|---|
| Blender | Optional alternate renderer | GPL-licensed application used headless, if installed. Rendering with Blender does not make this repository's code GPL; images it produces are the user's own output. This path is unvalidated (see `docs/simulation/blender.md`). |
| C++ compiler (e.g. Apple Clang, GCC) | Optional native-leaf experiment only | Toolchain license applies to the toolchain, not to this repository. The leaf is ~150 lines of original code with no third-party native dependency (no pybind11, no vendored headers). |

## Assets

- No binary assets are tracked: no images, fonts, point clouds, datasets, or
  compiled objects. Verified with `git ls-files` filtered for common binary
  extensions (zero matches), and `artifacts/` is untracked.
- All images in the demo and study are generated at runtime by the analytic
  renderer from seeded parameters and are not redistributed.
- Checkerboard targets are generated procedurally; no third-party target
  artwork is included.
- No model weights or pretrained artifacts are used anywhere.

## Repository license (owner decision pending)

This repository currently carries no `LICENSE` file. The release task's write
scope (`README.md`, `docs/release/`, `docs/demo/`, `scripts/demo/`) does not
include adding one. Before public publication the owner must choose and add a
license (a permissive license such as MIT or Apache-2.0 matches the
dependency set above) and confirm the copyright holder line. Do not treat this
inventory as legal advice.
