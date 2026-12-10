# Optional pinhole carving leaf

This is a standalone benchmark, not an inspection dependency. Python owns all
core algorithms, metrology and controls. The unchanged runtime continues to
record `software.native_used=false`, even if this extension is built.

After profiling the baseline (see `docs/benchmarks/README.md`), one stateless
primitive was selected: project world-mm voxel centers into undistorted pinhole
silhouettes and intersect their occupancy. Segmentation was the largest CPU
cost; projection/mask testing was another significant cost and matches the
contract's candidate primitive. This experiment does not accelerate segmentation.

## Build and skip

From the repository root, with Python/NumPy headers and a local C++ compiler:

```sh
python native/build.py
PYTHONPATH=native/build python -m unittest discover -s tests -p test_native.py -v
PYTHONPATH=native/build python -m benchmarks.leaf --out docs/benchmarks/leaf.json --build-metadata native/build/build.json
```

The build script uses the running interpreter's configured C++ compiler and
writes only under `native/build/` (already ignored by the repository's `build/`
rule). No downloads, setuptools or pybind11 are needed. GCC/Clang-style compiler
flags are used; Windows/MSVC building is unvalidated. Build failure is optional:
run the same tests and leaf benchmark without `PYTHONPATH` to test the reference
and report missing native measurements. Three native tests skip cleanly.
Compiler-free inference and the reference tests require no build step.
Do not include compiled objects in handoffs. Builds are specific to the active
Python/NumPy ABI; rebuild for another interpreter.

## Numerical contract

`native.reference.carve_reference(points_mm, P, masks)` and
`celltwin_native.carve(points_mm, P, masks)` accept exact native-endian, aligned,
C-contiguous float64 `(N,3)` world-frame millimeter points, float64 `(M,3,4)`
projection matrices and bool `(M,H,W)` silhouettes. M/H/W must be positive;
N may be zero. Neither modifies inputs. Invalid dtype/layout/rank/shape raises
ValueError without implicit conversion. Read-only arrays are accepted.

Every camera must have positive finite projected depth and finite projected
coordinates, with `floor(uv + 0.5)` inside the image and a true mask pixel.
Zero/negative depth, NaN, infinity and out-of-frame projections produce false.
All-view intersection returns an `(N,)` boolean array, bit-exact with the
reference. Explicit operation order and `-ffp-contract=off -fno-fast-math`
preserve half-pixel boundary behavior. The native loop short-circuits rejected
points, holds the GIL and adds no thread pool. The reference is vectorized NumPy.

`native.reference.carve(..., use_native=False)` defaults to Python. An explicit
true selects the extension only if import succeeded, otherwise the ImportError
fallback uses the reference. The low-level extension is available only to callers
who deliberately import it; no core module imports it.

The pipeline's existing projection supports distortion and chunking. This leaf
accepts pinhole matrices only; it must not be substituted blindly for that
interface. Measured leaf speed is not measured pipeline acceleration.
