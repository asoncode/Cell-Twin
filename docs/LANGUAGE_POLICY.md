# Language policy — Python-first

The portfolio must reflect the owner's existing Python/CV experience. The system is Python-first, not a thin Python wrapper around a custom C++ engine. Aim for roughly 80–90% Python among handwritten application code, but do not optimize line counts; this is a design guide, not a measured language statistic.

| System | Owner language / preferred tools |
|---|---|
| Simulation, synthetic cameras and dataset generation | Python, Blender scripting or analytic renderer |
| Calibration and rectification | Python, OpenCV-Python, NumPy |
| 3D reconstruction | Python, NumPy, OpenCV-Python; optional Open3D |
| Metrology, geometry fitting, uncertainty, defect decisions | Python, NumPy, SciPy |
| Acquisition, replay, queues, inspection pipeline | Python, standard library, OpenCV-Python |
| Virtual PLC, triggers, traceability | Python, SQLite; optional asyncua |
| Operator interface | Python, Streamlit/Plotly preferred; optional TypeScript only with justification |
| Research, profiling and tests | Python |
| Optional small acceleration experiment | C++17/20 under native/; Python reference implementation |

## Native scope
After profiling, select a small leaf operation (for example batched geometric residuals or a frame-buffer copy routine). Use pybind11 or a simple C ABI/ctypes bridge if appropriate; avoid extra infrastructure. Include a reference Python implementation, reproducible standalone benchmark, numerical parity tests, and documented build steps. No compiler is necessary for the default demo. If the native experiment does not help, keep it as a separate learning/benchmark artifact rather than forcing it into the runtime. Do not hide core logic in C++ bindings. Native code is not a prerequisite for the core release. If compilation is unavailable, document the unverified native experiment and do not claim it works. The coordinator's path gate prevents tracked native source changes outside native/; semantic ownership remains a reviewer responsibility.

## Engineering priorities
1. Correctness, uncertainty and traceability before optimization.
2. Type hints, readable modules, deterministic fixtures and reproducible commands.
3. Vectorization and library calls before custom native code. OpenCV and NumPy already use compiled kernels.
4. Bounded queues, profiling and measured latency rather than unsupported real-time claims.
5. Explain every substantial algorithm in documentation; include a small reproducible example for each core subsystem. The owner should be able to discuss the Python implementation in an interview.
