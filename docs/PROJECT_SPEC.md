# CellTwin: project brief

Build a fully virtual, independently inspectable battery-cell manufacturing line with multi-camera geometric metrology, closed-loop rejection, traceability and reproducible evaluation. Portfolio target: industrial machine vision software engineering. Not a Tesla product and not a physical production controller.

## MVP definition
- Synthetic nominal 46 mm diameter × 80 mm height cylindrical parts; dimensions are illustrative, not manufacturer specifications. Defects: diameter/height offsets, ovality, bulges, dents. Surface scratches optional and separate from geometry.
- 4 virtual RGB cameras with configurable poses; checkerboards, lighting and deterministic seeded geometry. Start with a simple replayable scene; Blender headless is preferred, analytic renderer acceptable for an initial test harness. Render truth to a separate evaluation-only directory. No real cameras or PLCs.
- Calibrate from rendered target observations; reconstruct geometry using silhouettes as a baseline. Visual hulls cannot recover hidden concavities; report this limitation, and only attempt stereo/structured light as a stretch. Never treat simulator depth as reconstructed geometry.
- Estimate dimensions, uncertainty and coverage. Pass/fail/inconclusive based on configurable tolerance; inconclusive never silently passes. Synthetic tolerances default to ±0.15 mm for height/diameter as an illustrative experiment, not a validated requirement.
- Trigger/result IDs and deadlines; a simulated controller rejects or holds parts. Persist measurements, input references and state transitions. Replay with bounded queues. Expose a minimal UI with actual inspection data.
- Report reproducible tests, accuracy and latency under stated conditions. Measure rendering separately. Keep dependencies modest; CPU-first, no GPU requirement for MVP. Python 3.11+ as the preferred runtime (3.10+ if dependencies support it), NumPy/SciPy and OpenCV-Python for geometry and inspection, Open3D optional, SQLite for initial persistence, OPC UA optional after state-machine integration. Python owns the entire core inspection pipeline and simulated controls. Start with a Python dashboard (Streamlit/Plotly or equivalent); use React/Three.js only if a clear need emerges. Include one small optional C++ leaf primitive under native/ after profiling; retain an equivalent Python implementation and a compiler-free default. See LANGUAGE_POLICY.md.

## Release gates
1. One command or documented steps reproduce a small end-to-end demo.
2. Source/test commands and exact environment described; deterministic seed recorded.
3. Geometry truth is inaccessible to inference pipeline by design; evaluation independently compares.
4. ID/deadline safety and invalid-observation behavior tested.
5. No false claims: simulation-only, untested features explicitly identified, benchmarks measured not aspirational.
6. Public release requires owner review. No automatic remote publication.
7. Core algorithms and runnable inspection demo are Python, including reconstruction, metrology and decision logic. Optional native module has a documented Python fallback, parity tests and honest benchmark results; lack of a compiler cannot block the Python demo.

## Stretch objectives
Structured light and dense point clouds, OPC UA interoperability, profile-guided optional native acceleration, fault injection, 24h replay, more realistic rendering. Do not delay a demonstrable MVP for these.
