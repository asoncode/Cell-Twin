# simulation

Deterministic synthetic line: rig, parts, analytic renderer, run generation
and the headless Blender script. Full docs: `docs/simulation/README.md`.

```bash
python -m simulation.generate --seed 7 --out-dir artifacts/runs/run-7-demo
python -m pytest tests/test_simulation.py -q
```

Public entry points: `generate_run(seed, out_dir, config)`,
`RunManifest`, `PublicRun`, `TruthAccessError` (see `simulation/__init__.py`).
