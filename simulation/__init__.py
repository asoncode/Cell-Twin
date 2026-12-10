"""CellTwin synthetic line (task 02-synthetic-line).

Generates deterministic multi-camera runs: RGB observations under ``public/``
and evaluation-only ground truth under ``truth/``. The default generator is a
documented NumPy analytic renderer; the Blender path (``blender_generate.py``)
is provided but Blender validation is pending (see ``docs/simulation/``).

Imports are lazy (PEP 562) so that ``simulation.rig`` and ``simulation.parts``
stay importable inside Blender's Python without PIL/OpenCV.
"""

__version__ = "0.1.0"

__all__ = [
    "TruthAccessError",
    "RunManifest",
    "PublicRun",
    "generate_run",
    "__version__",
]

_LAZY = {
    "TruthAccessError": "simulation.manifest",
    "RunManifest": "simulation.manifest",
    "PublicRun": "simulation.manifest",
    "generate_run": "simulation.generate",
}


def __getattr__(name: str):  # PEP 562 lazy export
    if name in _LAZY:
        import importlib

        module = importlib.import_module(_LAZY[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
