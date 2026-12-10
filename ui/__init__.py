"""CellTwin operator dashboard (simulation-only, read-only).

This package reads persisted inspection output — ``results/celltwin.sqlite``,
``public/`` frames and ``derived/`` reconstructions — and presents it to an
operator. It never writes to the database, never opens ``truth/``, and never
invents metrics: every displayed number comes from a stored record.
"""

__version__ = "0.1.0"
