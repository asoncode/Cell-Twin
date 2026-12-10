"""Virtual controls adapters.

This package holds the optional OPC UA adapter for the deterministic
controller in :mod:`celltwin.controls`. The core controller never depends on
this package; the adapter is a thin, replaceable edge.
"""

from .opcua_adapter import (
    AdapterUnavailableError,
    AsyncUaTransport,
    InMemoryTransport,
    OpcUaAdapter,
)

__all__ = [
    "AdapterUnavailableError",
    "AsyncUaTransport",
    "InMemoryTransport",
    "OpcUaAdapter",
]
