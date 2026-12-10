"""Optional OPC UA adapter for the virtual controller (simulation only).

Interop status: **UNTESTED against a live OPC UA server.** The action-to-node
mapping below is unit-tested with :class:`InMemoryTransport`, but no exchange
with a real server or PLC has been exercised. Treat this adapter as a
mapping reference plus a labeled prototype transport, not as validated
line equipment.

Design: :class:`OpcUaAdapter` translates a terminal
:class:`celltwin.controls.ControllerAction` into flat node writes through an
injected transport, so tests use the in-memory transport while deployments
may plug in :class:`AsyncUaTransport` (needs the third-party ``asyncua``
package, which is not a core dependency).
"""

from __future__ import annotations

import re
from typing import Any, Protocol

INTEROP_STATUS = "untested-live-interop"

# Contract ID and schema-version patterns (docs/contracts/schemas/
# common.schema.json). ``\A``/``\Z`` so a trailing newline cannot sneak
# through Python ``$``; kept in sync with celltwin.controls.
_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SCHEMA_VERSION_RE = re.compile(r"\A1\.[0-9]+\Z")


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and _ID_RE.match(value) is not None


class AdapterUnavailableError(RuntimeError):
    """Raised when the optional OPC UA client stack cannot be loaded."""


class Transport(Protocol):
    """Structural transport: flat node-id -> value writes."""

    def write_node(self, node_id: str, value: Any) -> None: ...


class InMemoryTransport:
    """Test transport recording node writes in a dict."""

    def __init__(self) -> None:
        self.nodes: dict = {}

    def write_node(self, node_id: str, value: Any) -> None:
        self.nodes[node_id] = value

    def read_node(self, node_id: str, default: Any = None) -> Any:
        return self.nodes.get(node_id, default)


class AsyncUaTransport:
    """Prototype transport over the ``asyncua`` sync client (untested live).

    The ``asyncua`` import happens lazily so the core suite never requires
    the package. Every method raises :class:`AdapterUnavailableError` with
    an install hint when the package is missing.
    """

    def __init__(self, url: str) -> None:
        if not isinstance(url, str) or not url:
            raise ValueError(f"invalid OPC UA url: {url!r}")
        self.url = url
        self._client: Any = None

    def _load(self) -> Any:
        try:
            from asyncua.sync import Client  # type: ignore
        except ImportError as exc:
            raise AdapterUnavailableError(
                "asyncua is not installed; install it to use AsyncUaTransport "
                "(pip install asyncua). Live-server interop is untested."
            ) from exc
        return Client

    def connect(self) -> None:
        """Open the client session (untested against a live server)."""
        client_cls = self._load()
        self._client = client_cls(self.url)
        self._client.connect()

    def disconnect(self) -> None:
        if self._client is not None:
            self._client.disconnect()
            self._client = None

    def write_node(self, node_id: str, value: Any) -> None:
        if self._client is None:
            raise AdapterUnavailableError(
                "AsyncUaTransport is not connected; call connect() first."
            )
        self._client.get_node(node_id).write_value(value)


class OpcUaAdapter:
    """Map terminal controller actions onto flat OPC UA node writes.

    Node layout under ``node_prefix`` (default ``"CellTwin"``)::

        <prefix>.<trigger_id>.action       str: continue | reject | hold
        <prefix>.<trigger_id>.cell_id      str
        <prefix>.<trigger_id>.result_id    str ("" when the action came from expiry)
        <prefix>.<trigger_id>.on_time      bool
        <prefix>.<trigger_id>.reason_codes str, comma-joined ("" when empty)
        <prefix>.<trigger_id>.actioned_ns  int ns
        <prefix>.<trigger_id>.deadline_ns  int ns

    ``publish`` accepts any object exposing ``to_dict()`` with the
    ``ControllerAction`` fields, so callers are not forced to import the
    controller module. The record is fully validated before anything is
    written: unknown actions, missing or mistyped fields, malformed IDs,
    a present-but-unsupported ``schema_version``, and impossible
    combinations (``continue``/``reject`` while late or without a result,
    ``on_time`` with ``actioned_ns`` past ``deadline_ns``) raise and write
    nothing, so a corrupt record can never energize an output.
    """

    def __init__(self, transport: Transport, node_prefix: str = "CellTwin") -> None:
        if not hasattr(transport, "write_node"):
            raise TypeError("transport must provide write_node(node_id, value)")
        if not isinstance(node_prefix, str) or not node_prefix:
            raise ValueError(f"invalid node_prefix: {node_prefix!r}")
        self.transport = transport
        self.node_prefix = node_prefix
        self.published: list = []

    def publish(self, action: Any) -> dict:
        """Write one terminal action to the transport; return node mapping.

        Every field is validated first, so a refusal always leaves the
        transport untouched.
        """
        to_dict = getattr(action, "to_dict", None)
        if not callable(to_dict):
            raise TypeError("publish needs an action exposing to_dict()")
        record = to_dict()
        if not isinstance(record, dict):
            raise TypeError(
                f"publish needs a dict record, got {type(record).__name__}"
            )
        name = record.get("action")
        if name not in ("continue", "reject", "hold"):
            raise ValueError(f"refusing to publish action: {name!r}")
        trigger_id = record.get("trigger_id")
        if not _valid_id(trigger_id):
            raise ValueError(f"invalid trigger_id in action: {trigger_id!r}")
        cell_id = record.get("cell_id")
        if not _valid_id(cell_id):
            raise ValueError(f"invalid cell_id in action: {cell_id!r}")
        result_id = record.get("result_id")
        if result_id is not None and not _valid_id(result_id):
            raise ValueError(f"invalid result_id in action: {result_id!r}")
        if "schema_version" in record:
            schema_version = record["schema_version"]
            if (
                not isinstance(schema_version, str)
                or _SCHEMA_VERSION_RE.match(schema_version) is None
            ):
                raise ValueError(
                    f"unsupported schema_version in action: {schema_version!r}"
                )
        on_time = record.get("on_time")
        if not isinstance(on_time, bool):
            raise ValueError(f"invalid on_time in action: {on_time!r}")
        reason_codes = record.get("reason_codes")
        if not isinstance(reason_codes, (list, tuple)) or not all(
            isinstance(code, str) and code for code in reason_codes
        ):
            raise ValueError(f"invalid reason_codes in action: {reason_codes!r}")
        for field in ("actioned_ns", "deadline_ns"):
            value = record.get(field)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"invalid {field} in action: {value!r}")
        if result_id is None and name != "hold":
            raise ValueError(
                f"refusing to publish {name!r} without a result_id"
            )
        if not on_time and name != "hold":
            raise ValueError(f"refusing to publish late action {name!r}")
        if on_time and record["actioned_ns"] > record["deadline_ns"]:
            raise ValueError(
                "refusing to publish on-time action actioned past its deadline"
            )
        base = f"{self.node_prefix}.{trigger_id}"
        mapping = {
            f"{base}.action": name,
            f"{base}.cell_id": cell_id,
            f"{base}.result_id": result_id if result_id is not None else "",
            f"{base}.on_time": on_time,
            f"{base}.reason_codes": ",".join(reason_codes),
            f"{base}.actioned_ns": record["actioned_ns"],
            f"{base}.deadline_ns": record["deadline_ns"],
        }
        for node_id, value in mapping.items():
            self.transport.write_node(node_id, value)
        self.published.append(trigger_id)
        return mapping
