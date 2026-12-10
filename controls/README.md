# controls

Optional adapters for the virtual controller in `celltwin/controls.py`.
The core controller never depends on this package.

- `controls/opcua_adapter.py`: maps terminal `ControllerAction` records onto
  flat OPC UA node writes through an injected transport. Every field is
  validated before anything is written, so corrupt records (including
  malformed IDs and unsupported schema versions) raise and write
  nothing. Mapping logic is unit-tested with `InMemoryTransport`;
  **live-server interop is UNTESTED** (`INTEROP_STATUS =
  "untested-live-interop"`). The `asyncua` package is optional and imported
  lazily.

Design, deadlines and state machine: `docs/controls/README.md`.
Tests: `python3 -m unittest tests.test_controls`.
