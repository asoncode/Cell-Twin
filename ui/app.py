"""CellTwin operator dashboard (simulation-only, read-only).

Run from the repository root with::

    streamlit run ui/app.py

then open the printed local URL in a browser. The dashboard reads one
pipeline output run: ``results/celltwin.sqlite`` (read-only), ``public/``
frames and ``derived/`` calibration/reconstructions. It never writes to the
database and never opens ``truth/``. Every displayed number comes from a
stored record; missing data renders as an explicit empty state.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# `streamlit run ui/app.py` (console script) puts only the script's directory
# on sys.path, not the repository root — so `from ui import ...`,
# `import celltwin...` and `import simulation...` would fail with
# ModuleNotFoundError. Insert the root (parent of this file's directory)
# before those imports; harmless when already present (e.g. `python -m`).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from ui import data as ui_data
from ui import figures as ui_figures

st.set_page_config(page_title="CellTwin operator dashboard", layout="wide")

DEFAULT_RUN_DIR = "artifacts/runs/platform-demo"

st.sidebar.header("Run")
run_dir = Path(
    st.sidebar.text_input("Run directory", value=DEFAULT_RUN_DIR)
).expanduser()
limit = st.sidebar.slider("Records to load", min_value=1, max_value=200, value=50)
if st.sidebar.button("Refresh"):
    st.rerun()

db_path = run_dir / "results" / "celltwin.sqlite"
public_dir = run_dir / "public"
derived_dir = run_dir / "derived"

st.title("CellTwin operator dashboard")
st.caption(
    "Simulation-only line monitor. All lengths are millimeters; stored timestamps are "
    "integer nanoseconds on the run's station clock (epoch arbitrary per run). "
    "Every value below comes from stored records — nothing is estimated live."
)

try:
    meta = ui_data.read_meta(db_path)
    history = ui_data.read_history(db_path, limit=limit)
except ui_data.DatabaseError as exc:
    st.error(str(exc))
    st.stop()

if not history:
    st.info(
        f"No inspection records in {db_path} yet — the pipeline has not completed "
        f"any cell. Start a demo with `{ui_data.DEMO_COMMAND}`, then press Refresh. "
        "Alarms and rejected messages below still reflect any stored rejections."
    )
    # Do not stop: rejection-only runs carry alarms/rejections with no
    # inspection rows, and stopping here would hide them. Fall through to
    # the tabbed UI with explicit per-cell empty states.
    selected: str | None = None
    record: dict = {}
    action = None
    measurement: dict = {}
    timing: dict = {}
else:
    latest = history[0]["result"]
    latest_action = history[0]["action"]
    decision = latest.get("decision", "?")
    action_name = (latest_action or {}).get("action", "no action row")
    on_time = (latest_action or {}).get("on_time")
    latest_violation = ui_data.timing_order_violation(latest, latest_action)
    if latest_violation is not None:
        timing_note = f" (INVALID TIMING: {latest_violation})"
    elif on_time is None:
        timing_note = ""
    else:
        timing_note = f" ({'on time' if on_time else 'LATE'})"
    banner = (
        f"Latest cell **{latest.get('cell_id', '?')}**: decision **{decision}**, "
        f"action **{action_name}**"
        + timing_note
        + f" — reason codes: {', '.join(latest.get('reason_codes') or []) or 'none'}."
    )
    if latest_violation is not None or decision == "fail" or on_time is False:
        st.error(banner)
    elif decision == "pass" and action_name == "continue":
        st.success(banner)
    else:
        st.warning(banner)

    by_cell = {entry["result"].get("cell_id", "?"): entry for entry in history}
    selected = st.selectbox("Cell", list(by_cell))
    entry = by_cell[selected]
    record = entry["result"]
    action = entry["action"]
    measurement = record.get("measurement") or {}
    timing = record.get("timing_ns") or {}

overview, cameras, geometry, measurements, history_tab, alarms = st.tabs(
    ["Overview", "Camera views", "Geometry", "Measurements", "History", "Alarms"]
)

with overview:
    if selected is None:
        st.info("No cell to show — no inspection records stored.")
        st.info("See the Alarms tab for any stored rejections.")
    else:
        violation = ui_data.timing_order_violation(record, action)
        left, middle, right = st.columns(3)
        with left:
            st.subheader("Decision")
            st.write(f"**{record.get('decision', '?')}**")
            st.write(f"result_id: `{record.get('result_id', '?')}`")
            st.write(f"trigger_id: `{record.get('trigger_id', '?')}`")
            st.write("reason codes: " + (", ".join(record.get("reason_codes") or []) or "none"))
        with middle:
            st.subheader("Terminal action")
            if action is None:
                st.warning("No action row stored for this trigger yet.")
            elif violation is not None:
                st.write(f"**{action['action']}** (INVALID TIMING: {violation})")
                st.write(f"actioned_ns: `{action['actioned_ns']}`")
                st.write("reason codes: " + (", ".join(action["reason_codes"]) or "none"))
            else:
                st.write(f"**{action['action']}** ({'on time' if action['on_time'] else 'LATE'})")
                st.write(f"actioned_ns: `{action['actioned_ns']}`")
                st.write("reason codes: " + (", ".join(action["reason_codes"]) or "none"))
        with right:
            st.subheader("Timing (station ns)")
            st.write(f"trigger_ns: `{timing.get('trigger_ns', '—')}`")
            st.write(f"decided_ns: `{timing.get('decided_ns', '—')}`")
            st.write(f"deadline_ns: `{record.get('deadline_ns', '—')}`")
            decided, deadline = timing.get("decided_ns"), record.get("deadline_ns")
            if violation is not None:
                st.write(f"margin: invalid timestamp order ({violation}) — deadline comparison not meaningful")
            elif isinstance(decided, int) and isinstance(deadline, int):
                st.write(f"margin: `{(deadline - decided) / 1e6:.3f} ms` (positive = on time)")
            else:
                st.write("margin: not recorded")
        st.subheader("Stage durations")
        latencies = ui_data.stage_latencies_ms(record)
        st.dataframe(
            [
                {"stage": stage, "duration": ui_data.format_duration_ms(value)}
                for stage, value in latencies.items()
            ],
            hide_index=True,
        )
        if violation is not None:
            st.warning(
                f"Invalid timestamp order ({violation}); affected stages show "
                "as not recorded and the deadline comparison is not meaningful."
            )
        st.subheader("Criteria vs stored measurement")
        criteria = record.get("criteria") or {}
        rows = []
        for quantity, spec in sorted(criteria.items()):
            rows.append(
                {
                    # None (not a placeholder string) keeps numeric columns
                    # type-consistent for the dataframe renderer.
                    "quantity": quantity,
                    "nominal_mm": spec.get("nominal"),
                    "tolerance_mm": spec.get("tolerance"),
                    "measured_mm": measurement.get(quantity),
                    "coverage": measurement.get("coverage"),
                    "min_coverage": record.get("min_coverage"),
                }
            )
        if rows:
            st.dataframe(rows, hide_index=True)
        else:
            st.info("This record carries no stored criteria.")
        st.subheader("Lifecycle")
        try:
            transitions: list | None = ui_data.read_transitions(db_path, cell_id=selected)
        except ui_data.DatabaseError as exc:
            st.error(str(exc))
            transitions = None  # unknown, not empty: skip the "no transitions" note
        if transitions:
            st.dataframe(
                [
                    {
                        "from": transition["from_state"] or "(none)",
                        "to": transition["to_state"],
                        "at_ns": transition["at_ns"],
                        "at_utc": transition["at_utc"],
                        "reason_codes": ", ".join(transition["reason_codes"]) or "none",
                    }
                    for transition in transitions
                ],
                hide_index=True,
            )
        elif transitions is not None:
            st.info("No stored lifecycle transitions for this cell.")

with cameras:
    if selected is None:
        st.info("No inspection records stored — no frames to show.")
    else:
        st.subheader(f"Synchronized frames — {selected}")
    image_refs = (record.get("inputs") or {}).get("image_refs") or {} if selected is not None else {}
    if selected is None:
        pass
    elif not image_refs:
        st.info("This record stores no image references (acquisition never completed).")
    else:
        try:
            from simulation.manifest import PublicRun

            public_run = PublicRun.open(public_dir)
        except Exception as exc:  # missing/corrupt public dir: show refs as text
            st.warning(f"Public frames unavailable ({exc}); showing stored references.")
            st.dataframe(
                [{"camera": cam, "ref": ref} for cam, ref in sorted(image_refs.items())],
                hide_index=True,
            )
            public_run = None
        if public_run is not None:
            columns = st.columns(len(image_refs))
            for column, camera_id in zip(columns, sorted(image_refs)):
                with column:
                    try:
                        frame = public_run.load_rgb(image_refs[camera_id])
                    except Exception as exc:
                        st.error(f"{camera_id}: unreadable ({exc})")
                        continue
                    st.image(frame, caption=f"{camera_id}: {image_refs[camera_id]}")
            manifest_cells = {
                cell["cell_id"]: cell for cell in public_run.manifest.cells
            }
            manifest_cell = manifest_cells.get(selected, {})
            offsets = {
                cam: frame.get("exposure_offset_ns")
                for cam, frame in (manifest_cell.get("frames") or {}).items()
            }
            if offsets:
                st.caption(
                    "Scheduled exposure offsets from the public manifest "
                    "(relative ns, not measured station times)."
                )
                st.dataframe(
                    [
                        {"camera": cam, "exposure_offset_ns": offset}
                        for cam, offset in sorted(offsets.items())
                    ],
                    hide_index=True,
                )
                values = [v for v in offsets.values() if isinstance(v, int)]
                if values:
                    st.write(f"offset spread: `{max(values) - min(values)} ns`")

with geometry:
    st.subheader("Estimated calibration")
    calibration_path = derived_dir / "calibration.json"
    if calibration_path.is_file():
        try:
            calibration = json.loads(calibration_path.read_text())
        except (OSError, ValueError) as exc:
            st.error(f"Could not parse {calibration_path}: {exc}")
            calibration = None
        if calibration is not None:
            st.write(f"status: **{calibration.get('status', '?')}**")
            rows = []
            for camera_id in sorted((calibration.get("cameras") or {})):
                camera = calibration["cameras"][camera_id]
                rows.append(
                    {
                        "camera": camera_id,
                        "status": camera.get("status", "?"),
                        "reprojection_rms_px": camera.get("reprojection_rms_px"),
                        "n_views_used": camera.get("n_views_used"),
                    }
                )
            st.dataframe(rows, hide_index=True)
    else:
        st.info(f"No estimated calibration at {calibration_path}.")
    if selected is None:
        st.info("No inspection records stored — no reconstruction to show.")
        st.plotly_chart(ui_figures.points_figure(None, "no cell"))
    else:
        st.subheader(f"Reconstructed surface — {selected}")
        points, error = ui_data.load_points_preview(
            derived_dir / "reconstruction" / f"{selected}.npz"
        )
        if error is not None:
            st.info(error)
        summary = ui_data.summarize_points(points)
        if summary is not None:
            st.dataframe(
                [
                    {
                        "stored points shown": summary["n_points"],
                        "min_xyz_mm": ", ".join(f"{v:.2f}" for v in summary["min_mm"]),
                        "max_xyz_mm": ", ".join(f"{v:.2f}" for v in summary["max_mm"]),
                        "extent_xyz_mm": ", ".join(f"{v:.2f}" for v in summary["extent_mm"]),
                    }
                ],
                hide_index=True,
            )
        st.plotly_chart(ui_figures.points_figure(points, selected))

with measurements:
    if selected is None:
        st.info("No inspection records stored — no measurement to show.")
    else:
        st.subheader(f"Stored measurement — {selected}")
    if selected is None:
        pass
    elif not measurement:
        st.warning(
            "No measurement stored (the cell never reached metrology). Reason codes: "
            + (", ".join(record.get("reason_codes") or []) or "none")
        )
    else:
        st.dataframe(
            [
                {
                    "quantity": quantity,
                    "value_mm": measurement.get(quantity),
                    "uncertainty_mm": (measurement.get("per_quantity_uncertainty_mm") or {}).get(
                        quantity
                    ),
                }
                for quantity in ("diameter_mm", "height_mm", "ovality_mm")
            ],
            hide_index=True,
        )
        st.write(
            f"expanded uncertainty (k=2): `{measurement.get('uncertainty_mm', 'not recorded')}` mm; "
            f"coverage: `{measurement.get('coverage', 'not recorded')}` "
            f"(minimum `{record.get('min_coverage', '—')}`)"
        )
        features = measurement.get("features") or []
        if features:
            st.dataframe(
                [
                    {
                        "feature": feature.get("name", "?"),
                        "value": feature.get("value"),
                        "observable": feature.get("observable"),
                        "uncertainty_mm": feature.get("uncertainty_mm"),
                        "reason_codes": ", ".join(feature.get("reason_codes") or []) or "none",
                    }
                    for feature in features
                ],
                hide_index=True,
            )
    st.subheader("History")
    quantity = st.selectbox("Quantity", ["diameter_mm", "height_mm", "ovality_mm"])
    st.plotly_chart(ui_figures.measurement_history_figure(history, quantity))

with history_tab:
    if not history:
        st.info("No inspection records stored — run the pipeline to populate this view.")
    else:
        st.subheader(f"Last {len(history)} stored cells")
        st.dataframe(
            [
                {
                    "cell": item["result"].get("cell_id", "?"),
                    "decision": item["result"].get("decision", "?"),
                    "reason_codes": ", ".join(item["result"].get("reason_codes") or []) or "none",
                    "action": (item["action"] or {}).get("action", "no action row"),
                    "on_time": (item["action"] or {}).get("on_time"),
                    "diameter_mm": (item["result"].get("measurement") or {}).get("diameter_mm"),
                    "height_mm": (item["result"].get("measurement") or {}).get("height_mm"),
                    "decided_ns": (item["result"].get("timing_ns") or {}).get("decided_ns"),
                }
                for item in history
            ],
            hide_index=True,
        )
    st.plotly_chart(ui_figures.decision_counts_figure(history))
    st.plotly_chart(ui_figures.latency_figure(history))

with alarms:
    st.subheader("Alarms from stored records")
    try:
        active: list | None = ui_data.collect_alarms(db_path, limit=limit)
    except ui_data.DatabaseError as exc:
        st.error(str(exc))
        active = None  # unknown, not clear: never show "no alarms" on failure
    if active:
        st.dataframe(
            [
                {
                    "severity": alarm["severity"],
                    "cell": alarm["cell_id"],
                    "code": alarm["code"],
                    "detail": alarm["detail"],
                    "at_ns": alarm["at_ns"],
                }
                for alarm in active
            ],
            hide_index=True,
        )
    elif active is not None:
        if history:
            st.success(f"No alarms in the last {len(history)} stored records.")
        else:
            st.success("No alarms stored (no inspection records and no rejections).")
    st.subheader("Rejected messages")
    try:
        rejections: list | None = ui_data.read_rejections(db_path, limit=limit)
    except ui_data.DatabaseError as exc:
        st.error(str(exc))
        rejections = None  # unknown, not empty: skip the "no rejections" note
    if rejections:
        st.dataframe(
            [
                {
                    "kind": rejected["kind"],
                    "reason_codes": ", ".join(rejected["reason_codes"]),
                    "at_ns": rejected["at_ns"],
                }
                for rejected in rejections
            ],
            hide_index=True,
        )
    elif rejections is not None:
        st.info("No rejected messages stored (no duplicate, unknown-ID or schema errors).")

st.caption(
    f"Sources: database `{db_path}`, frames `{public_dir}`, derived `{derived_dir}`. "
    f"Run `{meta.get('run_id', '?')}`, seed `{meta.get('seed', '?')}`, "
    f"schema `{meta.get('schema_version', '?')}`."
)
