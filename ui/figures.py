"""Plotly figures for the operator dashboard.

Every builder takes stored records (or stored point arrays) and returns a
``plotly.graph_objects.Figure``. Empty or missing input yields a figure with
an explicit "no data" annotation instead of an exception or a fabricated
placeholder series. This module never touches Streamlit, so tests can
exercise it headlessly.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from ui.data import stage_latencies_ms

QUANTITY_LABELS = {
    "diameter_mm": "Diameter (mm)",
    "height_mm": "Height (mm)",
    "ovality_mm": "Ovality (mm)",
}

_DECISION_COLORS = {"pass": "#2ca02c", "fail": "#d62728", "inconclusive": "#ff7f0e"}
_ACTION_COLORS = {"continue": "#2ca02c", "reject": "#d62728", "hold": "#ff7f0e"}
_STAGE_LABELS = {
    "acquire_ms": "acquire",
    "reconstruct_ms": "reconstruct",
    "measure_ms": "measure",
    "decide_ms": "decide",
}


def empty_figure(message: str, title: str = "") -> go.Figure:
    """Blank figure with a centered message for empty states."""
    figure = go.Figure()
    figure.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
    )
    figure.update_layout(title=title, xaxis_visible=False, yaxis_visible=False)
    return figure


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _criteria_for(
    history: list[dict[str, Any]], quantity: str
) -> tuple[float, float] | None:
    """Newest record's nominal/tolerance for ``quantity``, or None if absent."""
    for entry in history:  # history is newest-first
        criteria = (entry.get("result") or {}).get("criteria") or {}
        spec = criteria.get(quantity) or {}
        if _is_number(spec.get("nominal")) and _is_number(spec.get("tolerance")):
            return float(spec["nominal"]), float(spec["tolerance"])
    return None


def measurement_history_figure(
    history: list[dict[str, Any]], quantity: str = "diameter_mm"
) -> go.Figure:
    """Scatter of one measured quantity over recent cells, oldest to newest.

    Points with a recorded uncertainty carry symmetric error bars; points
    without one form a separate trace so a missing uncertainty never renders
    as an exact zero-width bar. The tolerance band comes from the newest
    stored criteria for that quantity.
    """
    label = QUANTITY_LABELS.get(quantity, quantity)
    if quantity not in QUANTITY_LABELS:
        return empty_figure(f"Unknown quantity {quantity!r}.", "Measurement history")
    with_u: list[tuple[str, float, float, str]] = []
    without_u: list[tuple[str, float, str]] = []
    for entry in reversed(history):  # chronological for the x axis
        record = entry.get("result") or {}
        measurement = record.get("measurement") or {}
        value = measurement.get(quantity)
        if not _is_number(value):
            continue
        cell_id = str(record.get("cell_id", "?"))
        hover = (
            f"{cell_id}<br>{label}: {value}<br>"
            f"decision: {record.get('decision', '?')}<br>"
            f"coverage: {measurement.get('coverage', 'not recorded')}"
        )
        per_q = measurement.get("per_quantity_uncertainty_mm") or {}
        uncertainty = per_q.get(quantity)
        if not _is_number(uncertainty):
            uncertainty = measurement.get("uncertainty_mm")
        if _is_number(uncertainty):
            with_u.append((cell_id, float(value), float(uncertainty), hover))
        else:
            without_u.append((cell_id, float(value), hover + "<br>uncertainty: not recorded"))
    if not with_u and not without_u:
        return empty_figure(
            f"No stored {label.lower()} values in these records.", "Measurement history"
        )
    figure = go.Figure()
    if with_u:
        figure.add_trace(
            go.Scatter(
                x=[cell for cell, _, _, _ in with_u],
                y=[value for _, value, _, _ in with_u],
                error_y={"type": "data", "array": [u for _, _, u, _ in with_u]},
                mode="markers",
                name="measured ± expanded uncertainty (k=2)",
                hovertext=[hover for _, _, _, hover in with_u],
                hoverinfo="text",
            )
        )
    if without_u:
        figure.add_trace(
            go.Scatter(
                x=[cell for cell, _, _ in without_u],
                y=[value for _, value, _ in without_u],
                mode="markers",
                name="measured (uncertainty not recorded)",
                marker={"symbol": "x"},
                hovertext=[hover for _, _, hover in without_u],
                hoverinfo="text",
            )
        )
    criteria = _criteria_for(history, quantity)
    title = f"{label} over recent cells (stored measurements)"
    if criteria is not None:
        nominal, tolerance = criteria
        xs = [cell for cell, _, _, _ in with_u] + [cell for cell, _, _ in without_u]
        figure.add_trace(
            go.Scatter(
                x=xs, y=[nominal] * len(xs), mode="lines",
                name=f"nominal {nominal} mm", line={"dash": "dash"},
            )
        )
        if quantity == "ovality_mm":
            figure.add_trace(
                go.Scatter(
                    x=xs, y=[tolerance] * len(xs), mode="lines",
                    name=f"upper limit {tolerance} mm", line={"dash": "dot"},
                )
            )
        else:
            figure.add_trace(
                go.Scatter(
                    x=xs, y=[nominal + tolerance] * len(xs), mode="lines",
                    name=f"tolerance ±{tolerance} mm", line={"dash": "dot"},
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=xs, y=[nominal - tolerance] * len(xs), mode="lines",
                    name=f"tolerance ±{tolerance} mm", line={"dash": "dot"},
                    showlegend=False,
                )
            )
        title += f" — nominal {nominal}, tolerance ±{tolerance} (newest stored criteria)"
    else:
        title += " — no stored criteria for this quantity"
    figure.update_layout(title=title, xaxis_title="cell", yaxis_title=label)
    return figure


def decision_counts_figure(history: list[dict[str, Any]]) -> go.Figure:
    """Grouped bars of stored decisions and terminal actions."""
    if not history:
        return empty_figure(
            "No inspection records yet — run the pipeline to populate this view.",
            "Decisions and actions",
        )
    decisions = {"pass": 0, "fail": 0, "inconclusive": 0}
    actions = {"continue": 0, "reject": 0, "hold": 0, "no action row": 0}
    for entry in history:
        decision = (entry.get("result") or {}).get("decision")
        if decision in decisions:
            decisions[decision] += 1
        action = (entry.get("action") or {}).get("action", "no action row")
        if action not in actions:
            action = "no action row"
        actions[action] += 1
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=list(decisions), y=[decisions[key] for key in decisions],
            name="decisions",
            marker_color=[_DECISION_COLORS[key] for key in decisions],
        )
    )
    figure.add_trace(
        go.Bar(
            x=list(actions), y=[actions[key] for key in actions],
            name="actions", xaxis="x2",
            marker_color=[_ACTION_COLORS.get(key, "#7f7f7f") for key in actions],
        )
    )
    figure.update_layout(
        title=f"Decisions and actions in the last {len(history)} stored records",
        barmode="group", xaxis={"title": "decision"}, xaxis2={"title": "action"},
        yaxis={"title": "cells"},
    )
    return figure


def latency_figure(history: list[dict[str, Any]], max_cells: int = 20) -> go.Figure:
    """Grouped per-stage durations in ms for the most recent cells.

    Stages that did not run (null stamps) leave gaps; they are never drawn
    as zero. Input is newest-first; the chart shows the newest ``max_cells``
    in chronological order.
    """
    cells = [
        ((entry.get("result") or {}).get("cell_id", "?"), stage_latencies_ms(entry["result"]))
        for entry in history[:max_cells]
        if entry.get("result") is not None
    ]
    cells.reverse()
    if not cells or all(
        value is None for _, latencies in cells for value in latencies.values()
    ):
        return empty_figure("No stored stage timestamps in these records.", "Stage latency")
    figure = go.Figure()
    for stage, label in _STAGE_LABELS.items():
        figure.add_trace(
            go.Bar(
                x=[cell_id for cell_id, _ in cells],
                y=[latencies[stage] for _, latencies in cells],
                name=f"{label} (ms)",
            )
        )
    figure.update_layout(
        title="Per-stage durations in ms (from stored integer-ns stamps; gaps ran no stage)",
        barmode="group", xaxis_title="cell", yaxis_title="ms",
    )
    return figure


def points_figure(points: Any, cell_id: str) -> go.Figure:
    """3D scatter of stored world-frame reconstruction points in mm."""
    if points is None or len(points) == 0:
        return empty_figure(
            f"No reconstructed points for {cell_id} "
            "(the cell never reached reconstruction, or its file is missing).",
            "Reconstructed geometry",
        )
    figure = go.Figure(
        data=[
            go.Scatter3d(
                x=points[:, 0], y=points[:, 1], z=points[:, 2],
                mode="markers", marker={"size": 2},
                name=f"{len(points)} stored points",
            )
        ]
    )
    figure.update_layout(
        title=f"Reconstructed surface points — {cell_id} "
        "(stored points_mm, right-handed world frame, mm)",
        scene={
            "xaxis_title": "world X (mm, conveyor travel)",
            "yaxis_title": "world Y (mm)",
            "zaxis_title": "world Z (mm, up)",
            "aspectmode": "data",
        },
    )
    return figure
