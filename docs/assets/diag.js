/* CellTwin demo console. All content is fetched from the Python backend;
   nothing is synthesized client-side. Missing data renders as empty states. */
"use strict";

/* Diagnostics tab: preserved engineering dashboard. Helpers from ctApi.js. */
const state = { runs: [], runId: null, history: [], cellId: null, mode: "rgb", stats: null, calib: null };

/* ---------------- runs + cells ---------------- */

async function loadRuns(selectId) {
  const { runs } = await ctApi("/api/runs");
  state.runs = runs;
  const box = ct$("runList");
  if (!runs.length) {
    box.innerHTML = `<div class="empty">No completed runs yet. Press <strong>Run demonstration</strong> above to generate a fresh isolated run.</div>`;
    return;
  }
  box.innerHTML = runs.map((r) => `
    <button class="pick${r.id === state.runId ? " active" : ""}" data-run="${ctEsc(r.id)}">
      <span class="t1"><span class="mono">${ctEsc(r.id)}</span>${ctBadge(r.decisions.fail ? "fail" : r.decisions.pass ? "pass" : "inconclusive")}</span>
      <span class="t2 mono">${ctEsc(r.run_id)} &middot; seed ${ctEsc(r.seed ?? "?")} &middot; ${r.n_cells} cells</span>
    </button>`).join("");
  box.querySelectorAll("[data-run]").forEach((b) =>
    b.addEventListener("click", () => selectRun(b.dataset.run)));
  const target = selectId || (runs.some((r) => r.id === state.runId) ? state.runId : runs[0].id);
  await selectRun(target);
}

async function selectRun(runId) {
  state.runId = runId; state.cellId = null;
  document.querySelectorAll("#runList .pick").forEach((b) =>
    b.classList.toggle("active", b.dataset.run === runId));
  const [detail, stats, events] = await Promise.all([
    ctApi(`/api/runs/${encodeURIComponent(runId)}`),
    ctApi(`/api/runs/${encodeURIComponent(runId)}/stats`),
    ctApi(`/api/runs/${encodeURIComponent(runId)}/events`),
  ]);
  state.history = detail.history; state.stats = stats; state.events = events;
  try { state.calib = await ctApi(`/api/runs/${encodeURIComponent(runId)}/calibration`); }
  catch { state.calib = null; }
  renderRunHeader(detail.meta); renderCells(); renderPerf(); renderHistory(state.history);
  renderCalib(); renderEventsOverview();
  const first = state.history.length
    ? [...state.history].sort((a, b) => String(a.result.trigger_id).localeCompare(String(b.result.trigger_id)))[0]
    : null;
  if (first) await selectCell(first.result.cell_id);
  else { state.cellId = null; renderEmptyCell(); }
}

function renderRunHeader(meta) {
  const s = state.stats;
  ct$("runMeta").innerHTML = `<strong class="mono">${ctEsc(state.runId)}</strong>
    <span class="mono" style="color:var(--muted)">run ${ctEsc(meta.run_id ?? "?")} &middot; seed ${ctEsc(meta.seed ?? "?")} &middot; ${ctEsc(meta.created_utc ?? "")}</span>`;
  ct$("decisionCounts").innerHTML =
    `${ctBadge("pass")} <span class="num">${s.decisions.pass}</span> &nbsp;` +
    `${ctBadge("fail")} <span class="num">${s.decisions.fail}</span> &nbsp;` +
    `${ctBadge("inconclusive")} <span class="num">${s.decisions.inconclusive}</span>`;
  ct$("liveDot").className = "dot";
  ct$("cellCount").textContent = `— ${state.history.length} cells`;
}

function cellMatches(entry, q) {
  if (!q) return true;
  const r = entry.result;
  return [r.cell_id, r.trigger_id, r.decision, ...(r.reason_codes || [])]
    .join(" ").toLowerCase().includes(q);
}

function renderCells() {
  const q = ct$("cellFilter").value.trim().toLowerCase();
  const rows = [...state.history]
    .sort((a, b) => String(a.result.trigger_id).localeCompare(String(b.result.trigger_id)))
    .filter((e) => cellMatches(e, q));
  const box = ct$("cellList");
  if (!rows.length) {
    box.innerHTML = `<div class="empty">${state.history.length ? "No cells match the filter." : "No inspection records in this run."}</div>`;
    return;
  }
  box.innerHTML = rows.map((e) => {
    const r = e.result, m = r.measurement || {};
    return `<button class="pick${r.cell_id === state.cellId ? " active" : ""}" data-cell="${ctEsc(r.cell_id)}">
      <span class="t1"><span class="mono">${ctEsc(r.cell_id)}</span>${ctBadge(r.decision)}</span>
      <span class="t2 mono">dia ${typeof m.diameter_mm === "number" ? m.diameter_mm.toFixed(2) : "—"} &middot; h ${typeof m.height_mm === "number" ? m.height_mm.toFixed(2) : "—"} &middot; ${(r.reason_codes || []).map(ctEsc).join(", ") || "no reason"}</span>
    </button>`;
  }).join("");
  box.querySelectorAll("[data-cell]").forEach((b) =>
    b.addEventListener("click", () => selectCell(b.dataset.cell)));
}

async function selectCell(cellId) {
  state.cellId = cellId;
  document.querySelectorAll("#cellList .pick").forEach((b) =>
    b.classList.toggle("active", b.dataset.cell === cellId));
  const detail = await ctApi(`/api/runs/${encodeURIComponent(state.runId)}/cells/${encodeURIComponent(cellId)}`);
  state.detail = detail;
  renderCameras(); renderDecision(); renderMeasurements(); renderCellEvents(); renderGeometry();
}

/* ---------------- cameras ---------------- */

function renderCameras() {
  const r = state.detail.result;
  const refs = (r.inputs || {}).image_refs || {};
  const cams = Object.keys(refs).sort();
  ct$("camTitle").textContent = `Synchronized frames — ${r.cell_id}`;
  const grid = ct$("camGrid");
  if (!cams.length) {
    grid.innerHTML = `<div class="empty">This record stores no image references (acquisition never completed).</div>`;
    ct$("camCaption").textContent = "";
    return;
  }
  const run = encodeURIComponent(state.runId), cell = encodeURIComponent(r.cell_id);
  grid.innerHTML = cams.map((cam) => {
    const src = state.mode === "rgb"
      ? `/api/runs/${run}/image?ref=${encodeURIComponent(refs[cam])}`
      : state.mode === "mask"
        ? `/api/runs/${run}/mask/${cell}/${cam}`
        : `/api/runs/${run}/overlay/${cell}/${cam}`;
    return `<div class="cam"><img src="${ctUrl(src)}" alt="${ctEsc(cam)} ${ctEsc(state.mode)}"
      onerror="this.parentElement.insertAdjacentHTML('beforeend','<div class=&quot;empty&quot; style=&quot;padding:12px&quot;>No stored ${ctEsc(state.mode)} for ${ctEsc(cam)}.</div>');this.remove();">
      <div class="lbl"><span><strong>${ctEsc(cam)}</strong> &middot; ${ctEsc(state.mode)}</span><code>${ctEsc(refs[cam])}</code></div></div>`;
  }).join("");
  ct$("camCaption").innerHTML = {
    rgb: "Raw analytic renders from <code>public/</code>, addressed by the record's stored <code>inputs.image_refs</code>. Native render resolution (v1 320&times;240, v2 640&times;480), scaled to fit.",
    mask: "Vision-derived silhouettes from <code>derived/reconstruction/&lt;cell&gt;.npz</code> (the masks actually used for carving: v1 background-subtraction, v2 hysteresis). Never simulator truth masks.",
    overlay: "Stored silhouette overlaid on the raw frame: translucent fill plus a contour outline, rendered live from the same stored mask.",
  }[state.mode];
}

/* ---------------- decision / measurements / events ---------------- */

function renderDecision() {
  const r = state.detail.result, a = state.detail.action;
  const t = r.timing_ns || {};
  let margin = "not recorded";
  if (state.detail.timing_violation) margin = `invalid timestamp order (${ctEsc(state.detail.timing_violation)}) — deadline comparison not meaningful`;
  else if (Number.isInteger(t.decided_ns) && Number.isInteger(r.deadline_ns))
    margin = `${((r.deadline_ns - t.decided_ns) / 1e6).toFixed(3)} ms (positive = on time)`;
  ct$("decisionBody").innerHTML = `
    <p style="margin:0 0 6px">${ctBadge(r.decision)} &nbsp;${a ? ctBadge(a.action) : '<span class="ctBadge neutral">no action row</span>'}</p>
    <dl class="kv">
      <dt>result</dt><dd class="mono">${ctEsc(r.result_id)} / ${ctEsc(r.trigger_id)}</dd>
      <dt>reasons</dt><dd><span class="reasonchips">${(r.reason_codes || []).map((c) => `<code>${ctEsc(c)}</code>`).join(" ") || "none"}</span></dd>
      <dt>decided</dt><dd class="mono num">${ctFmtInt(t.decided_ns)} ns</dd>
      <dt>deadline</dt><dd class="mono num">${ctFmtInt(r.deadline_ns)} ns</dd>
      <dt>margin</dt><dd class="mono">${margin}</dd>
      ${a ? `<dt>actioned</dt><dd class="mono num">${ctFmtInt(a.actioned_ns)} ns &middot; ${a.on_time ? "on time" : "LATE"}</dd>` : ""}
    </dl>`;
}

function renderMeasurements() {
  const r = state.detail.result, m = r.measurement || {};
  const box = ct$("measureBody");
  if (!m || !Object.keys(m).length) {
    box.innerHTML = `<div class="empty">No measurement stored (the cell never reached metrology). Reasons: ${(r.reason_codes || []).map(ctEsc).join(", ") || "none"}.</div>`;
    return;
  }
  const uq = m.per_quantity_uncertainty_mm || {};
  const row = (label, key) => `<tr><td>${label}</td><td class="n num">${ctFmt(m[key])}</td><td class="n num">${typeof uq[key] === "number" ? "± " + uq[key].toFixed(3) : "—"}</td></tr>`;
  const feats = (m.features || []).map((f) =>
    `<tr><td>${ctEsc(f.name)}</td><td class="n num">${typeof f.value === "number" ? f.value.toFixed(3) : ctEsc(f.value ?? "—")}</td><td class="n">${f.observable ? "yes" : "no"}</td></tr>`).join("");
  const crit = Object.entries(r.criteria || {}).map(([k, c]) =>
    `${ctEsc(k)} ${ctEsc(c.nominal)}±${ctEsc(c.tolerance)}`).join(", ");
  box.innerHTML = `
    <table class="data"><thead><tr><th>quantity</th><th class="n">mm</th><th class="n">unc (k=2)</th></tr></thead>
    <tbody>${row("diameter", "diameter_mm")}${row("height", "height_mm")}${row("ovality", "ovality_mm")}</tbody></table>
    <dl class="kv" style="margin-top:8px">
      <dt>expanded unc</dt><dd class="mono num">${ctFmt(m.uncertainty_mm)} mm</dd>
      <dt>coverage</dt><dd class="mono num">${typeof m.coverage === "number" ? m.coverage.toFixed(3) : "not recorded"} (min ${ctEsc(r.min_coverage ?? "—")})</dd>
    </dl>
    ${feats ? `<table class="data" style="margin-top:8px"><thead><tr><th>feature</th><th class="n">value</th><th class="n">observable</th></tr></thead><tbody>${feats}</tbody></table>` : ""}
    <div class="caption">Criteria (mm): ${crit} (stored per-record criteria).</div>`;
}

function renderCellEvents() {
  const tr = state.detail.transitions || [];
  const a = state.detail.action;
  ct$("eventBody").innerHTML = `
    <ul class="timeline">${tr.map((t) => {
      const codes = (t.reason_codes || []).map(ctEsc).join(", ");
      return `<li><span class="st">${ctEsc(t.from_state || "start")} → ${ctEsc(t.to_state)}${codes ? `<br><span class="rs mono">${codes}</span>` : ""}</span>
      <span class="ns mono">${ctFmtInt(t.at_ns)}</span></li>`;
    }).join("") || '<li><span class="empty">No stored transitions.</span></li>'}</ul>
    ${a ? `<div class="caption">Terminal PLC action: ${ctBadge(a.action)} at <span class="mono">${ctFmtInt(a.actioned_ns)}</span> ns (${a.on_time ? "on time" : "late"}).</div>`
        : `<div class="caption">No terminal action row stored for this trigger yet.</div>`}
    <div class="caption">Virtual conveyor replay: one producer thread emits triggers with absolute deadlines; one worker owns every SQLite write. Timestamps are station ns.</div>`;
}

function renderEventsOverview() {
  // Alarms across the run are folded into the history table title count.
  const n = (state.events.alarms || []).length;
  if (n) ct$("footText").textContent = `${n} stored alarm${n === 1 ? "" : "s"} in run ${state.runId} (inconclusive results surface as warnings, never silent). All values come from stored pipeline records.`;
}

/* ---------------- performance + history ---------------- */

function renderPerf() {
  const s = state.stats;
  const labels = { acquire_ms: "acquire", reconstruct_ms: "reconstruct", measure_ms: "measure", decide_ms: "decide" };
  const order = ["acquire_ms", "reconstruct_ms", "measure_ms", "decide_ms"];
  const stages = order.filter((k) => s.stages[k]).map((k) => [k, s.stages[k]]);
  const maxP50 = Math.max(0.001, ...stages.map(([, v]) => v.p50_ms));
  ct$("perfBody").innerHTML = stages.length ? stages.map(([k, v]) => `
    <div class="bar"><span>${labels[k] || k}</span>
      <span class="track"><span class="fill" style="display:block;width:${(100 * v.p50_ms / maxP50).toFixed(1)}%"></span></span>
      <span class="v mono num">p50 ${v.p50_ms.toFixed(1)} ms</span></div>`).join("") +
    `<div class="caption">n = ${stages.map(([, v]) => v.n).join("/")} samples. Full 15-sample distributions with p95/p99 are on the <a href="${ctPage("research")}#results">research page</a>.</div>`
    : `<div class="empty">No stored stage timestamps in this run.</div>`;
}

function renderHistory(rows) {
  const box = ct$("historyTable");
  if (!rows || !rows.length) {
    box.innerHTML = `<div class="empty">No inspection records in this run.</div>`;
    return;
  }
  const ordered = [...rows].sort((a, b) => String(a.result.trigger_id).localeCompare(String(b.result.trigger_id)));
  box.innerHTML = `<table class="data"><thead><tr><th>cell</th><th>decision</th><th>reason codes</th>
    <th>action</th><th class="n">dia mm</th><th class="n">h mm</th><th class="n">decided ns</th></tr></thead><tbody>` +
    ordered.map((e) => {
      const r = e.result, m = r.measurement || {};
      return `<tr><td class="mono"><a href="#" data-goto="${ctEsc(r.cell_id)}">${ctEsc(r.cell_id)}</a></td>
        <td>${ctBadge(r.decision)}</td><td class="mono" style="font-size:11.5px">${(r.reason_codes || []).map(ctEsc).join(", ") || "none"}</td>
        <td>${e.action ? ctBadge(e.action.action) : '<span class="ctBadge neutral">none</span>'}</td>
        <td class="n num">${typeof m.diameter_mm === "number" ? m.diameter_mm.toFixed(3) : "—"}</td>
        <td class="n num">${typeof m.height_mm === "number" ? m.height_mm.toFixed(3) : "—"}</td>
        <td class="n num mono" style="font-size:11.5px">${ctFmtInt((r.timing_ns || {}).decided_ns)}</td></tr>`;
    }).join("") + `</tbody></table>`;
  box.querySelectorAll("[data-goto]").forEach((a) => a.addEventListener("click", (ev) => {
    ev.preventDefault(); selectCell(a.dataset.goto);
  }));
}

async function renderSearchResults(q) {
  const { hits } = await ctApi(`/api/search?q=${encodeURIComponent(q)}`);
  const box = ct$("historyTable");
  if (!hits.length) { box.innerHTML = `<div class="empty">No records match ${ctEsc(JSON.stringify(q))} in any run.</div>`; return; }
  box.innerHTML = `<table class="data"><thead><tr><th>run</th><th>cell</th><th>decision</th><th>reason codes</th></tr></thead><tbody>` +
    hits.map((h) => `<tr><td class="mono">${ctEsc(h.run)}</td>
      <td class="mono"><a href="#" data-run="${ctEsc(h.run)}" data-goto="${ctEsc(h.cell_id)}">${ctEsc(h.cell_id)}</a></td>
      <td>${ctBadge(h.decision)}</td><td class="mono" style="font-size:11.5px">${h.reason_codes.map(ctEsc).join(", ")}</td></tr>`).join("") +
    `</tbody></table>`;
  box.querySelectorAll("[data-goto]").forEach((a) => a.addEventListener("click", async (ev) => {
    ev.preventDefault();
    if (a.dataset.run !== state.runId) await selectRun(a.dataset.run);
    selectCell(a.dataset.goto);
  }));
}

/* ---------------- calibration ---------------- */

function renderCalib() {
  const c = state.calib, box = ct$("calibTable");
  if (!c) {
    box.innerHTML = `<div class="empty">No estimated calibration stored for this run (derived/calibration.json missing).</div>`;
    ct$("rigCaption").textContent = "";
    drawRig(null); return;
  }
  const rows = Object.entries(c.cameras || {}).sort().map(([cid, cam]) =>
    `<tr><td class="mono">${ctEsc(cid)}</td><td class="mono" style="color:${cam.status === "ok" ? "var(--pass)" : "var(--fail)"};font-weight:700">${ctEsc(cam.status)}</td>
     <td class="n num">${typeof cam.reprojection_rms_px === "number" ? cam.reprojection_rms_px.toFixed(3) : "—"}</td>
     <td class="n num">${ctEsc(cam.n_views_used ?? "—")}</td>
     <td class="mono" style="font-size:11.5px">${Object.entries(cam.per_view_rms_px || {}).map(([k, v]) => `${ctEsc(k)}:${v.toFixed(2)}`).join(" ") || "—"}</td></tr>`).join("");
  box.innerHTML = `<table class="data"><thead><tr><th>camera</th><th>status</th><th class="n">reproj RMS px</th><th class="n">views</th><th>per-view RMS px</th></tr></thead><tbody>${rows}</tbody></table>
    <div class="caption">Estimated from public checkerboard RGB only (OpenCV, zero-distortion prior). Overall status: <strong>${ctEsc(c.status)}</strong>; gate ≤ ${ctEsc(c.max_reprojection_rms_px)} px. Board reprojection error is not independent 3D error at cell height.</div>`;
  ct$("rigCaption").textContent = "Estimated camera poses in the world frame (X = conveyor travel, Z = up, mm). Drag to rotate, scroll to zoom.";
  drawRig(c);
}

/* ---------------- tiny canvas 3D ----------------
   Dependency-free orthographic point/line renderer: drag to rotate,
   wheel to zoom. Units are millimeters in the world frame. */

function makeViewer(canvas) {
  const ctx = canvas.getContext("2d");
  const view = { yaw: -0.7, pitch: 0.5, scale: 1, cx: 0, cy: 0, cz: 40,
                 points: [], lines: [], colors: null, autorotate: false };
  const W = () => canvas.width, H = () => canvas.height;
  function project(p) {
    const [x, y, z] = [p[0] - view.cx, p[1] - view.cy, p[2] - view.cz];
    const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw);
    const cp = Math.cos(view.pitch), sp = Math.sin(view.pitch);
    const x1 = x * cy - y * sy, y1 = x * sy + y * cy;
    const y2 = y1 * cp - z * sp, z2 = y1 * sp + z * cp;
    const depth = y2; // camera looks along -Y after rotation
    return [W() / 2 + x1 * view.scale, H() / 2 - z2 * view.scale, depth];
  }
  function frame() {
    ctx.fillStyle = "#101318"; ctx.fillRect(0, 0, W(), H());
    // ground grid, 20 mm
    ctx.lineWidth = 1;
    for (let g = -80; g <= 80; g += 20) {
      for (const seg of [[[g, -80, 0], [g, 80, 0]], [[-80, g, 0], [80, g, 0]]]) {
        const [ax, ay] = project(seg[0]), [bx, by] = project(seg[1]);
        ctx.strokeStyle = g === 0 ? "#2c3542" : "#1c222b";
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      }
    }
    // axes: X red-ish, Y green-ish, Z blue-ish (muted industrial)
    const ax = (p, q, c) => {
      const [ax0, ay0] = project(p), [bx0, by0] = project(q);
      ctx.strokeStyle = c; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(ax0, ay0); ctx.lineTo(bx0, by0); ctx.stroke();
      ctx.fillStyle = c; ctx.font = "11px ui-monospace, monospace";
    };
    ax([0, 0, 0], [50, 0, 0], "#c96a5e"); ax([0, 0, 0], [0, 50, 0], "#6fae7f"); ax([0, 0, 0], [0, 0, 50], "#6a8fc9");
    const [ox, oy] = project([0, 0, 0]);
    const [xx, xy] = project([56, 0, 0]), [yx, yy] = project([0, 56, 0]), [zx, zy] = project([0, 0, 56]);
    ctx.fillStyle = "#c96a5e"; ctx.fillText("X", xx, xy);
    ctx.fillStyle = "#6fae7f"; ctx.fillText("Y", yx, yy);
    ctx.fillStyle = "#6a8fc9"; ctx.fillText("Z", zx, zy);
    // line segments (frustums, boxes)
    for (const seg of view.lines) {
      const [ax0, ay0] = project(seg.a), [bx0, by0] = project(seg.b);
      ctx.strokeStyle = seg.c || "#8fa6c9"; ctx.lineWidth = seg.w || 1;
      ctx.beginPath(); ctx.moveTo(ax0, ay0); ctx.lineTo(bx0, by0); ctx.stroke();
    }
    // points, painter-sorted, height-colored
    const order = view.points.map((p, i) => i).sort((a, b) =>
      project(view.points[b])[2] - project(view.points[a])[2]);
    for (const i of order) {
      const [sx, sy, depth] = project(view.points[i]);
      if (sx < -4 || sy < -4 || sx > W() + 4 || sy > H() + 4) continue;
      ctx.fillStyle = view.colors ? view.colors[i] : "#d8b24a";
      const s = view.pointSize || 2;
      ctx.fillRect(sx - s / 2, sy - s / 2, s, s);
    }
    ctx.font = "11px ui-monospace, monospace";
    for (const lab of view.labels || []) {
      const [lx, ly] = project(lab.p);
      ctx.fillStyle = lab.c || "#d8b24a";
      ctx.fillText(lab.text, lx + 6, ly - 6);
    }
    ctx.fillStyle = "#68727e";
    ctx.fillText("world frame, mm — drag to rotate, scroll to zoom", 10, H() - 10);
    if (view.autorotate) { view.yaw += 0.008; requestAnimationFrame(frame); }
  }
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    view.yaw -= (e.clientX - drag[0]) * 0.008;
    view.pitch = Math.max(-1.4, Math.min(1.4, view.pitch + (e.clientY - drag[1]) * 0.008));
    drag = [e.clientX, e.clientY]; frame();
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.scale = Math.max(0.2, Math.min(40, view.scale * (e.deltaY < 0 ? 1.12 : 0.89)));
    frame();
  }, { passive: false });
  view.redraw = frame;
  return view;
}

const geoView = makeViewer(ct$("gl"));
const rigView = makeViewer(ct$("rig"));
rigView.scale = 0.5; rigView.cz = 150; rigView.pitch = 0.62;

function heightColor(z, zmin, zmax) {
  const t = zmax > zmin ? (z - zmin) / (zmax - zmin) : 0.5;
  // muted steel-blue → amber ramp
  const a = [110, 143, 201], b = [216, 178, 74];
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

async function renderGeometry() {
  const cell = state.detail.result.cell_id;
  ct$("geoTitle").textContent = `Reconstructed surface — ${cell}`;
  let data;
  try {
    data = await ctApi(`/api/runs/${encodeURIComponent(state.runId)}/points/${encodeURIComponent(cell)}?max=4000`);
  } catch (e) {
    ct$("geoCaption").textContent = `Point preview unavailable: ${e.message}`;
    geoView.points = []; geoView.redraw(); return;
  }
  if (!data.available || !data.points.length) {
    ct$("geoCaption").textContent = data.reason || "No reconstructed points for this cell (the cell never reached reconstruction).";
    geoView.points = []; geoView.lines = []; geoView.redraw(); return;
  }
  const pts = data.points, s = data.summary;
  geoView.points = pts;
  geoView.colors = pts.map((p) => heightColor(p[2], s.min_mm[2], s.max_mm[2]));
  geoView.cx = (s.min_mm[0] + s.max_mm[0]) / 2;
  geoView.cy = (s.min_mm[1] + s.max_mm[1]) / 2;
  geoView.cz = (s.min_mm[2] + s.max_mm[2]) / 2;
  const ext = Math.max(...s.extent_mm, 1);
  geoView.scale = Math.min(7, 340 / ext);
  geoView.pointSize = pts.length > 2500 ? 2 : 3;
  // bounding box edges
  const [x0, y0, z0] = s.min_mm, [x1, y1, z1] = s.max_mm;
  const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
  const E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  geoView.lines = E.map(([a, b]) => ({ a: c[a], b: c[b], c: "#3a4350" }));
  geoView.redraw();
  ct$("geoCaption").innerHTML = `${s.n_points} stored surface points drawn (deterministic stride preview of <code>derived/reconstruction/${ctEsc(cell)}.npz</code>).
    Bounds X [${s.min_mm[0].toFixed(1)}, ${s.max_mm[0].toFixed(1)}], Y [${s.min_mm[1].toFixed(1)}, ${s.max_mm[1].toFixed(1)}], Z [${s.min_mm[2].toFixed(1)}, ${s.max_mm[2].toFixed(1)}] mm.`;
}

function drawRig(calib) {
  rigView.points = []; rigView.lines = []; rigView.labels = [];
  if (!calib) { rigView.redraw(); return; }
  const centers = calib._centers || {};
  // station volume outline: X/Y ±40, Z 0..90 (reconstruction bounds)
  const x0 = -40, x1 = 40, y0 = -40, y1 = 40, z0 = 0, z1 = 90;
  const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
  const E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  for (const [a, b] of E) rigView.lines.push({ a: c[a], b: c[b], c: "#3a4350" });
  // belt plane hint
  for (let g = -40; g <= 40; g += 20) {
    rigView.lines.push({ a: [g, -40, 0], b: [g, 40, 0], c: "#232a34" });
    rigView.lines.push({ a: [-40, g, 0], b: [40, g, 0], c: "#232a34" });
  }
  for (const [cid, cam] of Object.entries(calib.cameras || {})) {
    const ctr = centers[cid];
    if (!ctr || cam.status !== "ok") continue;
    const C = ctr.center_mm, F = ctr.forward;
    // optical axis toward station
    const tip = [C[0] + F[0] * 120, C[1] + F[1] * 120, C[2] + F[2] * 120];
    rigView.lines.push({ a: C, b: tip, c: "#8fa6c9", w: 1.5 });
    // small camera body tripod marker
    rigView.points.push(C);
    rigView.labels.push({ p: C, text: cid, c: "#d8b24a" });
    // frustum corners from K (image corners back-projected to a plane 120 mm out)
    try {
      const K = cam.K, w = cam.image_size_px[0], h = cam.image_size_px[1];
      const R = cam.T_camera_from_world.R, t = cam.T_camera_from_world.t_mm;
      const corners = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) => {
        const d = [(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1];
        const n = Math.hypot(d[0], d[1], d[2]);
        // camera→world: p = R^T (s·d̂ − t)
        const s = 120 / n;
        const q = [s * d[0] / n - t[0], s * d[1] / n - t[1], s * d[2] / n - t[2]];
        return [R[0][0] * q[0] + R[1][0] * q[1] + R[2][0] * q[2],
                R[0][1] * q[0] + R[1][1] * q[1] + R[2][1] * q[2],
                R[0][2] * q[0] + R[1][2] * q[1] + R[2][2] * q[2]];
      });
      for (const p of corners) rigView.lines.push({ a: C, b: p, c: "#4a5a72" });
      for (let i = 0; i < 4; i++)
        rigView.lines.push({ a: corners[i], b: corners[(i + 1) % 4], c: "#4a5a72" });
    } catch { /* keep axis marker only */ }
  }
  rigView.colors = rigView.points.map(() => "#d8b24a");
  rigView.pointSize = 4;
  rigView.redraw();
}

/* ---------------- tabs, filters, jobs ---------------- */

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("active", p.id === `pane-${t.dataset.tab}`));
  if (t.dataset.tab === "geometry") geoView.redraw();
  if (t.dataset.tab === "calib") rigView.redraw();
}));
document.querySelectorAll("#exp-diag .seg button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#exp-diag .seg button").forEach((x) => x.classList.toggle("active", x === b));
  state.mode = b.dataset.mode;
  if (state.detail) renderCameras();
}));
ct$("cellFilter").addEventListener("input", renderCells);
ct$("histFilter").addEventListener("input", (e) => {
  const q = e.target.value.trim();
  if (!q) renderHistory(state.history);
  else renderSearchResults(q).catch((err) => { ct$("historyTable").innerHTML = `<div class="empty">${ctEsc(err.message)}</div>`; });
});
ct$("autoRotate").addEventListener("change", (e) => {
  geoView.autorotate = e.target.checked;
  if (geoView.autorotate) geoView.redraw();
});
ct$("resetView").addEventListener("click", () => { if (state.detail) renderGeometry(); });

let polling = null;
ct$("runDemoBtn").addEventListener("click", async () => {
  const btn = ct$("runDemoBtn");
  btn.disabled = true;
  ct$("jobBar").hidden = false;
  ct$("jobText").textContent = "Starting demo run (fresh isolated directory, ~30–60 s)…";
  try {
    const job = await ctApi("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    ct$("jobText").textContent = `Demo run ${job.run_dir} in progress — generating the seed-7 scene and inspecting 3 cells…`;
    clearInterval(polling);
    polling = setInterval(async () => {
      try {
        const st = await ctApi(`/api/jobs/${encodeURIComponent(job.job_id)}`);
        if (st.status === "done") {
          clearInterval(polling);
          ct$("jobText").textContent = `Demo run ${st.run_dir} complete.`;
          btn.disabled = false;
          await loadRuns(st.run_dir);
        } else if (st.status === "failed") {
          clearInterval(polling);
          ct$("jobText").textContent = `Demo run failed: ${(st.log || []).slice(-1)[0] || "unknown error"}`;
          btn.disabled = false;
        }
      } catch (e) { /* keep polling on transient errors */ }
    }, 2000);
  } catch (e) {
    ct$("jobText").textContent = `Could not start demo run: ${e.message}`;
    btn.disabled = false;
  }
});
ct$("jobDismiss").addEventListener("click", () => { ct$("jobBar").hidden = true; });

function renderEmptyCell() {
  for (const id of ["camGrid", "decisionBody", "measureBody", "eventBody"])
    ct$(id).innerHTML = `<div class="empty">No cell selected.</div>`;
  ct$("camCaption").textContent = ""; ct$("geoCaption").textContent = "";
  geoView.points = []; geoView.redraw();
}

function applyHash() {
  // Deep links: #geometry / #calib tabs, #overlay / #mask camera modes.
  const h = (location.hash || "").replace("#", "");
  if (["cameras", "geometry", "calib"].includes(h))
    document.querySelector(`#exp-diag .tab[data-tab="${h}"]`).click();
  if (["rgb", "mask", "overlay"].includes(h))
    document.querySelector(`#exp-diag .seg button[data-mode="${h}"]`).click();
}

loadRuns().then(applyHash).catch((e) => {
  ct$("runList").innerHTML = `<div class="empty">Failed to load runs: ${ctEsc(e.message)}</div>`;
});
window.addEventListener("hashchange", applyHash);
