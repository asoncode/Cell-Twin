/* Inspection tab: focused single-cell visualization. Stage strip walks the
   physical cell -> captures -> masks -> reconstruction -> measured geometry
   -> uncertainty -> decision chain. Everything shown is a recorded artifact. */
"use strict";

const IN = { runId: null, cellId: null, detail: null, mode: "rgb", points: null, summary: null };

async function inLoadRuns(selectRun, selectCell) {
  const { runs } = await ctApi("/api/runs");
  const rs = ct$("inRun");
  rs.innerHTML = runs.map((r) =>
    `<option value="${ctEsc(r.id)}">${ctEsc(r.id)} (${r.n_cells} cells)</option>`).join("");
  IN.runId = selectRun || (runs[0] || {}).id || null;
  if (!IN.runId) return;
  rs.value = IN.runId;
  await inLoadCells(selectCell);
}
async function inLoadCells(selectCell) {
  const d = await ctApi("/api/runs/" + encodeURIComponent(IN.runId));
  const rows = [...d.history].sort((a, b) =>
    String(a.result.trigger_id).localeCompare(String(b.result.trigger_id)));
  const cs = ct$("inCell");
  cs.innerHTML = rows.map((e) =>
    `<option value="${ctEsc(e.result.cell_id)}">${ctEsc(e.result.cell_id)} — ${ctEsc(e.result.decision)}</option>`).join("");
  const measured = rows.find((e) => typeof ((e.result.measurement || {}).diameter_mm) === "number");
  IN.cellId = (selectCell && rows.some((e) => e.result.cell_id === selectCell))
    ? selectCell : ((measured || rows[0] || {}).result || {}).cell_id || null;
  if (!IN.cellId) return;
  cs.value = IN.cellId;
  await inSelectCell(IN.cellId);
}
async function inSelectCell(cellId) {
  IN.cellId = cellId;
  IN.detail = await ctApi("/api/runs/" + encodeURIComponent(IN.runId) +
    "/cells/" + encodeURIComponent(cellId));
  IN.points = null; IN.summary = null;
  try {
    const p = await ctApi("/api/runs/" + encodeURIComponent(IN.runId) +
      "/points/" + encodeURIComponent(cellId) + "?max=4000");
    if (p.available) { IN.points = p.points; IN.summary = p.summary; }
  } catch { /* no reconstruction */ }
  inRenderAll();
}

const STAGES = [
  ["physical", "Cell"],
  ["captures", "Captures"],
  ["masks", "Masks"],
  ["recon", "Reconstruction"],
  ["measured", "Measured"],
  ["unc", "Uncertainty"],
  ["decision", "Decision"],
];
function inRenderStages(active) {
  const r = IN.detail.result, m = r.measurement || {};
  const failedRecon = !IN.points;
  ct$("inStages").innerHTML = STAGES.map(([k, label]) => {
    let cls = "";
    if (k === active) cls = "active";
    else if ((k === "recon" || k === "measured" || k === "unc") && failedRecon && k === "recon") cls = "failed";
    else if (k === "measured" && !m.diameter_mm) cls = "failed";
    else cls = "done";
    return `<button data-stage="${k}" class="${cls}">${ctEsc(label)}</button>`;
  }).join("");
  ct$("inStages").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => inGotoStage(b.dataset.stage)));
}
function flash(el) {
  el.style.transition = "none";
  el.style.boxShadow = "0 0 0 2px #d8b24a";
  setTimeout(() => { el.style.transition = "box-shadow 0.6s"; el.style.boxShadow = "none"; }, 60);
}
function inGotoStage(k) {
  inRenderStages(k);
  const setMode = (m) => {
    IN.mode = m;
    ct$("inModeSeg").querySelectorAll("button").forEach((x) =>
      x.classList.toggle("active", x.dataset.mode === m));
    inRenderCams();
  };
  if (k === "captures") { setMode("rgb"); flash(ct$("inCamGrid")); }
  else if (k === "masks") { setMode("mask"); flash(ct$("inCamGrid")); }
  else if (k === "recon") { ct$("inDims").checked = false; inDrawGeo(); flash(ct$("inGl")); }
  else if (k === "measured") { ct$("inDims").checked = true; ct$("inUnc").checked = false; inDrawGeo(); flash(ct$("inGl")); }
  else if (k === "unc") { ct$("inDims").checked = true; ct$("inUnc").checked = true; inDrawGeo(); flash(ct$("inGl")); }
  else if (k === "decision") { flash(ct$("inDecision")); }
  else if (k === "physical") { setMode("rgb"); flash(ct$("inCamGrid")); }
}

function inRenderCams() {
  const r = IN.detail.result;
  const refs = (r.inputs || {}).image_refs || {};
  const cams = Object.keys(refs).sort();
  ct$("inTitle").textContent = `Cell ${r.cell_id} — ${IN.mode === "rgb" ? "recorded captures" : IN.mode === "mask" ? "stored segmentation masks" : "silhouette overlays"}`;
  const run = encodeURIComponent(IN.runId), cell = encodeURIComponent(r.cell_id);
  ct$("inCamGrid").innerHTML = cams.length ? cams.map((cam) => {
    const src = IN.mode === "rgb"
      ? `/api/runs/${run}/image?ref=${encodeURIComponent(refs[cam])}`
      : IN.mode === "mask" ? `/api/runs/${run}/mask/${cell}/${cam}` : `/api/runs/${run}/overlay/${cell}/${cam}`;
    return `<div class="cam"><img src="${ctUrl(src)}" alt="${ctEsc(cam)}" onerror="this.parentElement.insertAdjacentHTML('beforeend','<div class=&quot;empty&quot; style=&quot;padding:12px&quot;>No stored ${ctEsc(IN.mode)} for ${ctEsc(cam)}.</div>');this.remove();">
      <div class="lbl"><span><strong>${ctEsc(cam)}</strong></span><code>${ctEsc(refs[cam])}</code></div></div>`;
  }).join("") : `<div class="empty">This record stores no image references.</div>`;
  ct$("inCamCap").innerHTML = {
    rgb: "Raw analytic frames from <code>public/</code> at native render resolution (v1 320×240, v2 640×480). Cell bodies are nominal dia46×h80 geometry renders.",
    mask: "Vision-derived silhouettes from <code>derived/reconstruction/*.npz</code> — the masks the hull actually carved. Never simulator truth masks.",
    overlay: "Stored silhouette overlaid on the raw frame (translucent fill + contour).",
  }[IN.mode];
}

function inRenderSide() {
  const r = IN.detail.result, a = IN.detail.action, m = r.measurement || {};
  ct$("inDecision").innerHTML = `<p style="margin:0 0 6px">${ctBadge(r.decision)} ${a ? ctBadge(a.action) : ""}</p>
    <dl class="kv"><dt>reasons</dt><dd><span class="reasonchips">${(r.reason_codes || []).map((c) => `<code>${ctEsc(c)}</code>`).join(" ") || "none"}</span></dd>
    <dt>result</dt><dd class="mono">${ctEsc(r.result_id)}</dd>
    <dt>PLC</dt><dd class="mono">${a ? `${ctEsc(a.action)} · ${a.on_time ? "on time" : "LATE"}` : "no action row"}</dd></dl>
    <div class="caption">Inconclusive decisions and all error paths map to <strong>hold</strong> — the cell is diverted to quarantine in the Workcell view — never to silent pass or continue.</div>`;
  const box = ct$("inMeasure");
  if (!m || !Object.keys(m).length) {
    box.innerHTML = `<div class="empty">No measurement stored (never reached metrology). Reasons: ${(r.reason_codes || []).map(ctEsc).join(", ")}.</div>`;
    return;
  }
  const uq = m.per_quantity_uncertainty_mm || {};
  const row = (label, key) => `<tr><td>${label}</td><td class="n num">${ctFmt(m[key])}</td><td class="n num">${typeof uq[key] === "number" ? "± " + uq[key].toFixed(3) : "—"}</td></tr>`;
  const feats = (m.features || []).map((f) =>
    `<tr><td>${ctEsc(f.name)}</td><td class="n num">${typeof f.value === "number" ? f.value.toFixed(3) : ctEsc(f.value ?? "—")}</td><td class="n">${f.observable ? "yes" : "no"}</td></tr>`).join("");
  box.innerHTML = `<table class="data"><thead><tr><th>quantity</th><th class="n">mm</th><th class="n">unc (k=2)</th></tr></thead>
    <tbody>${row("diameter", "diameter_mm")}${row("height", "height_mm")}${row("ovality", "ovality_mm")}</tbody></table>
    ${feats ? `<table class="data" style="margin-top:8px"><thead><tr><th>feature</th><th class="n">value</th><th class="n">observable</th></tr></thead><tbody>${feats}</tbody></table>` : ""}
    <dl class="kv" style="margin-top:8px"><dt>expanded unc</dt><dd class="mono num">${ctFmt(m.uncertainty_mm)} mm</dd>
    <dt>coverage</dt><dd class="mono num">${typeof m.coverage === "number" ? m.coverage.toFixed(3) : "not recorded"} (min ${ctEsc(r.min_coverage ?? "—")})</dd></dl>`;
}

/* ---- 3D point viewer with engineering dimension annotations ---- */

const inView = { yaw: -0.7, pitch: 0.5, scale: 3, cx: 0, cy: 0, cz: 40 };
function inDrawGeo() {
  const cv = ct$("inGl"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const pts = IN.points, s = IN.summary, m = (IN.detail.result.measurement || {});
  ctx.fillStyle = "#101318"; ctx.fillRect(0, 0, W, H);
  if (!pts || !pts.length) {
    ctx.fillStyle = "#68727e"; ctx.font = "13px -apple-system, sans-serif"; ctx.textAlign = "center";
    ctx.fillText("No reconstructed points — " + ((IN.detail.result.reason_codes || []).join(", ") || "stage never reached"), W / 2, H / 2);
    ctx.fillText("Failed stages leave gaps, never fabricated geometry.", W / 2, H / 2 + 22);
    ct$("inGeoCap").textContent = "";
    return;
  }
  if (!inView.init) {
    inView.cx = (s.min_mm[0] + s.max_mm[0]) / 2;
    inView.cy = (s.min_mm[1] + s.max_mm[1]) / 2;
    inView.cz = (s.min_mm[2] + s.max_mm[2]) / 2;
    inView.scale = Math.min(6, 300 / Math.max(...s.extent_mm, 1));
    inView.init = true;
  }
  const P = (p) => {
    const [x, y, z] = [p[0] - inView.cx, p[1] - inView.cy, p[2] - inView.cz];
    const cy = Math.cos(inView.yaw), sy = Math.sin(inView.yaw);
    const cp = Math.cos(inView.pitch), sp = Math.sin(inView.pitch);
    const x1 = x * cy - y * sy, y1 = x * sy + y * cy;
    return [W / 2 + x1 * inView.scale, H / 2 - (y1 * sp + z * cp) * inView.scale, y1 * cp - z * sp];
  };
  const order = pts.map((_, i) => i).sort((a, b) => P(pts[b])[2] - P(pts[a])[2]);
  for (const i of order) {
    const [sx, sy] = P(pts[i]);
    if (sx < 0 || sy < 0 || sx > W || sy > H) continue;
    const t = (pts[i][2] - s.min_mm[2]) / Math.max(0.001, s.max_mm[2] - s.min_mm[2]);
    ctx.fillStyle = `rgb(${Math.round(110 + 106 * t)},${Math.round(143 + 35 * t)},${Math.round(201 - 127 * t)})`;
    ctx.fillRect(sx - 1, sy - 1, 2, 2);
  }
  // measured dimension lines (recorded values, not the nominal body)
  if (ct$("inDims").checked && typeof m.diameter_mm === "number") {
    const dia = m.diameter_mm, h = typeof m.height_mm === "number" ? m.height_mm : s.extent_mm[2];
    const zc = inView.cz, yTop = inView.cy;
    const seg = (a, b) => { const [ax, ay] = P(a), [bx, by] = P(b);
      ctx.strokeStyle = "#ffd97a"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke(); };
    seg([inView.cx - dia / 2, yTop + 6, zc + h / 2], [inView.cx + dia / 2, yTop + 6, zc + h / 2]);
    const hx = inView.cx + dia / 2 + 8;
    seg([hx, yTop + 6, zc - h / 2], [hx, yTop + 6, zc + h / 2]);
    ctx.fillStyle = "#ffd97a"; ctx.font = "12px ui-monospace, monospace"; ctx.textAlign = "left";
    const [dx, dy] = P([inView.cx, yTop + 6, zc + h / 2]);
    ctx.fillText(`dia ${dia.toFixed(2)}`, dx + 6, dy - 4);
    const [ex, ey] = P([hx, yTop + 6, zc]);
    ctx.fillText(`h ${h.toFixed(2)}`, ex + 6, ey);
    if (ct$("inUnc").checked) {
      const uq = m.per_quantity_uncertainty_mm || {};
      ctx.fillStyle = "#8fa6c9";
      if (typeof uq.diameter_mm === "number") ctx.fillText(`±${uq.diameter_mm.toFixed(2)} (k=2)`, dx + 6, dy + 12);
      if (typeof uq.height_mm === "number") ctx.fillText(`±${uq.height_mm.toFixed(2)} (k=2)`, ex + 6, ey + 14);
      if (typeof m.coverage === "number") {
        ctx.fillStyle = "#68727e";
        ctx.fillText(`coverage ${m.coverage.toFixed(3)} (min ${IN.detail.result.min_coverage})`, 12, H - 26);
      }
    }
  }
  ctx.fillStyle = "#68727e"; ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "left";
  ctx.fillText(`world frame, mm — ${s.n_points} stored points — drag to rotate, scroll to zoom`, 10, H - 10);
  ct$("inGeoTitle").textContent = `Reconstructed surface — ${IN.cellId}`;
  ct$("inGeoCap").textContent = `Stored points_mm with recorded measurement overlaid as dimension lines. Extent ${s.extent_mm.map((v) => v.toFixed(1)).join(" × ")} mm.`;
}
(function inControls() {
  const cv = ct$("inGl");
  let drag = null;
  cv.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", (e) => {
    if (!drag) return;
    inView.yaw -= (e.clientX - drag[0]) * 0.008;
    inView.pitch = Math.max(-1.4, Math.min(1.4, inView.pitch + (e.clientY - drag[1]) * 0.008));
    drag = [e.clientX, e.clientY]; inDrawGeo();
  });
  cv.addEventListener("pointerup", () => { drag = null; });
  cv.addEventListener("wheel", (e) => {
    e.preventDefault();
    inView.scale = Math.max(0.3, Math.min(30, inView.scale * (e.deltaY < 0 ? 1.12 : 0.89)));
    inDrawGeo();
  }, { passive: false });
})();

function inRenderAll() {
  inView.init = false;
  inRenderStages("captures");
  inRenderCams();
  inRenderSide();
  inDrawGeo();
}
ct$("inRun").addEventListener("change", (e) => inLoadCells());
ct$("inCell").addEventListener("change", (e) => inSelectCell(e.target.value));
ct$("inModeSeg").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
  ct$("inModeSeg").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
  IN.mode = b.dataset.mode; inRenderCams();
}));
ct$("inDims").addEventListener("change", inDrawGeo);
ct$("inUnc").addEventListener("change", inDrawGeo);

/* opened from the simulation cell card */
window.ctInspectOpen = async function (runId, cellId) {
  if (runId !== IN.runId) await inLoadRuns(runId, cellId);
  else if (cellId !== IN.cellId) { ct$("inCell").value = cellId; await inSelectCell(cellId); }
};
inLoadRuns();
