/* Research microsite. Tables and charts render from /api/research
   (checked-in docs/research + docs/benchmarks logs); figures load live
   pipeline imagery from the figure run. No value is hardcoded. */
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const f3 = (v) => (typeof v === "number" && isFinite(v) ? v.toFixed(3) : "unavailable");

async function api(path) {
  const res = await fetch(ctUrl(path));
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `request failed: ${res.status}`);
  return data;
}

function bar(label, value, max, text, cls) {
  return `<div class="chartbar"><span>${esc(label)}</span>
    <span class="track"><span class="fill ${cls || ""}" style="display:block;width:${(100 * value / max).toFixed(1)}%"></span></span>
    <span class="v mono">${esc(text)}</span></div>`;
}

async function main() {
  const bundle = await api("/api/research");
  const study = bundle.study, base = bundle.baseline, leaf = bundle.leaf;
  const figRun = bundle.figure_run;

  /* ---- live figures from the figure run ---- */
  if (figRun) {
    const stats = await api(`/api/runs/${encodeURIComponent(figRun)}/stats`);
    const hero = stats.cells.find((c) => typeof c.diameter_mm === "number") || stats.cells[0];
    if (hero) {
      const detail = await api(`/api/runs/${encodeURIComponent(figRun)}/cells/${encodeURIComponent(hero.cell_id)}`);
      const refs = (detail.result.inputs || {}).image_refs || {};
      const run = encodeURIComponent(figRun);
      $("heroGrid").innerHTML = Object.keys(refs).sort().map((cam) =>
        `<figure class="fig"><div class="flabel">${esc(cam)}</div>
         <img class="pix" src="${ctUrl(`/api/runs/${run}/image?ref=${encodeURIComponent(refs[cam])}`)}" alt="${esc(cam)} view"></figure>`).join("");
      $("heroCap").textContent = `Run ${figRun}, ${hero.cell_id} — decision ${detail.result.decision}${(detail.result.reason_codes || []).length ? ` (${detail.result.reason_codes.join(", ")})` : ""}.`;
      const cam0 = "cam0";
      $("segRow").innerHTML =
        `<figure class="fig"><div class="flabel">raw frame · ${esc(cam0)}</div>
          <img class="pix" src="${ctUrl(`/api/runs/${run}/image?ref=${encodeURIComponent(refs[cam0])}`)}" alt="raw frame"></figure>
         <figure class="fig"><div class="flabel">stored silhouette overlay</div>
          <img class="pix" src="${ctUrl(`/api/runs/${run}/overlay/${encodeURIComponent(hero.cell_id)}/${cam0}`)}" alt="segmentation overlay"></figure>`;
      $("segCap").textContent = `Run ${figRun}, ${hero.cell_id}, cam0.`;
      drawHull(run, hero.cell_id);
      renderDemoDecisions(stats, figRun);
    }
    try {
      const calib = await api(`/api/runs/${encodeURIComponent(figRun)}/calibration`);
      const caps = calib.source_captures || [];
      const ref = caps[0], tilted = caps[3] || caps[caps.length - 1];
      const run = encodeURIComponent(figRun);
      $("calibRow").innerHTML =
        `<figure class="fig"><div class="flabel">reference · ${esc(ref)} · cam0</div>
          <img class="pix" src="${ctUrl(`/api/runs/${run}/image?ref=${encodeURIComponent("calibration/" + ref + "/cam0.png")}`)}" alt="reference board"></figure>
         <figure class="fig"><div class="flabel">raised/tilted · ${esc(tilted)} · cam0</div>
          <img class="pix" src="${ctUrl(`/api/runs/${run}/image?ref=${encodeURIComponent("calibration/" + tilted + "/cam0.png")}`)}" alt="tilted board"></figure>`;
      $("calibCap").textContent = `Run ${figRun}; calibration status ${calib.status}.`;
      const rows = Object.entries(calib.cameras || {}).sort().map(([cid, cam]) =>
        `<tr><td class="mono">${esc(cid)}</td><td class="n num">${f3(cam.reprojection_rms_px)}</td>
         <td class="n num">${esc(cam.n_views_used ?? "—")}</td></tr>`).join("");
      $("calibTableLive").innerHTML = `<div class="tablewrap"><table class="data">
        <thead><tr><th>camera</th><th class="n">reprojection RMS (px)</th><th class="n">views used</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
        <p class="tabcap"><strong>Table 2.</strong> Estimated per-camera calibration quality for run
        <span class="mono">${esc(figRun)}</span> (gate &le; ${esc(calib.max_reprojection_rms_px)} px).</p>`;
    } catch { /* calibration figure stays empty with caption */ }
    $("figRunNote").textContent = `Figures 1, 3–5 show run ${figRun}.`;
  }

  renderStudyTables(study);
  if (bundle.study2) renderStudy2(bundle.study2);
  renderBench(base);
  renderLeaf(leaf);
}

function renderStudy2(s2) {
  const arms = s2.arms || {};
  const qrow = (arm, q) => {
    const m = (arm.mae_mm || {})[q];
    return `<td class="n num">${typeof m === "number" ? m.toFixed(4) : "—"}</td>`;
  };
  const cov = (arm, q) => {
    const c = (arm.coverage || {})[q];
    return typeof c === "number" ? c.toFixed(3) : "—";
  };
  const order = [["v1_320_std", "v1 @320, standard (baseline)"],
    ["v1_320_ext", "v1 @320, extended"], ["v1_640_std", "v1 @640 (resolution ablation)"],
    ["v2_640_std", "v2 @640, standard"], ["v2_640_ext", "v2 @640, extended"]];
  const rows = order.map(([key, label]) => {
    const a = arms[key] || {};
    return `<tr><td>${label}</td>${qrow(a, "diameter_mm")}${qrow(a, "height_mm")}${qrow(a, "ovality_mm")}${qrow(a, "bulge_max_mm")}
      <td class="n num">${esc(a.nominal_acceptance ?? "—")}</td>
      <td class="n num">${esc(a.observable_defect_detection ?? "—")}</td></tr>`;
  }).join("");
  const t = (s2.targets_vs_achieved || {});
  const v2e = arms.v2_640_ext || {}, v2s = arms.v2_640_std || {};
  $("study2Tables").innerHTML = `
    <div class="tablewrap"><table class="data">
      <thead><tr><th>arm (held-out seeds ${esc((s2.executed_seeds || []).join(", "))})</th>
      <th class="n">dia MAE</th><th class="n">h MAE</th><th class="n">ov MAE</th><th class="n">bulge MAE</th>
      <th class="n">nominal</th><th class="n">defect det.</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <p class="tabcap"><strong>Table 4b.</strong> Protocol 2.0 held-out results (mm; decisions at
    &plusmn;0.15 mm). v2 standard+extended: nominal acceptance
    <strong>${esc(t.nominal_acceptance ? t.nominal_acceptance.achieved : "?")}</strong>,
    observable-defect detection
    <strong>${esc(t.defect_detection_observable ? t.defect_detection_observable.achieved : "?")}</strong>,
    ${esc(s2.false_acceptance_beyond_tolerance_passed)}. Coverage (v2 std): diameter
    ${cov(v2s, "diameter_mm")}, height ${cov(v2s, "height_mm")}, ovality
    ${cov(v2s, "ovality_mm")}, bulge ${cov(v2s, "bulge_max_mm")}; extended:
    ${cov(v2e, "diameter_mm")}/${cov(v2e, "height_mm")}/${cov(v2e, "ovality_mm")}/${cov(v2e, "bulge_max_mm")}.
    Extended-kind detail: diameter_small 2&times;pass (conforming), borderlines hold,
    dents pass-with-scope (unobservable by physics, counted separately).</p>`;
  $("study2Charts").innerHTML =
    `<div class="flabel">diameter MAE by arm (mm, held-out)</div>` +
    order.map(([key, label]) => {
      const m = ((arms[key] || {}).mae_mm || {}).diameter_mm;
      return typeof m === "number" ? bar(label, m, 0.25, m.toFixed(4), key.startsWith("v2") ? "" : "warn") : "";
    }).join("") +
    `<div class="flabel" style="margin-top:14px">height MAE by arm (mm, held-out)</div>` +
    order.map(([key, label]) => {
      const m = ((arms[key] || {}).mae_mm || {}).height_mm;
      return typeof m === "number" ? bar(label, m, 2.0, m.toFixed(4), key.startsWith("v2") ? "" : "warn") : "";
    }).join("") +
    `<div class="legend"><span>v1@640 produced zero measurements (v1 cannot run at 640px): resolution alone is not the fix.</span></div>`;
}

function renderDemoDecisions(stats, figRun) {
  const rows = stats.cells.map((c) =>
    `<tr><td class="mono">${esc(c.cell_id)}</td><td>${esc(c.decision)}</td>
     <td class="mono" style="font-size:12px">${c.reason_codes.map(esc).join(", ")}</td>
     <td class="n num">${typeof c.diameter_mm === "number" ? c.diameter_mm.toFixed(3) : "—"}</td>
     <td class="n num">${typeof c.height_mm === "number" ? c.height_mm.toFixed(3) : "—"}</td></tr>`).join("");
  const n = stats.cells.length;
  const count = (d) => stats.cells.filter((c) => c.decision === d).length;
  $("demoDecisions").innerHTML = `<div class="tablewrap"><table class="data">
    <thead><tr><th>cell</th><th>decision</th><th>reason codes</th><th class="n">dia mm</th><th class="n">h mm</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="tabcap"><strong>Table 3.</strong> Demonstration run <span class="mono">${esc(figRun)}</span>
    (seed ${esc(stats.meta.seed)}): ${n} cells — ${count("pass")} pass, ${count("fail")} fail,
    ${count("inconclusive")} inconclusive. Missing measurements are cells
    that never reached metrology — shown as gaps, never zeros.</p>`;
}

/* ---- study tables + charts from the checked-in log ---- */

function maeCell(summary, qty) {
  const m = ((summary.methods || {}).ray_metrology || {})[qty] || {};
  if (!m.available) return `<td class="n num">0/${m.missing ?? "?"} — unavailable</td>`;
  return `<td class="n num">${m.available}/${m.available + m.missing} &middot; MAE ${f3(m.mae_mm)}</td>`;
}

function renderStudyTables(study) {
  const arm = study.strata.arm, light = study.strata.light_scale;
  const armRows = [["reference", "Reference, 1 mm voxels"], ["coarse_voxels", "Coarse, 2 mm voxels"], ["missing_view", "Missing camera"]]
    .map(([key, label]) => {
      const s = arm[key];
      return `<tr><td>${label}</td><td class="n num">${s.attempted}</td>${maeCell(s, "diameter_mm")}${maeCell(s, "height_mm")}</tr>`;
    }).join("");
  const lightRows = ["0.7", "1.0", "1.3"].map((L) => {
    const s = light[L];
    return `<tr><td class="num">light ${L} (reference arm)</td><td class="n num">${s.attempted}</td>${maeCell(s, "diameter_mm")}${maeCell(s, "height_mm")}</tr>`;
  }).join("");
  $("studyTables").innerHTML = `
    <div class="tablewrap"><table class="data">
      <thead><tr><th>treatment</th><th class="n">attempted</th><th class="n">diameter avail / MAE (mm)</th><th class="n">height avail / MAE (mm)</th></tr></thead>
      <tbody>${armRows}${lightRows}</tbody></table></div>
    <p class="tabcap"><strong>Table 4.</strong> Reference MAE is conditional on successful segmentation
    (21/36 attempts). Light 0.7 and missing-view arms produced zero measurements; all decisions
    inconclusive. Environment: Python ${esc(study.environment.python)}, NumPy ${esc(study.environment.numpy)},
    OpenCV ${esc(study.environment.opencv)}, ${esc(study.environment.platform)}.</p>
    <div id="methodTable"></div>`;

  // Method comparison on the same 21 successful reference attempts, computed
  // here from per-attempt records (not hardcoded).
  const ref = study.records.filter((r) => r.arm === "reference");
  const ok = ref.filter((r) => r.predictions.ray_metrology.diameter_mm !== null);
  const mae = (method, qty) => {
    const errs = ok.map((r) => Math.abs(r.errors[method][qty].error_mm));
    return errs.reduce((a, b) => a + b, 0) / errs.length;
  };
  const mrows = [["nominal_prior", "Nominal prior (observation-free)"], ["hull_aabb", "Hull bounding box (naive)"], ["ray_metrology", "Ray metrology (production)"]]
    .map(([m, label]) => `<tr><td>${label}</td><td class="n num">${f3(mae(m, "diameter_mm"))}</td><td class="n num">${f3(mae(m, "height_mm"))}</td></tr>`).join("");
  $("methodTable").innerHTML = `<div class="tablewrap"><table class="data">
    <thead><tr><th>method</th><th class="n">diameter MAE (mm)</th><th class="n">height MAE (mm)</th></tr></thead>
    <tbody>${mrows}</tbody></table></div>
    <p class="tabcap"><strong>Table 5.</strong> Same ${ok.length} successful reference attempts for all
    methods. The nominal prior ignores observations entirely; the bounding-box baseline
    overestimates grossly; ray metrology reduces geometric error but keeps wide uncertainty —
    hence inconclusive decisions throughout.</p>`;

  // Charts: availability by light (reference arm) + diameter MAE by method.
  const avail = (L) => ref.filter((r) => String(r.light_scale) === L && r.predictions.ray_metrology.diameter_mm !== null).length;
  const denom = (L) => ref.filter((r) => String(r.light_scale) === L).length;
  $("studyCharts").innerHTML =
    `<div class="flabel">measurement availability by light scale (reference arm, n=${ref.length})</div>` +
    ["0.7", "1.0", "1.3"].map((L) => bar(`light ${L}`, avail(L), denom(L) || 1, `${avail(L)}/${denom(L)}`, avail(L) === 0 ? "warn" : "")).join("") +
    `<div class="flabel" style="margin-top:14px">diameter MAE by method (same ${ok.length} successful attempts, mm)</div>` +
    bar("nominal prior", mae("nominal_prior", "diameter_mm"), 15, mae("nominal_prior", "diameter_mm").toFixed(3), "alt") +
    bar("hull bbox", mae("hull_aabb", "diameter_mm"), 15, mae("hull_aabb", "diameter_mm").toFixed(3), "warn") +
    bar("ray metrology", mae("ray_metrology", "diameter_mm"), 15, mae("ray_metrology", "diameter_mm").toFixed(3), "") +
    `<div class="legend"><span>A nominal prior can score low error in this narrowly nominal population while ignoring observations and defects.</span></div>`;
}

function renderBench(base) {
  const order = [["acquisition", "Acquisition"], ["reconstruction", "Reconstruction (incl. queue overhead)"],
    ["measurement", "Measurement (incl. persistence)"], ["decision", "Decision"], ["action", "Controller action"],
    ["trigger_to_action", "Trigger to action"]];
  const rows = order.map(([key, label]) => {
    const d = (base.stage_distributions || {})[key] || {};
    return `<tr><td>${label}</td><td class="n num">${d.count ?? "—"}</td><td class="n num">${f3(d.p50_ms)}</td>
      <td class="n num">${f3(d.p95_ms)}</td><td class="n num">${f3(d.p99_ms)}</td></tr>`;
  }).join("");
  const troughput = base.throughput_cells_per_s;
  const rss = base.peak_process_rss_bytes;
  $("benchTable").innerHTML = `<div class="tablewrap"><table class="data">
    <thead><tr><th>stage</th><th class="n">n</th><th class="n">p50 ms</th><th class="n">p95 ms</th><th class="n">p99 ms</th></tr></thead>
    <tbody>${rows}</tbody></table></div>
    <p class="tabcap"><strong>Table 6.</strong> Wall throughput
    <strong>${typeof troughput === "number" ? troughput.toFixed(3) : "?"} terminal cells/s</strong>
    (scheduled 3-cell replay rate incl. waits, I/O, thread lifecycle — not saturation throughput);
    process peak RSS <strong>${typeof rss === "number" ? (rss / 1048576).toFixed(1) : "?"} MiB</strong>
    incl. generation, calibration, and profiling. Failed stages have missing timestamps, not zero
    latency. Fifteen observations are insufficient for rare-tail claims; p95/p99 are empirical
    quantiles of this small workload. No real-time guarantees.</p>`;
}

function renderLeaf(leaf) {
  const lat = leaf.latency || {};
  const py = lat.python || {}, nat = lat.native || {};
  $("leafNote").innerHTML = `<div class="tablewrap"><table class="data">
    <thead><tr><th>path</th><th class="n">p50 ms</th><th class="n">p95 ms</th><th class="n">points/s</th></tr></thead>
    <tbody>
    <tr><td>NumPy reference</td><td class="n num">${f3(py.p50_ms)}</td><td class="n num">${f3(py.p95_ms)}</td>
      <td class="n num">${typeof (leaf.points_per_s || {}).python === "number" ? Math.round(leaf.points_per_s.python).toLocaleString("en-US") : "—"}</td></tr>
    <tr><td>Optional C++ leaf</td><td class="n num">${f3(nat.p50_ms)}</td><td class="n num">${f3(nat.p95_ms)}</td>
      <td class="n num">${typeof (leaf.points_per_s || {}).native === "number" ? Math.round(leaf.points_per_s.native).toLocaleString("en-US") : "—"}</td></tr>
    </tbody></table></div>
    <p class="tabcap"><strong>Table 7.</strong> One stateless pinhole carving primitive on a
    ${typeof leaf.points === "number" ? leaf.points.toLocaleString("en-US") : "?"}-point grid,
    ${esc(leaf.views)} observation-derived silhouettes, exact boolean parity after every call
    (30 timed calls per path, alternating order). This establishes only this standalone
    comparison — the core remains Python/NumPy and compiler-free
    (<code>native_used=false</code>).</p>`;
}

/* ---- small dependency-free 3D hull viewer (shared idea with demo.js) ---- */

async function drawHull(run, cellId) {
  const canvas = $("hullCanvas"), ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  let data;
  try {
    data = await api(`/api/runs/${run}/points/${encodeURIComponent(cellId)}?max=2500`);
  } catch { $("hullCap").textContent = "Point preview unavailable."; return; }
  if (!data.available) { $("hullCap").textContent = data.reason || "No reconstruction for this cell."; return; }
  const pts = data.points, s = data.summary;
  const cx = (s.min_mm[0] + s.max_mm[0]) / 2, cy = (s.min_mm[1] + s.max_mm[1]) / 2, cz = (s.min_mm[2] + s.max_mm[2]) / 2;
  const view = { yaw: -0.7, pitch: 0.5, scale: Math.min(6, 300 / Math.max(...s.extent_mm, 1)) };
  const col = (z) => {
    const t = (z - s.min_mm[2]) / Math.max(0.001, s.max_mm[2] - s.min_mm[2]);
    return `rgb(${Math.round(110 + 106 * t)},${Math.round(143 + 35 * t)},${Math.round(201 - 127 * t)})`;
  };
  function proj(p) {
    const [x, y, z] = [p[0] - cx, p[1] - cy, p[2] - cz];
    const cyv = Math.cos(view.yaw), syv = Math.sin(view.yaw);
    const cpv = Math.cos(view.pitch), spv = Math.sin(view.pitch);
    const x1 = x * cyv - y * syv, y1 = x * syv + y * cyv;
    const y2 = y1 * cpv - z * spv, z2 = y1 * spv + z * cpv;
    return [W / 2 + x1 * view.scale, H / 2 - z2 * view.scale, y2];
  }
  function frame() {
    ctx.fillStyle = "#101318"; ctx.fillRect(0, 0, W, H);
    const order = pts.map((_, i) => i).sort((a, b) => proj(pts[b])[2] - proj(pts[a])[2]);
    for (const i of order) {
      const [sx, sy] = proj(pts[i]);
      ctx.fillStyle = col(pts[i][2]);
      ctx.fillRect(sx - 1, sy - 1, 2, 2);
    }
    ctx.fillStyle = "#68727e"; ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(`world frame, mm — ${s.n_points} stored points — drag to rotate, scroll to zoom`, 10, H - 10);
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
    view.scale = Math.max(0.3, Math.min(30, view.scale * (e.deltaY < 0 ? 1.12 : 0.89)));
    frame();
  }, { passive: false });
  frame();
  $("hullCap").textContent = `${cellId}: ${s.n_points} stored surface points; ` +
    `extent ${s.extent_mm.map((v) => v.toFixed(1)).join(" × ")} mm.`;
}

main().catch((e) => {
  document.querySelector(".paper").insertAdjacentHTML("afterbegin",
    `<div class="notice err">Failed to load live results: ${esc(e.message)}</div>`);
});
