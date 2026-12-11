/* CellTwin workcell simulation: Three.js replay of recorded pipeline events.
   Station timestamps map 1:1 onto sim seconds (real-time replay); conveyor
   motion between recorded events is illustrative interpolation. Decisions,
   measurements, images, point clouds, and PLC actions are recorded values. */
import * as THREE from "./vendor/three.module.min.js";

const $ = (id) => document.getElementById(id);
const MM = 1; // 1 world unit = 1 mm
const BELT = { min: -680, max: 680, speed: 90, width: 150, top: 90 };
const LEAD = 4, TRAIL = 7, ROUTE_T = 3.0;
const NOMINAL = { dia: 46, h: 80 };

const S = {
  runId: null, cells: [], events: [], tEnd: 10,
  t: 0, playing: false, speed: 1, selected: null, view: "orbit",
  live: false, feedCount: 0, thumbsFor: null,
};

/* ================= renderer / scene ================= */

const canvas = $("simCanvas");
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
} catch {
  const note = document.createElement("div");
  note.className = "nogl";
  note.textContent = "3D viewport unavailable (WebGL context creation failed). " +
    "Replay controls, station events, and captured imagery remain functional.";
  canvas.after(note);
}

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xe9ecf0);
scene.fog = new THREE.Fog(0xe9ecf0, 1900, 4200);

const camera = new THREE.PerspectiveCamera(46, 1, 1, 9000);
const orbit = { theta: -0.85, phi: 1.06, r: 1680, tx: 90, ty: 50, tz: 60 };
const ORBIT_HOME = { ...orbit };

function applyOrbit() {
  const sp = Math.sin(orbit.phi), cp = Math.cos(orbit.phi);
  camera.position.set(
    orbit.tx + orbit.r * sp * Math.sin(orbit.theta),
    orbit.ty + orbit.r * cp,
    orbit.tz + orbit.r * sp * Math.cos(orbit.theta));
  camera.lookAt(orbit.tx, orbit.ty, orbit.tz);
}

(function controls() {
  let drag = null; // [x, y, button]
  canvas.addEventListener("pointerdown", (e) => {
    drag = [e.clientX, e.clientY, e.button]; canvas.setPointerCapture(e.pointerId);
    $("simHint").classList.add("gone");
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag[0], dy = e.clientY - drag[1];
    drag = [e.clientX, e.clientY, drag[2]];
    if (drag[2] === 2 || e.shiftKey) { // pan
      const s = orbit.r / 900;
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
      orbit.tx -= dx * s * right.x; orbit.ty -= dx * s * right.y; orbit.tz -= dx * s * right.z;
      orbit.tx += dy * s * up.x; orbit.ty += dy * s * up.y; orbit.tz += dy * s * up.z;
    } else {
      orbit.theta -= dx * 0.005;
      orbit.phi = Math.max(0.12, Math.min(1.5, orbit.phi - dy * 0.005));
    }
    if (S.view !== "track") { S.view = "orbit"; syncViewButtons(); }
  });
  canvas.addEventListener("pointerup", (e) => {
    const moved = drag && (Math.abs(e.clientX - drag[0]) + Math.abs(e.clientY - drag[1]));
    drag = null;
    if (moved < 5 && e.button === 0) pick(e);
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    orbit.r = Math.max(220, Math.min(2600, orbit.r * (e.deltaY < 0 ? 0.9 : 1.11)));
  }, { passive: false });
})();

/* lights */
scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa2ad, 1.35));
const fill = new THREE.DirectionalLight(0xaac0e0, 0.7);
fill.position.set(-600, 500, -700);
scene.add(fill);
const warm = new THREE.PointLight(0xffe2b0, 120000, 1500, 2);
warm.position.set(-300, 400, 300);
scene.add(warm);
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(500, 900, 600);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.left = -800; key.shadow.camera.right = 800;
key.shadow.camera.top = 800; key.shadow.camera.bottom = -800;
key.shadow.camera.far = 3000; key.shadow.bias = -0.0004;
scene.add(key);
const spot = new THREE.SpotLight(0xfff2d8, 600000, 1600, 0.5, 0.45, 2);
spot.position.set(0, 620, 0);
spot.target.position.set(0, 0, 0);
scene.add(spot, spot.target);

/* ================= materials ================= */

const M = {
  steel: new THREE.MeshStandardMaterial({ color: 0x9aa3ad, metalness: 0.85, roughness: 0.38 }),
  darkSteel: new THREE.MeshStandardMaterial({ color: 0x3d434b, metalness: 0.8, roughness: 0.45 }),
  alu: new THREE.MeshStandardMaterial({ color: 0xb9c1c9, metalness: 0.7, roughness: 0.5 }),
  belt: new THREE.MeshStandardMaterial({ color: 0x23262b, metalness: 0.1, roughness: 0.9 }),
  cellBody: new THREE.MeshStandardMaterial({ color: 0xd4d9e0, metalness: 0.72, roughness: 0.34 }),
  cellTop: new THREE.MeshStandardMaterial({ color: 0xa8b0b8, metalness: 0.72, roughness: 0.28 }),
  yellow: new THREE.MeshStandardMaterial({ color: 0xd8a24a, metalness: 0.2, roughness: 0.6 }),
  cabinet: new THREE.MeshStandardMaterial({ color: 0x4a525b, metalness: 0.6, roughness: 0.5 }),
  glass: new THREE.MeshBasicMaterial({ color: 0x8fa6c9, transparent: true, opacity: 0.10, side: THREE.DoubleSide }),
  sensorRed: new THREE.MeshBasicMaterial({ color: 0xff3b30 }),
  beam: new THREE.MeshBasicMaterial({ color: 0xff3b30, transparent: true, opacity: 0.5 }),
  green: new THREE.MeshBasicMaterial({ color: 0x2ecc71 }),
  amber: new THREE.MeshBasicMaterial({ color: 0xd8a24a }),
  red: new THREE.MeshBasicMaterial({ color: 0xff3b30 }),
  off: new THREE.MeshBasicMaterial({ color: 0x2c3542 }),
  quarantine: new THREE.MeshBasicMaterial({ color: 0xd8a24a, transparent: true, opacity: 0.10, side: THREE.DoubleSide }),
};

function box(w, h, d, mat, x, y, z, shadow = true) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, y, z);
  m.castShadow = shadow; m.receiveShadow = shadow;
  scene.add(m);
  return m;
}

/* ================= static workcell ================= */

const dyn = { rollers: [], camFlash: {}, camLED: {}, diverter: null, leds: {}, beltTex: null };

(function buildFloor() {
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(6000, 4000),
    new THREE.MeshStandardMaterial({ color: 0xdfe3e8, metalness: 0.0, roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(4000, 80, 0xc9ced6, 0xd5d9df);
  grid.position.y = 0.5;
  scene.add(grid);
})();

(function buildConveyor() {
  // belt with scrolling chevron texture (motion cue only)
  const cv = document.createElement("canvas"); cv.width = 128; cv.height = 32;
  const g = cv.getContext("2d");
  g.fillStyle = "#23262b"; g.fillRect(0, 0, 128, 32);
  g.strokeStyle = "#2e3238"; g.lineWidth = 5;
  for (let x = -32; x < 160; x += 32) {
    g.beginPath(); g.moveTo(x, 34); g.lineTo(x + 16, -2); g.stroke();
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(24, 2);
  dyn.beltTex = tex;
  const beltMat = new THREE.MeshStandardMaterial({ map: tex, metalness: 0.1, roughness: 0.9 });
  const belt = new THREE.Mesh(new THREE.BoxGeometry(BELT.max - BELT.min, 14, BELT.width), beltMat);
  belt.position.set(0, BELT.top - 7, 0);
  belt.receiveShadow = true;
  scene.add(belt);
  // rollers + legs + side guides
  const rollerGeo = new THREE.CylinderGeometry(9, 9, BELT.width - 8, 14);
  rollerGeo.rotateX(Math.PI / 2);
  for (let x = BELT.min + 20; x < BELT.max; x += 80) {
    const r = new THREE.Mesh(rollerGeo, M.darkSteel);
    r.position.set(x, BELT.top - 18, 0); r.castShadow = true;
    scene.add(r); dyn.rollers.push(r);
    if (Math.round(x / 80) % 3 === 0) {
      box(10, BELT.top - 20, 10, M.darkSteel, x, (BELT.top - 20) / 2, -BELT.width / 2 - 6);
      box(10, BELT.top - 20, 10, M.darkSteel, x, (BELT.top - 20) / 2, BELT.width / 2 + 6);
    }
  }
  box(BELT.max - BELT.min, 6, 6, M.steel, 0, BELT.top + 3, -BELT.width / 2 - 4);
  box(BELT.max - BELT.min, 6, 6, M.steel, 0, BELT.top + 3, BELT.width / 2 + 4);
  // drive motor
  box(70, 70, 60, M.cabinet, BELT.max - 40, 45, -BELT.width / 2 - 45);
})();

(function buildGantry() {
  // aluminum extrusion portal frame around the station + enclosure panels
  const P = 26, H = 560, X = 150, Z = 190;
  for (const [x, z] of [[-X, -Z], [X, -Z], [-X, Z], [X, Z]])
    box(P, H, P, M.alu, x, H / 2, z);
  box(2 * X + P, P, P, M.alu, 0, H, -Z);
  box(2 * X + P, P, P, M.alu, 0, H, Z);
  box(P, P, 2 * Z + P, M.alu, -X, H, 0);
  box(P, P, 2 * Z + P, M.alu, X, H, 0);
  box(2 * X + P, 10, 2 * Z + P, M.darkSteel, 0, H + 18, 0); // top plate
  // transparent enclosure panels (front/back), open at belt line
  for (const z of [-Z, Z]) {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(2 * X, 300), M.glass);
    p.position.set(0, H - 160, z); scene.add(p);
    const edge = new THREE.LineSegments(new THREE.EdgesGeometry(p.geometry),
      new THREE.LineBasicMaterial({ color: 0x3a4350 }));
    edge.position.copy(p.position); scene.add(edge);
  }
  // ring light above station
  const ring = new THREE.Mesh(new THREE.TorusGeometry(90, 10, 12, 40),
    new THREE.MeshBasicMaterial({ color: 0xfff2d8 }));
  ring.rotation.x = Math.PI / 2; ring.position.set(0, 470, 0);
  scene.add(ring);
})();

function buildCameras(calib) {
  // bodies at ESTIMATED camera centers; fallback to rig defaults if missing
  if (dyn.camGroup) { scene.remove(dyn.camGroup); }
  const group = new THREE.Group(); scene.add(group);
  dyn.camGroup = group;
  dyn.camFlash = {}; dyn.camLED = {};
  const centers = (calib && calib._centers) || {};
  const fallback = [45, 135, 225, 315].map((a) => {
    const r = a * Math.PI / 180;
    return [380 * Math.cos(r), 380 * Math.sin(r), 320]; // x, y, z-up
  });
  for (let i = 0; i < 4; i++) {
    const cid = "cam" + i;
    const c = centers[cid] ? centers[cid].center_mm : fallback[i];
    // world (x, y, z-up) -> three (x, y-up=z, z=y)
    const pos = new THREE.Vector3(c[0], c[2], c[1]);
    const body = new THREE.Mesh(new THREE.BoxGeometry(56, 44, 44), M.darkSteel);
    body.position.copy(pos); body.castShadow = true;
    body.lookAt(0, 35, 0);
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(14, 16, 30, 16),
      new THREE.MeshStandardMaterial({ color: 0x14171b, metalness: 0.9, roughness: 0.2 }));
    lens.geometry.rotateX(Math.PI / 2);
    lens.position.set(0, 0, 34); body.add(lens);
    const led = new THREE.Mesh(new THREE.SphereGeometry(4, 10, 10), M.off.clone());
    led.position.set(20, 26, 0); body.add(led);
    dyn.camLED[cid] = led;
    // flash cone (visible briefly at capture)
    const dist = pos.length();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(120, dist * 0.55, 20, 1, true),
      new THREE.MeshBasicMaterial({ color: 0xbfe0ff, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
    cone.geometry.translate(0, -dist * 0.275, 0);
    cone.geometry.rotateX(-Math.PI / 2);
    body.add(cone);
    dyn.camFlash[cid] = cone;
    // bracket arm to gantry top
    const top = new THREE.Vector3(Math.sign(pos.x) * 150, 560, Math.sign(pos.z || 1) * 190);
    const armLine = new THREE.BufferGeometry().setFromPoints([pos, top]);
    group.add(new THREE.Line(armLine, new THREE.LineBasicMaterial({ color: 0x6b7480 })));
    group.add(body);
    dyn[cid + "Pos"] = pos;
  }
}

let sensorBeam;
(function buildSensors() {
  // photoelectric gate AT the station: beam breaks at the recorded trigger
  for (const z of [-110, 110]) {
    box(18, 200, 18, M.yellow, 0, BELT.top + 100, z);
    const eye = new THREE.Mesh(new THREE.SphereGeometry(7, 12, 12), M.sensorRed);
    eye.position.set(0, BELT.top + 130, z > 0 ? 100 : -100);
    scene.add(eye);
  }
  sensorBeam = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 200, 8), M.beam);
  sensorBeam.geometry.rotateX(Math.PI / 2);
  sensorBeam.position.set(0, BELT.top + 130, 0);
  scene.add(sensorBeam);
  // PLC cabinet with LED stack
  box(180, 320, 120, M.cabinet, 330, 160, -330);
  box(4, 260, 2, M.darkSteel, 330, 150, -269);
  const ledGeo = new THREE.SphereGeometry(9, 12, 12);
  dyn.leds.run = new THREE.Mesh(ledGeo, M.green); dyn.leds.run.position.set(280, 280, -268);
  dyn.leds.hold = new THREE.Mesh(ledGeo, M.off.clone()); dyn.leds.hold.position.set(280, 250, -268);
  dyn.leds.fault = new THREE.Mesh(ledGeo, M.off.clone()); dyn.leds.fault.position.set(280, 220, -268);
  scene.add(dyn.leds.run, dyn.leds.hold, dyn.leds.fault);
})();

(function buildRouting() {
  // quarantine zone (+z spur) with floor marking
  const zone = new THREE.Mesh(new THREE.PlaneGeometry(560, 260), M.quarantine);
  zone.rotation.x = -Math.PI / 2; zone.position.set(180, 1, 330);
  scene.add(zone);
  const border = new THREE.LineLoop(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-100, 2, 200), new THREE.Vector3(460, 2, 200),
      new THREE.Vector3(460, 2, 460), new THREE.Vector3(-100, 2, 460)]),
    new THREE.LineBasicMaterial({ color: 0xd8a24a }));
  scene.add(border);
  // spur rails + stop posts
  box(560, 8, 8, M.steel, 180, BELT.top, 290);
  box(560, 8, 8, M.steel, 180, BELT.top, 290 + 80);
  for (let x = -60; x <= 420; x += 120) {
    box(10, BELT.top, 10, M.darkSteel, x, BELT.top / 2, 290);
    box(10, BELT.top, 10, M.darkSteel, x, BELT.top / 2, 370);
  }
  // diverter arm at x=+150 (swings only on recorded hold/reject actions)
  const arm = new THREE.Group(); arm.position.set(150, BELT.top + 10, -95);
  const blade = new THREE.Mesh(new THREE.BoxGeometry(14, 60, 190), M.yellow);
  blade.position.set(0, 30, 95); blade.castShadow = true;
  arm.add(blade); scene.add(arm);
  dyn.diverter = arm;
  // reject chute (-z), used only if a recorded reject action exists
  const chute = box(200, 10, 120, M.darkSteel, 150, 60, -260);
  chute.rotation.x = 0.35;
})();

function floorText(text, x, z, size = 32, color = "#d8a24a") {
  const cv = document.createElement("canvas"); cv.width = 640; cv.height = 80;
  const g = cv.getContext("2d");
  g.fillStyle = color; g.font = "700 " + size + "px ui-monospace, monospace";
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, 256, 48);
  const tex = new THREE.CanvasTexture(cv);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(340, 42),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true }));
  m.rotation.x = -Math.PI / 2; m.position.set(x, 2, z);
  scene.add(m);
}
floorText("QUARANTINE - HELD CELLS", 180, 415, 32, "#a8680f");
floorText("VIRTUAL PLC", 330, -240, 36, "#6b7380");

/* ================= replay data ================= */

const api = window.ctApi, esc = window.ctEsc;
const cellMeshes = new Map(); // cell_id -> {group, points, dims, ring}

function cellBodyMesh() {
  const g = new THREE.Group();
  const r = NOMINAL.dia / 2, h = NOMINAL.h;
  const body = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 40), M.cellBody);
  body.position.y = h / 2; body.castShadow = true;
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.55, r * 0.8, 6, 32), M.cellTop);
  cap.position.y = h + 3; cap.castShadow = true;
  const nub = new THREE.Mesh(new THREE.CylinderGeometry(5, 5, 5, 16), M.cellTop);
  nub.position.y = h + 8;
  const band = new THREE.Mesh(new THREE.TorusGeometry(r + 0.6, 1.6, 8, 40),
    new THREE.MeshStandardMaterial({ color: 0x5b5fc7, metalness: 0.4, roughness: 0.5 }));
  band.rotation.x = Math.PI / 2; band.position.y = 12;
  g.add(body, cap, nub, band);
  return g;
}

async function loadRun(runId) {
  S.runId = runId; S.t = 0; S.playing = false; S.selected = null;
  S.feedCount = 0; S.thumbsFor = null;
  for (const [, e] of cellMeshes) scene.remove(e.group);
  cellMeshes.clear();
  $("simFeed").innerHTML = "";
  const [detail, calib] = await Promise.all([
    api("/api/runs/" + encodeURIComponent(runId)),
    api("/api/runs/" + encodeURIComponent(runId) + "/calibration").catch(() => null),
  ]);
  buildCameras(calib);
  const rows = [...detail.history].sort((a, b) =>
    String(a.result.trigger_id).localeCompare(String(b.result.trigger_id)));
  const t0 = Math.min(...rows.map((e) => e.result.timing_ns.trigger_ns));
  const simT = (ns) => (ns === null || ns === undefined) ? null : LEAD + (ns - t0) / 1e9;
  S.cells = [];
  for (const [i, e] of rows.entries()) {
    const r = e.result, a = e.action, tm = r.timing_ns || {}, m = r.measurement || {};
    const cell = {
      id: r.cell_id, idx: i, record: r, action: a, measurement: m,
      tTrig: simT(tm.trigger_ns), tAcq: simT(tm.acquired_ns),
      tRecon: simT(tm.reconstructed_ns), tMeas: simT(tm.measured_ns),
      tDec: simT(tm.decided_ns), tAct: a ? simT(a.actioned_ns) : null,
      deadlineS: (r.deadline_ns - tm.trigger_ns) / 1e9,
      nViews: Object.keys((r.inputs || {}).image_refs || {}).length,
      hasPoints: false, points: null, summary: null,
    };
    if (cell.tAct === null) cell.tAct = cell.tDec;
    S.cells.push(cell);
    const g = cellBodyMesh();
    g.visible = false;
    scene.add(g);
    cellMeshes.set(cell.id, { group: g, points: null, dims: null, ring: null });
  }
  const lastT = Math.max(...S.cells.map((c) => c.tAct || c.tDec || 0));
  S.tEnd = lastT + TRAIL;
  // prefetch stored point clouds (recorded geometry only)
  await Promise.all(S.cells.map(async (cell) => {
    try {
      const d = await api("/api/runs/" + encodeURIComponent(runId) +
        "/points/" + encodeURIComponent(cell.id) + "?max=3000");
      if (d.available && d.points.length) {
        cell.hasPoints = true; cell.points = d.points; cell.summary = d.summary;
        cellMeshes.get(cell.id).points = makePoints(d.points);
      }
    } catch { /* no reconstruction: honest empty state */ }
  }));
  if (S.cells.length) S.selected = S.cells[0].id;
  buildEvents(); // after prefetch: hasPoints is known, so reconstruct events are truthful
  buildStageOptions();
  renderCellCard();
  setT(0);
  syncTransport();
}

function makePoints(points) {
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(points.length * 3);
  const col = new Float32Array(points.length * 3);
  let zmin = Infinity, zmax = -Infinity;
  for (const p of points) { zmin = Math.min(zmin, p[2]); zmax = Math.max(zmax, p[2]); }
  points.forEach((p, i) => {
    pos[i * 3] = p[0]; pos[i * 3 + 1] = BELT.top + p[2]; pos[i * 3 + 2] = p[1];
    const t = zmax > zmin ? (p[2] - zmin) / (zmax - zmin) : 0.5;
    col[i * 3] = (110 + 106 * t) / 255; col[i * 3 + 1] = (143 + 35 * t) / 255; col[i * 3 + 2] = (201 - 127 * t) / 255;
  });
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const mat = new THREE.PointsMaterial({ size: 2.2, vertexColors: true, transparent: true, opacity: 0 });
  const pts = new THREE.Points(geo, mat);
  pts.visible = false; pts.frustumCulled = false;
  scene.add(pts);
  return pts;
}

/* ---- kinematics: pure function of sim time (deterministic scrub) ---- */

function cellPose(cell, t) {
  // returns {x, z, visible, routed} — belt travel + dwell + recorded routing
  const tA = cell.tAct;
  if (t < cell.tTrig - (0 - BELT.min) / BELT.speed) return { visible: false };
  let x, z = 0, routed = false;
  if (t < cell.tTrig) {
    x = 0 - BELT.speed * (cell.tTrig - t);
  } else if (t < tA) {
    x = 0; // stop-and-inspect dwell at the station
  } else {
    const dt = Math.min(t - tA, ROUTE_T + 8);
    const action = (cell.action || {}).action;
    if (action === "hold") {
      routed = true;
      const k = Math.min(dt / ROUTE_T, 1);
      x = 260 * k;
      z = 330 * k * k;
      if (dt > ROUTE_T) { // parked in quarantine slot
        x = 120 + cell.idx * 70; z = 330;
      }
    } else if (action === "reject") {
      routed = true;
      const k = Math.min(dt / ROUTE_T, 1);
      x = 200 * k; z = -260 * k * k;
      if (dt > ROUTE_T) { x = 200; z = -260; }
    } else { // continue downstream (only if the recorded action says so)
      x = BELT.speed * dt;
      if (x > BELT.max + 120) return { visible: false };
    }
  }
  if (x < BELT.min - 60) return { visible: false };
  return { x, z, visible: true, routed };
}

/* ---- recorded stage events ---- */

function buildEvents() {
  S.events = [];
  const push = (t, cell, kind, text) => { if (t !== null) S.events.push({ t, cell, kind, text }); };
  for (const cell of S.cells) {
    const r = cell.record, m = cell.measurement, a = cell.action;
    const lat = (s, e) => {
      const tm = r.timing_ns || {};
      return (Number.isInteger(tm[s]) && Number.isInteger(tm[e])) ? ((tm[e] - tm[s]) / 1e6) : null;
    };
    push(cell.tTrig, cell, "trigger",
      `<b>${esc(cell.id)}</b> crossed the photoelectric gate — trigger <code>${esc(r.trigger_id)}</code>, deadline +${cell.deadlineS.toFixed(1)} s`);
    const acqMs = lat("trigger_ns", "acquired_ns");
    push(cell.tAcq, cell, "capture",
      `<b>${esc(cell.id)}</b> captured: ${cell.nViews}/4 views${acqMs !== null ? ` in ${acqMs.toFixed(1)} ms` : ""} — images below are the recorded frames`);
    if (cell.tRecon !== null && cell.hasPoints)
      push(cell.tRecon, cell, "reconstruct",
        `<b>${esc(cell.id)}</b> visual hull: <code>${cell.summary.n_points.toLocaleString("en-US")}</code> stored surface points, coverage ${typeof m.coverage === "number" ? m.coverage.toFixed(3) : "n/a"}`);
    else
      push(cell.tRecon !== null ? cell.tRecon : cell.tAcq, cell, "reconstruct",
        `<b>${esc(cell.id)}</b> reconstruction failed: <code>${esc((r.reason_codes || ["RECONSTRUCTION_FAILED"])[0])}</code> — no geometry, cell held`);
    if (cell.tMeas !== null) {
      const bulge = (m.features || []).find((f) => f.name === "bulge_max_mm");
      const bulgeTxt = bulge && typeof bulge.value === "number" ? ` · bulge ${bulge.value.toFixed(3)} mm` : "";
      push(cell.tMeas, cell, "measure",
        `<b>${esc(cell.id)}</b> metrology: dia ${val(m.diameter_mm)}${unc(m, "diameter_mm")} · h ${val(m.height_mm)}${unc(m, "height_mm")} · ovality ${typeof m.ovality_mm === "number" ? m.ovality_mm.toFixed(3) : "not recorded"} mm${bulgeTxt}`);
    }
    push(cell.tDec, cell, "decide",
      `<b>${esc(cell.id)}</b> decision <code>${esc(r.decision)}</code> (${esc((r.reason_codes || []).join(", ") || "no reason")}) — record <code>${esc(r.result_id)}</code> committed`);
    if (a)
      push(cell.tAct, cell, "action",
        `<b>${esc(cell.id)}</b> PLC: <code>${esc(a.action.toUpperCase())}</code> ${a.on_time ? "on time" : "LATE"} → ${routeText(a.action)}`);
  }
  S.events.sort((a, b) => a.t - b.t || a.kind.localeCompare(b.kind));
}
const val = (v) => (typeof v === "number" ? v.toFixed(3) : "—");
const unc = (m, k) => {
  const u = (m.per_quantity_uncertainty_mm || {})[k];
  return typeof u === "number" ? " ±" + u.toFixed(3) : "";
};
function routeText(action) {
  return action === "hold" ? "quarantine diverter (documented hold behavior)"
    : action === "reject" ? "reject chute" : "downstream conveyor";
}

function buildStageOptions() {
  const sel = $("simStage");
  sel.innerHTML = `<option value="">Jump to…</option>` + S.events.map((e, i) =>
    `<option value="${i}">${e.t.toFixed(1)}s — ${esc(e.cell.id)} ${esc(e.kind)}</option>`).join("");
  // timeline ticks: decisions as colored dots, other station events as gray marks
  const ticks = $("simTicks");
  ticks.innerHTML = S.events.map((e, i) => {
    const cls = e.kind === "decide" ? esc(e.cell.record.decision) : "";
    const label = `${e.t.toFixed(1)} s · ${e.cell.id} · ${e.kind}`;
    return `<button class="tick ${cls}" data-i="${i}" style="left:${(100 * e.t / S.tEnd).toFixed(3)}%" title="${esc(label)}" aria-label="${esc(label)}"></button>`;
  }).join("");
  ticks.querySelectorAll(".tick").forEach((b) => b.addEventListener("click", () => {
    setT(S.events[parseInt(b.dataset.i, 10)].t);
    S.playing = false; syncTransport();
  }));
}

/* ================= per-frame state ================= */

const labelLayer = $("simLabels");
let labelPool = [];
function labels(cells) {
  // cells: [{x, y, z, html, cls}]
  while (labelPool.length < cells.length) {
    const d = document.createElement("div");
    labelLayer.appendChild(d); labelPool.push(d);
  }
  const w = canvas.clientWidth, h = canvas.clientHeight;
  labelPool.forEach((d, i) => {
    if (i >= cells.length) { d.style.display = "none"; return; }
    const L = cells[i];
    const v = new THREE.Vector3(L.x, L.y, L.z).project(camera);
    if (v.z > 1 || v.z < -1) { d.style.display = "none"; return; }
    d.style.display = "block";
    d.className = "simlabel " + (L.cls || "");
    d.innerHTML = L.html;
    d.style.left = ((v.x * 0.5 + 0.5) * w) + "px";
    d.style.top = ((-v.y * 0.5 + 0.5) * h) + "px";
  });
}

function pulse(t, t0, width) {
  if (t0 === null) return 0;
  const d = Math.abs(t - t0);
  return d < width ? 1 - d / width : 0;
}

function updateScene() {
  const t = S.t;
  const labs = [];
  let flash = 0, sensorHot = 0, holdLED = false, faultLED = false, divertK = 0;
  let latestCapture = null;

  for (const cell of S.cells) {
    const pose = cellPose(cell, t);
    const E = cellMeshes.get(cell.id);
    E.group.visible = pose.visible;
    if (!pose.visible) { if (E.points) E.points.visible = false; setDims(cell, false); continue; }
    E.group.position.set(pose.x, BELT.top, pose.z);

    // capture flash (recorded acquired stamp)
    const f = pulse(t, cell.tAcq, 0.45);
    flash = Math.max(flash, f);
    if (cell.tAcq !== null && t >= cell.tAcq) latestCapture = cell;
    sensorHot = Math.max(sensorHot, pulse(t, cell.tTrig, 0.35));

    // point cloud: recorded geometry at the station while dwelling
    if (E.points) {
      const on = cell.tRecon !== null && t >= cell.tRecon && t < cell.tAct + 2.0 && !pose.routed;
      E.points.visible = on;
      if (on) E.points.material.opacity = Math.min(1, (t - cell.tRecon) / 0.6 + 0.15);
    }
    // dimensions + coverage while measured and at station
    const showDims = cell.tMeas !== null && t >= cell.tMeas && t < cell.tAct + 1.5 && !pose.routed;
    setDims(cell, showDims);
    if (showDims) {
      const m = cell.measurement;
      const y = BELT.top + NOMINAL.h + 26;
      if (typeof m.diameter_mm === "number")
        labs.push({ x: 0, y, z: 0, cls: "dim", html: `dia ${m.diameter_mm.toFixed(3)}${unc(m, "diameter_mm")} mm` });
      if (typeof m.height_mm === "number")
        labs.push({ x: 44, y: BELT.top + NOMINAL.h / 2, z: 0, cls: "dim", html: `h ${m.height_mm.toFixed(3)}${unc(m, "height_mm")}` });
      if (typeof m.coverage === "number")
        labs.push({ x: -52, y: BELT.top + 6, z: 0, cls: "", html: `coverage ${m.coverage.toFixed(3)}` });
    }
    // decision badge follows the cell (even into quarantine)
    const r = cell.record;
    if (cell.tDec !== null && t >= cell.tDec) {
      const col = r.decision === "pass" ? "ok" : r.decision === "fail" ? "warn" : "warn";
      labs.push({ x: pose.x, y: BELT.top + NOMINAL.h + 34, z: pose.z, cls: col,
        html: `${esc(r.decision)} · ${esc((r.reason_codes || []).join(","))}` });
    }
    // id tag for cells on the belt
    if (!pose.routed)
      labs.push({ x: pose.x, y: BELT.top + NOMINAL.h + 14, z: pose.z, cls: "", html: esc(cell.id) });

    // diverter + PLC on recorded actions only
    if (cell.action && cell.tAct !== null && t >= cell.tAct && t < cell.tAct + 2.5) {
      if (cell.action.action !== "continue") divertK = Math.max(divertK, Math.min(1, (t - cell.tAct) / 0.5));
      if (cell.action.action === "hold") holdLED = true;
      if (cell.action.action === "reject") faultLED = true;
    }
  }

  for (const cid of ["cam0", "cam1", "cam2", "cam3"]) {
    if (dyn.camFlash[cid]) dyn.camFlash[cid].material.opacity = flash * 0.35;
    if (dyn.camLED[cid]) dyn.camLED[cid].material = flash > 0.05 ? M.green : M.off;
  }
  sensorBeam.material.opacity = 0.35 + sensorHot * 0.65;
  sensorBeam.scale.set(1 + sensorHot * 0.8, 1, 1 + sensorHot * 0.8);
  if (dyn.diverter) dyn.diverter.rotation.y = divertK * 0.9;
  dyn.leds.hold.material = holdLED ? M.amber : M.off;
  dyn.leds.fault.material = faultLED ? M.red : M.off;

  if (latestCapture && latestCapture.id !== S.thumbsFor) showThumbs(latestCapture);
  if (!latestCapture && S.thumbsFor) {
    S.thumbsFor = null;
    $("simThumbs").innerHTML = `<div class="empty">Images appear when the cell reaches the cameras.</div>`;
  }
  labels(labs);
  updateFeed();
}

function setDims(cell, on) {
  const E = cellMeshes.get(cell.id);
  if (!on) {
    if (E.dims) { E.dims.visible = false; }
    if (E.ring) { E.ring.visible = false; }
    return;
  }
  const m = cell.measurement;
  if (!E.dims) {
    const g = new THREE.Group();
    const mat = new THREE.LineBasicMaterial({ color: 0xffd97a });
    const pts = [];
    const dia = typeof m.diameter_mm === "number" ? m.diameter_mm : NOMINAL.dia;
    const h = typeof m.height_mm === "number" ? m.height_mm : NOMINAL.h;
    const y0 = BELT.top, y1 = BELT.top + h;
    pts.push(-dia / 2, y1 + 8, 0, dia / 2, y1 + 8, 0); // diameter line
    pts.push(-dia / 2, y1 + 3, 0, -dia / 2, y1 + 13, 0);
    pts.push(dia / 2, y1 + 3, 0, dia / 2, y1 + 13, 0);
    const hx = dia / 2 + 18; // height line
    pts.push(hx, y0, 0, hx, y1, 0);
    pts.push(hx - 5, y0, 0, hx + 5, y0, 0);
    pts.push(hx - 5, y1, 0, hx + 5, y1, 0);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pts), 3));
    g.add(new THREE.LineSegments(geo, mat));
    scene.add(g);
    E.dims = g;
    if (typeof m.coverage === "number") { // coverage arc at the base
      const ring = new THREE.Mesh(new THREE.RingGeometry(34, 38, 48, 1, 0, m.coverage * Math.PI * 2),
        new THREE.MeshBasicMaterial({ color: 0x8fa6c9, side: THREE.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(0, BELT.top + 1, 0);
      scene.add(ring);
      E.ring = ring;
    }
  }
  E.dims.visible = true;
  if (E.ring) E.ring.visible = true;
}

/* ---- feed / thumbs / cell card ---- */

function updateFeed() {
  const feed = $("simFeed");
  const upto = S.events.filter((e) => e.t <= S.t + 1e-6);
  if (upto.length === S.feedCount) return;
  if (upto.length < S.feedCount) { feed.innerHTML = ""; S.feedCount = 0; } // seeked back
  if (!upto.length) $("simNow").textContent = "Press play to run the line.";
  for (let i = S.feedCount; i < upto.length; i++) {
    const e = upto[i];
    feed.insertAdjacentHTML("beforeend",
      `<li><span class="t">${e.t.toFixed(1)}s</span>${e.text}</li>`);
  }
  S.feedCount = upto.length;
  feed.scrollTop = feed.scrollHeight;
  const last = upto[upto.length - 1];
  $("simNow").innerHTML = last
    ? `<span class="t">${last.t.toFixed(1)}s</span>${last.text}`
    : "Press play to run the line.";
}

function showThumbs(cell) {
  S.thumbsFor = cell.id;
  const refs = (cell.record.inputs || {}).image_refs || {};
  const cams = Object.keys(refs).sort();
  $("simThumbs").innerHTML = cams.length ? cams.map((cam) =>
    `<figure><img src="${window.ctUrl(`/api/runs/${encodeURIComponent(S.runId)}/image?ref=${encodeURIComponent(refs[cam])}`)}" alt="${esc(cam)}"><figcaption>${esc(cam)}</figcaption></figure>`
  ).join("") : `<div class="empty">No recorded frames for ${esc(cell.id)}.</div>`;
}

function renderCellCard() {
  const card = $("simCellCard");
  const cell = S.cells.find((c) => c.id === S.selected);
  if (!cell) { card.innerHTML = `<div class="empty">Click a cell on the conveyor to see its measurements.</div>`; return; }
  const r = cell.record, m = cell.measurement, a = cell.action;
  const mm = (v) => (typeof v === "number" ? v.toFixed(2) : "—");
  card.innerHTML = `<div class="cc-head"><span class="cc-label">Decision</span>${window.ctBadge(r.decision)}</div>
    <dl class="cc-stats">
      <div><dt>Diameter</dt><dd>${mm(m.diameter_mm)}<small>mm</small></dd></div>
      <div><dt>Height</dt><dd>${mm(m.height_mm)}<small>mm</small></dd></div>
    </dl>
    <dl class="cc-meta">
      <dt>Routing</dt><dd>${a ? window.ctBadge(a.action) + (a.on_time ? " on time" : " late") : "no PLC action recorded"}</dd>
      <dt>Reasons</dt><dd class="mono">${esc((r.reason_codes || []).join(", ") || "none")}</dd>
      <dt>Trigger</dt><dd class="mono">${esc(r.trigger_id)}</dd>
    </dl>
    <button class="btn small ghost" id="simInspectBtn">Inspect this cell
      <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8h9M8.5 4.5 12 8l-3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
    <div class="cc-foot">The 3D body is a nominal dia 46 × h 80 shape; the numbers are the recorded measurements.</div>`;
  $("simInspectBtn").addEventListener("click", () => {
    document.querySelector('.exptab[data-exp="inspect"]').click();
    window.ctInspectOpen && window.ctInspectOpen(S.runId, cell.id);
  });
}

/* ---- picking ---- */

const ray = new THREE.Raycaster();
function pick(e) {
  const rect = canvas.getBoundingClientRect();
  const nd = new THREE.Vector2(
    ((e.clientX - rect.left) / rect.width) * 2 - 1,
    -((e.clientY - rect.top) / rect.height) * 2 + 1);
  ray.setFromCamera(nd, camera);
  const groups = [...cellMeshes.entries()].filter(([, E]) => E.group.visible).map(([id, E]) => E.group);
  const hits = ray.intersectObjects(groups, true);
  if (hits.length) {
    let g = hits[0].object;
    while (g && ![...cellMeshes.values()].some((E) => E.group === g)) g = g.parent;
    for (const [id, E] of cellMeshes) if (E.group === g) { selectCell(id); return; }
  }
}
function selectCell(id) {
  S.selected = id;
  if (S.cellSel) S.cellSel.value = id;
  renderCellCard();
  if (S.view === "track") { /* target follows in loop */ }
}

/* ================= transport ================= */

function setT(t) {
  S.t = Math.max(0, Math.min(S.tEnd, t));
  $("simSeek").value = Math.round((S.t / S.tEnd) * 1000);
  $("simSeek").style.setProperty("--p", (100 * S.t / S.tEnd).toFixed(2) + "%");
  $("simClock").textContent = S.t.toFixed(1) + " / " + S.tEnd.toFixed(1) + " s";
  updateScene();
}
function syncTransport() {
  $("simStart").disabled = S.playing;
  $("simPause").disabled = !S.playing;
}
function stepEvent(dir) {
  const ts = S.events.map((e) => e.t);
  const t = S.t + (dir > 0 ? 1e-3 : -1e-3);
  const cand = dir > 0 ? ts.filter((x) => x > t) : ts.filter((x) => x < t);
  if (!cand.length) return;
  setT(dir > 0 ? Math.min(...cand) : Math.max(...cand));
  S.playing = false; syncTransport();
}

$("simStart").addEventListener("click", () => {
  if (S.t >= S.tEnd) setT(0);
  S.playing = true;
  syncTransport();
});
$("simPause").addEventListener("click", () => { S.playing = false; syncTransport(); });
$("simRestart").addEventListener("click", () => { setT(0); S.playing = true; syncTransport(); });
$("simPrev").addEventListener("click", () => stepEvent(-1));
$("simNext").addEventListener("click", () => stepEvent(1));
$("simSpeed").addEventListener("change", (e) => { S.speed = parseFloat(e.target.value); });
$("simSeek").addEventListener("input", (e) => setT((parseFloat(e.target.value) / 1000) * S.tEnd));
$("simStage").addEventListener("change", (e) => {
  if (e.target.value === "") return;
  setT(S.events[parseInt(e.target.value, 10)].t);
  e.target.value = "";
});

// cell selector (inserted into the side panel header)
(function addCellSelect() {
  const sel = document.createElement("select");
  sel.id = "simCell"; sel.title = "Select battery cell";
  sel.setAttribute("aria-label", "Selected cell");
  sel.addEventListener("change", () => selectCell(sel.value));
  document.querySelector(".sp-pick").appendChild(sel);
  S.cellSel = sel;
})();
function syncCellSelect() {
  S.cellSel.innerHTML = S.cells.map((c) =>
    `<option value="${esc(c.id)}" ${c.id === S.selected ? "selected" : ""}>${esc(c.id)}</option>`).join("");
}

/* ---- viewpoints ---- */

function syncViewButtons() {
  document.querySelectorAll("#simViews button").forEach((b) =>
    b.classList.toggle("active", b.dataset.view === S.view));
}
document.querySelectorAll("#simViews button").forEach((b) =>
  b.addEventListener("click", () => setView(b.dataset.view)));
function setView(v) {
  S.view = v;
  if (v.startsWith("cam")) {
    const pos = dyn[v + "Pos"];
    if (pos) {
      // sight-line of the ESTIMATED camera pose, pulled back clear of the
      // camera body and enclosure so the viewpoint never sits inside geometry
      const off = pos.clone().sub(new THREE.Vector3(0, 60, 0));
      orbit.r = 950;
      orbit.theta = Math.atan2(off.x, off.z);
      orbit.phi = Math.acos(Math.max(-1, Math.min(1, off.y / off.length())));
      orbit.tx = 0; orbit.ty = 60; orbit.tz = 0;
    }
  } else if (v === "orbit") {
    Object.assign(orbit, ORBIT_HOME);
  }
  syncViewButtons();
}

/* ================= runs + live execution ================= */

async function refreshRunList(selectId) {
  const { runs } = await api("/api/runs");
  const sel = $("simRun");
  sel.innerHTML = runs.map((r) =>
    `<option value="${esc(r.id)}">${esc(r.id)} (${r.n_cells} cells)</option>`).join("");
  const target = selectId || (runs.some((r) => r.id === S.runId) ? S.runId : (runs[0] || {}).id);
  if (target) { sel.value = target; await loadRun(target); syncCellSelect(); }
}
$("simRun").addEventListener("change", async (e) => {
  S.live = false; setMode();
  await loadRun(e.target.value); syncCellSelect();
});
function setMode() {
  const m = $("simMode");
  m.textContent = S.live ? "Live" : (CT_STATIC ? "Prerecorded replay" : "Replay");
  m.className = "modebadge " + (S.live ? "live" : "replay");
}

/* new-run modal */
let runOptions = null;
$("simNewRun").addEventListener("click", async () => {
  if (!runOptions) runOptions = await api("/api/options");
  const kinds = $("optKinds");
  kinds.innerHTML = runOptions.kinds.map((k) =>
    `<label><input type="checkbox" value="${esc(k)}" ${["nominal", "bulge", "dent"].includes(k) ? "checked" : ""}> ${esc(k)}</label>`).join("");
  $("optSeed").value = runOptions.defaults.seed;
  $("optVoxel").value = String(runOptions.defaults.voxel_size_mm);
  $("optMaterial").value = runOptions.defaults.material;
  $("optEstimator").value = runOptions.defaults.estimator || "v2";
  $("optErr").textContent = "";
  $("runModal").hidden = false;
});
$("optCancel").addEventListener("click", () => { $("runModal").hidden = true; });
$("optGo").addEventListener("click", async () => {
  const kinds = [...$("optKinds").querySelectorAll("input:checked")].map((i) => i.value);
  if (!kinds.length) { $("optErr").textContent = "Select at least one cell kind."; return; }
  const body = {
    seed: parseInt($("optSeed").value, 10),
    kinds,
    voxel_size_mm: parseFloat($("optVoxel").value),
    material: $("optMaterial").value,
    estimator: $("optEstimator").value,
  };
  $("runModal").hidden = true;
  try {
    const job = await api("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    S.live = true; setMode();
    $("simLive").hidden = false;
    $("simLiveText").textContent = `executing backend: ${body.estimator}, seed ${body.seed}, ${kinds.join("+")}, ${body.voxel_size_mm} mm voxels…`;
    const timer = setInterval(async () => {
      try {
        const st = await api("/api/jobs/" + encodeURIComponent(job.job_id));
        if (st.status === "done") {
          clearInterval(timer);
          $("simLive").hidden = true;
          S.live = false; setMode();
          await refreshRunList(st.run_dir); syncCellSelect();
          setT(0); S.playing = true; syncTransport();
        } else if (st.status === "failed") {
          clearInterval(timer);
          $("simLiveText").textContent = "backend failed: " + ((st.log || []).slice(-1)[0] || "unknown error");
          setTimeout(() => { $("simLive").hidden = true; }, 6000);
          S.live = false; setMode();
        }
      } catch { /* keep polling */ }
    }, 2000);
  } catch (e) {
    $("runModal").hidden = false;
    $("optErr").textContent = e.message;
  }
});

/* ================= main loop / resize ================= */

function resize() {
  const wrap = $("simWrap");
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  if (renderer) renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
window.addEventListener("exp-shown", (e) => { if (e.detail === "sim") resize(); });

let lastWall = performance.now();
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.1, (now - lastWall) / 1000);
  lastWall = now;
  if (S.playing && !document.hidden) {
    let nt = S.t + dt * S.speed;
    if (nt >= S.tEnd) { nt = S.tEnd; S.playing = false; syncTransport(); }
    setT(nt);
  }
  // belt + rollers animate while playing (motion cue)
  if (S.playing && dyn.beltTex) {
    dyn.beltTex.offset.x -= dt * S.speed * 0.25;
    for (const r of dyn.rollers) r.rotation.z -= dt * S.speed * 2;
  }
  if (S.view === "track" && S.selected) {
    const cell = S.cells.find((c) => c.id === S.selected);
    if (cell) {
      const pose = cellPose(cell, S.t);
      if (pose.visible) {
        orbit.tx += (pose.x - orbit.tx) * 0.08;
        orbit.tz += (pose.z - orbit.tz) * 0.08;
        orbit.ty += ((BELT.top + 40) - orbit.ty) * 0.08;
        orbit.r += (520 - orbit.r) * 0.03;
      }
    }
  }
  applyOrbit();
  if (renderer) renderer.render(scene, camera);
  // keep HTML labels glued to the 3D view while orbiting (cheap: reuse last set)
  if (S.cells.length && $("exp-sim").classList.contains("active")) updateLabelsOnly();
}

// label refresh without feed churn (called every frame for orbit tracking)
let lastLabelKey = "";
function updateLabelsOnly() {
  const key = S.t.toFixed(2) + camera.position.toArray().map((v) => v.toFixed(1)).join(",");
  if (key === lastLabelKey) return;
  lastLabelKey = key;
  const t = S.t, labs = [];
  for (const cell of S.cells) {
    const pose = cellPose(cell, t);
    if (!pose.visible) continue;
    const m = cell.measurement, r = cell.record;
    const showDims = cell.tMeas !== null && t >= cell.tMeas && t < cell.tAct + 1.5 && !pose.routed;
    if (showDims) {
      if (typeof m.diameter_mm === "number")
        labs.push({ x: 0, y: BELT.top + NOMINAL.h + 26, z: 0, cls: "dim", html: `dia ${m.diameter_mm.toFixed(3)}${unc(m, "diameter_mm")} mm` });
      if (typeof m.height_mm === "number")
        labs.push({ x: 44, y: BELT.top + NOMINAL.h / 2, z: 0, cls: "dim", html: `h ${m.height_mm.toFixed(3)}${unc(m, "height_mm")}` });
      if (typeof m.coverage === "number")
        labs.push({ x: -52, y: BELT.top + 6, z: 0, cls: "", html: `coverage ${m.coverage.toFixed(3)}` });
    }
    if (cell.tDec !== null && t >= cell.tDec)
      labs.push({ x: pose.x, y: BELT.top + NOMINAL.h + 34, z: pose.z,
        cls: r.decision === "pass" ? "ok" : "warn",
        html: `${esc(r.decision)} · ${esc((r.reason_codes || []).join(","))}` });
    if (!pose.routed)
      labs.push({ x: pose.x, y: BELT.top + NOMINAL.h + 14, z: pose.z, cls: "", html: esc(cell.id) });
  }
  labels(labs);
}

/* boot (URL params: ?run=&t=&view=&play=1 — deep links and test hooks) */
resize();
applyOrbit();
syncTransport();
setMode();
(function boot() {
  const q = new URLSearchParams(location.search);
  refreshRunList(q.get("run") || undefined).then(() => {
    resize(); syncCellSelect(); syncTransport();
    if (q.get("view")) setView(q.get("view"));
    if (q.get("t") !== null) setT(parseFloat(q.get("t")));
    if (q.get("play") === "1") { S.playing = true; syncTransport(); }
  });
})();
requestAnimationFrame(loop);

