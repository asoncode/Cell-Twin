/* Shared demo helpers (classic script; globals used by diag/inspect/sim tabs). */
"use strict";

function ct$(id) { return document.getElementById(id); }
function ctEsc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function ctFmt(v, d = 3) {
  return (typeof v === "number" && isFinite(v) ? v.toFixed(d) : "not recorded");
}
function ctFmtInt(v) {
  return (typeof v === "number" && isFinite(v) ? Math.round(v).toLocaleString("en-US") : "not recorded");
}
function ctBadge(word) { return `<span class="badge ${ctEsc(word)}">${ctEsc(word)}</span>`; }
/* Static export (GitHub Pages): web/export_static.py marks <html data-static>
   and writes every recorded API response to a relative data/ file. ctUrl maps
   an /api/... path to that file; the server build uses the path unchanged. */
const CT_STATIC = document.documentElement.hasAttribute("data-static");
function ctUrl(path) {
  if (!CT_STATIC || !path.startsWith("/api/")) return path;
  const u = new URL(path, "http://x");
  const p = u.pathname.split("/").slice(2).map(decodeURIComponent);  // drop "", "api"
  const seg = (s) => encodeURIComponent(s);
  if (p[0] === "research") return "data/research.json";
  if (p[0] !== "runs") throw new Error("not available in the static replay: " + path);
  if (p.length === 1) return "data/runs.json";
  const base = "data/runs/" + seg(p[1]);
  if (p.length === 2) return base + "/run.json";
  const [, , kind, a, b] = p;
  if (kind === "image") return base + "/public/" + u.searchParams.get("ref").split("/").map(seg).join("/");
  if (kind === "mask" || kind === "overlay") return `${base}/${kind}/${seg(a)}/${seg(b)}.png`;
  if (kind === "points") return `${base}/points/${seg(a)}.max${u.searchParams.get("max") || 4000}.json`;
  if (kind === "cells" && a) return `${base}/cells/${seg(a)}.json`;
  if (["calibration", "events", "stats"].includes(kind)) return `${base}/${kind}.json`;
  throw new Error("not available in the static replay: " + path);
}
/* Page links: server routes vs exported files. */
function ctPage(name) { return CT_STATIC ? (name === "demo" ? "demo.html" : "index.html") : "/" + name; }
async function ctApi(path, opts) {
  if (CT_STATIC && path.startsWith("/api/search")) {
    // Same substring match as server.search_records, over the exported records.
    const needle = (new URL(path, "http://x").searchParams.get("q") || "").trim().toLowerCase();
    if (!needle) return { hits: [] };
    const { records } = await (await fetch("data/search.json")).json();
    return { hits: records.filter((r) => [r.cell_id, r.trigger_id, r.decision, (r.reason_codes || []).join(" ")]
      .join(" ").toLowerCase().includes(needle)).slice(0, 50) };
  }
  const res = await fetch(ctUrl(path), opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `request failed: ${res.status}`);
  return data;
}
/* Decision colors shared by 2D and 3D views. */
const CT_COLORS = {
  pass: "#18794e", fail: "#b4232a", inconclusive: "#b97a1a",
  hold: "#5b5fc7", continue: "#18794e", reject: "#b4232a",
};
