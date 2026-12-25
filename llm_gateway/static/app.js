"use strict";

const $ = (s) => document.querySelector(s);
const store = {
  get(k, d) { try { const v = localStorage.getItem("llmgw." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("llmgw." + k, JSON.stringify(v)); } catch { /* storage unavailable */ } },
};

let profiles = [];
let status = { active: null, status: "idle" };
let convs = store.get("convs", []);
let currentId = store.get("current", null);
let abortCtl = null;
let pendingActivate = null;
const BUSY_MSG = "The current model is in use or loading (a chat or API request is still running). Switching is possible once it finishes.";

// ── helpers ───────────────────────────────────────────────────────────────
function headers(json = true) {
  const h = json ? { "Content-Type": "application/json" } : {};
  const key = store.get("key", "");
  if (key) h.Authorization = "Bearer " + key;
  return h;
}
async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { ...headers(), ...(opts.headers || {}) } });
  if (r.status === 401) { showAuth(); throw new Error("API key required"); }
  const data = await r.json().catch(() => ({}));
  if (r.status === 409) throw new Error(BUSY_MSG);
  if (!r.ok) throw new Error(data?.error?.message || r.statusText);
  return data;
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtCtx = (n) => (n == null ? "—" : n >= 1048576 ? +(n / 1048576).toFixed(1) + "M" : n >= 1024 ? Math.round(n / 1024) + "K" : String(n));
const prof = (id) => profiles.find((p) => p.id === id);

function banner(text, kind = "error") {
  const b = $("#banner");
  if (!text) { b.hidden = true; return; }
  b.textContent = text; b.className = "banner" + (kind === "info" ? " info" : ""); b.hidden = false;
}
function showAuth() {
  $("#keyRow").hidden = false;
  banner("The server requires an API key. Enter it on the API page and save.");
}

// Minimal, safe markdown: HTML is escaped first; only a small set of constructs is rendered.
function md(src) {
  const parts = String(src).split(/```/);
  return parts.map((seg, i) => {
    if (i % 2 === 1) {
      const nl = seg.indexOf("\n");
      const code = nl >= 0 ? seg.slice(nl + 1) : seg;
      return `<pre><code>${esc(code.replace(/\n$/, ""))}</code></pre>`;
    }
    return seg.split(/\n{2,}/).map(block).join("");
  }).join("");
}
function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
// Line-based: headings, rules and list runs can sit anywhere inside a paragraph block.
function block(b) {
  let html = "", para = [], list = null;
  const flushPara = () => { if (para.length) { html += `<p>${para.map(inline).join("<br>")}</p>`; para = []; } };
  const flushList = () => { if (list) { html += `<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`; list = null; } };
  for (const line of b.split("\n")) {
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    const li = /^\s*([-*+]|\d+[.)])\s+(.*)$/.exec(line);
    if (!line.trim()) { flushPara(); flushList(); }
    else if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { flushPara(); flushList(); html += "<hr>"; }
    else if (h) { flushPara(); flushList(); const n = Math.min(h[1].length + 1, 4); html += `<h${n}>${inline(h[2])}</h${n}>`; }
    else if (li) {
      flushPara();
      const tag = /\d/.test(li[1]) ? "ol" : "ul";
      if (list && list.tag !== tag) flushList();
      if (!list) list = { tag, items: [] };
      list.items.push(li[2]);
    } else { flushList(); para.push(line); }
  }
  flushPara(); flushList();
  return html;
}

// "Working" indicator (chat and agent): bouncing dots plus what is happening right now.
function workingEl(label) {
  const d = document.createElement("div");
  d.className = "working";
  d.setAttribute("role", "status");
  d.innerHTML = `<span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span class="lbl"></span>`;
  d.querySelector(".lbl").textContent = label;
  return d;
}

// ── tabs ──────────────────────────────────────────────────────────────────
let lastMainView = "chat";
function showView(name) {
  if (name !== "settings") lastMainView = name;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.view === name));
  $("#settingsBtn").classList.toggle("on", name === "settings");
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("on", v.id === "view-" + name));
  store.set("view", name);
  renderResources();
  if (name === "settings") loadSettings();
}
$("#tabs").addEventListener("click", (e) => { const v = e.target.closest("button")?.dataset.view; if (v) showView(v); });
$("#settingsBtn").addEventListener("click", () => {
  showView(store.get("view", "chat") === "settings" ? lastMainView : "settings");
});

// ── status ────────────────────────────────────────────────────────────────
function renderStatus() {
  const p = prof(status.active);
  const loadingP = prof(status.loading);
  const dot = $("#activeDot");
  dot.className = "dot " + (status.status === "ready" ? "ready" : status.status === "loading" ? "loading" : status.status === "error" ? "error" : "");
  if (status.status === "loading" && loadingP) {
    $("#activeName").textContent = "Loading: " + loadingP.name;
    $("#activeMeta").textContent = (loadingP.engine || loadingP.backend) + " · context " + fmtCtx(loadingP.context);
  } else if (p) {
    $("#activeName").textContent = p.name;
    const sp = p.speed_zh_tps || p.speed_tps;
    $("#activeMeta").textContent = `${p.engine || p.backend} · context ${fmtCtx(p.context)}${sp ? " · ~" + sp + " tok/s" : ""}`;
  } else {
    $("#activeName").textContent = status.status === "error" ? "Load failed" : "No model loaded";
    $("#activeMeta").textContent = "";
  }
  // Always there, so a stuck load or a forgotten agent can never lock the GPU.
  $("#unloadBtn").title = status.busy ? "The model is in use: releasing stops what runs on it now (asks to confirm)"
    : "Release the model and free the GPU";
  if (status.status === "error" && status.error) banner("Model failed to load: " + status.error);
  else if ($("#banner").textContent.startsWith("Model failed to load")) banner("");
  renderResources();
  renderMemoryGuard();
  renderModels();
  renderJobs();
  renderChatHead();
}

function renderMemoryGuard() {
  const b = $("#memBanner");
  if (!b) return;
  const mg = status.memory_guard || {};
  if (mg.blocked && mg.profile) {
    const parts = [];
    if (mg.need_ram_gb && mg.avail_ram_gb != null) parts.push(`RAM ${mg.avail_ram_gb} / ${mg.need_ram_gb} GB`);
    if (mg.need_vram_gb && mg.avail_vram_gb != null) parts.push(`VRAM ${mg.avail_vram_gb} / ${mg.need_vram_gb} GB`);
    const n = mg.waiting_jobs || 0;
    b.className = "banner";
    b.innerHTML = `<span>⚠ Low memory (${esc(parts.join(" · "))}): paused ${n} background job${n === 1 ? "" : "s"} to avoid SSD swap.</span> `
      + `<button type="button" class="ghost" id="forceLoadBtn" style="margin-left:10px;padding:2px 10px;font-size:.8rem">Force Load</button>`;
    b.hidden = false;
    const btn = $("#forceLoadBtn");
    if (btn) btn.onclick = async () => {
      btn.disabled = true;
      btn.textContent = "Loading…";
      try {
        await api("/api/activate", { method: "POST", body: JSON.stringify({ id: mg.profile }) });
        pollStatus();
      } catch (err) {
        banner(err.message);
        btn.disabled = false;
        btn.textContent = "Force Load";
      }
    };
  } else if (mg.ssd_spill) {
    b.className = "banner";
    b.textContent = `⚠ SSD Spill detected (${Math.round(mg.ssd_spill_mb)} MB read from disk): host RAM is too low for all model experts.`;
    b.hidden = false;
  } else {
    b.hidden = true;
  }
}

// ── async jobs: today's numbers, the queue and the dead letters (jobs.py) ─────────────────────
let deadLetters = [], deadFetchedAt = 0;
function renderJobs() {
  const j = status.jobs, board = $("#jbBoard");
  board.hidden = !j;
  if (!j) return;
  // the job queue: queued jobs (one whose model is loading included) plus the one generating
  const inGpu = gpuJobIds();
  const bgWaiting = (j.waiting || []).filter((w) => !inGpu.has(w.id)).length;
  const gpuQueued = (status.queue || []).length;
  const agentWaiting = (status.tasks?.waiting || []).length;
  const gpuRunning = status.running ? 1 : 0;
  const bgRunning = (j.running && status.running?.request_id !== j.running.id) ? 1 : 0;
  const running = gpuRunning + bgRunning;
  const queued = running + gpuQueued + agentWaiting + bgWaiting;
  const queuedSub = [running ? `${running} running` : "",
    j.waiting_retry ? `${j.waiting_retry} retrying` : ""].filter(Boolean).join(" · ");
  const dead = j.suspended + j.failed;
  const card = (k, v, sub = "", cls = "") => `<div class="jb-card ${cls}"><span class="jb-k">${k}</span><span class="jb-v">${v}</span>${sub ? `<small>${sub}</small>` : ""}</div>`;
  // the counters run from the gateway's local midnight; say when that was in the viewer's time
  const since = new Date((j.since ?? 0) * 1000), midnight = new Date(); midnight.setHours(0, 0, 0, 0);
  const hhmm = since.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  $("#jbSince").textContent = "Requests and jobs since " +
    (since.getTime() === midnight.getTime() ? "00:00 today" : `${since.toLocaleDateString()} ${hhmm}`);
  $("#jbCards").innerHTML = [
    card("Requests", j.today_requests, `${j.today_cancelled ?? 0} cancelled`),
    card("Succeeded", j.today_success, `${j.today_cached ?? 0} cache`, j.today_success ? "ok" : ""),
    card("Failed", j.today_failed, dead ? `${dead} dead` : "", j.today_failed ? "bad" : ""),
    card("Queued", queued, queuedSub),
  ].join("");
  $("#jbDeadN").textContent = String(dead);
  $("#jbDeadN").classList.toggle("bad", dead > 0);
  if (store.get("view", "chat") === "models") refreshDead(false);
}
async function refreshDead(force) {
  const n = status.jobs.suspended + status.jobs.failed;
  if (!n) { deadLetters = []; renderDead(); return; }
  if (!force && deadLetters.length === n && Date.now() - deadFetchedAt < 10000) return;
  deadFetchedAt = Date.now();
  try { deadLetters = (await api("/v1/jobs?status=suspended,failed&limit=100")).jobs; renderDead(); } catch (e) { /* the next poll retries */ }
}
function renderDead() {
  const ago = (t) => { const s = Math.max(0, Date.now() / 1000 - t); return s < 90 ? "just now" : s < 5400 ? Math.round(s / 60) + " min ago" : s < 172800 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " d ago"; };
  $("#jbDeadList").innerHTML = deadLetters.length ? deadLetters.map((d) => `<li class="jb-dead-row">
    <div class="jb-dead-main"><b>${esc(prof(d.model)?.name || d.model)}</b><span class="jb-tag">${esc(d.priority)}</span><span class="jb-tag ${d.status === "suspended" ? "warn" : "bad"}">${d.status === "suspended" ? "gave up after " + d.attempts + " tries" : "rejected"}</span>
      <small>${esc(d.dedup_key || d.id)} · ${ago(d.finished || d.created)}</small>
      <p class="jb-err">${esc(d.error_kind || "error")}: ${esc(d.error || "")}</p></div>
    <div class="jb-dead-actions"><button type="button" class="ghost" data-act="resume" data-id="${esc(d.id)}">Resume</button><button type="button" class="ghost danger" data-act="discard" data-id="${esc(d.id)}">Discard</button></div></li>`).join("")
    : `<li class="jb-empty">Nothing here.</li>`;
}
$("#jbDeadList").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  if (btn.dataset.act === "discard" && btn.dataset.armed !== "1") {      // dropping a job is for good: ask once
    btn.dataset.armed = "1"; btn.textContent = "Confirm?";
    setTimeout(() => { if (btn.isConnected) { btn.dataset.armed = ""; btn.textContent = "Discard"; } }, 4000);
    return;
  }
  btn.disabled = true;
  try {
    await api(`/v1/jobs/${encodeURIComponent(btn.dataset.id)}${btn.dataset.act === "resume" ? "/resume" : ""}`,
      { method: btn.dataset.act === "resume" ? "POST" : "DELETE" });
    await refreshDead(true);
    pollStatus();
  } catch (err) { banner(err.message); btn.disabled = false; }
});
// CPU, RAM, GPU and VRAM of the machine running the gateway (refreshed with the 2-second status poll).
function renderResources() {
  const s = status.system, g = status.gpu;
  const gb = (mb) => (mb / 1024).toFixed(1);
  const meters = [];
  if (s) {
    meters.push({ k: "CPU", pct: s.cpu_percent, v: `${Math.round(s.cpu_percent)}%`, t: `${s.cpu_count} threads` });
    meters.push({ k: "RAM", pct: 100 * s.memory_used_mb / s.memory_total_mb, v: `${gb(s.memory_used_mb)}/${gb(s.memory_total_mb)} GB`, t: "System memory" });
  }
  if (g) {
    meters.push({ k: "GPU", pct: g.utilization, v: `${g.utilization}%`, t: g.name });
    meters.push({ k: "VRAM", pct: 100 * g.memory_used_mb / g.memory_total_mb, v: `${gb(g.memory_used_mb)}/${gb(g.memory_total_mb)} GB`, t: g.name + " memory" });
  }
  const box = $("#res");
  const open = store.get("resOpen", false);      // collapsed until the user opens it
  const onModels = store.get("view", "chat") === "models";   // the GPU queue is shown only on the Models page
  $("#resToggle").hidden = !meters.length;
  $("#resToggle").textContent = open ? "Resources ▾" : "Resources ▸";
  $("#resToggle").setAttribute("aria-expanded", String(open));
  box.hidden = !meters.length || !open;
  box.innerHTML = meters.map((m) => `<div class="res-item" title="${esc(m.t)}">
    <span class="res-k">${m.k}</span><span class="res-v">${m.v}</span>
    <span class="meter"><span class="meter-fill${m.pct >= 90 ? " hot" : ""}" style="width:${Math.min(100, m.pct).toFixed(0)}%"></span></span></div>`).join("")
    + (onModels ? renderQueue() : "");
  const inQueue = gpuJobIds();
  const bg = (status.jobs?.waiting || []).filter((b) => !inQueue.has(b.id)).length;
  const n = onModels ? (status.queue?.length || 0) + (status.tasks?.waiting?.length || 0) + bg : 0;
  $("#resToggle").innerHTML = (open ? "Resources ▾" : "Resources ▸") +
    (n ? `<span class="badge" title="${n} waiting for the GPU or to start">${n}</span>` : "");
}

// Background jobs already holding or waiting for the GPU: the scheduler lists them itself. A job stays
// "queued" in jobs.py until its model is loaded, so this keeps it from being shown twice.
function gpuJobIds() {
  return new Set([status.running, ...(status.queue || [])].filter(Boolean).map((x) => x.request_id));
}
// The GPU scheduler's state (manager.py + agent/dispatch.py), shown only in the Resources panel.
function who(item) {
  const name = prof(item.model)?.name || item.model;
  const by = item.title ? `Agent “${item.title}”` : { chat: "Chat", agent: "Agent", omp: "OMP", api: "API client", admin: "Model load" }[item.source] || item.source;
  return `${esc(by)} · ${esc(name)}`;
}
// The GPU queue as one ordered list: the running job boxed on top (or Empty), then the jobs
// waiting for the GPU in the order they will run, then agent tasks waiting to start.
function jobRows() {
  const run = status.running, queue = status.queue || [], leases = status.leases || [];
  const waiting = status.tasks?.waiting || [];
  const rows = [];
  if (run) {
    const kept = leases.find((l) => l.id === run.lease);
    rows.push(`<li class="job running"><span class="job-n">Running</span><span class="job-what">${who(run)}
      <small>${run.running_s ?? 0}s${kept ? " · keeps the model until the task ends" : ""}</small></span></li>`);
  } else {
    const kept = leases[0];
    rows.push(`<li class="job running idle"><span class="job-n">Running</span><span class="job-what">Empty${kept
      ? `<small>${esc(kept.title ? `Agent “${kept.title}”` : kept.id)} keeps ${esc(prof(kept.model)?.name || kept.model)} between its steps</small>` : ""}</span></li>`);
  }
  let n = 0;
  for (const q of queue) {
    rows.push(`<li class="job"><span class="job-n">${++n}</span><span class="job-what">${who(q)}<small>waiting ${q.waiting_s}s</small></span></li>`);
  }
  for (const w of waiting) {
    rows.push(`<li class="job"><span class="job-n">${++n}</span><span class="job-what">Agent “${esc(w.title)}”<small>task waiting to start · ${w.waiting_s}s</small></span></li>`);
  }
  // background jobs (jobs.py) not yet asking for the GPU, in the order they will run
  const inQueue = gpuJobIds();
  for (const b of status.jobs?.waiting || []) {
    if (inQueue.has(b.id)) continue;
    const when = b.retry_in_s ? `retry in ${b.retry_in_s}s` : b.priority === "idle_only" ? "runs when the GPU is idle" : `waiting ${b.waiting_s}s`;
    rows.push(`<li class="job"><span class="job-n">${++n}</span><span class="job-what">Background job · ${esc(prof(b.model)?.name || b.model)}<small>${esc(b.priority)} · ${when}</small></span></li>`);
  }
  return rows.join("");
}
function formatProtection(guard) {
  const name = guard?.owner || guard?.sources?.[0];
  if (!guard?.grace_s || !name) return "protection, off";
  if (guard.active) return `${name} protection, active`;
  if (guard.remaining_s > 0) return `${name} protection, ${Math.ceil(guard.remaining_s)}s left`;
  return `${name} protection, idle`;
}
function renderQueue() {
  const guard = status.protection || status.omp;
  const label = formatProtection(guard);
  const seconds = (ms) => ms == null ? "—" : (ms / 1000).toFixed(2);
  const rows = (status.recent_latency || []).map((r) => {
    const hit = r.input_tokens && r.cached_tokens != null ?
      (100 * r.cached_tokens / r.input_tokens).toFixed(1) + "%" : "—";
    return `<tr title="${esc(r.model)}"><td>${esc(r.source)}</td>
      <td>${seconds(r.prefill_ms)}</td><td>${seconds(r.ttft_ms)}</td><td>${seconds(r.visible_ms)}</td>
      <td>${hit}</td><td>${r.reasoning_tokens ?? "—"}</td></tr>`;
  }).join("");
  return `<ol class="jobs res-queue">${jobRows()}</ol>
    <div class="res-queue latency"><div class="latency-head"><strong>${esc(label)}</strong>
      <a class="latency-link" href="/latency" target="_blank" rel="noopener">Details ↗</a></div>
    ${rows ? `<table><caption>Latest replies · seconds</caption><thead><tr><th>Source</th>
      <th>Prefill</th><th>TTFT</th><th>Answer</th><th>Reuse</th><th>Reason tokens</th></tr></thead>
      <tbody>${rows}</tbody></table>` : ""}</div>`;
}

// ── settings page ─────────────────────────────────────────────────────────
let savedTimer = null;
function flashSaved(msg = "Saved") {
  const el = $("#settingsSaved");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(savedTimer);
  savedTimer = setTimeout(() => { el.hidden = true; }, 2200);
}
function fillSettings(s) {
  if (!s) return;
  $("#setDefaultThinking").value = s.default_thinking || "low";
  const srcs = Array.isArray(s.protected_sources) ? s.protected_sources : ["omp"];
  const sel = $("#setProtectedHarness");
  const first = srcs[0] || "off";
  if (![...sel.options].some((o) => o.value === first)) {
    const opt = document.createElement("option");
    opt.value = first; opt.textContent = first;
    sel.appendChild(opt);
  }
  sel.value = first;
  $("#setOmpGrace").value = String(s.omp_grace_s ?? 600);
  $("#setOmpMaxDefer").value = String(s.omp_max_defer_s ?? 1800);
}
function readProtectedSources() {
  const v = $("#setProtectedHarness").value;
  return v === "off" ? [] : [v];
}
async function loadSettings() {
  try {
    const data = await api("/api/settings");
    fillSettings(data.settings);
  } catch (err) { banner(err.message); }
}
async function saveSettingsPatch(patch) {
  try {
    const data = await api("/api/settings", { method: "POST", body: JSON.stringify(patch) });
    fillSettings(data.settings);
    flashSaved("Saved");
    pollStatus();
  } catch (err) { banner(err.message); }
}
$("#setDefaultThinking").addEventListener("change", (e) => saveSettingsPatch({ default_thinking: e.target.value }));
$("#setProtectedHarness").addEventListener("change", () => saveSettingsPatch({ protected_sources: readProtectedSources() }));
$("#saveOmpBtn").addEventListener("click", () => saveSettingsPatch({
  protected_sources: readProtectedSources(),
  omp_grace_s: Number($("#setOmpGrace").value),
  omp_max_defer_s: Number($("#setOmpMaxDefer").value),
}));
$("#resetSettingsBtn").addEventListener("click", async () => {
  try {
    const data = await api("/api/settings/reset", { method: "POST" });
    fillSettings(data.settings);
    flashSaved("Reset to defaults");
    pollStatus();
  } catch (err) { banner(err.message); }
});

$("#resToggle").addEventListener("click", () => { store.set("resOpen", !store.get("resOpen", false)); renderResources(); });

let offline = false;
async function pollStatus() {
  try {
    status = await api("/api/status");
    if (offline) { offline = false; banner(""); }
    renderStatus();
  } catch (e) {
    if (e instanceof TypeError) { offline = true; banner("Cannot reach llm-gateway, retrying…", "info"); }
  }
}
// While the GPU is busy, the first click only arms the button; a second click within 4 s releases.
let releaseArmed = null;
$("#unloadBtn").addEventListener("click", async () => {
  const btn = $("#unloadBtn");
  if (status.busy && !releaseArmed) {
    btn.textContent = "Confirm?";
    releaseArmed = setTimeout(() => { releaseArmed = null; btn.textContent = "Release GPU"; }, 4000);
    return;
  }
  clearTimeout(releaseArmed); releaseArmed = null;
  btn.textContent = "Release GPU"; btn.disabled = true;
  try { status = await api("/api/unload?force=true", { method: "POST" }); renderStatus(); } catch (e) { banner(e.message); }
  btn.disabled = false;
});

// ── models page ───────────────────────────────────────────────────────────
// ── real-request speed (/api/speed): mean ± std per model, a histogram and the speed over time ──
const SPEED_MAX = 80;            // tok/s at the right end of every speed bar and chart
let speedData = null, speedAt = 0, speedLoading = false;
async function loadSpeed(force) {
  if (speedLoading || (!force && Date.now() - speedAt < 60000)) return;
  speedLoading = true;
  try {
    speedData = await api(`/api/speed?days=${$("#speedDays").value}`);
    speedAt = Date.now();
    renderModels();
  } catch { /* keep the last numbers; the status poll reports a dead gateway */ } finally { speedLoading = false; }
}
const pct = (v) => Math.max(0, Math.min(100, v / SPEED_MAX * 100));
function realUseBar(s) {
  if (!s) return "";
  if (s.n < 5) return `<div class="speed real"><span class="lbl">Real use</span><span class="note">${s.n ? `n=${s.n}, not enough data` : `${s.requests} short repl${s.requests === 1 ? "y" : "ies"} only`}</span></div>`;
  const lo = s.std ? s.mean - s.std : s.mean, hi = s.std ? s.mean + s.std : s.mean;
  return `<div class="speed real" title="Mean of ${s.n} replies of ${speedData.min_tokens}+ tokens; the light band is ± one standard deviation">
    <span class="lbl">Real use</span><span class="track"><span class="fill${s.mean < 30 ? " slow" : ""}" style="width:${pct(s.mean)}%"></span>
    <span class="band" style="left:${pct(lo)}%;width:${pct(hi) - pct(lo)}%"></span><span class="goal"></span></span>
    <span class="val">${s.mean}${s.std != null ? ` ± ${s.std}` : ""} tok/s</span></div>`;
}
function speedCharts(s) {
  const W = 300, H = 80, x = (v) => (Math.min(v, SPEED_MAX) / SPEED_MAX * W).toFixed(1);
  const ticks = [0, 20, 40, 60, 80].map((t) => `<text x="${x(t)}" y="${H + 12}" text-anchor="middle">${t}</text>`).join("");
  const top = Math.max(...s.histogram.bins.map(([, n]) => n));
  const bars = s.histogram.bins.map(([b, n]) => { const h = n / top * (H - 4);
    return `<rect x="${x(b)}" y="${(H - h).toFixed(1)}" width="${Math.max(1, x(s.histogram.step) - 1)}" height="${h.toFixed(1)}"><title>${b}–${b + s.histogram.step} tok/s: ${n}</title></rect>`; }).join("");
  const hist = `<svg class="chart" viewBox="-10 -2 ${W + 20} ${H + 16}" role="img" aria-label="Histogram of reply speeds">
    ${bars}<line class="mean" x1="${x(s.mean)}" x2="${x(s.mean)}" y1="0" y2="${H}"/><line class="axis" x1="0" x2="${W}" y1="${H}" y2="${H}"/>${ticks}</svg>`;
  const t0 = speedData.since || s.points[0][0], t1 = Date.now() / 1000, span = Math.max(1, t1 - t0);
  const y = (v) => (H - Math.min(v, SPEED_MAX) / SPEED_MAX * H).toFixed(1);
  const dots = s.points.map(([t, v]) => `<circle cx="${((t - t0) / span * W).toFixed(1)}" cy="${y(v)}" r="1.8"><title>${new Date(t * 1000).toLocaleString()}: ${v} tok/s</title></circle>`).join("");
  const yticks = [0, 40, 80].map((t) => `<text x="-4" y="${(+y(t) + 3).toFixed(1)}" text-anchor="end">${t}</text>`).join("");
  const scatter = `<svg class="chart" viewBox="-22 -4 ${W + 24} ${H + 18}" role="img" aria-label="Reply speed over time">
    <line class="goal" x1="0" x2="${W}" y1="${y(30)}" y2="${y(30)}"/><line class="axis" x1="0" x2="${W}" y1="${H}" y2="${H}"/>${dots}${yticks}
    <text x="0" y="${H + 13}">${new Date(t0 * 1000).toLocaleDateString()}</text><text x="${W}" y="${H + 13}" text-anchor="end">now</text></svg>`;
  const nums = [["Mean", s.mean], ["Std dev", s.std ?? "—"], ["Median", s.median], ["p10 / p90", `${s.p10} / ${s.p90}`],
    ["Min / max", `${s.min} / ${s.max}`], ["Replies", `${s.n} of ${s.requests} (${speedData.min_tokens}+ tokens)`],
    ["Prompt reading", s.prompt_tps_median ? `${s.prompt_tps_median} tok/s median` : "—"],
    ["First token", s.prompt_ms_median ? `${(s.prompt_ms_median / 1000).toFixed(2)} s median` : "—"]];
  return `<div class="charts"><figure>${hist}<figcaption>Replies by speed (tok/s)</figcaption></figure>
    <figure>${scatter}<figcaption>Speed over time; dashed line 30 tok/s</figcaption></figure></div>
    <dl>${nums.map(([k, v]) => `<dt>${k}</dt><dd>${esc(String(v))}</dd>`).join("")}</dl>`;
}
function renderModels() {
  const list = $("#modelList");
  loadSpeed();
  const ranked = byRank(profiles);
  list.innerHTML = ranked.map((p, i) => {
    const sec = sizeSection(p);
    const head = i === 0 || sizeSection(ranked[i - 1]) !== sec
      ? `<h3 class="size-section">${sectionTitle(ranked.filter((q) => sizeSection(q) === sec))}</h3>` : "";
    const active = p.id === status.active;
    const loading = p.id === status.loading || p.id === pendingActivate;
    const bar = (label, v) => v ? `<div class="speed"><span class="lbl">${label}</span><span class="track"><span class="fill${v < 30 ? " slow" : ""}" style="width:${Math.min(100, v / 80 * 100)}%"></span><span class="goal"></span></span><span class="val">${v} tok/s</span></div>` : "";
    const busyNote = status.loading ? "Another model is loading; switching is possible once it finishes" : "The current model is in use; switching is possible once it finishes";
    const btn = active ? `<button type="button" class="ghost" disabled>Loaded</button>`
      : loading ? `<button type="button" class="ghost" disabled>Loading…</button>`
      : status.busy ? `<button type="button" class="ghost" disabled title="${busyNote}">In use</button>`
      : `<button type="button" class="primary" data-activate="${esc(p.id)}">Load</button>`;
    const quant = p.quant ? `<span>Quant <b>${esc(p.quant)}</b>${p.bits ? ` · avg ${p.bits} bit` : ""}</span>` : "";
    const details = [
      ["Model file", p.model],
      ["Parameters", p.params_b ? `${p.params_b}B` : ""],
      ["Avg bits", p.bits ? `${p.bits} bits per parameter (file size ÷ parameters, including unquantized parts such as embeddings)` : ""],
      ["Launch flags", p.args?.length ? p.args.join(" ") : ""],
      ["Notes", p.notes],
    ].filter(([, v]) => v);
    return head + `<article class="model${active ? " active" : ""}">
      <div class="name">${esc(p.name)} <span class="id">${esc(p.id)}</span>
        ${engineTag(p)}${p.type ? `<span class="tag">${p.type === "moe" ? "MoE" : "Dense"}</span>` : ""}
        ${p.placement ? `<span class="tag ${p.placement === "gpu" ? "on-gpu" : "on-cpu"}" title="${p.placement === "gpu" ? "The whole model is on the GPU" : "Too big for the GPU: part of it runs on the CPU / system RAM"}">${p.placement === "gpu" ? "GPU" : "GPU+CPU"}</span>` : ""}
        ${active ? '<span class="tag on">Loaded</span>' : ""}</div>
      <div class="facts"><span>context <b>${fmtCtx(p.context)}</b>${p.max_context ? ` / max ${fmtCtx(p.max_context)}` : ""}</span>
        ${quant}${p.size_gb ? `<span>Size <b>${p.size_gb} GB</b></span>` : ""}</div>
      <div class="act">${btn}</div>
      ${bar("Chinese", p.speed_zh_tps)}${bar("English code", p.speed_tps)}${realUseBar(speedData?.models[p.id])}
      ${speedData?.models[p.id]?.n >= 5 ? `<details class="more" data-id="speed:${esc(p.id)}"${openDetails.has("speed:" + p.id) ? " open" : ""}><summary>Real use: ${speedData.days ? `last ${speedData.days} day${speedData.days === 1 ? "" : "s"}` : "everything recorded"}, n=${speedData.models[p.id].n}</summary>
        ${speedCharts(speedData.models[p.id])}</details>` : ""}
      ${details.length ? `<details class="more" data-id="${esc(p.id)}"${openDetails.has(p.id) ? " open" : ""}><summary>Details</summary>
        <dl>${details.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("")}</dl></details>` : ""}
    </article>`;
  }).join("");
}
const openDetails = new Set();  // survive the 2-second re-render
$("#modelList").addEventListener("toggle", (e) => {
  const id = e.target.dataset?.id;
  if (id) e.target.open ? openDetails.add(id) : openDetails.delete(id);
}, true);
$("#modelList").addEventListener("click", async (e) => {
  const id = e.target.closest("[data-activate]")?.dataset.activate;
  if (!id) return;
  pendingActivate = id; renderModels(); banner("");
  pollStatus();
  try { status = await api("/api/activate", { method: "POST", body: JSON.stringify({ id }) }); }
  catch (err) { banner(err.message === BUSY_MSG ? BUSY_MSG : "Model failed to load: " + err.message, err.message === BUSY_MSG ? "info" : "error"); }
  pendingActivate = null; pollStatus();
});

// ── chat ──────────────────────────────────────────────────────────────────
function saveConvs() { store.set("convs", convs); store.set("current", currentId); }
function current() { return convs.find((c) => c.id === currentId); }
function newConv() {
  const c = { id: Date.now().toString(36), title: "New chat", model: chatProfileId() || status.active, messages: [] };
  convs.unshift(c); currentId = c.id; saveConvs(); renderConvs(); renderMessages();
}
function renderConvs() {
  $("#convList").innerHTML = convs.map((c) => `<li class="${c.id === currentId ? "on" : ""}">
    <button type="button" class="title" data-open="${c.id}">${esc(c.title)}</button>
    <button type="button" class="ren" data-rename="${c.id}" aria-label="Rename">✎</button>
    <button type="button" class="del" data-del="${c.id}" aria-label="Delete">✕</button></li>`).join("");
}
// Rename in place (chat and agent lists): the title becomes a text box; Enter or tapping elsewhere
// saves, Esc cancels.
function inlineRename(li, current, save) {
  const btn = li.querySelector(".title");
  const input = document.createElement("input");
  input.className = "rename";
  input.value = current;
  input.maxLength = 120;
  input.setAttribute("aria-label", "New name");
  btn.replaceWith(input);
  input.focus(); input.select();
  let done = false;
  const finish = async (keep) => {
    if (done) return;
    done = true;
    const name = input.value.trim();
    if (keep && name && name !== current) {
      try { await save(name); return; } catch (e) { banner(e.message); }
    }
    input.replaceWith(btn);
  };
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); finish(true); }
    if (e.key === "Escape") { e.stopPropagation(); finish(false); }   // don't also close the drawer
  });
  input.addEventListener("blur", () => finish(true));
}
$("#convList").addEventListener("click", (e) => {
  const open = e.target.closest("[data-open]")?.dataset.open;
  const del = e.target.closest("[data-del]")?.dataset.del;
  const ren = e.target.closest("[data-rename]")?.dataset.rename;
  if (ren) {
    const c = convs.find((x) => x.id === ren);
    if (c) inlineRename(e.target.closest("li"), c.title, (name) => { c.title = name; saveConvs(); renderConvs(); });
    return;
  }
  if (open) { currentId = open; const c = current(); if (c?.model && prof(c.model)) selectChatProfile(c.model); saveConvs(); renderConvs(); renderMessages(); renderChatHead(); setConvsOpen(false); }
  if (del) { convs = convs.filter((c) => c.id !== del); if (currentId === del) currentId = convs[0]?.id || null; saveConvs(); renderConvs(); renderMessages(); }
});
function setConvsOpen(open) {
  $("#convs").classList.toggle("open", open);
  $("#scrim").hidden = !open;
}
$("#newChat").addEventListener("click", () => { newConv(); setConvsOpen(false); $("#input").focus(); });
$("#toggleConvs").addEventListener("click", () => setConvsOpen(!$("#convs").classList.contains("open")));
$("#closeConvs").addEventListener("click", () => setConvsOpen(false));
$("#scrim").addEventListener("click", () => setConvsOpen(false));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("#convs").classList.contains("open")) setConvsOpen(false); });

// Profiles with the same "group" are one model (same file and settings) on different engines: the model
// menu lists the group once, and the engine menu next to it picks the profile.
// A menu pair is { model, engine, wrap }: the model <select>, the engine <select> and the element that hides it.
// The Chat and Agent pages use the same pair of menus. note(p) adds to an option's hint line.
const groupOf = (p) => p.group || p.id;
const groupMembers = (p) => byName(profiles.filter((q) => groupOf(q) === groupOf(p)));
const profileHint = (p, note) => [note(p), p.quant, p.speed_zh_tps ? `~${p.speed_zh_tps} tok/s` : ""].filter(Boolean).join(" · ");
function fillModelMenu(menus, note = () => "") {
  menus.model.innerHTML = byRank(profiles.filter((p) => groupMembers(p)[0].id === p.id)).map((p) => {
    const members = groupMembers(p);
    const hint = members.length > 1 ? members.map(note).find(Boolean) || "" : profileHint(p, note);
    return modelOption(p.id, members.length > 1 ? p.group : p.name, p.context, hint, engineTags(members), members.length > 1);
  }).join("");
  menus.note = note;
}
function pickedProfileId(menus) {
  const p = prof(menus.model.value);
  return p && groupMembers(p).length > 1 ? menus.engine.value : menus.model.value;
}
function fillEngineMenu(menus, id) {
  const p = prof(menus.model.value);
  const members = p ? groupMembers(p) : [];
  const sel = menus.engine;
  menus.wrap.hidden = members.length < 2;
  if (members.length < 2) return;
  const key = members.map((m) => m.id).join(",");
  if (sel.dataset.key !== key) {
    sel.innerHTML = members.map((m) => `<option value="${esc(m.id)}" data-tags="${esc(engineTags([m]))}" data-tagonly data-hint="${esc(
      profileHint(m, menus.note || (() => "")))}">${esc(m.engine || m.backend)}</option>`).join("");
    sel.dataset.key = key;
  }
  sel.value = members.some((m) => m.id === id) ? id : members[0].id;
}
function selectProfile(menus, id) {   // show a profile in the model and engine menus
  const p = prof(id);
  if (!p) return;
  menus.model.value = groupMembers(p)[0].id;
  fillEngineMenu(menus, id);
}
const chatMenus = { model: $("#chatModel"), engine: $("#chatEngine"), wrap: $("#chatEngineWrap") };
const chatProfileId = () => pickedProfileId(chatMenus);
const selectChatProfile = (id) => selectProfile(chatMenus, id);
function renderChatHead() {
  const sel = $("#chatModel");
  if (!sel.options.length && profiles.length) {
    fillModelMenu(chatMenus);
    const saved = store.get("model", null);
    selectChatProfile((saved && prof(saved)) ? saved : (status.active || profiles[0].id));
  }
  const p = prof(chatProfileId());
  if (!p) return;
  const note = p.id === status.active ? "loaded" : "switches on send";
  const used = estimateTokens(current()?.messages || []);
  const usedTxt = used ? `~${used >= 1024 ? (used / 1024).toFixed(1) + "K" : used} / ` : "";
  $("#chatCtx").textContent = `context ${usedTxt}${fmtCtx(p.context)} · ${note}`;
}
// Every model shows which engine runs it, as a coloured tag.
// The coloured tag is the inference engine; a grey tag names the app that launches it, when that is not the
// gateway. Ollama is an app, not an engine: its logs show every model here loaded through llama.cpp's llama-server.
const ENGINES = { llamacpp: "llama.cpp", strata: "Strata" };
const engineKey = (p) => p.backend === "ollama" ? "llamacpp" : (p.engine || p.backend);
const appOf = (p) => p.backend === "ollama" ? "Ollama" : "";
const tagList = (p) => [[ENGINES[engineKey(p)] || engineKey(p), `eng-${engineKey(p)}`], ...(appOf(p) ? [[appOf(p), "app"]] : [])];
const engineTag = (p) => tagList(p).map(([label, cls]) => `<span class="tag ${esc(cls)}">${esc(label)}</span>`).join("");
const engineTags = (list) => (list.length > 1 ? list.map((p) => tagList(p)[0]) : tagList(list[0]))
  .map(([label, cls]) => `${label}|${cls}`).join(";");   // for the picker
// Engine menus list a group's profiles alphabetically ("Qwen3 8B" before "Qwen3 14B": numbers compare as numbers).
const byName = (list) => [...list].sort((x, y) => x.name.localeCompare(y.name, undefined, { numeric: true }));
// Model lists come in size sections, biggest first. Inside a section: Qwen, then Gemma, then the rest;
// newer versions first (Qwen4 before Qwen3.6), then longer context, then profiles added later to config.json.
const sizeB = (p) => parseFloat((p.name.match(/(\d+(?:\.\d+)?)B\b/) || [])[1]) || p.params_b || 0;   // "Gemma 4 26B-A4B" -> 26
const SIZE_SECTIONS = [30, 14, 10, 0];   // 30B and up, 14-29B, 10-13B, under 10B
const sizeSection = (p) => SIZE_SECTIONS.findIndex((min) => sizeB(p) >= min);
const family = (p) => /^qwen/i.test(p.id) ? 0 : /^gemma/i.test(p.id) ? 1 : 2;
const version = (p) => parseFloat((p.id.match(/^[a-z]+(\d+(?:\.\d+)?)/i) || [])[1]) || 0;   // qwen3.6-35b -> 3.6
const byRank = (list) => [...list].sort((x, y) => sizeSection(x) - sizeSection(y) || family(x) - family(y) ||
  version(y) - version(x) || sizeB(y) - sizeB(x) || (y.context || 0) - (x.context || 0) || profiles.indexOf(y) - profiles.indexOf(x));
// Section title from the sizes in it: "30–35B", "12B".
function sectionTitle(members) {
  const sizes = members.map(sizeB), lo = Math.min(...sizes), hi = Math.max(...sizes);
  return lo === hi ? `${lo}B` : `${lo}–${hi}B`;
}
// Closed menu: "Qwen3 8B · 32K"; open menu: the full name plus a hint line.
function modelOption(id, name, context, hint, tags = "", multi = false) {
  const short = `${name.split(" · ")[0]} · ${fmtCtx(context)}`;
  return `<option value="${esc(id)}" data-short="${esc(short)}"${tags ? ` data-tags="${esc(tags)}"` : ""}${multi ? " data-multi" : ""} data-hint="${esc(`context ${fmtCtx(context)}${hint ? " · " + hint : ""}`)}">${esc(name)}</option>`;
}
// Same rough estimate the server uses: CJK chars ≈ 1 token, other text ≈ 3.5 chars per token.
function estimateTokens(messages) {
  return messages.reduce((sum, m) => {
    const t = (m.content || "");
    const cjk = (t.match(/[　-鿿가-힯豈-﫿＀-￯]/g) || []).length;
    return sum + 6 + cjk + Math.round((t.length - cjk) / 3.5);
  }, 0);
}
$("#thinkToggle").checked = store.get("think", false);
$("#thinkToggle").addEventListener("change", () => store.set("think", $("#thinkToggle").checked));
function chatModelChanged() { const id = chatProfileId(); store.set("model", id); const c = current(); if (c) { c.model = id; saveConvs(); } renderChatHead(); }
$("#chatModel").addEventListener("change", () => { fillEngineMenu(chatMenus, store.get("model", null)); chatModelChanged(); });
$("#chatEngine").addEventListener("change", chatModelChanged);

function msgEl(m) {
  const div = document.createElement("div");
  div.className = "msg " + m.role;
  if (m.role === "user") {
    div.innerHTML = `<div class="body"></div>`;
    div.querySelector(".body").textContent = m.content;
  } else {
    div.innerHTML = `${m.reasoning ? `<details class="think"><summary>Reasoning</summary><div></div></details>` : ""}<div class="body${m.error ? " error" : ""}"></div><div class="meta"></div>`;
    if (m.reasoning) div.querySelector(".think div").textContent = m.reasoning;
    div.querySelector(".body").innerHTML = m.error ? esc(m.error) : md(m.content || "");
    div.querySelector(".meta").textContent = m.meta || "";
  }
  return div;
}
function renderMessages() {
  const box = $("#messages");
  const c = current();
  box.innerHTML = "";
  if (!c || !c.messages.length) { box.innerHTML = $("#emptyTpl").innerHTML; return; }
  c.messages.forEach((m) => box.appendChild(msgEl(m)));
  box.scrollTop = box.scrollHeight;
}

async function send(text) {
  let c = current();
  if (!c) { newConv(); c = current(); }
  const model = chatProfileId();
  c.model = model;
  if (!c.messages.length) c.title = text.slice(0, 40);
  c.messages.push({ role: "user", content: text });
  const reply = { role: "assistant", content: "", reasoning: "", meta: "" };
  c.messages.push(reply);
  saveConvs(); renderConvs(); renderMessages();

  const box = $("#messages");
  const el = box.lastElementChild;
  const body = el.querySelector(".body");
  const metaEl = el.querySelector(".meta");
  const p = prof(model);
  if (model !== status.active) { metaEl.textContent = `Loading ${p?.name || model}…`; pollStatus(); }
  const working = workingEl("Thinking…");       // until the answer is complete
  el.insertBefore(working, metaEl);

  const history = c.messages.slice(0, -1).filter((m) => !m.error).map((m) => ({ role: m.role, content: m.content }));
  abortCtl = new AbortController();
  $("#sendBtn").hidden = true; $("#stopBtn").hidden = false;
  const t0 = performance.now();
  let tFirst = null, nChunks = 0, usage = null, timings = null;
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: { ...headers(), "X-LLM-Gateway-Source": "chat" }, signal: abortCtl.signal,
      body: JSON.stringify({ model, messages: history, stream: true, think: $("#thinkToggle").checked }),
    });
    if (r.status === 401) { showAuth(); throw new Error("API key required"); }
    if (r.status === 409) throw new Error(BUSY_MSG);
    if (!r.ok || !r.body) { const d = await r.json().catch(() => ({})); throw new Error(d?.error?.message || r.statusText); }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim(); buf = buf.slice(idx + 1);
        if (line.startsWith(": llm-gateway ")) {  // server-side auto-compaction notice
          try { reply.compacted = JSON.parse(line.slice(14)); } catch { /* ignore */ }
          continue;
        }
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j; try { j = JSON.parse(data); } catch { continue; }
        if (j.error) throw new Error(j.error.message || "Backend error");
        const d = j.choices?.[0]?.delta || {};
        if (d.content || d.reasoning_content) {
          if (tFirst == null) { tFirst = performance.now(); metaEl.textContent = ""; }
          if (d.content) working.querySelector(".lbl").textContent = "Writing…";
          nChunks++;
        }
        if (d.reasoning_content) reply.reasoning += d.reasoning_content;
        if (d.content) reply.content += d.content;
        if (j.usage) usage = j.usage;
        if (j.timings) timings = j.timings;
        if (d.content || d.reasoning_content) {
          if (reply.reasoning && !el.querySelector(".think")) {
            const det = document.createElement("details"); det.className = "think";
            det.innerHTML = "<summary>Reasoning</summary><div></div>"; el.insertBefore(det, body);
          }
          if (reply.reasoning) {
            el.querySelector(".think div").textContent = reply.reasoning;
            el.querySelector(".think summary").textContent = reply.content ? "Reasoning" : `Thinking… (${reply.reasoning.length} chars)`;
          }
          body.innerHTML = md(reply.content);
          box.scrollTop = box.scrollHeight;
        }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") reply.meta = "Stopped";
    else { reply.error = "Error: " + e.message; }
  } finally {
    const secs = tFirst ? (performance.now() - tFirst) / 1000 : 0;
    const n = timings?.predicted_n || usage?.completion_tokens || nChunks;
    const tps = timings?.predicted_per_second || (secs > 0 ? n / secs : null);
    if (!reply.error && !reply.meta) {
      reply.meta = `${p?.name || model} · ${n} tokens${tps ? ` · ${tps.toFixed(1)} tok/s` : ""}${tFirst ? ` · first token ${((tFirst - t0) / 1000).toFixed(1)}s` : ""}`;
    }
    if (reply.compacted) {
      reply.meta = `${reply.meta ? reply.meta + " · " : ""}the chat outgrew the context: ${reply.compacted.compacted_messages} earlier messages were summarized`;
    }
    abortCtl = null;
    $("#sendBtn").hidden = false; $("#stopBtn").hidden = true;
    saveConvs(); renderMessages(); pollStatus();
  }
}
$("#composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text || abortCtl) return;
  $("#input").value = ""; autosize();
  send(text);
});
$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("#composer").requestSubmit(); }
});
function autosize() { const t = $("#input"); t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, window.innerHeight * 0.4) + "px"; }
$("#input").addEventListener("input", autosize);
$("#stopBtn").addEventListener("click", () => abortCtl?.abort());

// ── API page ──────────────────────────────────────────────────────────────
const apiMenus = { model: $("#apiModel"), engine: $("#apiEngine"), wrap: $("#apiEngineWrap") };   // same menus as Chat
function renderApi() {
  const base = location.origin;
  $("#baseUrl").textContent = base + "/v1";
  const auth = store.get("key", "") ? ' -H "Authorization: Bearer $LLM_GATEWAY_KEY"' : "";
  if (!apiMenus.model.options.length && profiles.length) {
    fillModelMenu(apiMenus, (p) => p.tools ? "recommended for agent work" : "");
    const saved = store.get("apiModel", null);
    selectProfile(apiMenus, prof(saved) ? saved : (status.active || profiles[0].id));
  }
  const example = pickedProfileId(apiMenus) || profiles[0]?.id || "qwen3-8b-q4km-8k-ollama";
  $("#apiModelNote").textContent = `model id: ${example}`;
  const eps = [
    { m: "GET", p: "/v1/models", d: "List all models, with context size and whether each is loaded.", c: `curl ${base}/v1/models${auth}` },
    { m: "POST", p: "/v1/chat/completions", d: "Chat. If model differs from the loaded one, the gateway switches to it. While the GPU is busy the request waits in the queue (see Resources). Streaming supported.", c: `curl ${base}/v1/chat/completions${auth} \\\n  -H "Content-Type: application/json" \\\n  -d '{"model": "${example}", "stream": true,\n       "messages": [{"role": "user", "content": "Hello"}]}'` },
    { m: "GET", p: "/api/status", d: "Loaded model, state (idle / loading / ready / error) and GPU memory.", c: `curl ${base}/api/status${auth}` },
    { m: "POST", p: "/api/activate", d: "Load a model ahead of time (unloads the current one).", c: `curl -X POST ${base}/api/activate${auth} \\\n  -H "Content-Type: application/json" -d '{"id": "${example}"}'` },
    { m: "POST", p: "/api/unload", d: "Unload the current model and free the GPU.", c: `curl -X POST ${base}/api/unload${auth}` },
    { m: "ENV", p: "Claude Code (/v1/messages)", d: "Anthropic Messages API. Pick a model with a large context (64K): Claude Code's prompt and tools alone are ~20K tokens.", c: `ANTHROPIC_BASE_URL=${base}
ANTHROPIC_AUTH_TOKEN=local
ANTHROPIC_MODEL=${example}
ANTHROPIC_DEFAULT_HAIKU_MODEL=${example}
CLAUDE_CODE_MAX_CONTEXT_TOKENS=${prof(example)?.context || 65536}
CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192
CLAUDE_CODE_ATTRIBUTION_HEADER=0` },
    { m: "TOML", p: "Codex (/v1/responses)", d: "OpenAI Responses API, in ~/.codex/config.toml.", c: `model = "${example}"
model_provider = "llmgw"
model_context_window = ${prof(example)?.context || 65536}

[model_providers.llmgw]
name = "llm-gateway"
base_url = "${base}/v1"
wire_api = "responses"` },
    { m: "PY", p: "OpenAI Python SDK", d: "Any OpenAI-compatible tool connects the same way.", c: `from openai import OpenAI\nclient = OpenAI(base_url="${base}/v1", api_key="${store.get("key", "") ? "<your key>" : "none"}")\nr = client.chat.completions.create(\n    model="${example}",\n    messages=[{"role": "user", "content": "Hello"}],\n)\nprint(r.choices[0].message.content)` },
  ];
  $("#endpoints").innerHTML = eps.map((e, i) => `<div class="ep">
    <div class="ep-head"><span class="method${e.m === "POST" ? " post" : ""}">${e.m}</span><code>${esc(e.p)}</code></div>
    <p>${esc(e.d)}</p><pre id="ep${i}">${esc(e.c)}</pre>
    <button type="button" class="ghost copy" data-copy="#ep${i}">Copy</button></div>`).join("");
}
document.addEventListener("click", async (e) => {
  const sel = e.target.closest("[data-copy]")?.dataset.copy;
  if (!sel) return;
  const text = $(sel).textContent;
  const btn = e.target.closest("button");
  try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; }
  catch { const r = document.createRange(); r.selectNodeContents($(sel)); const s = getSelection(); s.removeAllRanges(); s.addRange(r); btn.textContent = "Selected, press Ctrl+C"; }
  setTimeout(() => (btn.textContent = "Copy"), 1500);
});
$("#saveKey").addEventListener("click", () => { store.set("key", $("#apiKey").value.trim()); banner(""); init(); });

// ── boot ──────────────────────────────────────────────────────────────────
async function init() {
  const tpl = document.createElement("template"); tpl.id = "emptyTpl"; tpl.innerHTML = $("#emptyState")?.outerHTML || ""; if (!$("#emptyTpl")) document.body.appendChild(tpl);
  try {
    profiles = (await api("/api/profiles")).profiles;
    status = await api("/api/status");
    $("#keyRow").hidden = !status.auth_required;
  } catch (e) { if (e.message !== "API key required") banner("Cannot reach llm-gateway: " + e.message); return; }
  renderChatHead(); renderStatus(); renderConvs(); renderMessages(); renderApi();
}
enhanceSelect($("#chatModel"), "Model");
$("#speedDays").value = store.get("speedDays", "7");
enhanceSelect($("#speedDays"), "Real use over");
$("#speedDays").addEventListener("change", () => { store.set("speedDays", $("#speedDays").value); loadSpeed(true); });
enhanceSelect($("#chatEngine"), "Engine");
enhanceSelect($("#apiModel"), "Model");
enhanceSelect($("#apiEngine"), "Engine");
function apiModelChanged() { store.set("apiModel", pickedProfileId(apiMenus)); renderApi(); }
$("#apiModel").addEventListener("change", () => { fillEngineMenu(apiMenus, store.get("apiModel", null)); apiModelChanged(); });
$("#apiEngine").addEventListener("change", apiModelChanged);
showView(store.get("view", "chat"));
init();
setInterval(pollStatus, 2000);
