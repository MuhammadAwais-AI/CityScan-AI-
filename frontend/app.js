const state = {
  token: sessionStorage.getItem("cityscan_token") || "",
  activeTab: "overview",
  refreshTimer: null,
};

const TAB_TITLES = {
  overview: ["Overview Dashboard", "Real-time smart-city monitoring, AI detection, and 24-hour resolution verification"],
  live: ["Live Monitoring", "Connected and disconnected cameras, sampling activity, and live previews"],
  incidents: ["Incidents & Evidence Gallery", "Filter incidents, inspect evidence, manage lifecycle statuses, and export reports"],
  map: ["Location-Based Incident Map", "Spatial distribution of monitored cameras and reported incidents"],
  verifications: ["24-Hour Verification History", "Persistent scheduled checks, countdown timers, retries, and AI comparisons"],
  notifications: ["Alerts & Notification Settings", "Authority delivery history, SMTP/simulated mode, and admin controls"],
  cameras: ["Camera Management", "Register RTSP cameras, webcams, or upload simulated street videos"],
  users: ["User & Administrator Management", "Manage PBKDF2-protected RBAC accounts (admin, operator, viewer)"],
  config: ["Reports & System Settings", "Daily/weekly cleanliness digests and sanitized runtime configuration"],
  health: ["System Health", "Background worker, scheduler, CPU/RAM/GPU metrics, and hardware capabilities"],
};

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtLocal(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString();
}

function fmtCountdown(sec) {
  if (sec <= 0) return "Due now";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  return `${h}h ${m}m ${s}s`;
}

function statusPill(status) {
  const s = String(status || "").toLowerCase();
  if (["connected", "resolved", "sent", "apparently_resolved", "completed"].includes(s)) {
    return `<span class="pill pill-success">${esc(status)}</span>`;
  }
  if (["reconnecting", "in progress", "reported", "pending", "simulated", "uncertain"].includes(s)) {
    return `<span class="pill pill-warning">${esc(status)}</span>`;
  }
  if (["offline", "error", "reopened", "failed", "still_present", "unverified", "camera_unavailable"].includes(s)) {
    return `<span class="pill pill-danger">${esc(status)}</span>`;
  }
  return `<span class="pill pill-info">${esc(status)}</span>`;
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "var(--danger)" : "var(--primary)";
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 4500);
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) {
    headers.set("Authorization", `Bearer ${state.token}`);
  }
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...options, headers });
  if (resp.status === 401 && path !== "/api/auth/login") {
    logout();
    throw new Error("Session expired. Please sign in again.");
  }
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const err = await resp.json();
      detail = err.detail || JSON.stringify(err);
    } catch (_) {}
    throw new Error(detail);
  }
  const contentType = resp.headers.get("content-type") || "";
  if (contentType.includes("application/json")) return resp.json();
  return resp;
}

function evidenceUrl(path) {
  return `/api/evidence/file?path=${encodeURIComponent(path)}&token=${encodeURIComponent(state.token)}`;
}

function previewUrl(cameraId) {
  return `/api/cameras/${encodeURIComponent(cameraId)}/preview?token=${encodeURIComponent(state.token)}&t=${Date.now()}`;
}

function showLogin() {
  document.getElementById("login-view").classList.remove("hidden");
  document.getElementById("app-shell").classList.add("hidden");
  if (state.refreshTimer) {
    clearInterval(state.refreshTimer);
    state.refreshTimer = null;
  }
}

function showApp() {
  document.getElementById("login-view").classList.add("hidden");
  document.getElementById("app-shell").classList.remove("hidden");
  loadAllActive();
  if (!state.refreshTimer) {
    state.refreshTimer = setInterval(() => {
      if (state.token) loadAllActive();
    }, 5000);
  }
}

function logout() {
  state.token = "";
  sessionStorage.removeItem("cityscan_token");
  showLogin();
}

async function handleLogin(e) {
  e.preventDefault();
  const errEl = document.getElementById("login-error");
  errEl.classList.add("hidden");
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value;
  try {
    const data = await api("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
    state.token = data.access_token;
    sessionStorage.setItem("cityscan_token", state.token);
    showApp();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tab}`);
  });
  const [title, sub] = TAB_TITLES[tab] || ["CityScan AI", ""];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;
  loadAllActive();
}

async function loadAllActive() {
  const refreshBtn = document.getElementById("refresh-btn");
  if (refreshBtn) {
    refreshBtn.disabled = true;
    refreshBtn.textContent = "Syncing...";
  }
  try {
    const overview = await api("/api/overview");
    renderHeaderStatus(overview);
    if (state.activeTab === "overview") await renderOverview(overview);
    else if (state.activeTab === "live") await renderLiveMonitoring();
    else if (state.activeTab === "incidents") await renderIncidents();
    else if (state.activeTab === "map") await renderMap();
    else if (state.activeTab === "verifications") await renderVerifications();
    else if (state.activeTab === "notifications") await renderNotifications();
    else if (state.activeTab === "cameras") await renderCameras();
    else if (state.activeTab === "users") await renderUsers();
    else if (state.activeTab === "config") await renderConfigAndReports();
    else if (state.activeTab === "health") await renderHealth();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    if (refreshBtn) {
      refreshBtn.disabled = false;
      refreshBtn.textContent = "Refresh";
    }
  }
}

function renderHeaderStatus(overview) {
  const modePill = document.getElementById("mode-pill");
  modePill.textContent = overview.demo_mode ? "Demo Mode" : "24h Production";
  modePill.className = `pill ${overview.demo_mode ? "pill-sim" : "pill-success"}`;

  const demoBanner = document.getElementById("demo-banner");
  const simCount = (overview.cameras && overview.cameras.simulated) || 0;
  if (overview.demo_mode || simCount > 0) {
    demoBanner.textContent = `DEMO MODE / VIRTUAL CCTV ACTIVE — ${simCount} simulated video camera(s), ${
      (overview.cameras && overview.cameras.real) || 0
    } physical camera(s). Simulated detections & intervals are clearly separated from production CCTV.`;
    demoBanner.classList.remove("hidden");
  } else {
    demoBanner.classList.add("hidden");
  }

  const running = Boolean(overview.worker && overview.worker.is_running);
  const chip = document.getElementById("worker-status-chip");
  chip.textContent = running ? "Worker: RUNNING" : "Worker: STOPPED";
  chip.style.borderColor = running ? "var(--success)" : "var(--warning)";

  const toggleBtn = document.getElementById("toggle-worker-btn");
  toggleBtn.textContent = running ? "Stop Monitoring" : "Start Monitoring";
  toggleBtn.dataset.running = running ? "1" : "0";
}

function renderBars(containerId, countsObj, total) {
  const el = document.getElementById(containerId);
  const entries = Object.entries(countsObj || {});
  if (!entries.length) {
    el.innerHTML = `<p class="muted">No data recorded yet.</p>`;
    return;
  }
  const denom = Math.max(total || 1, 1);
  el.innerHTML = entries
    .map(([label, count]) => {
      const pct = Math.round((count / denom) * 100);
      return `
        <div class="bar-row">
          <div class="bar-head"><span>${esc(label)}</span><span>${count} (${pct}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        </div>
      `;
    })
    .join("");
}

async function renderOverview(overview) {
  const infer = (overview.worker && overview.worker.inference) || {};
  const kpis = [
    ["Total Cameras", overview.cameras.total, `${overview.cameras.connected} connected / ${overview.cameras.disconnected} disconnected`],
    ["Active Incidents", overview.incidents.pending, `${overview.incidents.reopened} reopened`],
    ["Resolved Incidents", overview.incidents.resolved, `${overview.incidents.total} total detected`],
    ["Pending 24h Checks", overview.verifications.pending_jobs, `${overview.verifications.total_jobs} total scheduled`],
    ["AI Workers & FPS", `${infer.worker_count || 0} worker(s)`, `${infer.throughput_fps ?? 0} FPS · Model: ${overview.worker.detector_ready ? overview.worker.detector_model : "Unconfigured"}`],
  ];
  document.getElementById("overview-kpis").innerHTML = kpis
    .map(
      ([label, val, sub]) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(label)}</div>
        <div class="kpi-value">${esc(val)}</div>
        <div class="kpi-sub">${esc(sub)}</div>
      </div>`
    )
    .join("");

  renderBars("category-bars", overview.incidents.by_category, overview.incidents.total);
  renderBars("status-bars", overview.incidents.by_status, overview.incidents.total);

  const incidents = await api("/api/incidents");
  const recent = incidents.slice(0, 6);
  document.getElementById("overview-recent-incidents").innerHTML = renderIncidentTable(recent);
}

function renderIncidentTable(items) {
  if (!items.length) return `<p class="muted">No incidents recorded yet.</p>`;
  return `
    <table>
      <thead><tr><th>ID</th><th>Camera</th><th>Location</th><th>Category</th><th>Conf.</th><th>Status</th><th>Created (Local)</th><th>Action</th></tr></thead>
      <tbody>
        ${items
          .map(
            (i) => `
          <tr>
            <td><code>${esc(i.id)}</code></td>
            <td>${esc(i.camera_id)} ${i.is_simulated ? '<span class="pill pill-sim">SIM</span>' : ""}</td>
            <td>${esc(i.location)}</td>
            <td>${esc(i.category)}</td>
            <td>${Number(i.confidence).toFixed(2)}</td>
            <td>${statusPill(i.status)}${i.admin_review_status === "confirmed" ? ' <span class="pill pill-success">Verified</span>' : ""}</td>
            <td>${esc(fmtLocal(i.created_at))}</td>
            <td><button class="btn btn-secondary btn-sm" onclick="openIncidentModal('${esc(i.id)}')">Inspect</button></td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

async function renderLiveMonitoring() {
  const [cameras, stats] = await Promise.all([api("/api/cameras"), api("/api/system/health")]);
  const perCam = (stats.worker && stats.worker.per_camera) || {};
  const grid = document.getElementById("live-camera-grid");
  if (!cameras.length) {
    grid.innerHTML = `<p class="muted">No cameras configured. Add a camera or simulated video under Camera Management.</p>`;
    return;
  }
  grid.innerHTML = cameras
    .map((c) => {
      const m = perCam[c.id] || {};
      return `
      <div class="cam-card">
        <img class="cam-preview" src="${previewUrl(c.id)}" alt="Camera ${esc(c.id)} preview" onerror="this.alt='No live frame yet'; this.style.opacity='0.35';" />
        <div class="cam-body">
          <div class="row-between">
            <strong>${esc(c.name)}</strong>
            ${c.is_simulated ? '<span class="pill pill-sim">SIMULATED</span>' : '<span class="pill pill-info">' + esc(c.source_type.toUpperCase()) + '</span>'}
          </div>
          <div class="row-between">
            <span class="muted">${esc(c.id)} · ${esc(c.location)}</span>
            ${statusPill(c.connection_status)}
          </div>
          <div class="muted">Last frame: ${esc(fmtLocal(c.last_seen))}</div>
          <div class="muted">Backend: ${esc(m.active_backend || c.ingestion_backend || "opencv")} · Sampled: ${m.frames_sampled || 0} · Dropped: ${m.dropped_frames || 0} · Errors: ${m.errors || 0}</div>
          <button class="btn btn-secondary btn-sm" onclick="reconnectCam('${esc(c.id)}')">Reconnect</button>
        </div>
      </div>`;
    })
    .join("");
}

function getFilterQuery() {
  const params = new URLSearchParams();
  const s = document.getElementById("filter-status").value;
  const c = document.getElementById("filter-category").value;
  const sd = document.getElementById("filter-start-date").value;
  const ed = document.getElementById("filter-end-date").value;
  if (s) params.set("status", s);
  if (c) params.set("category", c);
  if (sd) params.set("start_date", sd);
  if (ed) params.set("end_date", ed);
  return params.toString();
}

async function renderIncidents() {
  const qs = getFilterQuery();
  const items = await api(`/api/incidents${qs ? "?" + qs : ""}`);
  const gallery = document.getElementById("evidence-gallery");
  if (!items.length) {
    gallery.innerHTML = `<p class="muted">No incidents match the current filter.</p>`;
    return;
  }
  gallery.innerHTML = items
    .map((inc) => {
      const imgPath = inc.annotated_evidence_path || inc.evidence_path;
      return `
      <div class="evidence-card">
        <img class="cam-preview" src="${evidenceUrl(imgPath)}" alt="Evidence ${esc(inc.id)}" />
        <div class="evidence-body">
          <div class="row-between">
            <strong>${esc(inc.category)}</strong>
            ${statusPill(inc.status)}
          </div>
          <div class="muted">${esc(inc.location)} (${esc(inc.camera_id)})</div>
          <div class="muted">Conf: ${Number(inc.confidence).toFixed(2)} · Obs: ${inc.observation_count} · ${inc.is_simulated ? "Simulated" : "Live"}</div>
          <div class="muted">Detected: ${esc(fmtLocal(inc.created_at))}</div>
          <div class="muted">24h Check Due: ${esc(fmtLocal(inc.verification_due_at))}</div>
          <button class="btn btn-primary btn-sm" onclick="openIncidentModal('${esc(inc.id)}')">Manage &amp; Verify</button>
        </div>
      </div>`;
    })
    .join("");
}

async function renderMap() {
  const [cameras, incidents] = await Promise.all([api("/api/cameras"), api("/api/incidents")]);
  const geoPoints = cameras.filter((c) => c.latitude !== null && c.longitude !== null);
  const container = document.getElementById("geo-map-container");

  if (!geoPoints.length) {
    container.innerHTML = `<p class="muted" style="padding:1rem;">No cameras currently have GPS coordinates (latitude/longitude). Add coordinates when registering a camera to plot it on the spatial grid.</p>`;
  } else {
    const lats = geoPoints.map((p) => Number(p.latitude));
    const lons = geoPoints.map((p) => Number(p.longitude));
    const minLat = Math.min(...lats) - 0.01;
    const maxLat = Math.max(...lats) + 0.01;
    const minLon = Math.min(...lons) - 0.01;
    const maxLon = Math.max(...lons) + 0.01;

    const pins = geoPoints
      .map((cam) => {
        const x = 40 + ((Number(cam.longitude) - minLon) / Math.max(maxLon - minLon, 0.001)) * 720;
        const y = 220 - ((Number(cam.latitude) - minLat) / Math.max(maxLat - minLat, 0.001)) * 180;
        const openCount = incidents.filter((i) => i.camera_id === cam.id && i.status !== "Resolved").length;
        const color = openCount > 0 ? "#ef4444" : "#22c55e";
        return `
          <g>
            <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="${color}" stroke="#ffffff" stroke-width="2" />
            <text x="${(x + 13).toFixed(1)}" y="${(y + 4).toFixed(1)}" fill="#e2e8f0" font-size="12">
              ${esc(cam.name)} (${openCount} active)
            </text>
          </g>`;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 800 260" width="100%" height="260">
        <rect x="0" y="0" width="800" height="260" fill="transparent" />
        ${pins}
      </svg>`;
  }

  document.getElementById("geo-table").innerHTML = incidents.length
    ? `<table><thead><tr><th>Incident</th><th>Camera</th><th>Location</th><th>Coordinates</th><th>Status</th></tr></thead><tbody>
        ${incidents
          .map(
            (i) => `<tr><td><code>${esc(i.id)}</code></td><td>${esc(i.camera_id)}</td><td>${esc(i.location)}</td><td>${i.latitude ?? "—"}, ${i.longitude ?? "—"}</td><td>${statusPill(i.status)}</td></tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No incidents recorded yet.</p>`;
}

async function renderVerifications() {
  const data = await api("/api/verifications");
  const jobsEl = document.getElementById("scheduled-jobs-table");
  const histEl = document.getElementById("verification-history-table");

  jobsEl.innerHTML = data.scheduled_jobs.length
    ? `<table><thead><tr><th>Job ID</th><th>Incident</th><th>Due (Local)</th><th>Countdown</th><th>Attempts</th><th>Status</th><th>Action</th></tr></thead><tbody>
        ${data.scheduled_jobs
          .map(
            (j) => `<tr>
              <td><code>${esc(j.id)}</code></td>
              <td><code>${esc(j.incident_id)}</code></td>
              <td>${esc(fmtLocal(j.scheduled_at))}</td>
              <td>${j.status === "pending" ? esc(fmtCountdown(j.seconds_remaining)) : "—"}</td>
              <td>${j.attempts}/${j.max_attempts}</td>
              <td>${statusPill(j.status)}</td>
              <td>${j.status === "pending" ? `<button class="btn btn-secondary btn-sm" onclick="verifyNow('${esc(j.incident_id)}')">Verify Now</button>` : ""}</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No verification jobs scheduled yet.</p>`;

  histEl.innerHTML = data.history.length
    ? `<table><thead><tr><th>Verification ID</th><th>Incident</th><th>Checked (Local)</th><th>Outcome</th><th>Frames</th><th>Similarity</th><th>Notes</th></tr></thead><tbody>
        ${data.history
          .map(
            (v) => `<tr>
              <td><code>${esc(v.id)}</code></td>
              <td><code>${esc(v.incident_id)}</code></td>
              <td>${esc(fmtLocal(v.checked_at))}</td>
              <td>${statusPill(v.outcome)}</td>
              <td>${v.frames_checked}</td>
              <td>${v.similarity_score !== null && v.similarity_score !== undefined ? Number(v.similarity_score).toFixed(2) : "—"}</td>
              <td>${esc(v.notes || "")}</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No verification checks executed yet.</p>`;
}

async function renderNotifications() {
  const [cfg, items] = await Promise.all([api("/api/notifications/config"), api("/api/notifications")]);
  document.getElementById("cfg-enabled").checked = Boolean(cfg.enabled);
  document.getElementById("cfg-mode").value = cfg.mode || "auto";
  document.getElementById("cfg-emails").value = cfg.authority_emails || "";
  document.getElementById("cfg-new").checked = Boolean(cfg.notify_on_new_incident);
  document.getElementById("cfg-unresolved").checked = Boolean(cfg.notify_on_unresolved);
  document.getElementById("cfg-resolved").checked = Boolean(cfg.notify_on_resolved);
  document.getElementById("cfg-offline").checked = Boolean(cfg.notify_on_camera_offline);
  document.getElementById("cfg-verfail").checked = Boolean(cfg.notify_on_verification_failure);

  document.getElementById("notifications-table").innerHTML = items.length
    ? `<table><thead><tr><th>Type</th><th>Recipient</th><th>Subject</th><th>Delivery</th><th>Attempts</th><th>Sent (Local)</th></tr></thead><tbody>
        ${items
          .map(
            (n) => `<tr>
              <td>${esc(n.notification_type)}</td>
              <td>${esc(n.recipient)}</td>
              <td>${esc(n.subject)}</td>
              <td>${statusPill(n.delivery_status)}</td>
              <td>${n.attempts}</td>
              <td>${esc(fmtLocal(n.sent_at))}</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No notifications sent yet.</p>`;
}

async function renderCameras() {
  const cams = await api("/api/cameras");
  document.getElementById("cameras-table").innerHTML = cams.length
    ? `<table><thead><tr><th>ID</th><th>Name</th><th>Group</th><th>Type</th><th>Backend</th><th>Source (Masked)</th><th>Location</th><th>Status</th><th>Last Seen (Local)</th><th>Actions</th></tr></thead><tbody>
        ${cams
          .map(
            (c) => `<tr>
              <td><code>${esc(c.id)}</code></td>
              <td>${esc(c.name)}</td>
              <td>${esc(c.camera_group || "default")}</td>
              <td>${c.is_simulated ? '<span class="pill pill-sim">simulated</span>' : esc(c.source_type)}</td>
              <td><code>${esc(c.ingestion_backend || "opencv")}</code></td>
              <td><code>${esc(c.masked_source)}</code></td>
              <td>${esc(c.location)}</td>
              <td>${statusPill(c.connection_status)}</td>
              <td>${esc(fmtLocal(c.last_seen))}</td>
              <td>
                <button class="btn btn-secondary btn-sm" onclick="reconnectCam('${esc(c.id)}')">Reconnect</button>
                <button class="btn btn-danger btn-sm" onclick="deleteCam('${esc(c.id)}')">Remove</button>
              </td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No cameras registered yet.</p>`;
}

async function renderHealth() {
  const health = await api("/api/system/health");
  let modelStatusPayload = null;
  try {
    modelStatusPayload = await api("/api/models/status");
  } catch (_) {}
  const infer = (health.worker && health.worker.inference) || {};
  const db = health.database || {};
  const redis = health.redis || {};
  const storage = health.storage || {};
  const detHealth = health.detector_health || {};
  const modelSub = health.detector_ready
    ? `${health.detector_model} · calls: ${detHealth.inference_calls ?? 0}`
    : `${health.detector_model}${detHealth.load_error ? " · " + detHealth.load_error : ""}`;
  const cards = [
    ["CPU Usage", `${health.cpu_percent}%`, "Host CPU utilization"],
    ["Memory Usage", `${health.memory_percent}%`, `${health.memory_used_mb} / ${health.memory_total_mb} MB`],
    ["Database", `${db.dialect || "unknown"}`, `${db.status || "unknown"} (${db.latency_ms ?? "—"} ms)`],
    ["Redis / Queue", `${redis.mode || "fallback"}`, `Queue depth: ${infer.queue_depth ?? 0}/${infer.queue_max_size ?? 0} · Dropped: ${infer.dropped_frames ?? 0}`],
    ["Evidence Storage", `${storage.mode || "local"}`, `${storage.local_artifact_count ?? 0} local artifact(s) · ${storage.retention_days ?? 90}d retention`],
    ["AI Latency & FPS", `${infer.avg_latency_ms ?? 0} ms`, `p95: ${infer.p95_latency_ms ?? 0} ms · ${infer.throughput_fps ?? 0} fps`],
    ["Pending 24h Jobs", health.pending_scheduled_jobs, health.scheduler_running ? "Scheduler active" : "Scheduler stopped"],
    ["AI Model", health.detector_ready ? "Ready" : "Unconfigured", modelSub],
  ];
  document.getElementById("health-cards").innerHTML = cards
    .map(
      ([label, val, sub]) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(label)}</div>
        <div class="kpi-value" style="font-size:1.25rem;">${esc(val)}</div>
        <div class="kpi-sub">${esc(sub)}</div>
      </div>`
    )
    .join("");

  const ing = health.ingestion || {};
  document.getElementById("infra-status-table").innerHTML = `
    <table>
      <thead><tr><th>Subsystem</th><th>Backend / Mode</th><th>Status</th><th>Details</th></tr></thead>
      <tbody>
        <tr><td>Database</td><td>${esc(db.dialect || "sqlite")}</td><td>${statusPill(db.status || "unknown")}</td><td>Latency: ${db.latency_ms ?? "—"} ms</td></tr>
        <tr><td>Task Queue &amp; Cache</td><td>${esc(redis.mode || "fallback_local")}</td><td>${statusPill(redis.status === "healthy" ? "connected" : "simulated")}</td><td>DLQ: ${(redis.queues && redis.queues.dead_letter) || 0} · Retried: ${redis.retried_tasks || 0}</td></tr>
        <tr><td>Evidence Storage</td><td>${esc(storage.mode || "local")}</td><td>${statusPill("connected")}</td><td>${storage.bucket ? "Bucket: " + esc(storage.bucket) : esc(storage.local_dir || "")}</td></tr>
        <tr><td>AI Detector</td><td>${esc(detHealth.model_name || health.detector_model || "unconfigured")} (${esc((modelStatusPayload && modelStatusPayload.status) || "unavailable")})</td><td>${statusPill(health.detector_ready ? "connected" : "simulated")}</td><td>${detHealth.load_error ? esc(detHealth.load_error) : `Device: ${esc(detHealth.device || "cpu")} · Conf >= ${detHealth.confidence_threshold ?? "N/A"} · Cleanliness model: ${detHealth.is_cleanliness_specialized ? "yes" : "no"}`}</td></tr>
        <tr><td>Discovered Weights</td><td>${esc((modelStatusPayload && modelStatusPayload.discovery && modelStatusPayload.discovery.discovered_count) ?? 0)} file(s)</td><td>${statusPill((modelStatusPayload && modelStatusPayload.discovery && !modelStatusPayload.discovery.custom_training_required) ? "connected" : "simulated")}</td><td>Configured: <code>${esc((modelStatusPayload && modelStatusPayload.discovery && modelStatusPayload.discovery.configured_model_path) || "—")}</code></td></tr>
        <tr><td>Video Ingestion</td><td>OpenCV=${ing.opencv ? "yes" : "no"} · FFmpeg=${ing.ffmpeg ? "yes" : "no"} · GSt=${ing.gstreamer ? "yes" : "no"}</td><td>${statusPill("connected")}</td><td>MediaMTX: ${ing.mediamtx_configured ? "configured" : "not configured"}</td></tr>
      </tbody>
    </table>`;

  const profiles = health.available_profiles || [];
  document.getElementById("scale-profiles-table").innerHTML = profiles.length
    ? `<table><thead><tr><th>Profile</th><th>Cameras</th><th>Capture / Infer</th><th>Batch</th><th>Sampling</th></tr></thead><tbody>
        ${profiles
          .map(
            (p) => `<tr>
              <td><code>${esc(p.name)}</code>${p.name === health.scale_profile ? ' <span class="pill pill-info">ACTIVE</span>' : ""}</td>
              <td>${p.target_cameras}</td>
              <td>${p.monitoring_max_workers} / ${p.inference_workers}</td>
              <td>${p.inference_batch_size}</td>
              <td>${p.camera_sampling_interval_seconds}s (${p.camera_frame_width}x${p.camera_frame_height})</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No scale profiles loaded.</p>`;

  try {
    const audits = await api("/api/audit-logs?limit=15");
    document.getElementById("audit-logs-table").innerHTML = audits.length
      ? `<table><thead><tr><th>Time (Local)</th><th>Actor</th><th>Role</th><th>Action</th><th>Resource</th><th>Status</th></tr></thead><tbody>
          ${audits
            .map(
              (a) => `<tr><td>${esc(fmtLocal(a.created_at))}</td><td>${esc(a.actor)}</td><td>${esc(a.actor_role)}</td><td><code>${esc(a.action)}</code></td><td>${esc(a.resource_type)} ${esc(a.resource_id || "")}</td><td>${statusPill(a.status)}</td></tr>`
            )
            .join("")}
        </tbody></table>`
      : `<p class="muted">No audit events recorded yet.</p>`;
  } catch (_) {
    document.getElementById("audit-logs-table").innerHTML = `<p class="muted">Audit logs require administrator role.</p>`;
  }

  document.getElementById("health-json").textContent = JSON.stringify(health, null, 2);
}

async function renderUsers() {
  const target = document.getElementById("users-table");
  try {
    const users = await api("/api/users");
    target.innerHTML = users.length
      ? `<table><thead><tr><th>Username</th><th>Role</th><th>Email</th><th>Active</th><th>Last Login</th></tr></thead><tbody>
          ${users
            .map(
              (u) => `<tr>
                <td><strong>${esc(u.username)}</strong></td>
                <td>${statusPill(u.role)}</td>
                <td>${esc(u.email || "—")}</td>
                <td>${u.is_active ? "Yes" : "No"}</td>
                <td>${esc(fmtLocal(u.last_login_at))}</td>
              </tr>`
            )
            .join("")}
        </tbody></table>`
      : `<p class="muted">No user accounts found.</p>`;
  } catch (err) {
    target.innerHTML = `<p class="muted">${esc(err.message)} (Admin role required)</p>`;
  }
}

async function loadDigest(period = "daily") {
  const digest = await api(`/api/reports/digest?period=${encodeURIComponent(period)}`);
  const cards = [
    ["Window", `${digest.window_days}d (${digest.period})`, fmtLocal(digest.generated_at_utc)],
    ["Incidents Created", digest.incidents_created, `${digest.high_priority_in_window} high-priority`],
    ["Resolved (Window)", digest.incidents_resolved_in_window, `${digest.open_incidents_total} currently open`],
    ["Verifications Run", digest.verifications_executed, `${digest.cameras_total} total cameras`],
  ];
  document.getElementById("digest-summary").innerHTML = cards
    .map(
      ([label, val, sub]) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(label)}</div>
        <div class="kpi-value" style="font-size:1.2rem;">${esc(val)}</div>
        <div class="kpi-sub">${esc(sub)}</div>
      </div>`
    )
    .join("");
  document.getElementById("digest-json").textContent = JSON.stringify(digest, null, 2);
}

async function renderConfigAndReports() {
  await loadDigest("daily");
  const cfg = await api("/api/config/runtime");
  document.getElementById("runtime-config-table").innerHTML = `
    <table>
      <thead><tr><th>Setting</th><th>Value</th></tr></thead>
      <tbody>
        ${Object.entries(cfg)
          .map(([k, v]) => `<tr><td><code>${esc(k)}</code></td><td>${esc(v)}</td></tr>`)
          .join("")}
      </tbody>
    </table>`;
}

window.openIncidentModal = async function (incidentId) {
  try {
    const detail = await api(`/api/incidents/${encodeURIComponent(incidentId)}`);
    const inc = detail.incident;
    const latestVer = detail.verifications[0] || null;
    document.getElementById("modal-inc-title").textContent = `Incident ${inc.id} — ${inc.category}`;

    document.getElementById("modal-inc-body").innerHTML = `
      <div class="stack">
        <div class="row-between">
          <div>${statusPill(inc.status)} ${inc.admin_review_status === "confirmed" ? '<span class="pill pill-success">Verified</span>' : ""} ${statusPill(inc.verification_outcome)} ${inc.is_simulated ? '<span class="pill pill-sim">SIMULATED FEED</span>' : ""}</div>
          <span class="muted">Created: ${esc(fmtLocal(inc.created_at))} · Due: ${esc(fmtLocal(inc.verification_due_at))}</span>
        </div>
        <div class="muted">
          Camera: <strong>${esc(inc.camera_id)}</strong> · Location: <strong>${esc(inc.location)}</strong> ·
          Severity: <strong>${esc(inc.severity)}</strong> · Confidence: <strong>${Number(inc.confidence).toFixed(2)}</strong> ·
          Assigned: <strong>${esc(inc.assigned_to || "Unassigned")}</strong> ·
          Admin Review: <strong>${esc(inc.admin_review_status || "none")}</strong>
        </div>
        <div class="compare-grid">
          <div>
            <h4>Original Evidence</h4>
            <img src="${evidenceUrl(inc.annotated_evidence_path || inc.evidence_path)}" alt="Original Evidence" />
          </div>
          <div>
            <h4>24h Verification Evidence</h4>
            ${
              latestVer && latestVer.evidence_path
                ? `<img src="${evidenceUrl(latestVer.annotated_evidence_path || latestVer.evidence_path)}" alt="Verification Evidence" />
                   <p class="muted">Outcome: ${esc(latestVer.outcome)} | Similarity: ${latestVer.similarity_score !== null && latestVer.similarity_score !== undefined ? Number(latestVer.similarity_score).toFixed(2) : "—"}</p>
                   <p class="muted">${esc(latestVer.notes || "")}</p>`
                : `<p class="muted">${latestVer ? esc(latestVer.notes || "No verification image captured.") : "No verification image captured yet."}</p>`
            }
          </div>
        </div>
        <div class="card" style="padding:0.9rem;">
          <h4>Administrator Actions</h4>
          <div class="filter-row">
            <select id="modal-status-select">
              ${["New", "Reported", "In Progress", "Resolved", "Reopened"]
                .map((s) => `<option value="${s}" ${inc.status === s ? "selected" : ""}>${s}</option>`)
                .join("")}
            </select>
            <input type="text" id="modal-admin-notes" placeholder="Admin review notes..." value="${esc(inc.admin_notes || "")}" style="flex:1;" />
            <button class="btn btn-primary btn-sm" onclick="saveIncidentStatus('${esc(inc.id)}')">Save Status</button>
          </div>
          <div class="filter-row" style="margin-top:0.5rem;">
            <input type="text" id="modal-assigned-to" placeholder="Assign team/operator (e.g. Ward-4 Team)..." value="${esc(inc.assigned_to || "")}" style="flex:1;" />
            <button class="btn btn-secondary btn-sm" onclick="assignIncident('${esc(inc.id)}')">Assign Team</button>
          </div>
          <div class="filter-row" style="margin-top:0.5rem;">
            <button class="btn btn-success btn-sm" onclick="confirmResolution('${esc(inc.id)}')">Confirm Resolution</button>
            <button class="btn btn-danger btn-sm" onclick="rejectResolution('${esc(inc.id)}')">Reject &amp; Reopen</button>
            <button class="btn btn-secondary btn-sm" onclick="verifyNow('${esc(inc.id)}')">Run Verification Now</button>
          </div>
        </div>
      </div>`;
    document.getElementById("incident-modal").classList.remove("hidden");
  } catch (err) {
    showToast(err.message, true);
  }
};

window.saveIncidentStatus = async function (incidentId) {
  try {
    const newStatus = document.getElementById("modal-status-select").value;
    const notes = document.getElementById("modal-admin-notes").value;
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/status`, {
      method: "PATCH",
      body: JSON.stringify({ status: newStatus, admin_notes: notes }),
    });
    showToast(`Incident ${incidentId} updated to ${newStatus}.`);
    document.getElementById("incident-modal").classList.add("hidden");
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.assignIncident = async function (incidentId) {
  try {
    const assignedTo = document.getElementById("modal-assigned-to").value.trim();
    const notes = document.getElementById("modal-admin-notes").value;
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/assign`, {
      method: "PATCH",
      body: JSON.stringify({ assigned_to: assignedTo || null, notes }),
    });
    showToast(assignedTo ? `Incident ${incidentId} assigned to ${assignedTo}.` : `Cleared assignment for ${incidentId}.`);
    document.getElementById("incident-modal").classList.add("hidden");
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.confirmResolution = async function (incidentId) {
  try {
    const notes = document.getElementById("modal-admin-notes").value;
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/confirm-resolution`, {
      method: "POST",
      body: JSON.stringify({ notes }),
    });
    showToast(`Resolution confirmed for ${incidentId}.`);
    document.getElementById("incident-modal").classList.add("hidden");
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.rejectResolution = async function (incidentId) {
  try {
    const notes = document.getElementById("modal-admin-notes").value;
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/reject-resolution`, {
      method: "POST",
      body: JSON.stringify({ notes }),
    });
    showToast(`Incident ${incidentId} reopened and verification rescheduled.`);
    document.getElementById("incident-modal").classList.add("hidden");
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.verifyNow = async function (incidentId) {
  try {
    const res = await api(`/api/incidents/${encodeURIComponent(incidentId)}/verify-now`, { method: "POST" });
    showToast(`Verification executed: ${res.verification ? res.verification.outcome : "completed"}`);
    document.getElementById("incident-modal").classList.add("hidden");
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.reconnectCam = async function (cameraId) {
  try {
    const res = await api(`/api/cameras/${encodeURIComponent(cameraId)}/reconnect`, { method: "POST" });
    showToast(res.connected ? `Camera ${cameraId} connected.` : `Camera ${cameraId} failed to connect.`, !res.connected);
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.deleteCam = async function (cameraId) {
  try {
    await api(`/api/cameras/${encodeURIComponent(cameraId)}`, { method: "DELETE" });
    showToast(`Removed camera ${cameraId}.`);
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("login-form").addEventListener("submit", handleLogin);
  document.getElementById("logout-btn").addEventListener("click", logout);
  document.getElementById("refresh-btn").addEventListener("click", loadAllActive);
  document.getElementById("modal-close-btn").addEventListener("click", () => {
    document.getElementById("incident-modal").classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      document.getElementById("incident-modal").classList.add("hidden");
    }
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("toggle-worker-btn").addEventListener("click", async (e) => {
    const running = e.target.dataset.running === "1";
    try {
      await api(running ? "/api/monitoring/stop" : "/api/monitoring/start", { method: "POST" });
      showToast(running ? "Monitoring paused." : "Background monitoring started.");
      loadAllActive();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("incident-filter-form").addEventListener("submit", (e) => {
    e.preventDefault();
    renderIncidents();
  });

  document.getElementById("export-csv-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=csv&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });
  document.getElementById("export-json-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=json&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });

  document.getElementById("notif-config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/notifications/config", {
        method: "PUT",
        body: JSON.stringify({
          enabled: document.getElementById("cfg-enabled").checked,
          mode: document.getElementById("cfg-mode").value,
          authority_emails: document.getElementById("cfg-emails").value,
          notify_on_new_incident: document.getElementById("cfg-new").checked,
          notify_on_unresolved: document.getElementById("cfg-unresolved").checked,
          notify_on_resolved: document.getElementById("cfg-resolved").checked,
          notify_on_camera_offline: document.getElementById("cfg-offline").checked,
          notify_on_verification_failure: document.getElementById("cfg-verfail").checked,
        }),
      });
      showToast("Notification settings saved.");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("retry-failed-notifs-btn").addEventListener("click", async () => {
    try {
      const res = await api("/api/notifications/retry-failed", { method: "POST" });
      showToast(`Retried ${res.retried_count} failed notification(s).`);
      renderNotifications();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("add-camera-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const lat = document.getElementById("cam-lat").value;
    const lon = document.getElementById("cam-lon").value;
    const interval = document.getElementById("cam-interval").value;
    try {
      await api("/api/cameras", {
        method: "POST",
        body: JSON.stringify({
          id: document.getElementById("cam-id").value,
          name: document.getElementById("cam-name").value,
          source: document.getElementById("cam-source").value,
          location: document.getElementById("cam-location").value,
          camera_group: document.getElementById("cam-group").value || "default",
          sampling_interval_seconds: interval ? Number(interval) : null,
          ingestion_backend: document.getElementById("cam-backend").value || "opencv",
          latitude: lat ? Number(lat) : null,
          longitude: lon ? Number(lon) : null,
          connect_now: true,
        }),
      });
      showToast("Camera registered.");
      e.target.reset();
      renderCameras();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("upload-video-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("upload-file");
    if (!fileInput.files.length) return;
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("camera_id", document.getElementById("upload-cam-id").value);
    fd.append("camera_name", document.getElementById("upload-cam-name").value);
    fd.append("location", document.getElementById("upload-cam-location").value);
    fd.append("register_camera", "true");
    try {
      const up = await api("/api/uploads/video", { method: "POST", body: fd });
      const info = up.video_info || {};
      const details = info.readable
        ? ` (${info.width}x${info.height}, ${info.frame_count} frames @ ${info.fps} FPS)`
        : "";
      showToast(`Demo video uploaded and registered as SIMULATED camera${details}.`);
      renderCameras();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("image-test-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("test-image-file");
    if (!fileInput.files.length) return;
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("camera_id", document.getElementById("test-image-cam").value.trim() || "SIM_IMAGE_TEST");
    fd.append("location", document.getElementById("test-image-loc").value.trim() || "Uploaded Test Frame");
    fd.append("create_incident", document.getElementById("test-image-incident").checked ? "true" : "false");
    const outEl = document.getElementById("image-test-result");
    outEl.innerHTML = `<p class="muted">Running frame preprocessing and model inference...</p>`;
    try {
      const res = await api("/api/uploads/image", { method: "POST", body: fd });
      const detRows = (res.detections || []).length
        ? `<table><thead><tr><th>Category</th><th>Label</th><th>Confidence</th><th>Severity</th><th>BBox</th></tr></thead><tbody>
            ${res.detections
              .map(
                (d) =>
                  `<tr><td>${esc(d.category)}</td><td>${esc(d.label)}</td><td>${Number(d.confidence).toFixed(2)}</td><td>${statusPill(d.severity)}</td><td><code>[${esc(d.bbox.join(", "))}]</code></td></tr>`
              )
              .join("")}
          </tbody></table>`
        : `<p class="muted">${esc(res.note || "0 detections on this image.")}</p>`;
      outEl.innerHTML = `
        <div class="compare-grid">
          <div>
            ${
              res.annotated_image_data_url
                ? `<img src="${res.annotated_image_data_url}" alt="Annotated Test Frame" />`
                : `<p class="muted">Preview unavailable.</p>`
            }
          </div>
          <div class="stack">
            <div class="row-between">
              <div><span class="pill pill-sim">${esc(res.feed_label)}</span> ${statusPill(res.detector_ready ? "connected" : "simulated")}</div>
              <span class="muted">${res.width}x${res.height} · ${res.inference_ms} ms (${esc(res.device)})</span>
            </div>
            <div class="muted">Model: <strong>${esc(res.detector_model)}</strong> · Detections: <strong>${res.detections_count}</strong> · Incidents created: <strong>${(res.created_incidents || []).length}</strong></div>
            ${detRows}
          </div>
        </div>`;
    } catch (err) {
      outEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
      showToast(err.message, true);
    }
  });

  document.getElementById("user-upsert-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/users", {
        method: "POST",
        body: JSON.stringify({
          username: document.getElementById("usr-username").value.trim(),
          password: document.getElementById("usr-password").value,
          role: document.getElementById("usr-role").value,
          email: document.getElementById("usr-email").value.trim() || null,
          is_active: true,
        }),
      });
      showToast("User account saved.");
      e.target.reset();
      renderUsers();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("digest-daily-btn").addEventListener("click", () => loadDigest("daily"));
  document.getElementById("digest-weekly-btn").addEventListener("click", () => loadDigest("weekly"));

  if (state.token) {
    showApp();
  } else {
    showLogin();
  }
});
