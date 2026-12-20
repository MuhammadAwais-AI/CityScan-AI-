const state = {
  token: sessionStorage.getItem("cityscan_token") || "",
  activeTab: "overview",
  refreshTimer: null,
  galleryMode: "both",
  formDirty: false,
  modalOpen: false,
  allTeams: [],
  allDepts: [],
};

const TAB_TITLES = {
  overview: ["Overview Dashboard", "Real-time smart-city monitoring, AI detection, and 24-hour resolution verification"],
  live: ["Live Monitoring", "Connected and disconnected cameras, sampling activity, and live previews"],
  incidents: ["Incidents & Evidence Gallery", "Filter incidents, inspect evidence, manage lifecycle statuses, and export reports"],
  map: ["Location-Based Incident Map", "Spatial distribution of monitored cameras and reported incidents"],
  verifications: ["24-Hour Verification History", "Persistent scheduled checks, countdown timers, retries, and AI comparisons"],
  notifications: ["Alerts & Notification Settings", "Authority delivery history, read/unread status, SMTP/simulated mode, and admin controls"],
  cameras: ["Camera Management", "Register RTSP cameras, webcams, or upload simulated street videos"],
  departments: ["Departments & Teams", "Municipal department routing, field teams, and workload tracking"],
  users: ["User & Administrator Management", "Manage PBKDF2-protected RBAC accounts (5 municipal roles + activation/reset)"],
  config: ["Reports & System Settings", "Detection thresholds, PDF/Excel/CSV digests, and sanitized runtime configuration"],
  health: ["System Health", "Background worker, scheduler, CPU/RAM/Disk/GPU metrics, and hardware capabilities"],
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
  if (["connected", "resolved", "verified resolved", "sent", "apparently_resolved", "completed", "healthy"].includes(s)) {
    return `<span class="pill pill-success">${esc(status)}</span>`;
  }
  if (["reconnecting", "in progress", "assigned", "reported", "under review", "pending", "resolved — pending verification", "simulated", "uncertain"].includes(s)) {
    return `<span class="pill pill-warning">${esc(status)}</span>`;
  }
  if (["offline", "error", "reopened", "failed", "still_present", "unverified", "camera_unavailable", "unable to verify", "rejected", "disconnected"].includes(s)) {
    return `<span class="pill pill-danger">${esc(status)}</span>`;
  }
  if (["new", "detected"].includes(s)) {
    return `<span class="pill pill-info">${esc(status)}</span>`;
  }
  return `<span class="pill pill-muted">${esc(status || "—")}</span>`;
}

function severityPill(severity) {
  const s = String(severity || "medium").toLowerCase();
  if (s === "critical") return `<span class="pill pill-danger">CRITICAL</span>`;
  if (s === "high") return `<span class="pill pill-warning">HIGH</span>`;
  if (s === "low") return `<span class="pill pill-muted">LOW</span>`;
  return `<span class="pill pill-info">MEDIUM</span>`;
}

function isResolvedStatus(status) {
  const s = String(status || "").toLowerCase();
  return s === "resolved" || s === "verified resolved";
}

function closeIncidentModal() {
  state.modalOpen = false;
  document.getElementById("incident-modal").classList.add("hidden");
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
      if (!state.token || state.modalOpen) return;
      // Avoid overwriting form inputs while user is editing notification or threshold settings
      if (state.activeTab === "notifications" || state.activeTab === "config") return;
      const ae = document.activeElement;
      if (ae && ["INPUT", "SELECT", "TEXTAREA"].includes(ae.tagName)) return;
      loadAllActive({ background: true });
    }, 8000);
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

async function loadAllActive(opts = {}) {
  const refreshBtn = document.getElementById("refresh-btn");
  if (refreshBtn && !opts.background) {
    refreshBtn.disabled = true;
    refreshBtn.textContent = "Syncing...";
  }
  try {
    const overview = await api("/api/overview");
    renderHeaderStatus(overview);
    if (state.activeTab === "overview") await renderOverview(overview);
    else if (state.activeTab === "live") {
      await renderLiveMonitoring();
      if (!opts.background) loadDemoSamples();
    }
    else if (state.activeTab === "incidents") await renderIncidents();
    else if (state.activeTab === "map") await renderMap();
    else if (state.activeTab === "verifications") await renderVerifications();
    else if (state.activeTab === "notifications") await renderNotifications();
    else if (state.activeTab === "cameras") await renderCameras();
    else if (state.activeTab === "departments") await renderDepartments();
    else if (state.activeTab === "users") await renderUsers();
    else if (state.activeTab === "config") await renderConfigAndReports();
    else if (state.activeTab === "health") await renderHealth();
  } catch (err) {
    if (!opts.background) showToast(err.message, true);
  } finally {
    if (refreshBtn && !opts.background) {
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
  const dets = overview.detections || {};
  const kpis = [
    ["Detected Potholes", dets.pothole_count ?? (overview.incidents.potholes || 0), "Road damage detections/incidents"],
    ["Detected Garbage", dets.garbage_count ?? (overview.incidents.garbage || 0), "Urban garbage & litter detections"],
    ["Active Incidents", overview.incidents.pending, `${overview.incidents.resolved} resolved · ${overview.incidents.reopened} reopened`],
    ["Cameras (Sim / Real)", `${overview.cameras.connected}/${overview.cameras.total}`, `${overview.cameras.simulated || 0} SIMULATED CCTV · ${overview.cameras.real || 0} real`],
    ["Pending 24h Checks", overview.verifications.pending_jobs, `${overview.verifications.total_jobs} scheduled verification(s)`],
    ["Model & Avg Conf.", overview.worker.detector_ready ? overview.worker.detector_model : "Unconfigured", `Avg Conf: ${((dets.avg_confidence || 0) * 100).toFixed(1)}% · ${dets.processing_fps ?? infer.throughput_fps ?? 0} FPS`],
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

  try {
    const analytics = await api("/api/analytics/summary");
    const ch = analytics.charts || {};
    const totInc = analytics.totals ? analytics.totals.total_incidents : overview.incidents.total;
    const totVer = analytics.verifications ? analytics.verifications.total_records : 0;
    renderBars("department-bars", ch.by_department || {}, totInc);
    renderBars("verification-bars", ch.verification_outcomes || {}, totVer);
    renderBars("timeline-bars", ch.over_time || {}, totInc);
    const dpEl = document.getElementById("dept-perf-table");
    if (dpEl) {
      const rows = analytics.department_performance || [];
      dpEl.innerHTML = rows.length
        ? `<table><thead><tr><th>Department</th><th>Total</th><th>Active</th><th>Resolved</th><th>Critical</th><th>Rate</th></tr></thead><tbody>
            ${rows.map((r) => `<tr><td><strong>${esc(r.department_name)}</strong></td><td>${r.total}</td><td>${r.active}</td><td>${r.resolved}</td><td>${r.critical}</td><td>${r.resolution_rate_pct}%</td></tr>`).join("")}
          </tbody></table>`
        : `<p class="muted">No department data available.</p>`;
    }
  } catch (_) {}

  const classMap = dets.class_names || {};
  const classText = Object.keys(classMap).length
    ? Object.entries(classMap).map(([id, name]) => `${id}: ${name}`).join(", ")
    : "None loaded";
  const modelInfoEl = document.getElementById("overview-model-info");
  if (modelInfoEl) {
    modelInfoEl.innerHTML = `
      <table>
        <tbody>
          <tr><th>Status</th><td>${statusPill(dets.model_ready ? "connected" : "disconnected")}</td><th>Model</th><td><code>${esc(dets.model_name || "unconfigured")}</code></td></tr>
          <tr><th>Weights Path</th><td><code>${esc(dets.model_path || "N/A")}</code></td><th>Size / Load</th><td>${dets.model_size_mb != null ? esc(dets.model_size_mb) + " MB" : "N/A"} · ${dets.load_time_seconds != null ? esc(dets.load_time_seconds) + "s" : "N/A"}</td></tr>
          <tr><th>Device</th><td>${esc(dets.device || "cpu")}</td><th>Processing FPS</th><td>${esc(dets.processing_fps ?? infer.throughput_fps ?? 0)} FPS</td></tr>
          <tr><th>Classes (${esc(dets.num_classes || 0)})</th><td colspan="3">${esc(classText)}</td></tr>
        </tbody>
      </table>`;
  }

  const recentDetsEl = document.getElementById("overview-recent-detections");
  if (recentDetsEl) {
    const rList = overview.recent_detections || [];
    recentDetsEl.innerHTML = rList.length
      ? `<table>
          <thead><tr><th>Class</th><th>Category</th><th>Confidence</th><th>Camera</th><th>Model</th><th>Detected (Local)</th></tr></thead>
          <tbody>
            ${rList.map((d) => `
              <tr>
                <td><strong>${esc(d.label)}</strong></td>
                <td>${esc(d.category)}</td>
                <td>${(Number(d.confidence) * 100).toFixed(1)}%</td>
                <td>${esc(d.camera_id)}</td>
                <td><code>${esc(d.model_name)}</code></td>
                <td>${esc(fmtLocal(d.detected_at))}</td>
              </tr>`).join("")}
          </tbody>
        </table>`
      : `<p class="muted">No model detections recorded yet.</p>`;
  }

  const incidents = await api("/api/incidents");
  const recent = incidents.slice(0, 6);
  document.getElementById("overview-recent-incidents").innerHTML = renderIncidentTable(recent);
}

function renderIncidentTable(items) {
  if (!items.length) return `<p class="muted">No incidents recorded yet.</p>`;
  return `
    <table>
      <thead><tr><th>ID</th><th>Source</th><th>Location</th><th>Category</th><th>Severity</th><th>Conf.</th><th>Assigned</th><th>Status</th><th>Created (Local)</th><th>Action</th></tr></thead>
      <tbody>
        ${items
          .map(
            (i) => `
          <tr>
            <td><code class="code-sm">${esc(i.id)}</code></td>
            <td>${esc(i.camera_id)} ${i.is_simulated ? '<span class="pill pill-sim">SIM</span>' : '<span class="pill pill-real">LIVE</span>'}</td>
            <td>${esc(i.location)}</td>
            <td>${esc(i.detection_class || i.category)}</td>
            <td>${severityPill(i.severity)}</td>
            <td>${(Number(i.confidence) * 100).toFixed(1)}%</td>
            <td>${esc(i.assigned_to || i.team_name || i.department_name || "Unassigned")}</td>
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
            ${c.is_simulated ? '<span class="pill pill-sim">SIMULATED CCTV</span>' : '<span class="pill pill-info">' + esc(c.source_type.toUpperCase()) + '</span>'}
          </div>
          <div class="row-between">
            <span class="muted">${esc(c.id)} · ${esc(c.location)}</span>
            ${statusPill(c.connection_status)}
          </div>
          <div class="muted">Last frame: ${esc(fmtLocal(c.last_seen))}</div>
          <div class="muted">Detections: <strong>${m.detections_count || 0}</strong> · Incidents: <strong>${m.incidents_created || 0}</strong> · Suppressed: ${m.duplicates_suppressed || 0}</div>
          <div class="muted">Backend: ${esc(m.active_backend || c.ingestion_backend || "opencv")} · Sampled: ${m.frames_sampled || 0} · Dropped: ${m.dropped_frames || 0} · Errors: ${m.errors || 0}</div>
          <button class="btn btn-secondary btn-sm" onclick="reconnectCam('${esc(c.id)}')">Reconnect</button>
        </div>
      </div>`;
    })
    .join("");
}

function getFilterQuery() {
  const params = new URLSearchParams();
  const qEl = document.getElementById("filter-search");
  const s = document.getElementById("filter-status").value;
  const c = document.getElementById("filter-category").value;
  const sevEl = document.getElementById("filter-severity");
  const depEl = document.getElementById("filter-department");
  const teamEl = document.getElementById("filter-team");
  const sd = document.getElementById("filter-start-date").value;
  const ed = document.getElementById("filter-end-date").value;
  if (qEl && qEl.value.trim()) params.set("q", qEl.value.trim());
  if (s) params.set("status", s);
  if (c) params.set("category", c);
  if (sevEl && sevEl.value) params.set("severity", sevEl.value);
  if (depEl && depEl.value) params.set("department_id", depEl.value);
  if (teamEl && teamEl.value) params.set("team_id", teamEl.value);
  if (sd) params.set("start_date", sd);
  if (ed) params.set("end_date", ed);
  return params.toString();
}

async function renderIncidents() {
  try {
    const [depts, teams] = await Promise.all([
      api("/api/departments"),
      api("/api/teams"),
    ]);
    state.allDepts = depts;
    state.allTeams = teams;
    const depSel = document.getElementById("filter-department");
    if (depSel && depSel.options.length !== depts.length + 1) {
      const prevDep = depSel.value;
      depSel.innerHTML = `<option value="">All Departments</option>`;
      depts.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = d.name;
        depSel.appendChild(opt);
      });
      if (prevDep) depSel.value = prevDep;
    }
    const teamSel = document.getElementById("filter-team");
    if (teamSel && teamSel.options.length !== teams.length + 1) {
      const prevTeam = teamSel.value;
      teamSel.innerHTML = `<option value="">All Teams</option>`;
      teams.forEach((t) => {
        const opt = document.createElement("option");
        opt.value = t.id;
        opt.textContent = `${t.name} (${t.department_name || t.department_id})`;
        teamSel.appendChild(opt);
      });
      if (prevTeam) teamSel.value = prevTeam;
    }
  } catch (_) {}
  const qs = getFilterQuery();
  const items = await api(`/api/incidents${qs ? "?" + qs : ""}`);
  const gallery = document.getElementById("evidence-gallery");
  gallery.className = `gallery-grid mode-${state.galleryMode}`;

  const histCount = document.getElementById("incident-history-count");
  if (histCount) histCount.textContent = `${items.length} incident(s)`;
  const histTable = document.getElementById("incidents-history-table");
  if (histTable) histTable.innerHTML = renderIncidentTable(items);

  if (!items.length) {
    gallery.innerHTML = `<p class="muted">No incidents match the current filter.</p>`;
    return;
  }
  gallery.innerHTML = items
    .map((inc) => {
      const origPath = inc.evidence_path;
      const annPath = inc.annotated_evidence_path || inc.evidence_path;
      let mediaHtml = "";
      if (state.galleryMode === "both" && origPath && annPath && origPath !== annPath) {
        mediaHtml = `
          <div class="evidence-pair">
            <figure>
              <img class="cam-preview" src="${evidenceUrl(origPath)}" alt="Original ${esc(inc.id)}" />
              <figcaption>ORIGINAL</figcaption>
            </figure>
            <figure>
              <img class="cam-preview" src="${evidenceUrl(annPath)}" alt="Annotated ${esc(inc.id)}" />
              <figcaption>YOLO ANNOTATED</figcaption>
            </figure>
          </div>`;
      } else if (state.galleryMode === "original" && origPath) {
        mediaHtml = `<img class="cam-preview" src="${evidenceUrl(origPath)}" alt="Original ${esc(inc.id)}" />`;
      } else if (annPath) {
        mediaHtml = `<img class="cam-preview" src="${evidenceUrl(annPath)}" alt="Annotated ${esc(inc.id)}" />`;
      } else {
        mediaHtml = `<div class="cam-preview" style="display:grid;place-items:center;color:var(--muted);font-size:0.85rem;">No image evidence</div>`;
      }
      return `
      <div class="evidence-card ${state.galleryMode === "both" ? "gallery-card-wide" : ""}">
        ${mediaHtml}
        <div class="evidence-body">
          <div class="row-between">
            <strong>${esc(inc.detection_class || inc.category)}</strong>
            <div>${severityPill(inc.severity)} ${statusPill(inc.status)}</div>
          </div>
          <div class="row-between">
            <code class="code-sm">${esc(inc.id)}</code>
            ${inc.is_simulated ? '<span class="pill pill-sim">SIMULATED</span>' : '<span class="pill pill-real">LIVE</span>'}
          </div>
          <div class="muted">${esc(inc.location)} · ${esc(inc.camera_id)}</div>
          <div class="muted">Conf: <strong>${(Number(inc.confidence) * 100).toFixed(1)}%</strong> · Obs: ${inc.observation_count} · ${inc.affected_area_pct != null ? esc(inc.affected_area_pct) + "% 2D area" : "—"}</div>
          <div class="muted">Dept: <strong>${esc(inc.department_name || "Unassigned")}</strong>${inc.team_name ? " · " + esc(inc.team_name) : ""}${inc.assigned_to ? " · " + esc(inc.assigned_to) : ""}</div>
          <div class="muted">Detected: ${esc(fmtLocal(inc.created_at))}</div>
          <div class="row-between" style="margin-top:0.2rem;">
            <span class="muted">Verify: ${statusPill(inc.verification_outcome)}</span>
            <button class="btn btn-primary btn-sm" onclick="openIncidentModal('${esc(inc.id)}')">Manage &amp; Verify</button>
          </div>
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
        const openCount = incidents.filter(
          (i) => i.camera_id === cam.id && !isResolvedStatus(i.status) && i.status !== "Rejected"
        ).length;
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
  const [data, incidents] = await Promise.all([
    api("/api/verifications"),
    api("/api/incidents").catch(() => []),
  ]);
  const jobsEl = document.getElementById("scheduled-jobs-table");
  const histEl = document.getElementById("verification-history-table");

  const verSel = document.getElementById("ver-tab-incident");
  if (verSel) {
    const prev = verSel.value;
    verSel.innerHTML =
      `<option value="">Choose an incident...</option>` +
      incidents
        .map(
          (i) =>
            `<option value="${esc(i.id)}">${esc(i.id)} — ${esc(i.detection_class || i.category)} (${esc(i.severity)}, ${esc(i.status)})</option>`
        )
        .join("");
    if (prev && incidents.some((i) => i.id === prev)) verSel.value = prev;
  }

  jobsEl.innerHTML = data.scheduled_jobs.length
    ? `<table><thead><tr><th>Job ID</th><th>Incident</th><th>Due (Local)</th><th>Countdown</th><th>Attempts</th><th>Status</th><th>Action</th></tr></thead><tbody>
        ${data.scheduled_jobs
          .map(
            (j) => `<tr>
              <td><code class="code-sm">${esc(j.id)}</code></td>
              <td><a href="#" onclick="openIncidentModal('${esc(j.incident_id)}'); return false;" style="color:var(--primary);"><code class="code-sm">${esc(j.incident_id)}</code></a></td>
              <td>${esc(fmtLocal(j.scheduled_at))}</td>
              <td>${j.status === "pending" ? esc(fmtCountdown(j.seconds_remaining)) : "—"}</td>
              <td>${j.attempts}/${j.max_attempts}</td>
              <td>${statusPill(j.status)}</td>
              <td>${
                j.status === "pending"
                  ? `<button class="btn btn-secondary btn-sm" onclick="openIncidentModal('${esc(j.incident_id)}')">Upload Verify</button>`
                  : `<button class="btn btn-ghost btn-sm" onclick="openIncidentModal('${esc(j.incident_id)}')">Inspect</button>`
              }</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No verification jobs scheduled yet.</p>`;

  histEl.innerHTML = data.history.length
    ? `<table><thead><tr><th>Verification ID</th><th>Incident</th><th>Source</th><th>Checked (Local)</th><th>Outcome</th><th>Dets (Before→After)</th><th>Similarity</th><th>Comparison</th></tr></thead><tbody>
        ${data.history
          .map(
            (v) => `<tr>
              <td><code class="code-sm">${esc(v.id)}</code></td>
              <td><a href="#" onclick="openIncidentModal('${esc(v.incident_id)}'); return false;" style="color:var(--primary);"><code class="code-sm">${esc(v.incident_id)}</code></a></td>
              <td>${v.evidence_source === "admin_upload_demo" ? '<span class="pill pill-sim">DEMO UPLOAD</span>' : esc(v.evidence_source || "camera")}</td>
              <td>${esc(fmtLocal(v.checked_at))}</td>
              <td>${statusPill(v.outcome)}</td>
              <td>${v.original_detection_count ?? "—"} → ${v.new_detection_count ?? "—"}</td>
              <td>${v.similarity_score !== null && v.similarity_score !== undefined ? Number(v.similarity_score).toFixed(2) : "—"}</td>
              <td>${esc(v.comparison_result || v.notes || "")}</td>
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
    ? `<table><thead><tr><th>State</th><th>Type</th><th>Recipient</th><th>Subject</th><th>Delivery</th><th>Attempts</th><th>Sent (Local)</th><th>Action</th></tr></thead><tbody>
        ${items
          .map(
            (n) => `<tr>
              <td>${n.is_read ? '<span class="pill pill-info">Read</span>' : '<span class="pill pill-warning">Unread</span>'}</td>
              <td>${esc(n.notification_type)}</td>
              <td>${esc(n.recipient)}</td>
              <td>${esc(n.subject)}</td>
              <td>${statusPill(n.delivery_status)}</td>
              <td>${n.attempts}</td>
              <td>${esc(fmtLocal(n.sent_at))}</td>
              <td>${n.is_read ? "—" : `<button class="btn btn-secondary btn-sm" onclick="markNotifRead('${esc(n.id)}')">Mark Read</button>`}</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="muted">No notifications sent yet.</p>`;
}

window.markNotifRead = async function (notifId) {
  try {
    await api(`/api/notifications/${encodeURIComponent(notifId)}/read`, { method: "PATCH" });
    renderNotifications();
  } catch (err) {
    showToast(err.message, true);
  }
};

async function renderDepartments() {
  const workload = await api("/api/departments/workload");
  const depts = workload.departments || [];
  const teams = workload.teams || [];

  const deptSelect = document.getElementById("team-dept-id");
  if (deptSelect) {
    deptSelect.innerHTML = depts
      .map((d) => `<option value="${esc(d.department_id)}">${esc(d.department_name)}</option>`)
      .join("");
  }

  document.getElementById("dept-workload-table").innerHTML = depts.length
    ? `<table><thead><tr><th>Department</th><th>Total</th><th>Active</th><th>Resolved</th><th>Critical</th><th>Resolution Rate</th></tr></thead><tbody>
        ${depts.map((d) => `<tr><td><strong>${esc(d.department_name)}</strong></td><td>${d.total}</td><td>${d.active}</td><td>${d.resolved}</td><td>${d.critical}</td><td>${d.resolution_rate_pct}%</td></tr>`).join("")}
      </tbody></table>`
    : `<p class="muted">No departments configured.</p>`;

  document.getElementById("teams-workload-table").innerHTML = teams.length
    ? `<table><thead><tr><th>Team</th><th>Department</th><th>Zone</th><th>Lead</th><th>Active</th><th>Resolved</th><th>Total</th></tr></thead><tbody>
        ${teams.map((t) => {
          const w = t.workload || {};
          return `<tr><td><strong>${esc(t.name)}</strong></td><td>${esc(t.department_name)}</td><td>${esc(t.zone)}</td><td>${esc(t.lead_name || "—")}</td><td>${w.active || 0}</td><td>${w.resolved || 0}</td><td>${w.total || 0}</td></tr>`;
        }).join("")}
      </tbody></table>`
    : `<p class="muted">No teams created yet.</p>`;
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
    const depts = await api("/api/departments");
    const uDeptSel = document.getElementById("usr-dept-id");
    if (uDeptSel && uDeptSel.options.length <= 1) {
      depts.forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.id;
        opt.textContent = d.name;
        uDeptSel.appendChild(opt);
      });
    }
    const users = await api("/api/users");
    target.innerHTML = users.length
      ? `<table><thead><tr><th>Username</th><th>Role</th><th>Dept</th><th>Email</th><th>Active</th><th>Last Login</th><th>Actions</th></tr></thead><tbody>
          ${users
            .map(
              (u) => `<tr>
                <td><strong>${esc(u.username)}</strong></td>
                <td>${statusPill(u.role)}</td>
                <td>${esc(u.department_id || "—")}</td>
                <td>${esc(u.email || "—")}</td>
                <td>${u.is_active ? "Yes" : "No"}</td>
                <td>${esc(fmtLocal(u.last_login_at))}</td>
                <td>
                  <button class="btn btn-secondary btn-sm" onclick="toggleUserActive('${esc(u.username)}', ${u.is_active ? "false" : "true"})">${u.is_active ? "Deactivate" : "Activate"}</button>
                </td>
              </tr>`
            )
            .join("")}
        </tbody></table>`
      : `<p class="muted">No user accounts found.</p>`;
  } catch (err) {
    target.innerHTML = `<p class="muted">${esc(err.message)} (Admin role required)</p>`;
  }
}

window.toggleUserActive = async function (username, nextActive) {
  try {
    await api(`/api/users/${encodeURIComponent(username)}/status`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: Boolean(nextActive) }),
    });
    showToast(`User ${username} ${nextActive ? "activated" : "deactivated"}.`);
    renderUsers();
  } catch (err) {
    showToast(err.message, true);
  }
};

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
  try {
    const thr = await api("/api/settings/thresholds");
    document.getElementById("thr-conf").value = thr.confidence_threshold;
    document.getElementById("thr-iou").value = thr.iou_threshold;
    document.getElementById("thr-cooldown").value = thr.incident_cooldown_seconds;
  } catch (_) {}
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
    const [detail, depts, teams] = await Promise.all([
      api(`/api/incidents/${encodeURIComponent(incidentId)}`),
      api("/api/departments").catch(() => []),
      api("/api/teams").catch(() => []),
    ]);
    state.allDepts = depts;
    state.allTeams = teams;
    const inc = detail.incident;
    const latestVer = detail.verifications[0] || null;
    const historyItems = [];
    historyItems.push({
      at: inc.created_at,
      title: "Incident Created",
      text: `${inc.detection_class || inc.category} detected on ${inc.camera_id} (${(Number(inc.confidence) * 100).toFixed(1)}% conf, ${inc.severity} severity)${inc.is_simulated ? " [SIMULATED]" : ""}`,
    });
    (detail.verifications || []).forEach((v) => {
      historyItems.push({
        at: v.checked_at,
        title: `Verification (${v.evidence_source === "admin_upload_demo" ? "DEMO UPLOAD" : v.evidence_source})`,
        text: `${v.outcome} — ${v.comparison_result || v.notes || ""}`,
      });
    });
    (detail.notifications || []).forEach((n) => {
      historyItems.push({
        at: n.sent_at,
        title: `Alert (${n.delivery_status})`,
        text: n.subject,
      });
    });
    historyItems.sort((a, b) => new Date(b.at) - new Date(a.at));

    const origImg = inc.evidence_path
      ? `<img src="${evidenceUrl(inc.evidence_path)}" alt="Original Evidence" />`
      : `<p class="muted">No original image saved.</p>`;
    const annImg = inc.annotated_evidence_path
      ? `<img src="${evidenceUrl(inc.annotated_evidence_path)}" alt="Annotated Evidence" />`
      : origImg;
    const verImgHtml =
      latestVer && latestVer.evidence_path
        ? `<div class="compare-grid">
             <div>
               <div class="muted" style="margin-bottom:0.3rem;"><strong>After (Original)</strong></div>
               <img src="${evidenceUrl(latestVer.evidence_path)}" alt="Verification Original" />
             </div>
             <div>
               <div class="muted" style="margin-bottom:0.3rem;"><strong>After (YOLO Annotated)</strong></div>
               <img src="${evidenceUrl(latestVer.annotated_evidence_path || latestVer.evidence_path)}" alt="Verification Annotated" />
             </div>
           </div>
           <div class="muted">
             Source: <strong>${esc(latestVer.evidence_source === "admin_upload_demo" ? "ADMIN UPLOADED — DEMO MODE" : latestVer.evidence_source || "camera")}</strong> ·
             Checked: ${esc(fmtLocal(latestVer.checked_at))} ·
             Outcome: ${statusPill(latestVer.outcome)} ·
             Dets: <strong>${latestVer.original_detection_count ?? "—"} → ${latestVer.new_detection_count ?? "—"}</strong> ·
             Scene Similarity: <strong>${latestVer.similarity_score != null ? Number(latestVer.similarity_score).toFixed(2) : "—"}</strong>
           </div>
           <div class="muted"><strong>${esc(latestVer.comparison_result || "")}</strong> ${esc(latestVer.notes || "")}</div>`
        : `<p class="muted">No verification evidence uploaded or captured yet.</p>`;

    document.getElementById("modal-inc-title").textContent = `Incident ${inc.id}`;
    document.getElementById("modal-inc-body").innerHTML = `
      <div class="stack">
        <div class="row-between">
          <div>
            ${severityPill(inc.severity)}
            ${statusPill(inc.status)}
            ${inc.admin_review_status === "confirmed" ? '<span class="pill pill-success">Admin Confirmed</span>' : ""}
            ${statusPill(inc.verification_outcome)}
            ${inc.is_simulated ? '<span class="pill pill-sim">SIMULATED INPUT</span>' : '<span class="pill pill-real">LIVE FEED</span>'}
          </div>
          <span class="muted">Created: ${esc(fmtLocal(inc.created_at))}</span>
        </div>
        <div class="muted">
          Source: <strong>${esc(inc.camera_id)}</strong> · Location: <strong>${esc(inc.location)}</strong> ·
          Class: <strong>${esc(inc.detection_class || inc.category)}</strong> ·
          Confidence: <strong>${(Number(inc.confidence) * 100).toFixed(1)}%</strong> ·
          2D Area: <strong>${inc.affected_area_pct != null ? esc(inc.affected_area_pct) + "%" : "—"}</strong> ·
          Dept: <strong>${esc(inc.department_name || "Unassigned")}</strong> ·
          Team: <strong>${esc(inc.team_name || "—")}</strong> ·
          Assignee: <strong>${esc(inc.assigned_to || "Unassigned")}</strong>
        </div>

        <div class="modal-section">
          <h4>Original &amp; YOLO Annotated Evidence</h4>
          <div class="compare-grid">
            <div>
              <div class="muted" style="margin-bottom:0.3rem;"><strong>Original Frame</strong></div>
              ${origImg}
            </div>
            <div>
              <div class="muted" style="margin-bottom:0.3rem;"><strong>Annotated Detection Output</strong></div>
              ${annImg}
            </div>
          </div>
          <div class="muted">Observations: ${inc.observation_count} · Verification Due: ${esc(fmtLocal(inc.verification_due_at))}</div>
        </div>

        <div class="modal-section">
          <h4>24-Hour Verification Evidence</h4>
          ${verImgHtml}
        </div>

        <div class="modal-section">
          <h4>Simulated 24-Hour Verification <span class="pill pill-sim">ADMIN UPLOADED — DEMO MODE</span></h4>
          <div class="two-col">
            <label>
              <span>Before Image (optional — defaults to original above)</span>
              <input type="file" id="modal-verify-before-file" accept=".jpg,.jpeg,.png,.bmp,.webp" />
            </label>
            <label>
              <span>After Image (required — checked by YOLO model)</span>
              <input type="file" id="modal-verify-file" accept=".jpg,.jpeg,.png,.bmp,.webp" />
            </label>
          </div>
          <div class="filter-row">
            <button id="modal-verify-upload-btn" class="btn btn-primary btn-sm" onclick="submitDemoVerification('${esc(inc.id)}')">Upload &amp; Run AI Verification</button>
            <span class="muted">No fake results: YOLO re-runs on the uploaded image and computes background scene similarity.</span>
          </div>
        </div>

        <div class="modal-section">
          <h4>Administrator Actions &amp; Team Assignment</h4>
          <div class="filter-row">
            <select id="modal-severity-select" title="Severity">
              ${["low", "medium", "high", "critical"]
                .map((sev) => `<option value="${sev}" ${inc.severity === sev ? "selected" : ""}>Severity: ${sev.toUpperCase()}</option>`)
                .join("")}
            </select>
            <select id="modal-status-select" title="Status">
              ${["Detected", "New", "Under review", "Reported", "Assigned", "In Progress", "Resolved — Pending Verification", "Resolved", "Verified Resolved", "Reopened", "Rejected", "Unable to Verify"]
                .map((s) => `<option value="${s}" ${inc.status === s ? "selected" : ""}>${s}</option>`)
                .join("")}
            </select>
            <input type="text" id="modal-admin-notes" placeholder="Admin review notes..." value="${esc(inc.admin_notes || "")}" style="flex:1; min-width:180px;" />
            <button class="btn btn-primary btn-sm" onclick="saveIncidentStatus('${esc(inc.id)}')">Save Status &amp; Severity</button>
          </div>
          <div class="filter-row">
            <select id="modal-dept-select" onchange="filterModalTeams()">
              <option value="">Department...</option>
              ${depts.map((d) => `<option value="${esc(d.id)}" ${inc.department_id === d.id ? "selected" : ""}>${esc(d.name)}</option>`).join("")}
            </select>
            <select id="modal-team-select">
              <option value="">Team...</option>
              ${teams
                .filter((t) => !inc.department_id || t.department_id === inc.department_id)
                .map((t) => `<option value="${esc(t.id)}" ${inc.team_id === t.id ? "selected" : ""}>${esc(t.name)} (${esc(t.zone)})</option>`)
                .join("")}
            </select>
            <input type="text" id="modal-assigned-to" placeholder="Assignee / crew lead..." value="${esc(inc.assigned_to || "")}" style="flex:1; min-width:160px;" />
            <button class="btn btn-secondary btn-sm" onclick="assignIncident('${esc(inc.id)}')">Assign Team</button>
          </div>
          <div class="filter-row">
            <button class="btn btn-success btn-sm" onclick="confirmResolution('${esc(inc.id)}')">Confirm Resolution</button>
            <button class="btn btn-danger btn-sm" onclick="rejectResolution('${esc(inc.id)}')">Reject &amp; Reopen</button>
            ${
              inc.is_manual_upload_source
                ? `<span class="muted">Image-upload source: use Before/After upload above for verification.</span>`
                : `<button class="btn btn-secondary btn-sm" onclick="verifyNow('${esc(inc.id)}')">Run Camera Verification</button>`
            }
          </div>
        </div>

        <div class="modal-section">
          <h4>Incident History (${historyItems.length})</h4>
          <div class="timeline-list">
            ${historyItems
              .map(
                (h) => `<div class="timeline-item"><strong>${esc(h.title)}</strong> <span class="muted">(${esc(fmtLocal(h.at))})</span><br/>${esc(h.text)}</div>`
              )
              .join("")}
          </div>
        </div>
      </div>`;
    state.modalOpen = true;
    document.getElementById("incident-modal").classList.remove("hidden");
  } catch (err) {
    showToast(err.message, true);
  }
};

window.filterModalTeams = function () {
  const deptSel = document.getElementById("modal-dept-select");
  const teamSel = document.getElementById("modal-team-select");
  if (!deptSel || !teamSel) return;
  const deptId = deptSel.value;
  const prev = teamSel.value;
  const filtered = state.allTeams.filter((t) => !deptId || t.department_id === deptId);
  teamSel.innerHTML =
    `<option value="">Team...</option>` +
    filtered.map((t) => `<option value="${esc(t.id)}">${esc(t.name)} (${esc(t.zone)})</option>`).join("");
  if (filtered.some((t) => t.id === prev)) teamSel.value = prev;
};

window.submitDemoVerification = async function (incidentId) {
  const fileEl = document.getElementById("modal-verify-file");
  const beforeEl = document.getElementById("modal-verify-before-file");
  const btn = document.getElementById("modal-verify-upload-btn");
  if (!fileEl || !fileEl.files.length) {
    showToast("Please choose an After verification image first.", true);
    return;
  }
  const fd = new FormData();
  fd.append("file", fileEl.files[0]);
  if (beforeEl && beforeEl.files.length) {
    fd.append("before_file", beforeEl.files[0]);
  }
  fd.append("evidence_source", "admin_upload_demo");
  fd.append("notes", (document.getElementById("modal-admin-notes") || {}).value || "");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running YOLO Verification...";
  }
  try {
    const res = await api(`/api/incidents/${encodeURIComponent(incidentId)}/verify-upload`, {
      method: "POST",
      body: fd,
    });
    showToast(`Verification complete: ${res.comparison_result}`);
    openIncidentModal(incidentId);
    loadAllActive({ background: true });
  } catch (err) {
    showToast(err.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Upload & Run AI Verification";
    }
  }
};

window.saveIncidentStatus = async function (incidentId) {
  try {
    const newStatus = document.getElementById("modal-status-select").value;
    const newSeverity = (document.getElementById("modal-severity-select") || {}).value;
    const notes = document.getElementById("modal-admin-notes").value;
    if (newSeverity) {
      await api(`/api/incidents/${encodeURIComponent(incidentId)}`, {
        method: "PATCH",
        body: JSON.stringify({ severity: newSeverity, admin_notes: notes }),
      });
    }
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/status`, {
      method: "PATCH",
      body: JSON.stringify({ status: newStatus, admin_notes: notes }),
    });
    showToast(`Incident ${incidentId} updated to ${newStatus}${newSeverity ? " (" + newSeverity.toUpperCase() + ")" : ""}.`);
    closeIncidentModal();
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.assignIncident = async function (incidentId) {
  try {
    const assignedTo = document.getElementById("modal-assigned-to").value.trim();
    const deptId = (document.getElementById("modal-dept-select") || {}).value || null;
    const teamId = (document.getElementById("modal-team-select") || {}).value || null;
    const notes = document.getElementById("modal-admin-notes").value;
    await api(`/api/incidents/${encodeURIComponent(incidentId)}/assign`, {
      method: "PATCH",
      body: JSON.stringify({
        assigned_to: assignedTo || null,
        department_id: deptId || null,
        team_id: teamId || null,
        notes,
      }),
    });
    showToast(`Updated assignment for ${incidentId}.`);
    openIncidentModal(incidentId);
    loadAllActive({ background: true });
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
    closeIncidentModal();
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
    closeIncidentModal();
    loadAllActive();
  } catch (err) {
    showToast(err.message, true);
  }
};

window.verifyNow = async function (incidentId) {
  try {
    const res = await api(`/api/incidents/${encodeURIComponent(incidentId)}/verify-now`, { method: "POST" });
    showToast(`Verification executed: ${res.verification ? res.verification.outcome : "completed"}`);
    closeIncidentModal();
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
  document.getElementById("modal-close-btn").addEventListener("click", closeIncidentModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeIncidentModal();
  });
  document.getElementById("incident-modal").addEventListener("click", (e) => {
    if (e.target.id === "incident-modal") closeIncidentModal();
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

  const clearFiltersBtn = document.getElementById("clear-filters-btn");
  if (clearFiltersBtn) {
    clearFiltersBtn.addEventListener("click", () => {
      document.getElementById("incident-filter-form").reset();
      renderIncidents();
    });
  }

  document.querySelectorAll("#gallery-mode-toggle .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.galleryMode = btn.dataset.mode || "both";
      document.querySelectorAll("#gallery-mode-toggle .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderIncidents();
    });
  });

  const demoVerifyTabForm = document.getElementById("demo-verify-tab-form");
  if (demoVerifyTabForm) {
    demoVerifyTabForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const incId = document.getElementById("ver-tab-incident").value;
      const afterEl = document.getElementById("ver-tab-after");
      const beforeEl = document.getElementById("ver-tab-before");
      const submitBtn = document.getElementById("ver-tab-submit-btn");
      const outEl = document.getElementById("ver-tab-result");
      if (!incId || !afterEl.files.length) {
        showToast("Select an incident and upload an After image.", true);
        return;
      }
      const fd = new FormData();
      fd.append("file", afterEl.files[0]);
      if (beforeEl && beforeEl.files.length) fd.append("before_file", beforeEl.files[0]);
      fd.append("evidence_source", "admin_upload_demo");
      fd.append("notes", document.getElementById("ver-tab-notes").value || "");
      submitBtn.disabled = true;
      submitBtn.textContent = "Running YOLO Verification...";
      outEl.innerHTML = `<p class="muted">Running YOLO model on uploaded before/after images...</p>`;
      try {
        const res = await api(`/api/incidents/${encodeURIComponent(incId)}/verify-upload`, {
          method: "POST",
          body: fd,
        });
        const v = res.verification || {};
        outEl.innerHTML = `
          <div class="modal-section">
            <div class="row-between">
              <div><span class="pill pill-sim">${esc(res.evidence_label)}</span> ${statusPill(v.outcome)} ${statusPill(res.incident.status)}</div>
              <button type="button" class="btn btn-secondary btn-sm" onclick="openIncidentModal('${esc(incId)}')">Inspect / Confirm</button>
            </div>
            <div class="compare-grid">
              <div>
                <div class="muted" style="margin-bottom:0.25rem;"><strong>Before Evidence</strong></div>
                <img src="${evidenceUrl(res.before_annotated_path || res.before_evidence_path)}" alt="Before Evidence" />
              </div>
              <div>
                <div class="muted" style="margin-bottom:0.25rem;"><strong>After Evidence (YOLO Annotated)</strong></div>
                <img src="${evidenceUrl(v.annotated_evidence_path || v.evidence_path)}" alt="After Evidence" />
              </div>
            </div>
            <div class="muted">
              <strong>${esc(res.comparison_result)}</strong> · Detections: <strong>${v.original_detection_count ?? "—"} → ${v.new_detection_count ?? "—"}</strong> ·
              Scene Similarity: <strong>${v.similarity_score != null ? Number(v.similarity_score).toFixed(2) : "—"}</strong>
            </div>
          </div>`;
        showToast(`Simulated 24h verification complete: ${v.outcome}`);
        renderVerifications();
      } catch (err) {
        outEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
        showToast(err.message, true);
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Run Simulated 24h Verification";
      }
    });
  }

  document.getElementById("export-pdf-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=pdf&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });
  document.getElementById("export-xlsx-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=xlsx&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });
  document.getElementById("export-csv-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=csv&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });
  document.getElementById("export-json-btn").addEventListener("click", () => {
    const qs = getFilterQuery();
    window.open(`/api/incidents/report/export?format=json&token=${encodeURIComponent(state.token)}${qs ? "&" + qs : ""}`, "_blank");
  });

  document.getElementById("mark-all-read-btn").addEventListener("click", async () => {
    try {
      const res = await api("/api/notifications/mark-all-read", { method: "POST" });
      showToast(`Marked ${res.updated_count} notification(s) as read.`);
      renderNotifications();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("dept-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/departments", {
        method: "POST",
        body: JSON.stringify({
          code: document.getElementById("dept-code").value.trim(),
          name: document.getElementById("dept-name").value.trim(),
          contact_email: document.getElementById("dept-email").value.trim() || null,
          description: document.getElementById("dept-desc").value.trim() || null,
        }),
      });
      showToast("Department created.");
      e.target.reset();
      renderDepartments();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("team-create-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/teams", {
        method: "POST",
        body: JSON.stringify({
          department_id: document.getElementById("team-dept-id").value,
          name: document.getElementById("team-name").value.trim(),
          zone: document.getElementById("team-zone").value.trim() || "All Zones",
          lead_name: document.getElementById("team-lead").value.trim() || null,
        }),
      });
      showToast("Team created.");
      e.target.reset();
      renderDepartments();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  document.getElementById("threshold-config-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/settings/thresholds", {
        method: "PUT",
        body: JSON.stringify({
          confidence_threshold: Number(document.getElementById("thr-conf").value),
          iou_threshold: Number(document.getElementById("thr-iou").value),
          incident_cooldown_seconds: Number(document.getElementById("thr-cooldown").value),
        }),
      });
      showToast("Detection thresholds updated.");
    } catch (err) {
      showToast(err.message, true);
    }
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
    const submitBtn = e.target.querySelector('button[type="submit"]');
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("camera_id", document.getElementById("test-image-cam").value.trim() || "SIM_IMAGE_TEST");
    fd.append("location", document.getElementById("test-image-loc").value.trim() || "Uploaded Test Frame");
    fd.append("create_incident", document.getElementById("test-image-incident").checked ? "true" : "false");
    const outEl = document.getElementById("image-test-result");
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Detecting...";
    }
    outEl.innerHTML = `<p class="muted">Running frame preprocessing and live YOLO inference (<code>models/cityscan_detector_v2.pt</code>)...</p>`;
    try {
      const res = await api("/api/uploads/image", { method: "POST", body: fd });
      renderImageDetectionResult(res, outEl);
      if ((res.created_incidents || []).length) loadAllActive({ background: true });
    } catch (err) {
      outEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
      showToast(err.message, true);
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Upload Image & Detect";
      }
    }
  });

  document.getElementById("video-process-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("proc-video-file");
    if (!fileInput.files.length) return;
    const submitBtn = e.target.querySelector('button[type="submit"]');
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("camera_id", document.getElementById("proc-video-cam").value.trim() || "SIM_VIDEO_01");
    fd.append("location", document.getElementById("proc-video-loc").value.trim() || "Uploaded Street Clip");
    fd.append("sample_every_n_frames", document.getElementById("proc-video-stride").value || "5");
    fd.append("create_incidents", document.getElementById("proc-video-incident").checked ? "true" : "false");
    const outEl = document.getElementById("video-process-result");
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Processing Video...";
    }
    outEl.innerHTML = `<p class="muted">Processing video frames through live YOLO detector (please wait)...</p>`;
    try {
      const res = await api("/api/uploads/video/process", { method: "POST", body: fd });
      renderVideoDetectionResult(res, outEl);
      loadAllActive({ background: true });
    } catch (err) {
      outEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
      showToast(err.message, true);
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Upload Video & Detect";
      }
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
          department_id: (document.getElementById("usr-dept-id") || {}).value || null,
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

// ---- Hackathon Demo Upload & Sample Gallery Helpers ----

function jumpToDemoSection(sectionId) {
  switchTab("live");
  setTimeout(() => {
    const el = document.getElementById(sectionId);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }, 120);
}

function renderCreatedIncidentsHtml(incidents) {
  if (!incidents || !incidents.length) return "";
  return `
    <div class="stack" style="gap:0.45rem;">
      <strong style="font-size:0.9rem;">Created Incidents (${incidents.length})</strong>
      <div class="created-incident-grid">
        ${incidents
          .map((inc) => {
            const imgPath = inc.annotated_evidence_path || inc.evidence_path || "";
            const thumb = imgPath ? `<img src="${evidenceUrl(imgPath)}" alt="${esc(inc.id)}" />` : "";
            const confPct =
              inc.confidence !== undefined && inc.confidence !== null
                ? (Number(inc.confidence) * 100).toFixed(1)
                : null;
            const resStatus = inc.resolution_status || inc.status || "New";
            return `
              <div class="created-incident-card">
                ${thumb || `<div class="sample-video-thumb">No Img</div>`}
                <div class="stack" style="gap:0.25rem;">
                  <div style="font-size:0.78rem; font-weight:700; word-break:break-all;">${esc(inc.id)}</div>
                  <div class="summary-chip-row">
                    ${severityPill(inc.severity)}
                    ${statusPill(resStatus)}
                  </div>
                  <div class="muted" style="font-size:0.78rem;">Category: <strong>${esc(inc.category || "unknown")}</strong></div>
                  ${
                    confPct !== null
                      ? `<div class="muted" style="font-size:0.78rem;">Confidence: <strong>${confPct}%</strong></div>`
                      : ""
                  }
                  <div>
                    <button type="button" class="btn btn-success btn-sm" onclick="openIncidentModal('${esc(inc.id)}')">Inspect Incident</button>
                  </div>
                </div>
              </div>`;
          })
          .join("")}
      </div>
    </div>`;
}

function renderImageDetectionResult(res, outEl) {
  const dets = res.detections || [];
  const detRows = dets.length
    ? `<table><thead><tr><th>Class</th><th>Category</th><th>Confidence</th><th>Severity</th><th>BBox [x1,y1,x2,y2]</th></tr></thead><tbody>
        ${dets
          .map((d) => {
            const pct =
              d.confidence_pct !== undefined
                ? Number(d.confidence_pct)
                : Number(d.confidence) * 100;
            const clsBadge =
              String(d.label).toLowerCase().includes("pothole") ? "pill-warning" : "pill-info";
            return `<tr>
              <td><span class="pill ${clsBadge}">${esc(d.label)}</span></td>
              <td>${esc(d.category)}</td>
              <td>
                <div class="conf-bar-wrap">
                  <div class="conf-bar"><div class="conf-bar-fill" style="width:${Math.min(100, Math.max(0, pct)).toFixed(1)}%"></div></div>
                  <strong>${pct.toFixed(1)}%</strong>
                </div>
              </td>
              <td>${severityPill(d.severity)}</td>
              <td><code>[${esc(d.bbox.join(", "))}]</code></td>
            </tr>`;
          })
          .join("")}
      </tbody></table>`
    : `<p class="muted">${esc(res.note || "0 detections on this image (honest YOLO result — nothing fabricated).")}</p>`;

  const createdIncidents = res.created_incidents || [];
  const createBtnHtml =
    res.analysis_id && dets.length && !createdIncidents.length
      ? `<div class="filter-row">
           <button type="button" id="btn-create-img-inc" class="btn btn-success" onclick="createIncidentFromImage('${esc(res.analysis_id)}')">Create Incident with Unique ID</button>
           <span class="muted">Creates a tracked database incident with saved original &amp; annotated evidence.</span>
         </div>`
      : "";

  const suppressedNote =
    (res.suppressed_duplicates || 0) > 0
      ? `<p class="muted">${res.suppressed_duplicates} duplicate alert(s) suppressed within cooldown window.</p>`
      : "";

  outEl.innerHTML = `
    <div class="compare-grid">
      <div>
        <h4>Original Input (DEMO)</h4>
        ${
          res.original_image_data_url
            ? `<img src="${res.original_image_data_url}" alt="Original Test Frame" />`
            : `<p class="muted">Original unavailable.</p>`
        }
      </div>
      <div>
        <h4>Annotated Detection Output (Boxes, Labels &amp; Confidence)</h4>
        ${
          res.annotated_image_data_url
            ? `<img src="${res.annotated_image_data_url}" alt="Annotated Test Frame" />`
            : `<p class="muted">Preview unavailable.</p>`
        }
      </div>
    </div>
    <div class="stack">
      <div class="row-between">
        <div class="summary-chip-row">
          <span class="pill pill-sim">${esc(res.feed_label || "SIMULATED")}</span>
          ${statusPill(res.detector_ready ? "connected" : "simulated")}
          <span class="pill pill-info">Garbage: ${res.garbage_count ?? 0}</span>
          <span class="pill pill-warning">Pothole: ${res.pothole_count ?? 0}</span>
        </div>
        <span class="muted">${res.width}x${res.height} · ${res.inference_ms} ms (${esc(res.device)})</span>
      </div>
      <div class="muted">Model: <strong>${esc(res.detector_model)}</strong> · Total detections: <strong>${res.detections_count}</strong> · Source: <strong>${esc(res.filename || "uploaded image")}</strong></div>
      ${createBtnHtml}
      <div id="image-created-incidents-slot">${renderCreatedIncidentsHtml(createdIncidents)}${suppressedNote}</div>
      ${detRows}
    </div>`;
}

async function createIncidentFromImage(analysisId) {
  const btn = document.getElementById("btn-create-img-inc");
  const slot = document.getElementById("image-created-incidents-slot");
  const loc = document.getElementById("test-image-loc")?.value.trim() || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Creating Incident...";
  }
  try {
    const fd = new FormData();
    fd.append("analysis_id", analysisId);
    if (loc) fd.append("location", loc);
    const res = await api("/api/uploads/image/create-incident", { method: "POST", body: fd });
    const created = res.created_incidents || [];
    const sup = res.suppressed_duplicates || 0;
    if (slot) {
      slot.innerHTML =
        renderCreatedIncidentsHtml(created) +
        (sup > 0
          ? `<p class="muted">${sup} duplicate detection(s) suppressed within cooldown window (observation count incremented on existing incident).</p>`
          : "");
    }
    if (btn) btn.remove();
    showToast(
      created.length
        ? `Created ${created.length} incident(s) from image detection.`
        : "Duplicate incident suppressed within cooldown window."
    );
    loadAllActive({ background: true });
  } catch (err) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Create Incident with Unique ID";
    }
    showToast(err.message, true);
  }
}

function renderVideoDetectionResult(res, outEl) {
  const vidUrl = res.processed_video_url
    ? `${res.processed_video_url}?token=${encodeURIComponent(state.token)}`
    : "";
  const createdIncidents = res.incidents_created || [];
  const createBtnHtml =
    res.analysis_id && (res.unique_event_episodes || 0) > 0 && !createdIncidents.length
      ? `<div class="filter-row">
           <button type="button" id="btn-create-vid-inc" class="btn btn-success" onclick="createIncidentFromVideo('${esc(res.analysis_id)}')">Create Incident(s) from Video Episodes</button>
           <span class="muted">Creates deduplicated incident records with unique IDs from the detected video frames.</span>
         </div>`
      : "";
  const stripHtml = (res.episode_previews || []).length
    ? `<div class="video-strip">${res.episode_previews
        .map(
          (ep) => `<figure>
            <img src="${evidenceUrl(ep.evidence_path)}" alt="Frame ${ep.frame_index}" />
            <figcaption>Frame #${ep.frame_index} · ${esc((ep.labels || []).join(", "))} (${ep.max_confidence_pct}%)</figcaption>
          </figure>`
        )
        .join("")}</div>`
    : `<p class="muted">No defect episodes detected in sampled frames (honest YOLO result).</p>`;

  outEl.innerHTML = `
    <div class="stack">
      <div class="row-between">
        <div class="summary-chip-row">
          <span class="pill pill-sim">${esc(res.feed_label || "SIMULATED CCTV")}</span>
          ${statusPill(res.detector_ready ? "connected" : "simulated")}
          <span class="pill pill-info">Garbage: ${res.garbage_detections ?? 0}</span>
          <span class="pill pill-warning">Pothole: ${res.pothole_detections ?? 0}</span>
        </div>
        <span class="muted">Processed ${res.frames_processed} frame(s) @ <strong>${res.processing_fps} FPS</strong> · Avg: ${res.avg_inference_ms ?? 0} ms · P95: ${res.p95_inference_ms ?? 0} ms · Peak RAM: ${res.peak_rss_mb ?? 0} MB</span>
      </div>
      <div class="muted">Model: <strong>${esc(res.detector_model)}</strong> · Total detections: <strong>${res.total_detections}</strong> · Unique episodes: <strong>${res.unique_event_episodes}</strong> (Garbage: ${res.garbage_episodes ?? 0}, Pothole: ${res.pothole_episodes ?? 0})</div>
      ${res.note ? `<p class="muted">${esc(res.note)}</p>` : ""}
      ${createBtnHtml}
      <div id="video-created-incidents-slot">${renderCreatedIncidentsHtml(createdIncidents)}</div>
      ${stripHtml}
      ${
        vidUrl
          ? `<div><a class="btn btn-secondary btn-sm" href="${vidUrl}" target="_blank">Download Annotated Video</a></div>`
          : ""
      }
    </div>`;
}

async function createIncidentFromVideo(analysisId) {
  const btn = document.getElementById("btn-create-vid-inc");
  const slot = document.getElementById("video-created-incidents-slot");
  const loc = document.getElementById("proc-video-loc")?.value.trim() || "";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Creating Incidents...";
  }
  try {
    const fd = new FormData();
    fd.append("analysis_id", analysisId);
    if (loc) fd.append("location", loc);
    const res = await api("/api/uploads/video/create-incident", { method: "POST", body: fd });
    const created = res.incidents_created || [];
    const sup = res.suppressed_duplicates || 0;
    if (slot) {
      slot.innerHTML =
        renderCreatedIncidentsHtml(created) +
        (sup > 0
          ? `<p class="muted">${sup} duplicate episode(s) suppressed within cooldown window.</p>`
          : "");
    }
    if (btn) btn.remove();
    showToast(
      created.length
        ? `Created ${created.length} incident(s) from video detections.`
        : "Duplicate video incidents suppressed within cooldown window."
    );
    loadAllActive({ background: true });
  } catch (err) {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Create Incident(s) from Video Episodes";
    }
    showToast(err.message, true);
  }
}

async function loadDemoSamples() {
  const grid = document.getElementById("demo-samples-grid");
  if (!grid || !state.token) return;
  try {
    const data = await api("/api/demo/samples");
    const samples = data.samples || [];
    if (!samples.length) {
      grid.innerHTML = `<p class="muted">No local sample images or videos found on disk yet. Upload any JPG/PNG or MP4/AVI above to run live YOLO inference.</p>`;
      return;
    }
    grid.innerHTML = samples
      .map((s) => {
        const fileUrl = `${s.url}&token=${encodeURIComponent(state.token)}`;
        const media =
          s.kind === "image"
            ? `<img src="${fileUrl}" alt="${esc(s.label)}" loading="lazy" />`
            : `<div class="sample-video-thumb">🎬 VIDEO CLIP<br /><span class="muted">${esc(s.filename)}</span></div>`;
        const btnClass = s.kind === "image" ? "btn-primary" : "btn-secondary";
        const kindPill =
          s.kind === "image"
            ? `<span class="pill pill-info">IMAGE</span>`
            : `<span class="pill pill-sim">VIDEO</span>`;
        return `
          <div class="sample-card">
            <div class="sample-card-media">${media}</div>
            <div class="sample-card-body">
              <div class="stack" style="gap:0.25rem;">
                <div class="summary-chip-row">${kindPill}<span class="muted" style="font-size:0.75rem;">${s.size_kb} KB</span></div>
                <div class="sample-card-title">${esc(s.filename)}</div>
              </div>
              <button type="button" class="btn ${btnClass} btn-sm full-width" onclick="runDemoSample('${esc(s.id)}', '${esc(s.kind)}', '${esc(s.filename)}')">Run Live YOLO</button>
            </div>
          </div>`;
      })
      .join("");
  } catch (err) {
    grid.innerHTML = `<p class="muted">Unable to load sample gallery: ${esc(err.message)}</p>`;
  }
}

async function runDemoSample(sampleId, kind, filename) {
  const isImage = kind === "image";
  const targetSection = isImage ? "upload-image-section" : "upload-video-section";
  const outEl = document.getElementById(isImage ? "image-test-result" : "video-process-result");
  const sectionEl = document.getElementById(targetSection);
  if (sectionEl) sectionEl.scrollIntoView({ behavior: "smooth", block: "start" });
  if (outEl) {
    outEl.innerHTML = `<p class="muted">Loading sample <strong>${esc(filename)}</strong> and running live YOLO inference...</p>`;
  }
  try {
    const fileResp = await fetch(
      `/api/demo/samples/file?sample_id=${encodeURIComponent(sampleId)}&token=${encodeURIComponent(state.token)}`
    );
    if (!fileResp.ok) throw new Error(`Failed to fetch sample (${fileResp.status})`);
    const blob = await fileResp.blob();
    const fd = new FormData();
    fd.append("file", new File([blob], filename, { type: blob.type || (isImage ? "image/jpeg" : "video/mp4") }));
    if (isImage) {
      fd.append("camera_id", "SIM_IMAGE_SAMPLE");
      fd.append("location", `Demo Sample: ${filename}`);
      fd.append("create_incident", "false");
      const res = await api("/api/uploads/image", { method: "POST", body: fd });
      renderImageDetectionResult(res, outEl);
    } else {
      fd.append("camera_id", "SIM_VIDEO_SAMPLE");
      fd.append("location", `Demo Video Sample: ${filename}`);
      fd.append("sample_every_n_frames", "5");
      fd.append("create_incidents", "false");
      const res = await api("/api/uploads/video/process", { method: "POST", body: fd });
      renderVideoDetectionResult(res, outEl);
    }
    showToast(`Completed live YOLO detection on ${filename}.`);
  } catch (err) {
    if (outEl) outEl.innerHTML = `<div class="alert-banner">${esc(err.message)}</div>`;
    showToast(err.message, true);
  }
}
