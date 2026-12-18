(() => {
  const VIEW_TITLES = {
    live: "Live Detection",
    playlist: "Playlist",
    history: "History",
    analytics: "Analytics",
    export: "Export",
    videos: "Videos",
    images: "Images",
    stream: "Live Stream",
    youtube: "YouTube",
    settings: "Settings",
  };
  const SPEEDS = [0.5, 1, 2, 4];

  let appState = null;
  let isDrawingZone = false;
  let draftPoints = [];
  let isSeeking = false;
  let lastTrackKey = null;

  const els = {
    navItems: document.querySelectorAll(".nav-item[data-view]"),
    viewPanes: document.querySelectorAll(".view-pane"),
    pageTitle: document.getElementById("page-title"),
    livePill: document.getElementById("live-pill"),
    livePillText: document.getElementById("live-pill-text"),
    sidebarDevice: document.getElementById("sidebar-device"),
    sidebarPipeline: document.getElementById("sidebar-pipeline"),
    playlistCount: document.getElementById("playlist-count"),
    statusBarMsg: document.getElementById("status-bar-msg"),

    kpiLbl1: document.getElementById("kpi-lbl-1"),
    kpiLbl2: document.getElementById("kpi-lbl-2"),
    kpiDetected: document.getElementById("kpi-detected"),
    kpiTrackingStatus: document.getElementById("kpi-tracking-status"),
    kpiUnique: document.getElementById("kpi-unique"),
    kpiReads: document.getElementById("kpi-reads"),
    kpiLatency: document.getElementById("kpi-latency"),
    kpiValid: document.getElementById("kpi-valid"),
    kpiPatternSub: document.getElementById("kpi-pattern-sub"),

    sourceNameChip: document.getElementById("source-name-chip"),
    sourceResChip: document.getElementById("source-res-chip"),
    zoneDrawingBanner: document.getElementById("zone-drawing-banner"),
    videoStage: document.getElementById("video-stage"),
    streamImg: document.getElementById("stream-img"),
    zoneCanvas: document.getElementById("zone-canvas"),
    emptyStage: document.getElementById("empty-stage"),

    btnPlayPause: document.getElementById("btn-play-pause"),
    iconPlay: document.getElementById("icon-play"),
    iconPause: document.getElementById("icon-pause"),
    timeCurrent: document.getElementById("time-current"),
    timeTotal: document.getElementById("time-total"),
    seekSlider: document.getElementById("seek-slider"),
    btnSpeed: document.getElementById("btn-speed"),

    btnDrawZone: document.getElementById("btn-draw-zone"),
    btnClearZone: document.getElementById("btn-clear-zone"),
    btnFinishZone: document.getElementById("btn-finish-zone"),

    latestNewBadge: document.getElementById("latest-new-badge"),
    latestStatusPill: document.getElementById("latest-status-pill"),
    latestStatusText: document.getElementById("latest-status-text"),
    latestCropImg: document.getElementById("latest-crop-img"),
    latestCropPlaceholder: document.getElementById("latest-crop-placeholder"),
    latestLabel: document.getElementById("latest-label"),
    latestMeta1Lbl: document.getElementById("latest-meta-1-lbl"),
    latestState: document.getElementById("latest-state"),
    latestReads: document.getElementById("latest-reads"),
    latestTime: document.getElementById("latest-time"),
    recentList: document.getElementById("recent-list"),

    playlistGrid: document.getElementById("playlist-grid"),
    historyTbody: document.getElementById("history-tbody"),
    historySearch: document.getElementById("history-search"),
    historyValidFilter: document.getElementById("history-valid-filter"),

    anaUnique: document.getElementById("ana-unique"),
    anaReads: document.getElementById("ana-reads"),
    anaValidPct: document.getElementById("ana-valid-pct"),
    anaValidCount: document.getElementById("ana-valid-count"),
    anaZone: document.getElementById("ana-zone"),
    anaAvgConf: document.getElementById("ana-avg-conf"),
    analyticsChart: document.getElementById("analytics-chart"),
    analyticsStates: document.getElementById("analytics-states"),
  };

  function switchView(view) {
    els.navItems.forEach((btn) => btn.classList.toggle("active", btn.dataset.view === view));
    els.viewPanes.forEach((pane) => pane.classList.toggle("active", pane.id === `view-${view}`));
    els.pageTitle.textContent = VIEW_TITLES[view] || "Live Detection";
    if (view === "settings" && appState) syncSettingsForm(appState.settings);
    if (view === "history") loadHistory();
    if (view === "analytics") loadAnalytics();
  }

  let toastTimer = null;
  function notify(message, isProblem = false) {
    const toast = document.getElementById("toast");
    toast.textContent = message;
    toast.classList.toggle("problem", isProblem);
    toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), isProblem ? 8000 : 3000);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try {
        const b = await res.json();
        if (b.detail) msg = b.detail;
      } catch (_) {}
      throw new Error(msg);
    }
    return res.json();
  }

  async function uploadFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    const form = new FormData();
    Array.from(fileList).forEach((f) => form.append("files", f));
    form.append("auto_start", "true");
    els.statusBarMsg.textContent = "Uploading media...";
    try {
      const res = await fetch("/api/source/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      if (data.state) renderState(data.state);
      switchView("live");
    } catch (err) {
      notify(err.message, true);
    }
  }

  async function connectSource(sourceType, uri) {
    try {
      const data = await apiJson("/api/source/connect", {
        method: "POST",
        body: JSON.stringify({ source_type: sourceType, uri, auto_start: true }),
      });
      if (data.state) renderState(data.state);
      switchView("live");
    } catch (err) {
      notify(err.message, true);
    }
  }

  let lastErrorShown = "";
  function renderState(state) {
    appState = state;
    // A failure (bad link, camera busy...) shows as a red message once, not only in the footer.
    if (state.status === "error" && state.status_message !== lastErrorShown) {
      lastErrorShown = state.status_message;
      notify(state.status_message, true);
    } else if (state.status !== "error") {
      lastErrorShown = "";
    }
    els.statusBarMsg.textContent = state.model_error
      ? `Model error: ${state.model_error}`
      : state.status_message;

    els.sidebarDevice.textContent = `Model · ${state.device_label || "CPU"}`;
    const fps = state.video?.processing_fps || state.video?.source_fps || 30;
    const flow = state.pipeline_mode === "carperson" ? "Detect → Track" : "Detect → Read → Track";
    els.sidebarPipeline.textContent = `${flow} · ${fps} fps`;
    els.playlistCount.textContent = String((state.playlist || []).length);

    const platesMode = state.pipeline_mode !== "carperson";
    if (platesMode) {
      els.kpiLbl1.textContent = "Plates detected";
      els.kpiLbl2.textContent = "Unique plates";
      els.latestMeta1Lbl.textContent = "State";
    } else {
      els.kpiLbl1.textContent = "Objects detected";
      els.kpiLbl2.textContent = "Unique tracks";
      els.latestMeta1Lbl.textContent = "Class";
    }
    document.getElementById("kpi-unique-note").textContent = platesMode
      ? "different numbers confirmed"
      : "each followed from frame to frame";
    els.kpiLatency.textContent = platesMode ? "each plate is read several times" : "one box per car or person";

    els.livePill.classList.remove("live", "idle", "error");
    if (state.status === "playing") {
      els.livePill.classList.add("live");
      els.livePillText.textContent = "LIVE";
    } else if (state.status === "error") {
      els.livePill.classList.add("error");
      els.livePillText.textContent = "ERROR";
    } else if (state.status === "completed") {
      els.livePill.classList.add("live");
      els.livePillText.textContent = "DONE";
    } else {
      els.livePill.classList.add("idle");
      els.livePillText.textContent = (state.status || "idle").toUpperCase();
    }

    const k = state.kpis || {};
    els.kpiDetected.textContent = k.plates_detected ?? 0;
    els.kpiTrackingStatus.textContent =
      state.status === "playing" ? "Tracking" : state.models_loaded ? "Ready" : "Loading models";
    els.kpiUnique.textContent = k.unique_plates ?? 0;
    els.kpiReads.textContent = k.total_reads ?? 0;
    els.kpiLatency.title = `The last frame took ${state.video?.latency_ms ?? 0} ms to process`;
    els.kpiValid.textContent = `${k.valid_pct ?? 0}%`;
    els.kpiPatternSub.textContent = platesMode
      ? `${k.verified_plates ?? 0} verified by two readers`
      : "Car & Person model";
    if (!settingsSynced && state.settings) syncSettingsForm(state.settings);

    if (state.active_source) {
      els.sourceNameChip.textContent = state.active_source.name;
      const vw = state.video?.width || 0;
      const vh = state.video?.height || 0;
      const sfps = state.video?.source_fps || 0;
      els.sourceResChip.textContent = vw > 0 ? `${vw}×${vh} · ${sfps} fps` : `${sfps} fps`;
    } else {
      els.sourceNameChip.textContent = "No source loaded";
      els.sourceResChip.textContent = "— × — · 0 fps";
    }

    if (state.has_frame) {
      if (state.active_source?.source_type === "image") {
        const imgUrl = `/api/frame/latest?seq=${state.frame_seq}`;
        if (els.streamImg.dataset.currentSrc !== imgUrl) {
          els.streamImg.src = imgUrl;
          els.streamImg.dataset.currentSrc = imgUrl;
        }
      } else if (els.streamImg.dataset.currentSrc !== "/api/stream") {
        els.streamImg.src = "/api/stream";
        els.streamImg.dataset.currentSrc = "/api/stream";
      }
      els.streamImg.classList.remove("hidden");
      els.emptyStage.classList.add("hidden");
    } else {
      els.streamImg.classList.add("hidden");
      els.emptyStage.classList.remove("hidden");
    }

    // a source is already chosen (for example from the command line) but its first
    // picture is not ready yet: say "Loading", don't ask the user to upload something
    const loading = !state.has_frame && Boolean(state.active_source) && state.status !== "error";
    document.getElementById("empty-title").textContent = loading
      ? `Loading ${state.active_source.name}…`
      : "Select a sample from Playlist or drop a video/image";
    document.getElementById("empty-sub").textContent = loading
      ? (state.models_loaded ? "Opening the video. The first picture appears in a few seconds." : "Loading the detection models first. This takes about 10–20 seconds.")
      : "Reads Indian number plates, cars and people from videos, photos and cameras.";
    document.getElementById("empty-actions").classList.toggle("hidden", loading);

    els.iconPlay.classList.toggle("hidden", Boolean(state.is_playing));
    els.iconPause.classList.toggle("hidden", !state.is_playing);
    els.timeCurrent.textContent = state.video?.current_time || "00:00";
    els.timeTotal.textContent = state.video?.total_time || "00:00";
    if (!isSeeking) {
      els.seekSlider.value = Math.round((state.video?.progress || 0) * 1000);
    }
    els.btnSpeed.textContent = `Speed ${state.playback_speed || 1}x`;
    els.btnClearZone.classList.toggle("hidden", !state.zone?.active);

    const latest = state.latest_detection;
    if (latest) {
      els.latestNewBadge.classList.toggle("hidden", latest.track_key === lastTrackKey && lastTrackKey !== null);
      lastTrackKey = latest.track_key;
      const latestStatus = statusInfo(latest);
      els.latestStatusPill.dataset.tier = latestStatus.tier;
      els.latestStatusText.textContent = latestStatus.pill;
      els.latestLabel.textContent = latest.display_text || "—";
      els.latestLabel.className = "latest-main-label " + (latest.category === "Plate" ? "plate-frame" : "object-label");
      els.latestState.textContent = latest.state_name || "—";
      els.latestReads.textContent = String(latest.reads || 0);
      els.latestTime.textContent = latest.video_time || "—";
      if (latest.crop_url) {
        els.latestCropImg.src = latest.crop_url;
        els.latestCropImg.classList.remove("hidden");
        els.latestCropPlaceholder.classList.add("hidden");
      } else {
        els.latestCropImg.classList.add("hidden");
        els.latestCropPlaceholder.classList.remove("hidden");
      }
    } else {
      els.latestNewBadge.classList.add("hidden");
      els.latestStatusPill.dataset.tier = "none";
      els.latestStatusText.textContent = "WAITING";
      els.latestLabel.textContent = "—";
      els.latestLabel.className = "latest-main-label object-label";
      els.latestState.textContent = "—";
      els.latestReads.textContent = "0";
      els.latestTime.textContent = "—";
      els.latestCropImg.classList.add("hidden");
      els.latestCropPlaceholder.classList.remove("hidden");
    }

    const recent = state.recent_detections || [];
    if (recent.length === 0) {
      els.recentList.innerHTML = `<div class="empty-list-msg">Detections will appear here in real time.</div>`;
    } else {
      els.recentList.innerHTML = recent
        .map((item) => {
          const st = statusInfo(item);
          const thumb = item.crop_url
            ? `<img class="recent-thumb" src="${item.crop_url}" alt="" />`
            : `<span class="recent-thumb"></span>`;
          return `
          <div class="recent-row">
            ${thumb}
            <div>
              <div class="recent-title">${escapeHtml(item.display_text)}</div>
              <div class="recent-sub">${escapeHtml(item.state_name)} · ${item.reads} read${item.reads === 1 ? "" : "s"}</div>
            </div>
            <div class="recent-right">
              <div class="recent-status" data-tier="${st.tier}">${st.label}</div>
              <div class="recent-time">${item.video_time}</div>
            </div>
          </div>`;
        })
        .join("");
    }

    renderPlaylist(state.playlist || [], state.active_source?.id);
  }

  function renderPlaylist(items, activeId) {
    if (items.length === 0) {
      els.playlistGrid.innerHTML = `<div class="empty-list-msg">No sources queued yet.</div>`;
      return;
    }
    els.playlistGrid.innerHTML = items
      .map(
        (item) => `
        <div class="playlist-item ${item.id === activeId ? "active" : ""}">
          <div><strong>${escapeHtml(item.name)}</strong></div>
          <div class="muted-text">${item.source_type.toUpperCase()} · ${escapeHtml(item.display_uri)}</div>
          <div class="playlist-actions">
            <button class="btn btn-primary" onclick="window.__drishtiStart('${item.id}')">Play</button>
            <button class="btn btn-secondary" onclick="window.__drishtiDel('${item.id}')">Remove</button>
          </div>
        </div>`
      )
      .join("");
  }

  window.__drishtiStart = async (id) => {
    renderState(await apiJson(`/api/playlist/${id}/start`, { method: "POST" }));
    switchView("live");
  };
  window.__drishtiDel = async (id) => {
    renderState(await apiJson(`/api/playlist/${id}`, { method: "DELETE" }));
  };

  async function loadHistory() {
    const search = els.historySearch.value.trim();
    const filter = els.historyValidFilter.value;
    const params = new URLSearchParams({ limit: "100" });
    if (search) params.set("search", search);
    if (filter === "valid") params.set("valid_only", "true");
    if (filter === "verified") params.set("verified_only", "true");
    const data = await apiJson(`/api/history?${params.toString()}`);
    const rows = data.items || [];
    if (rows.length === 0) {
      els.historyTbody.innerHTML = `<tr><td colspan="7" class="empty-list-msg">No recorded detections found.</td></tr>`;
      return;
    }
    els.historyTbody.innerHTML = rows
      .map((r) => {
        const st = statusInfo(r);
        return `
        <tr>
          <td>${r.crop_url ? `<img class="table-thumb" src="${r.crop_url}" alt="" />` : "—"}</td>
          <td><span class="plate-text">${escapeHtml(r.display_text)}</span></td>
          <td>${escapeHtml(r.state_name)}</td>
          <td class="cell-status" data-tier="${st.tier}">${st.label === "Reading" ? "Candidate" : st.label}</td>
          <td>${r.reads}</td>
          <td>${escapeHtml(r.source_name)}</td>
          <td>${escapeHtml(r.video_time)}</td>
        </tr>`;
      })
      .join("");
  }

  async function loadAnalytics() {
    const data = await apiJson("/api/analytics");
    els.anaUnique.textContent = data.unique_items ?? 0;
    els.anaReads.textContent = data.total_reads ?? 0;
    els.anaValidPct.textContent = `${data.valid_pct ?? 0}%`;
    els.anaValidCount.textContent = `${data.valid_count ?? 0} valid plates`;
    els.anaZone.textContent = data.zone_count ?? 0;
    els.anaAvgConf.textContent = `Avg conf ${data.avg_confidence ?? 0}%`;

    const timeline = data.timeline || [];
    if (timeline.length === 0) {
      els.analyticsChart.innerHTML = `<div class="empty-list-msg">Run detection on a sample video to view timeline analytics.</div>`;
    } else {
      const maxVal = Math.max(1, ...timeline.map((b) => Math.max(b.valid, b.other)));
      const w = 620;
      const barGroupW = Math.max(24, Math.floor((w - 40) / timeline.length));
      const bars = timeline
        .map((b, i) => {
          const x = 24 + i * barGroupW;
          const vh = Math.round((b.valid / maxVal) * 130);
          const oh = Math.round((b.other / maxVal) * 130);
          const lbl = (b.bucket || "").slice(11);
          return `
            <rect x="${x}" y="${150 - vh}" width="9" height="${vh}" rx="2" fill="#1c7a44"></rect>
            <rect x="${x + 11}" y="${150 - oh}" width="9" height="${oh}" rx="2" fill="#b9b2a1"></rect>
            <text x="${x + 10}" y="170" fill="#8a8476" font-size="9" text-anchor="middle">${lbl}</text>`;
        })
        .join("");
      els.analyticsChart.innerHTML = `<svg viewBox="0 0 ${w} 190" width="100%" height="200"><line x1="16" y1="150" x2="${w - 16}" y2="150" stroke="#bfb7a4" />${bars}</svg>`;
    }

    const states = data.by_state || [];
    els.analyticsStates.innerHTML =
      states.length === 0
        ? `<div class="empty-list-msg">No state/class stats yet.</div>`
        : states
            .map(
              (s) => `
              <div class="source-stat-row">
                <span>${escapeHtml(s.state_name)}</span>
                <span class="muted-text">${s.cnt} tracks</span>
              </div>`
            )
            .join("");
  }

  function redrawZoneCanvas() {
    const canvas = els.zoneCanvas;
    const rect = els.videoStage.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!isDrawingZone || draftPoints.length === 0) return;

    ctx.beginPath();
    draftPoints.forEach(([nx, ny], idx) => {
      const px = nx * canvas.width;
      const py = ny * canvas.height;
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    if (draftPoints.length >= 3) ctx.closePath();
    ctx.fillStyle = "rgba(29, 107, 255, 0.18)";
    ctx.fill();
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.stroke();

    draftPoints.forEach(([nx, ny]) => {
      ctx.beginPath();
      ctx.arc(nx * canvas.width, ny * canvas.height, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = "#1d6bff";
      ctx.lineWidth = 2;
      ctx.stroke();
    });
  }

  function startZoneDrawing() {
    switchView("live");
    isDrawingZone = true;
    draftPoints = [];
    els.zoneCanvas.classList.add("drawing");
    els.btnDrawZone.classList.add("active-mode");
    els.zoneDrawingBanner.classList.remove("hidden");
    redrawZoneCanvas();
  }

  async function finishZoneDrawing() {
    isDrawingZone = false;
    els.zoneCanvas.classList.remove("drawing");
    els.btnDrawZone.classList.remove("active-mode");
    els.zoneDrawingBanner.classList.add("hidden");
    if (draftPoints.length >= 3) {
      renderState(
        await apiJson("/api/zone", { method: "POST", body: JSON.stringify({ points: draftPoints }) })
      );
    }
    draftPoints = [];
    redrawZoneCanvas();
  }

  // How sure are we about this card? Plates: verified (two readers agree), probable
  // (one reader), disputed (readers disagree), otherwise still being read.
  // tier = the colour key shown next to the picture; label = one word; pill = a short sentence.
  function statusInfo(item) {
    if (item.category && item.category !== "Plate") {
      return { label: "Detected", pill: "DETECTED", tier: "none" };
    }
    switch (item.verification) {
      case "verified":
        return { label: "Verified", pill: "VERIFIED PLATE", tier: "verified" };
      case "probable":
        return { label: "Probable", pill: "PROBABLE PLATE", tier: "probable" };
      case "disputed":
        return { label: "Disputed", pill: "READERS DISAGREE", tier: "disputed" };
      default:
        return item.valid_format
          ? { label: "Valid", pill: "VALID PLATE", tier: "probable" }
          : { label: "Reading", pill: "CANDIDATE", tier: "candidate" };
    }
  }

  // The Settings form must show what the program is really using, not fixed defaults:
  // saving it unchanged then changes nothing.
  let settingsSynced = false;
  function setSelect(id, value, label) {
    const select = document.getElementById(id);
    value = String(value);
    if (![...select.options].some((o) => o.value === value)) {
      select.add(new Option(label, value), 0);
    }
    select.value = value;
  }
  function syncSettingsForm(s) {
    if (!s) return;
    settingsSynced = true;
    setSelect("set-mode", s.pipeline_mode, s.pipeline_mode);
    setSelect("set-max-width", s.max_width, `${s.max_width} px`);
    setSelect("set-step", s.frame_step, `${s.frame_step}th frame`);
    document.getElementById("set-plate-conf").value = s.plate_conf;
    document.getElementById("set-plate-conf-val").textContent = Number(s.plate_conf).toFixed(2);
    document.getElementById("set-conf").value = s.conf_threshold;
    document.getElementById("set-conf-val").textContent = Number(s.conf_threshold).toFixed(2);
    document.getElementById("set-zone-only").checked = Boolean(s.zone_filter_only);
    document.getElementById("set-verify").checked = s.verify_plates !== false;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  els.navItems.forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
  document.getElementById("quick-file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });
  document.getElementById("playlist-upload-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });
  document.getElementById("video-file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });
  document.getElementById("image-file-input").addEventListener("change", (e) => { uploadFiles(e.target.files); e.target.value = ""; });

  els.videoStage.addEventListener("dragover", (e) => e.preventDefault());
  els.videoStage.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer?.files?.length) uploadFiles(e.dataTransfer.files);
  });

  document.getElementById("btn-quick-webcam").addEventListener("click", () => connectSource("stream", "0"));
  document.getElementById("btn-connect-stream").addEventListener("click", () => connectSource("stream", document.getElementById("stream-uri-input").value.trim() || "0"));
  document.getElementById("btn-connect-youtube").addEventListener("click", () => {
    const uri = document.getElementById("youtube-uri-input").value.trim();
    if (uri) connectSource("youtube", uri);
  });
  document.getElementById("btn-connect-local-video").addEventListener("click", () => {
    const uri = document.getElementById("local-video-path").value.trim();
    if (uri) connectSource("video", uri);
  });
  document.getElementById("btn-connect-local-image").addEventListener("click", () => {
    const uri = document.getElementById("local-image-path").value.trim();
    if (uri) connectSource("image", uri);
  });

  els.btnPlayPause.addEventListener("click", async () => {
    renderState(await apiJson("/api/playback", { method: "POST", body: JSON.stringify({ action: "toggle" }) }));
  });
  els.seekSlider.addEventListener("mousedown", () => { isSeeking = true; });
  els.seekSlider.addEventListener("change", async (e) => {
    isSeeking = false;
    renderState(await apiJson("/api/playback", { method: "POST", body: JSON.stringify({ seek: Number(e.target.value) / 1000 }) }));
  });
  els.btnSpeed.addEventListener("click", async () => {
    const cur = appState?.playback_speed || 1;
    const nextSpeed = SPEEDS[(SPEEDS.indexOf(cur) + 1) % SPEEDS.length];
    renderState(await apiJson("/api/playback", { method: "POST", body: JSON.stringify({ speed: nextSpeed }) }));
  });

  els.btnDrawZone.addEventListener("click", () => (isDrawingZone ? finishZoneDrawing() : startZoneDrawing()));
  els.btnFinishZone.addEventListener("click", finishZoneDrawing);
  els.btnClearZone.addEventListener("click", async () => {
    renderState(await apiJson("/api/zone", { method: "POST", body: JSON.stringify({ points: [] }) }));
  });
  els.zoneCanvas.addEventListener("click", (e) => {
    if (!isDrawingZone) return;
    const rect = els.zoneCanvas.getBoundingClientRect();
    draftPoints.push([(e.clientX - rect.left) / Math.max(1, rect.width), (e.clientY - rect.top) / Math.max(1, rect.height)]);
    redrawZoneCanvas();
  });
  els.zoneCanvas.addEventListener("dblclick", (e) => {
    if (!isDrawingZone) return;
    e.preventDefault();
    finishZoneDrawing();
  });

  document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);
  els.historySearch.addEventListener("input", loadHistory);
  els.historyValidFilter.addEventListener("change", loadHistory);
  document.getElementById("btn-clear-history").addEventListener("click", async () => {
    await apiJson("/api/history", { method: "DELETE" });
    loadHistory();
  });

  const pconf = document.getElementById("set-plate-conf");
  const conf = document.getElementById("set-conf");
  pconf.addEventListener("input", () => { document.getElementById("set-plate-conf-val").textContent = Number(pconf.value).toFixed(2); });
  conf.addEventListener("input", () => { document.getElementById("set-conf-val").textContent = Number(conf.value).toFixed(2); });
  document.getElementById("btn-save-settings").addEventListener("click", async () => {
    const payload = {
      pipeline_mode: document.getElementById("set-mode").value,
      max_width: Number(document.getElementById("set-max-width").value),
      plate_conf: Number(pconf.value),
      conf_threshold: Number(conf.value),
      frame_step: Number(document.getElementById("set-step").value),
      zone_filter_only: document.getElementById("set-zone-only").checked,
      verify_plates: document.getElementById("set-verify").checked,
    };
    try {
      renderState(await apiJson("/api/settings", { method: "POST", body: JSON.stringify(payload) }));
      notify("Settings saved.");
    } catch (err) {
      notify("The settings could not be saved: " + err.message, true);
    }
  });


  async function downloadCsv() {
    try {
      const res = await fetch("/api/export/csv");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "drishti_detections.csv";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      notify("The CSV could not be downloaded: " + err.message, true);
    }
  }

  document.getElementById("btn-export-csv").addEventListener("click", downloadCsv);

  let wsConnected = false;

  function connectTelemetry() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
    ws.onopen = () => { wsConnected = true; };
    ws.onmessage = (evt) => {
      try { renderState(JSON.parse(evt.data)); } catch (_) {}
    };
    ws.onclose = () => {
      wsConnected = false;
      setTimeout(connectTelemetry, 2000);
    };
  }

  setInterval(() => {
    if (!wsConnected) {
      apiJson("/api/state").then(renderState).catch(() => {});
    }
  }, 500);

  apiJson("/api/state").then(renderState).catch(() => {});
  connectTelemetry();
})();
