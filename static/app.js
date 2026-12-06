/* GPU Command Center — Real-Time Telemetry, Charts, Stress Controls & WebGL2 3D Raymarcher */
(() => {
  "use strict";

  const GAUGE_ARC_LEN = 144.5;
  const MAX_HISTORY = 480; // 2 minutes at 4 Hz

  const state = {
    gpuInfo: null,
    catalog: [],
    history: [],
    stress: null,
    runs: [],
    thermalCutoffC: 85,
    webglRunning: false,
    lastSafetyAlertKey: null,
  };

  // ---------- DOM Helpers ----------
  const $ = (id) => document.getElementById(id);

  function setGauge(el, pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    const offset = GAUGE_ARC_LEN * (1 - clamped / 100);
    el.style.strokeDashoffset = offset.toFixed(1);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------- HiDPI Time-Series Chart Renderer ----------
  class TimeSeriesChart {
    constructor(canvasId, config) {
      this.canvas = $(canvasId);
      this.ctx = this.canvas.getContext("2d");
      this.config = config;
    }

    render(history) {
      const canvas = this.canvas;
      const rect = canvas.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(rect.width * dpr);
      const h = Math.round(rect.height * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);

      const W = rect.width;
      const H = rect.height;
      const padL = 42;
      const padR = this.config.rightAxis ? 42 : 12;
      const padT = 10;
      const padB = 20;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      ctx.clearRect(0, 0, W, H);

      // Compute Y scales
      const leftMax = this.config.leftMax(history);
      const rightMax = this.config.rightAxis ? this.config.rightMax(history) : 100;

      // Gridlines & left/right axis ticks
      ctx.font = '10px "JetBrains Mono", Consolas, monospace';
      ctx.lineWidth = 1;
      const ticks = 4;
      for (let i = 0; i <= ticks; i++) {
        const frac = i / ticks;
        const y = padT + plotH * (1 - frac);

        ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();

        ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const lv = leftMax * frac;
        ctx.fillText(this.config.leftFmt(lv), padL - 6, y);

        if (this.config.rightAxis) {
          ctx.textAlign = "left";
          const rv = rightMax * frac;
          ctx.fillText(this.config.rightFmt(rv), padL + plotW + 6, y);
        }
      }

      // Time axis labels
      ctx.fillStyle = "rgba(148, 163, 184, 0.52)";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("-2m", padL, padT + plotH + 5);
      ctx.textAlign = "center";
      ctx.fillText("-1m", padL + plotW / 2, padT + plotH + 5);
      ctx.textAlign = "right";
      ctx.fillText("now", padL + plotW, padT + plotH + 5);

      // Optional threshold line (e.g., thermal cutoff)
      if (this.config.threshold) {
        const tv = this.config.threshold();
        if (tv > 0 && tv <= leftMax) {
          const ty = padT + plotH * (1 - tv / leftMax);
          ctx.save();
          ctx.strokeStyle = "rgba(244, 63, 94, 0.75)";
          ctx.setLineDash([5, 4]);
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(padL, ty);
          ctx.lineTo(padL + plotW, ty);
          ctx.stroke();
          ctx.restore();
        }
      }

      if (!history.length) {
        ctx.restore();
        return;
      }

      const totalSlots = MAX_HISTORY;
      const offsetSlots = Math.max(0, totalSlots - history.length);

      for (const s of this.config.series) {
        const yMax = s.axis === "right" ? rightMax : leftMax;
        if (yMax <= 0) continue;

        ctx.beginPath();
        let firstX = padL;
        let lastX = padL;
        for (let i = 0; i < history.length; i++) {
          const raw = s.get(history[i]);
          const val = Math.max(0, Math.min(yMax, Number(raw) || 0));
          const x = padL + ((offsetSlots + i) / (totalSlots - 1)) * plotW;
          const y = padT + plotH * (1 - val / yMax);
          if (i === 0) {
            firstX = x;
            ctx.moveTo(x, y);
          } else {
            ctx.lineTo(x, y);
          }
          lastX = x;
        }

        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 1.9;
        ctx.lineJoin = "round";
        ctx.stroke();

        if (s.fill) {
          ctx.lineTo(lastX, padT + plotH);
          ctx.lineTo(firstX, padT + plotH);
          ctx.closePath();
          const grad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
          grad.addColorStop(0, s.fill);
          grad.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = grad;
          ctx.fill();
        }
      }

      ctx.restore();
    }
  }

  const charts = {
    util: new TimeSeriesChart("chartUtil", {
      leftMax: () => 100,
      leftFmt: (v) => `${Math.round(v)}%`,
      series: [
        { get: (d) => d.vram_pct, color: "#10b981", fill: "rgba(16, 185, 129, 0.14)", width: 1.6 },
        { get: (d) => d.mem_util, color: "#f59e0b", width: 1.6 },
        { get: (d) => d.gpu_util, color: "#00e5ff", fill: "rgba(0, 229, 255, 0.18)", width: 2.1 },
      ],
    }),
    thermal: new TimeSeriesChart("chartThermal", {
      leftMax: () => 100,
      leftFmt: (v) => `${Math.round(v)}°`,
      rightAxis: true,
      rightMax: () => Math.max(100, Math.ceil(((state.gpuInfo?.power_limit_w || 350) + 20) / 50) * 50),
      rightFmt: (v) => `${Math.round(v)}W`,
      threshold: () => state.thermalCutoffC,
      series: [
        { get: (d) => d.power_w, axis: "right", color: "#a855f7", fill: "rgba(168, 85, 247, 0.16)", width: 1.9 },
        { get: (d) => d.temp_c, axis: "left", color: "#f43f5e", fill: "rgba(244, 63, 94, 0.16)", width: 2.1 },
      ],
    }),
    clocks: new TimeSeriesChart("chartClocks", {
      leftMax: () => Math.max(2500, Math.ceil(((state.gpuInfo?.max_graphics_clock_mhz || 3200) + 100) / 500) * 500),
      leftFmt: (v) => `${Math.round(v)}`,
      rightAxis: true,
      rightMax: () => Math.max(5000, Math.ceil(((state.gpuInfo?.max_memory_clock_mhz || 15000) + 500) / 2000) * 2000),
      rightFmt: (v) => `${(v / 1000).toFixed(0)}k`,
      series: [
        { get: (d) => d.clock_memory_mhz, axis: "right", color: "#10b981", width: 1.7 },
        { get: (d) => d.clock_graphics_mhz, axis: "left", color: "#38bdf8", fill: "rgba(56, 189, 248, 0.17)", width: 2.1 },
      ],
    }),
    pcieFan: new TimeSeriesChart("chartPcieFan", {
      leftMax: () => 100,
      leftFmt: (v) => `${Math.round(v)}%`,
      rightAxis: true,
      rightMax: (hist) => {
        let m = 250;
        for (const d of hist) m = Math.max(m, (d.pcie_tx_mbs || 0) + (d.pcie_rx_mbs || 0));
        return Math.ceil(m / 250) * 250;
      },
      rightFmt: (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)}G` : `${Math.round(v)}M`),
      series: [
        { get: (d) => (d.pcie_tx_mbs || 0) + (d.pcie_rx_mbs || 0), axis: "right", color: "#f59e0b", fill: "rgba(245, 158, 11, 0.15)", width: 1.8 },
        { get: (d) => d.fan_avg, axis: "left", color: "#00e5ff", width: 2.0 },
      ],
    }),
  };

  function renderAllCharts() {
    charts.util.render(state.history);
    charts.thermal.render(state.history);
    charts.clocks.render(state.history);
    charts.pcieFan.render(state.history);
  }

  // ---------- UI Updaters ----------
  function renderStaticInfo(info) {
    state.gpuInfo = info.gpu;
    state.catalog = info.catalog || [];

    const g = info.gpu;
    $("gpuName").textContent = g.name || "NVIDIA GPU";
    $("gpuSpecs").innerHTML = [
      `<span class="spec-chip">${escapeHtml(g.architecture)}</span>`,
      g.sm_count ? `<span class="spec-chip">${g.sm_count} SMs</span>` : "",
      `<span class="spec-chip">${g.vram_total_gb} GiB VRAM</span>`,
      `<span class="spec-chip">Driver ${escapeHtml(g.driver_version)}</span>`,
      `<span class="spec-chip">CUDA ${escapeHtml(g.cuda_version)}</span>`,
      `<span class="spec-chip">TDP ${g.power_limit_w}W</span>`,
      `<span class="spec-chip">VBIOS ${escapeHtml(g.vbios_version)}</span>`,
    ]
      .filter(Boolean)
      .join("");

    // Adjust VRAM slider max safely
    const maxVramSel = Math.max(2, Math.min(14, Math.floor((g.vram_total_gb || 16) - 2)));
    const vramSlider = $("ctrlVram");
    vramSlider.max = String(maxVramSel);
    if (Number(vramSlider.value) > maxVramSel) vramSlider.value = String(maxVramSel);
    $("lblVram").textContent = `${vramSlider.value} GB`;

    renderCatalogCards();
  }

  function renderCatalogCards() {
    const grid = $("testCardsGrid");
    const activeId = state.stress?.running ? state.stress.test_id : null;

    grid.innerHTML = state.catalog
      .map((t) => {
        const isRunning = activeId === t.id;
        return `
          <article class="test-card ${isRunning ? "active-card" : ""}" style="--card-accent:${t.accent}" data-testid="${t.id}">
            <div>
              <div class="test-card-top">
                <h3>${escapeHtml(t.name)}</h3>
                <span class="cat-tag">${escapeHtml(t.category)}</span>
              </div>
              <p style="margin-top:8px">${escapeHtml(t.description)}</p>
            </div>
            <div class="test-card-foot">
              <span class="unit-tag">Metric: ${escapeHtml(t.metric_unit)}${t.supports_vram_gb ? " · Uses VRAM Target" : ""}</span>
              <button class="btn btn-run ${isRunning ? "running-btn" : ""}" data-action="${isRunning ? "stop" : "start"}" data-id="${t.id}">
                ${isRunning ? "&#9632; Stop" : "&#9654; Run Test"}
              </button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function updateTelemetryUI(t) {
    if (!t) return;

    // Header pills
    $("hdrPstate").textContent = t.pstate || "--";
    $("hdrPcie").textContent = `Gen${t.pcie_gen} ×${t.pcie_width}`;
    const throt = (t.throttle_reasons || ["None"])[0];
    const throtEl = $("hdrThrottle");
    throtEl.textContent = throt === "None" ? "Full Boost" : throt;
    throtEl.className = "pill-val" + (throt.includes("Thermal") ? " hot" : throt.includes("Power") ? " warn" : "");

    // Gauge 1: GPU Core Load
    $("valGpuUtil").textContent = t.gpu_util;
    setGauge($("gaugeGpu"), t.gpu_util);
    $("kpiCoreClock").textContent = `${t.clock_graphics_mhz} MHz`;
    $("valSmClock").textContent = t.clock_sm_mhz;
    $("peakGpuUtil").textContent = `${t.peaks?.gpu_util ?? t.gpu_util}%`;

    // Gauge 2: Temperature
    $("valTemp").textContent = t.temp_c;
    const tempGauge = $("gaugeTemp");
    setGauge(tempGauge, (t.temp_c / 100) * 100);
    if (t.temp_c >= 75) {
      tempGauge.style.stroke = "#f43f5e";
    } else if (t.temp_c >= 58) {
      tempGauge.style.stroke = "#f59e0b";
    } else {
      tempGauge.style.stroke = "#00e5ff";
    }
    $("kpiFans").textContent = `Fans: ${Math.round(t.fan_avg)}%`;
    $("peakTemp").textContent = `${t.peaks?.temp_c ?? t.temp_c}°C`;

    // Gauge 3: Power
    $("valPower").textContent = Math.round(t.power_w);
    setGauge($("gaugePower"), t.power_pct);
    $("kpiPowerPct").textContent = `${Math.round(t.power_pct)}% TDP`;
    $("valPowerCap").textContent = `${Math.round(t.power_limit_w)} W`;
    $("peakPower").textContent = `${(t.peaks?.power_w ?? t.power_w).toFixed(1)} W`;

    // Gauge 4: VRAM
    $("valVramPct").textContent = Math.round(t.vram_pct);
    setGauge($("gaugeVram"), t.vram_pct);
    $("kpiMemClock").textContent = `${t.clock_memory_mhz} MHz`;
    $("valVramRatio").textContent = `${Math.round(t.vram_used_mb)} / ${Math.round(t.vram_total_mb)} MiB`;
    $("valMemUtil").textContent = `${t.mem_util}%`;

    // Card 5: Interconnect & Engines
    $("kpiVideoClock").textContent = `VID ${t.clock_video_mhz} MHz`;
    $("valPcieTx").textContent = `${t.pcie_tx_mbs.toFixed(1)} MB/s`;
    $("valPcieRx").textContent = `${t.pcie_rx_mbs.toFixed(1)} MB/s`;
    $("valEnc").textContent = t.encoder_util;
    $("valDec").textContent = t.decoder_util;
    $("peakClock").textContent = `${t.peaks?.clock_graphics_mhz ?? t.clock_graphics_mhz} MHz`;
    $("valFanList").textContent =
      t.fans && t.fans.length ? t.fans.map((f, i) => `F${i + 1}: ${f}%`).join(" · ") : `${Math.round(t.fan_avg)}%`;

    // Active GPU Processes
    const procs = t.processes || [];
    $("procCountLabel").textContent = `${procs.length} process${procs.length === 1 ? "" : "es"}`;
    const ptb = $("procTableBody");
    if (!procs.length) {
      ptb.innerHTML = '<tr><td colspan="4" class="empty-cell">No active GPU processes reported</td></tr>';
    } else {
      ptb.innerHTML = procs
        .map(
          (p) => `
          <tr>
            <td class="name-col">${escapeHtml(p.name)}</td>
            <td>${p.pid}</td>
            <td>${escapeHtml((p.types || []).join("+"))}</td>
            <td>${p.vram_mb !== null && p.vram_mb !== undefined ? `${p.vram_mb.toFixed(0)} MiB` : "WDDM"}</td>
          </tr>
        `
        )
        .join("");
    }
  }

  function updateStressUI(s) {
    if (!s) return;
    const prevRunningId = state.stress?.running ? state.stress.test_id : null;
    const newRunningId = s.running ? s.test_id : null;
    state.stress = s;

    if (typeof s.thermal_cutoff_c === "number") {
      state.thermalCutoffC = s.thermal_cutoff_c;
      $("valCutoffLabel").textContent = `${s.thermal_cutoff_c}°C`;
      $("lblCutoff").textContent = `${s.thermal_cutoff_c}°C`;
      $("ctrlCutoff").value = String(s.thermal_cutoff_c);
    }

    const panel = $("activeStressPanel");
    const badge = $("stressBadge");
    const stopBtn = $("btnStopCompute");

    panel.classList.toggle("running", !!s.running);
    stopBtn.classList.toggle("hidden", !s.running);

    if (s.running) {
      badge.textContent = "RUNNING";
      badge.className = "state-badge running";
      $("stressActiveName").textContent = s.test_name || s.test_id;
    } else if (s.error || (s.last_stop_reason || "").startsWith("thermal_cutoff")) {
      badge.textContent = "STOPPED";
      badge.className = "state-badge error";
      $("stressActiveName").textContent = s.test_name ? `${s.test_name} — Halted` : "Stress Engine Idle";
    } else {
      badge.textContent = "IDLE";
      badge.className = "state-badge";
      $("stressActiveName").textContent = s.test_name ? `Last Run: ${s.test_name}` : "No Native Stress Test Running";
    }

    $("stressStatusText").textContent = s.status_text || "";

    // Progress bar
    const pbar = $("stressProgressBar");
    if (s.running && s.duration_s > 0) {
      const pct = Math.min(100, (s.elapsed_s / s.duration_s) * 100);
      pbar.style.width = `${pct.toFixed(1)}%`;
    } else if (s.running && s.duration_s === 0) {
      pbar.style.width = "100%";
    } else {
      pbar.style.width = "0%";
    }

    // Metrics
    $("stressMetricVal").textContent = s.metric_value > 0 ? s.metric_value.toFixed(2) : "--";
    $("stressMetricUnit").textContent = s.metric_unit || "READY";
    $("stressMetricPeak").textContent = s.metric_peak > 0 ? `${s.metric_peak.toFixed(2)} ${s.metric_unit}` : "--";
    $("stressEfficiency").textContent =
      s.efficiency_per_w > 0
        ? s.metric_unit === "TFLOP/s"
          ? `${s.efficiency_per_w} GFLOP/W`
          : `${s.efficiency_per_w} /W`
        : "--";
    $("stressElapsed").textContent =
      s.remaining_s !== null && s.running
        ? `${s.elapsed_s.toFixed(1)}s (-${s.remaining_s.toFixed(0)}s)`
        : `${(s.elapsed_s || 0).toFixed(1)}s`;

    const errEl = $("stressVramErr");
    errEl.textContent = String(s.vram_errors || 0);
    errEl.className = (s.vram_errors || 0) === 0 ? "ok-text" : "fail-text";

    // Secondary chips
    const chips = Object.entries(s.secondary_metrics || {})
      .map(([k, v]) => `<span class="sec-chip"><span>${escapeHtml(k)}:</span>${escapeHtml(v)}</span>`)
      .join("");
    $("stressSecondaryChips").innerHTML = chips;

    // Thermal safety alert banner
    if ((s.last_stop_reason || "").startsWith("thermal_cutoff") && !s.running) {
      const key = `${s.test_id}-${s.elapsed_s}-${s.last_stop_reason}`;
      if (state.lastSafetyAlertKey !== key) {
        state.lastSafetyAlertKey = key;
        $("safetyBannerText").textContent = `Thermal Safety Cutoff Triggered: ${s.last_stop_reason}. Workload stopped and VRAM released safely.`;
        $("safetyBanner").classList.remove("hidden");
      }
    }

    // Re-render card button states only when running test changes
    if (prevRunningId !== newRunningId) {
      renderCatalogCards();
    }

    updateEmergencyButtonState();
  }

  function updateRunsTable(runs) {
    if (!runs) return;
    state.runs = runs;
    const tb = $("runsTableBody");
    if (!runs.length) {
      tb.innerHTML = '<tr><td colspan="7" class="empty-cell">No stress runs completed yet. Launch any test above!</td></tr>';
      return;
    }
    tb.innerHTML = runs
      .map((r) => {
        const isCutoff = (r.reason || "").startsWith("thermal_cutoff");
        const isErr = r.reason === "error" || (r.vram_errors || 0) > 0;
        const cls = isErr ? "bad" : isCutoff ? "warn" : "ok";
        const label = isErr
          ? r.vram_errors > 0
            ? `${r.vram_errors} VRAM ERR`
            : "ERROR"
          : isCutoff
          ? "THERMAL CUTOFF"
          : r.reason === "completed"
          ? "PASS"
          : "STOPPED";
        return `
          <tr>
            <td>${escapeHtml(r.timestamp)}</td>
            <td class="name-col">${escapeHtml(r.test_name)} <small style="color:#7c8ea6">(${r.intensity}%)</small></td>
            <td>${r.duration_s}s</td>
            <td><strong>${r.peak_metric}</strong> ${escapeHtml(r.metric_unit)}</td>
            <td>${r.peak_temp_c}&deg;C</td>
            <td>${r.peak_power_w} W</td>
            <td><span class="status-pill-sm ${cls}">${label}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function updateEmergencyButtonState() {
    const anyActive = Boolean(state.stress?.running || state.webglRunning);
    $("btnEmergencyStop").classList.toggle("armed", anyActive);
  }

  // ---------- API Actions ----------
  async function apiPost(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return res.json();
  }

  async function startStressTest(testId) {
    const intensity = Number($("ctrlIntensity").value);
    const duration_s = Number($("ctrlDuration").value);
    const vram_gb = Number($("ctrlVram").value);
    const data = await apiPost("/api/stress/start", {
      test_id: testId,
      intensity,
      duration_s,
      vram_gb,
    });
    if (data.ok && data.stress) {
      updateStressUI(data.stress);
    } else if (data.error) {
      alert(`Failed to start test: ${data.error}`);
    }
  }

  async function stopStressTest() {
    const data = await apiPost("/api/stress/stop");
    if (data.stress) updateStressUI(data.stress);
    if (data.runs) updateRunsTable(data.runs);
  }

  async function emergencyStopAll() {
    if (state.webglRunning) webglStress.stop();
    await stopStressTest();
  }

  // ---------- SSE Connection ----------
  let eventSource = null;

  function connectSSE() {
    if (eventSource) eventSource.close();
    eventSource = new EventSource("/api/stream");

    eventSource.onopen = () => {
      $("connDot").classList.remove("offline");
    };

    eventSource.addEventListener("tick", (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        const t = msg.telemetry;
        if (t) {
          state.history.push({
            ts: t.ts,
            gpu_util: t.gpu_util,
            mem_util: t.mem_util,
            vram_pct: t.vram_pct,
            vram_used_mb: t.vram_used_mb,
            temp_c: t.temp_c,
            power_w: t.power_w,
            clock_graphics_mhz: t.clock_graphics_mhz,
            clock_memory_mhz: t.clock_memory_mhz,
            fan_avg: t.fan_avg,
            pcie_tx_mbs: t.pcie_tx_mbs,
            pcie_rx_mbs: t.pcie_rx_mbs,
          });
          if (state.history.length > MAX_HISTORY) {
            state.history.splice(0, state.history.length - MAX_HISTORY);
          }
          updateTelemetryUI(t);
          renderAllCharts();
        }
        if (msg.stress) updateStressUI(msg.stress);
        if (msg.runs) updateRunsTable(msg.runs);
      } catch (err) {
        console.error("SSE parse error:", err);
      }
    });

    eventSource.onerror = () => {
      $("connDot").classList.add("offline");
    };
  }

  // ---------- WebGL2 3D Raymarching Graphics Stress Engine ----------
  const VERT_SRC = `#version 300 es
  precision highp float;
  const vec2 verts[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  void main() {
    gl_Position = vec4(verts[gl_VertexID], 0.0, 1.0);
  }`;

  const FRAG_SRC = `#version 300 es
  precision highp float;
  uniform vec2 u_res;
  uniform float u_time;
  uniform int u_steps;
  uniform int u_scene;
  out vec4 fragColor;

  mat2 rot(float a) {
    float s = sin(a), c = cos(a);
    return mat2(c, -s, s, c);
  }

  float sdMandelbulb(vec3 pos, out float trap) {
    vec3 z = pos;
    float dr = 1.0;
    float r = 0.0;
    trap = 1e6;
    float power = 8.0 + 1.5 * sin(u_time * 0.35);
    for (int i = 0; i < 10; i++) {
      r = length(z);
      trap = min(trap, r);
      if (r > 2.2) break;
      float theta = acos(clamp(z.z / max(r, 1e-5), -1.0, 1.0));
      float phi = atan(z.y, z.x);
      dr = pow(r, power - 1.0) * power * dr + 1.0;
      float zr = pow(r, power);
      theta *= power;
      phi *= power;
      z = zr * vec3(sin(theta) * cos(phi), sin(phi) * sin(theta), cos(theta)) + pos;
    }
    return 0.5 * log(max(r, 1e-5)) * r / max(dr, 1e-5);
  }

  float sdGyroid(vec3 p, out float trap) {
    p.z += u_time * 1.4;
    p.xy *= rot(p.z * 0.14);
    float d1 = abs(dot(sin(p * 1.7), cos(p.zxy * 1.7))) - 0.18;
    float d2 = abs(dot(sin(p * 4.2 + u_time), cos(p.yzx * 4.2))) * 0.16;
    trap = length(sin(p * 0.8));
    return (d1 * 0.52 + d2 * 0.18);
  }

  float hash31(vec3 p) {
    p = fract(p * vec3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
  }

  float sdPlasma(vec3 p, out float trap) {
    vec3 q = p;
    q.xz *= rot(u_time * 0.35);
    q.yz *= rot(u_time * 0.25);
    vec3 ip = floor(q * 1.5);
    vec3 fp = fract(q * 1.5) - 0.5;
    float minD = 9.0;
    for (int x = -1; x <= 1; x++) {
      for (int y = -1; y <= 1; y++) {
        for (int z = -1; z <= 1; z++) {
          vec3 o = vec3(float(x), float(y), float(z));
          float h = hash31(ip + o);
          vec3 jitter = 0.32 * sin(u_time * 1.3 + 6.2831 * vec3(h, fract(h * 13.7), fract(h * 37.3)));
          float d = length(o + jitter - fp);
          minD = min(minD, d);
        }
      }
    }
    trap = minD;
    return minD - 0.36;
  }

  float mapScene(vec3 p, out float trap) {
    if (u_scene == 0) return sdMandelbulb(p, trap);
    if (u_scene == 1) return sdGyroid(p, trap);
    return sdPlasma(p, trap);
  }

  vec3 palette(float t) {
    vec3 a = vec3(0.45, 0.50, 0.55);
    vec3 b = vec3(0.50, 0.45, 0.50);
    vec3 c = vec3(1.0, 1.0, 1.0);
    vec3 d = vec3(0.05, 0.32, 0.68);
    return a + b * cos(6.28318 * (c * t + d));
  }

  void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * u_res) / min(u_res.x, u_res.y);
    vec3 ro = (u_scene == 0) ? vec3(0.0, 0.0, -2.55) : vec3(0.0, 0.0, -3.2);
    vec3 rd = normalize(vec3(uv, 1.35));

    if (u_scene == 0) {
      ro.xz *= rot(u_time * 0.4);
      rd.xz *= rot(u_time * 0.4);
      ro.yz *= rot(sin(u_time * 0.25) * 0.45);
      rd.yz *= rot(sin(u_time * 0.25) * 0.45);
    }

    float t = 0.0;
    float trap = 0.0;
    float glow = 0.0;
    int hitStep = u_steps;

    for (int i = 0; i < 256; i++) {
      if (i >= u_steps) break;
      vec3 p = ro + rd * t;
      float d = mapScene(p, trap);
      glow += exp(-abs(d) * 7.5) * 0.018;
      if (d < 0.0012 || t > 18.0) {
        hitStep = i;
        break;
      }
      t += max(d * 0.72, 0.002);
    }

    vec3 col = vec3(0.02, 0.04, 0.08);
    if (t < 18.0) {
      vec3 p = ro + rd * t;
      vec2 e = vec2(0.0015, 0.0);
      float dummy;
      vec3 n = normalize(vec3(
        mapScene(p + e.xyy, dummy) - mapScene(p - e.xyy, dummy),
        mapScene(p + e.yxy, dummy) - mapScene(p - e.yxy, dummy),
        mapScene(p + e.yyx, dummy) - mapScene(p - e.yyx, dummy)
      ));
      vec3 ldir = normalize(vec3(0.6, 0.8, -0.5));
      float diff = max(dot(n, ldir), 0.0);
      float spec = pow(max(dot(reflect(-ldir, n), -rd), 0.0), 32.0);
      float ao = 1.0 - float(hitStep) / float(max(u_steps, 1));
      vec3 base = palette(trap * 0.9 + u_time * 0.08);
      col = base * (0.18 + 0.95 * diff) * ao + vec3(0.4, 0.85, 1.0) * spec * 0.7;
    }

    col += palette(glow * 0.6 + u_time * 0.12) * glow * 1.15;
    col = pow(max(col, 0.0), vec3(0.88));
    fragColor = vec4(col, 1.0);
  }`;

  const webglStress = (() => {
    let gl = null;
    let prog = null;
    let locs = {};
    let rafId = null;
    let startTime = 0;
    let frameCount = 0;
    let lastHudUpdate = 0;
    let lastFrameTs = 0;
    let smoothMs = 16.6;

    function initGL() {
      if (gl) return true;
      const canvas = $("webglCanvas");
      gl = canvas.getContext("webgl2", { antialias: false, powerPreference: "high-performance" });
      if (!gl) {
        alert("WebGL2 is not supported in this browser.");
        return false;
      }

      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(sh));
        }
        return sh;
      };

      const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
      const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
      prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(prog));
      }
      gl.useProgram(prog);
      locs = {
        res: gl.getUniformLocation(prog, "u_res"),
        time: gl.getUniformLocation(prog, "u_time"),
        steps: gl.getUniformLocation(prog, "u_steps"),
        scene: gl.getUniformLocation(prog, "u_scene"),
      };
      return true;
    }

    function loop(now) {
      if (!state.webglRunning) return;
      const canvas = $("webglCanvas");
      const rect = canvas.getBoundingClientRect();
      const scale = Number($("glScale").value) || 1.5;
      const w = Math.max(64, Math.round(rect.width * scale));
      const h = Math.max(64, Math.round(rect.height * scale));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }

      gl.viewport(0, 0, w, h);
      gl.useProgram(prog);

      const sceneMap = { mandelbulb: 0, gyroid: 1, plasma: 2 };
      const sceneIdx = sceneMap[$("glScene").value] ?? 0;
      const steps = Number($("glSteps").value) || 128;
      const passes = Number($("glExtraPasses").value) || 1;
      const elapsed = (now - startTime) * 0.001;

      gl.uniform2f(locs.res, w, h);
      gl.uniform1i(locs.steps, steps);
      gl.uniform1i(locs.scene, sceneIdx);

      for (let p = 0; p < passes; p++) {
        gl.uniform1f(locs.time, elapsed + p * 0.004);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }

      if (lastFrameTs > 0) {
        const dt = now - lastFrameTs;
        smoothMs = smoothMs * 0.88 + dt * 0.12;
      }
      lastFrameTs = now;
      frameCount++;

      if (now - lastHudUpdate >= 300) {
        const fps = smoothMs > 0.1 ? 1000 / smoothMs : 0;
        const mpps = (w * h * passes * fps) / 1e6;
        $("glFps").textContent = fps.toFixed(0);
        $("glFrameMs").textContent = `${smoothMs.toFixed(1)} ms`;
        $("glRes").textContent = `${w}×${h}`;
        $("glMpps").textContent = `${mpps.toFixed(1)} MP/s`;
        lastHudUpdate = now;
      }

      rafId = requestAnimationFrame(loop);
    }

    return {
      start() {
        if (!initGL()) return;
        state.webglRunning = true;
        startTime = performance.now();
        lastFrameTs = 0;
        lastHudUpdate = 0;
        frameCount = 0;
        $("webglOverlay").classList.add("hidden");
        $("webglHud").classList.remove("hidden");
        const btn = $("btnToggle3D");
        btn.innerHTML = "&#9632; Stop 3D Shader Stress";
        btn.className = "btn btn-danger armed";
        updateEmergencyButtonState();
        rafId = requestAnimationFrame(loop);
      },
      stop() {
        state.webglRunning = false;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = null;
        $("webglOverlay").classList.remove("hidden");
        $("webglHud").classList.add("hidden");
        const btn = $("btnToggle3D");
        btn.innerHTML = "&#9654; Start 3D Shader Stress";
        btn.className = "btn btn-primary";
        updateEmergencyButtonState();
      },
      toggle() {
        if (state.webglRunning) this.stop();
        else this.start();
      },
    };
  })();

  // ---------- Event Wiring ----------
  function intensityLabel(val) {
    if (val >= 95) return `${val}% (Extreme)`;
    if (val >= 70) return `${val}% (High)`;
    if (val >= 45) return `${val}% (Medium)`;
    return `${val}% (Light)`;
  }

  function wireControls() {
    const intSlider = $("ctrlIntensity");
    intSlider.addEventListener("input", () => {
      const v = Number(intSlider.value);
      $("lblIntensity").textContent = intensityLabel(v);
      document.querySelectorAll(".chip-btn[data-intensity]").forEach((b) => {
        b.classList.toggle("active", Number(b.dataset.intensity) === v);
      });
    });

    document.querySelectorAll(".chip-btn[data-intensity]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = Number(btn.dataset.intensity);
        intSlider.value = String(v);
        $("lblIntensity").textContent = intensityLabel(v);
        document.querySelectorAll(".chip-btn[data-intensity]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    $("ctrlVram").addEventListener("input", (e) => {
      $("lblVram").textContent = `${e.target.value} GB`;
    });

    let cutoffTimer = null;
    $("ctrlCutoff").addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state.thermalCutoffC = val;
      $("lblCutoff").textContent = `${val}°C`;
      $("valCutoffLabel").textContent = `${val}°C`;
      renderAllCharts();
      clearTimeout(cutoffTimer);
      cutoffTimer = setTimeout(() => {
        apiPost("/api/config/safety", { thermal_cutoff_c: val });
      }, 220);
    });

    // Delegate test card clicks
    $("testCardsGrid").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-id]");
      if (!btn) return;
      const id = btn.dataset.id;
      const action = btn.dataset.action;
      if (action === "stop") stopStressTest();
      else startStressTest(id);
    });

    $("btnStopCompute").addEventListener("click", stopStressTest);
    $("btnEmergencyStop").addEventListener("click", emergencyStopAll);
    $("btnResetPeaks").addEventListener("click", async () => {
      await apiPost("/api/peaks/reset");
    });
    $("btnDismissBanner").addEventListener("click", () => {
      $("safetyBanner").classList.add("hidden");
    });

    // WebGL controls
    $("btnToggle3D").addEventListener("click", () => webglStress.toggle());
    $("glSteps").addEventListener("input", (e) => ($("lblGlSteps").textContent = e.target.value));
    $("glScale").addEventListener("input", (e) => ($("lblGlScale").textContent = `${Number(e.target.value).toFixed(2).replace(/\.00$/, "")}×`));
    $("glExtraPasses").addEventListener("input", (e) => ($("lblGlPasses").textContent = `${e.target.value}×`));

    // Keyboard shortcut: Escape stops everything
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && (state.stress?.running || state.webglRunning)) {
        emergencyStopAll();
      }
    });

    window.addEventListener("resize", () => renderAllCharts());
  }

  // ---------- Bootstrap ----------
  async function boot() {
    wireControls();
    try {
      const [infoRes, telRes] = await Promise.all([fetch("/api/info"), fetch("/api/telemetry")]);
      const info = await infoRes.json();
      const tel = await telRes.json();

      renderStaticInfo(info);
      state.history = (tel.history || []).slice(-MAX_HISTORY);
      if (tel.telemetry) updateTelemetryUI(tel.telemetry);
      if (tel.stress) updateStressUI(tel.stress);
      if (tel.runs) updateRunsTable(tel.runs);
      renderAllCharts();
    } catch (err) {
      console.error("Bootstrap error:", err);
    }
    connectSSE();
  }

  boot();
})();
