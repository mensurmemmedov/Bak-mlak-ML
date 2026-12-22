/* BakıƏmlak ML — Frontend logic & Canvas/SVG visualizations (zero external deps) */

const HISTORY_KEY = "baku_emlak_ml_history_v1";
const THEME_KEY = "baku_emlak_ml_theme_v1";

let appMeta = null;
let livePredictTimer = null;
let scatterLayout = [];
let histLayout = [];

const fmtAZN = (n) =>
  new Intl.NumberFormat("az-AZ", { maximumFractionDigits: 0 }).format(Math.round(Number(n) || 0));

const fmtSignedAZN = (n) => {
  const rounded = Math.round(Number(n) || 0);
  const prefix = rounded > 0 ? "+" : rounded < 0 ? "−" : "";
  return `${prefix}${fmtAZN(Math.abs(rounded))}`;
};

const $ = (id) => document.getElementById(id);

function showBanner(type, message) {
  const errEl = $("errorBanner");
  const infoEl = $("infoBanner");
  if (!message) {
    errEl.hidden = true;
    infoEl.hidden = true;
    return;
  }
  if (type === "error") {
    errEl.textContent = message;
    errEl.hidden = false;
    infoEl.hidden = true;
  } else {
    infoEl.textContent = message;
    infoEl.hidden = false;
    errEl.hidden = true;
  }
}

/* ---------- Theme ---------- */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const isDark = theme === "dark";
  $("themeIconSun").style.display = isDark ? "none" : "block";
  $("themeIconMoon").style.display = isDark ? "block" : "none";
  localStorage.setItem(THEME_KEY, theme);
  if (appMeta) {
    drawScatterChart(appMeta.scatter_points);
    drawHistogramChart(appMeta.price_histogram);
  }
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(theme);
  $("themeToggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });
}

/* ---------- Navigation ---------- */
function initTabs() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => {
        const active = b.dataset.tab === tab;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${tab}`);
      });
      if (tab === "analytics" && appMeta) {
        requestAnimationFrame(() => {
          drawScatterChart(appMeta.scatter_points);
          drawHistogramChart(appMeta.price_histogram);
        });
      }
      if (tab === "dataset") {
        loadDatasetRows();
      }
    });
  });
}

/* ---------- Form Controls ---------- */
function getFormPayload() {
  return {
    district: $("district").value,
    area_sqm: Number($("area_sqm").value),
    rooms: Number($("rooms").value),
    floor: Number($("floor").value),
    total_floors: Number($("total_floors").value),
    building_type: $("building_type").value,
    renovation: $("renovation").value,
    metro_distance_min: Number($("metro_distance_min").value),
    has_deed: $("has_deed").checked ? 1 : 0,
    has_elevator: $("has_elevator").checked ? 1 : 0,
    has_parking: $("has_parking").checked ? 1 : 0,
  };
}

function setFormValues(values) {
  if (!values) return;
  $("district").value = values.district;
  $("area_sqm").value = values.area_sqm;
  $("area_sqm_range").value = Math.min(280, Math.max(25, values.area_sqm));
  $("areaDisplay").textContent = values.area_sqm;
  $("rooms").value = values.rooms;
  $("total_floors").value = values.total_floors;
  $("floor").value = Math.min(values.floor, values.total_floors);
  $("metro_distance_min").value = values.metro_distance_min;
  $("metroDisplay").textContent = values.metro_distance_min;
  $("has_deed").checked = Number(values.has_deed) === 1;
  $("has_elevator").checked = Number(values.has_elevator) === 1;
  $("has_parking").checked = Number(values.has_parking) === 1;

  ["building_type", "renovation"].forEach((field) => {
    const val = values[field];
    $(field).value = val;
    const container = document.querySelector(`.segmented[data-target="${field}"]`);
    if (container) {
      container.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.value === val);
      });
    }
  });
}

function initFormListeners() {
  const areaRange = $("area_sqm_range");
  const areaInput = $("area_sqm");
  const metroRange = $("metro_distance_min");
  const floorInput = $("floor");
  const totalFloorsInput = $("total_floors");

  areaRange.addEventListener("input", () => {
    areaInput.value = areaRange.value;
    $("areaDisplay").textContent = areaRange.value;
    schedulePredict();
  });

  areaInput.addEventListener("input", () => {
    const val = Number(areaInput.value);
    if (!Number.isNaN(val)) {
      areaRange.value = Math.min(280, Math.max(25, val));
      $("areaDisplay").textContent = val;
      schedulePredict();
    }
  });

  metroRange.addEventListener("input", () => {
    $("metroDisplay").textContent = metroRange.value;
    schedulePredict();
  });

  totalFloorsInput.addEventListener("change", () => {
    const tf = Math.max(1, Math.min(35, Number(totalFloorsInput.value) || 1));
    totalFloorsInput.value = tf;
    if (Number(floorInput.value) > tf) {
      floorInput.value = tf;
    }
    schedulePredict();
  });

  floorInput.addEventListener("change", () => {
    const tf = Math.max(1, Number(totalFloorsInput.value) || 1);
    const fl = Math.max(1, Math.min(tf, Number(floorInput.value) || 1));
    floorInput.value = fl;
    schedulePredict();
  });

  document.querySelectorAll(".segmented").forEach((group) => {
    const targetId = group.dataset.target;
    group.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        group.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        $(targetId).value = btn.dataset.value;
        schedulePredict();
      });
    });
  });

  ["district", "rooms", "has_deed", "has_elevator", "has_parking"].forEach((id) => {
    $(id).addEventListener("change", schedulePredict);
  });

  $("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction(true);
  });

  $("clearHistoryBtn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  });

  $("dsFilterDistrict").addEventListener("change", loadDatasetRows);
  $("dsFilterBuilding").addEventListener("change", loadDatasetRows);
  $("retrainBtn").addEventListener("click", handleRetrain);
}

function schedulePredict() {
  clearTimeout(livePredictTimer);
  livePredictTimer = setTimeout(() => runPrediction(false), 140);
}

/* ---------- API Calls ---------- */
async function loadMetadata() {
  try {
    const res = await fetch("/api/meta");
    if (!res.ok) throw new Error("Metadata yüklənmədi.");
    appMeta = await res.json();
    populateSelectors(appMeta);
    renderAnalytics(appMeta);
    renderDatasetMeta(appMeta);

    const best = appMeta.best_model;
    $("headerModelText").textContent = `${best.name} · R² ${best.r2.toFixed(3)}`;
    $("footerMeta").textContent = `Son təlim: ${appMeta.trained_at} · ${appMeta.dataset.rows} nümunə`;

    if (appMeta.presets && appMeta.presets.length > 0) {
      setFormValues(appMeta.presets[0].values);
    }
    await runPrediction(false);
  } catch (err) {
    showBanner("error", `Xəta: ${err.message}`);
  }
}

function populateSelectors(meta) {
  const districtSelect = $("district");
  const dsFilterDistrict = $("dsFilterDistrict");
  districtSelect.innerHTML = "";
  dsFilterDistrict.innerHTML = `<option value="all">Bütün rayonlar</option>`;

  meta.options.districts.forEach((d) => {
    districtSelect.add(new Option(d, d));
    dsFilterDistrict.add(new Option(d, d));
  });

  const presetsList = $("presetsList");
  presetsList.innerHTML = "";
  (meta.presets || []).forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.textContent = preset.label;
    btn.addEventListener("click", () => {
      setFormValues(preset.values);
      runPrediction(false);
    });
    presetsList.appendChild(btn);
  });
}

async function runPrediction(saveToHistory) {
  const payload = getFormPayload();
  const spinner = $("predictSpinner");
  const btn = $("predictBtn");

  if (saveToHistory) {
    spinner.hidden = false;
    btn.disabled = true;
  }

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      showBanner("error", data.error || "Proqnoz zamanı xəta baş verdi.");
      return;
    }
    showBanner(null, "");
    renderPrediction(data);
    if (saveToHistory) {
      pushHistory(data);
      showBanner("info", `Proqnoz tarixçəyə əlavə olundu: ${fmtAZN(data.predicted_price)} AZN`);
      setTimeout(() => {
        if ($("infoBanner").textContent.includes("tarixçəyə")) {
          showBanner(null, "");
        }
      }, 2800);
    }
  } catch (err) {
    showBanner("error", `Serverlə əlaqə xətası: ${err.message}`);
  } finally {
    if (saveToHistory) {
      spinner.hidden = true;
      btn.disabled = false;
    }
  }
}

function renderPrediction(data) {
  $("predictedPrice").textContent = fmtAZN(data.predicted_price);
  $("bestModelNameBadge").textContent = `Ən yaxşı: ${data.best_model}`;
  $("pricePerSqm").textContent = `${fmtAZN(data.price_per_sqm)} AZN/m²`;
  $("districtAvgPpm").textContent = data.district_avg_ppm
    ? `${fmtAZN(data.district_avg_ppm)} AZN/m²`
    : "—";

  const diffEl = $("districtDiffPill");
  if (data.district_diff_pct === null || data.district_diff_pct === undefined) {
    diffEl.textContent = "—";
    diffEl.className = "diff-pill neutral";
  } else if (data.district_diff_pct > 2) {
    diffEl.textContent = `+${data.district_diff_pct}% baha`;
    diffEl.className = "diff-pill up";
  } else if (data.district_diff_pct < -2) {
    diffEl.textContent = `${data.district_diff_pct}% ucuz`;
    diffEl.className = "diff-pill down";
  } else {
    diffEl.textContent = `Orta səviyyədə`;
    diffEl.className = "diff-pill neutral";
  }

  $("rangeLow").textContent = `${fmtAZN(data.range_low)} AZN`;
  $("rangeHigh").textContent = `${fmtAZN(data.range_high)} AZN`;
  const span = Math.max(1, data.range_high - data.range_low);
  const pct = Math.max(6, Math.min(94, ((data.predicted_price - data.range_low) / span) * 100));
  $("rangeMarker").style.left = `${pct}%`;

  // 4 Model comparison bars
  const maxPred = Math.max(...data.model_predictions.map((m) => m.price_azn), 1);
  const barsEl = $("modelComparisonBars");
  barsEl.innerHTML = data.model_predictions
    .map((m) => {
      const width = Math.max(12, (m.price_azn / maxPred) * 100);
      return `
        <div class="bar-row">
          <div class="bar-row-top">
            <span class="bar-name">
              ${m.name}
              ${m.is_best ? `<span class="best-tag">Ən yaxşı</span>` : ""}
            </span>
            <span class="bar-val">${fmtAZN(m.price_azn)} AZN</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${m.is_best ? "is-best" : ""}" style="width: ${width.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");

  // Feature impacts
  $("baselineMeta").textContent = `Baza (${fmtAZN(data.baseline_price)} AZN)-ə nisbətən`;
  const impEl = $("featureImpactsList");
  if (!data.feature_impacts || data.feature_impacts.length === 0) {
    impEl.innerHTML = `<div class="empty-cell">Parametrlər baza mənzilə uyğundur.</div>`;
    return;
  }

  const maxAbs = Math.max(...data.feature_impacts.map((i) => Math.abs(i.delta_azn)), 1);
  impEl.innerHTML = data.feature_impacts
    .map((imp) => {
      const isPos = imp.delta_azn >= 0;
      const halfPct = Math.max(3, (Math.abs(imp.delta_azn) / maxAbs) * 48);
      const leftPct = isPos ? 50 : 50 - halfPct;
      return `
        <div class="impact-row">
          <div class="impact-label">
            <strong>${imp.label}</strong>
            <span>${imp.value}</span>
          </div>
          <div class="impact-axis">
            <div class="impact-center"></div>
            <div class="impact-bar ${isPos ? "pos" : "neg"}" style="left:${leftPct.toFixed(1)}%; width:${halfPct.toFixed(1)}%"></div>
          </div>
          <div class="impact-delta ${isPos ? "pos" : "neg"}">${fmtSignedAZN(imp.delta_azn)}</div>
        </div>
      `;
    })
    .join("");
}

/* ---------- History ---------- */
function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function pushHistory(data) {
  const list = readHistory();
  list.unshift({
    input: data.input,
    predicted_price: data.predicted_price,
    price_per_sqm: data.price_per_sqm,
    at: new Date().toLocaleTimeString("az-AZ", { hour: "2-digit", minute: "2-digit" }),
  });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 12)));
  renderHistory();
}

function renderHistory() {
  const body = $("historyBody");
  const list = readHistory();
  if (!list.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty-cell">Hələ saxlanmış proqnoz yoxdur.</td></tr>`;
    return;
  }

  body.innerHTML = list
    .map(
      (item, idx) => `
      <tr class="clickable" data-idx="${idx}" title="Bu parametrləri yenidən yüklə">
        <td><strong>${item.input.district}</strong></td>
        <td>${item.input.area_sqm} m² · ${item.input.rooms} otaq</td>
        <td>${item.input.building_type} · ${item.input.renovation}</td>
        <td><strong>${fmtAZN(item.predicted_price)} AZN</strong></td>
        <td>${fmtAZN(item.price_per_sqm)}</td>
        <td>${item.at}</td>
      </tr>
    `
    )
    .join("");

  body.querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      const idx = Number(tr.dataset.idx);
      const selected = list[idx];
      if (selected) {
        setFormValues(selected.input);
        runPrediction(false);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  });
}

/* ---------- Analytics ---------- */
function renderAnalytics(meta) {
  const best = meta.best_model;
  $("kpiBestModel").textContent = best.name;
  $("kpiTrainedAt").textContent = `Təlim: ${meta.trained_at}`;
  $("kpiR2").textContent = best.r2.toFixed(4);
  $("kpiCvR2").textContent = `3-fold CV: ${best.cv_r2_mean.toFixed(4)} ± ${best.cv_r2_std.toFixed(4)}`;
  $("kpiMae").textContent = `${fmtAZN(best.mae)} AZN`;
  $("kpiRmse").textContent = `RMSE: ${fmtAZN(best.rmse)} AZN`;
  $("kpiMape").textContent = `${best.mape.toFixed(2)}%`;
  $("kpiTestSize").textContent = `${meta.dataset.test_rows} test nümunəsi`;

  // Models table
  const tbody = $("modelsTableBody");
  tbody.innerHTML = meta.models
    .map((m) => {
      const isBest = m.key === best.key;
      return `
        <tr>
          <td><strong>${m.name}</strong></td>
          <td><strong>${m.r2.toFixed(4)}</strong></td>
          <td>${m.cv_r2_mean.toFixed(4)} ± ${m.cv_r2_std.toFixed(3)}</td>
          <td>${fmtAZN(m.mae)}</td>
          <td>${fmtAZN(m.rmse)}</td>
          <td>${m.mape.toFixed(2)}%</td>
          <td>${isBest ? `<span class="best-tag">Seçilib</span>` : "Müqayisə"}</td>
        </tr>
      `;
    })
    .join("");

  // Feature importance bars
  const fiMax = Math.max(...meta.feature_importance.map((x) => x.percent), 1);
  $("featureImportanceChart").innerHTML = meta.feature_importance
    .slice(0, 8)
    .map(
      (f, idx) => `
      <div class="bar-row">
        <div class="bar-row-top">
          <span class="bar-name">${f.label}</span>
          <span class="bar-val">${f.percent.toFixed(1)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${idx === 0 ? "is-best" : ""}" style="width:${Math.max(4, (f.percent / fiMax) * 100).toFixed(1)}%"></div>
        </div>
      </div>
    `
    )
    .join("");

  // District stats bars
  const dsMax = Math.max(...meta.district_stats.map((d) => d.avg_ppm), 1);
  $("districtStatsChart").innerHTML = meta.district_stats
    .map(
      (d, idx) => `
      <div class="bar-row">
        <div class="bar-row-top">
          <span class="bar-name">${d.district} <span class="card-meta">(${d.count} elan)</span></span>
          <span class="bar-val">${fmtAZN(d.avg_ppm)} AZN/m²</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${idx < 3 ? "is-best" : ""}" style="width:${Math.max(8, (d.avg_ppm / dsMax) * 100).toFixed(1)}%"></div>
        </div>
      </div>
    `
    )
    .join("");

  drawScatterChart(meta.scatter_points);
  drawHistogramChart(meta.price_histogram);
}

function getPalette() {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    grid: dark ? "#24324f" : "#e5e9f0",
    text: dark ? "#a3b3cc" : "#526074",
    accent: dark ? "#818cf8" : "#4f46e5",
    accentSoft: dark ? "rgba(129, 140, 248, 0.35)" : "rgba(79, 70, 229, 0.55)",
    ideal: dark ? "#34d399" : "#059669",
    bar: dark ? "#6366f1" : "#4f46e5",
    barHover: dark ? "#38bdf8" : "#0ea5e9",
  };
}

function setupCanvasHiDPI(canvas, logicalW, logicalH) {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = logicalW * dpr;
  canvas.height = logicalH * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function drawScatterChart(points) {
  const canvas = $("scatterCanvas");
  if (!canvas || !points || !points.length) return;
  const W = 560;
  const H = 310;
  const ctx = setupCanvasHiDPI(canvas, W, H);
  const c = getPalette();

  const pad = { top: 20, right: 20, bottom: 42, left: 64 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const vals = points.flatMap((p) => [p.actual, p.predicted]);
  const minV = Math.floor(Math.min(...vals) / 50000) * 50000;
  const maxV = Math.ceil(Math.max(...vals) / 50000) * 50000;
  const span = Math.max(1, maxV - minV);

  const xPos = (v) => pad.left + ((v - minV) / span) * plotW;
  const yPos = (v) => pad.top + plotH - ((v - minV) / span) * plotH;

  ctx.clearRect(0, 0, W, H);
  ctx.font = "11px Inter, Segoe UI, sans-serif";
  ctx.strokeStyle = c.grid;
  ctx.fillStyle = c.text;
  ctx.lineWidth = 1;

  // Grid
  for (let i = 0; i <= 4; i++) {
    const val = minV + (span / 4) * i;
    const y = yPos(val);
    const x = xPos(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`${Math.round(val / 1000)}k`, pad.left - 8, y);

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(`${Math.round(val / 1000)}k`, x, H - pad.bottom + 8);
  }

  // Axis labels
  ctx.fillText("Real qiymət (AZN)", pad.left + plotW / 2, H - 15);
  ctx.save();
  ctx.translate(15, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText("Proqnoz (AZN)", 0, 0);
  ctx.restore();

  // Ideal diagonal
  ctx.save();
  ctx.strokeStyle = c.ideal;
  ctx.setLineDash([5, 5]);
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(xPos(minV), yPos(minV));
  ctx.lineTo(xPos(maxV), yPos(maxV));
  ctx.stroke();
  ctx.restore();

  // Points
  scatterLayout = [];
  points.forEach((p) => {
    const px = xPos(p.actual);
    const py = yPos(p.predicted);
    ctx.beginPath();
    ctx.arc(px, py, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = c.accentSoft;
    ctx.fill();
    ctx.strokeStyle = c.accent;
    ctx.lineWidth = 1;
    ctx.stroke();
    scatterLayout.push({ x: px, y: py, logicalW: W, logicalH: H, data: p });
  });
}

function drawHistogramChart(bins, activeIdx = -1) {
  const canvas = $("histCanvas");
  if (!canvas || !bins || !bins.length) return;
  const W = 560;
  const H = 290;
  const ctx = setupCanvasHiDPI(canvas, W, H);
  const c = getPalette();

  const pad = { top: 18, right: 16, bottom: 44, left: 44 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxCount = Math.max(...bins.map((b) => b.count), 1);

  ctx.clearRect(0, 0, W, H);
  ctx.font = "11px Inter, Segoe UI, sans-serif";
  ctx.strokeStyle = c.grid;
  ctx.fillStyle = c.text;

  for (let i = 0; i <= 4; i++) {
    const v = (maxCount / 4) * i;
    const y = pad.top + plotH - (v / maxCount) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.round(v), pad.left - 8, y);
  }

  const slotW = plotW / bins.length;
  const barW = Math.max(4, slotW - 5);
  histLayout = [];

  bins.forEach((b, i) => {
    const h = (b.count / maxCount) * plotH;
    const x = pad.left + i * slotW + 2.5;
    const y = pad.top + plotH - h;
    ctx.fillStyle = i === activeIdx ? c.barHover : c.bar;
    ctx.beginPath();
    ctx.roundRect(x, y, barW, h, [5, 5, 0, 0]);
    ctx.fill();

    if (i % 3 === 0 || i === bins.length - 1) {
      ctx.fillStyle = c.text;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${Math.round(b.min / 1000)}k`, x + barW / 2, H - pad.bottom + 8);
    }

    histLayout.push({ x, y, w: barW, h, logicalW: W, logicalH: H, bin: b, idx: i });
  });

  ctx.fillStyle = c.text;
  ctx.textAlign = "center";
  ctx.fillText("Qiymət intervalı (AZN)", pad.left + plotW / 2, H - 15);
}

function initChartTooltips() {
  const scatterCanvas = $("scatterCanvas");
  const scatterTip = $("scatterTooltip");
  scatterCanvas.addEventListener("mousemove", (e) => {
    const rect = scatterCanvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * 560;
    const my = ((e.clientY - rect.top) / rect.height) * 310;
    let best = null;
    let bestDist = 14;
    for (const pt of scatterLayout) {
      const d = Math.hypot(pt.x - mx, pt.y - my);
      if (d < bestDist) {
        bestDist = d;
        best = pt;
      }
    }
    if (!best) {
      scatterTip.hidden = true;
      return;
    }
    const p = best.data;
    scatterTip.innerHTML = `
      <strong>${p.district}</strong> · ${p.area_sqm} m²<br/>
      Real: ${fmtAZN(p.actual)} AZN<br/>
      Proqnoz: ${fmtAZN(p.predicted)} AZN (${p.error_pct > 0 ? "+" : ""}${p.error_pct}%)
    `;
    scatterTip.style.left = `${(best.x / 560) * rect.width}px`;
    scatterTip.style.top = `${(best.y / 310) * rect.height}px`;
    scatterTip.hidden = false;
  });
  scatterCanvas.addEventListener("mouseleave", () => {
    scatterTip.hidden = true;
  });

  const histCanvas = $("histCanvas");
  const histTip = $("histTooltip");
  histCanvas.addEventListener("mousemove", (e) => {
    const rect = histCanvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * 560;
    const hit = histLayout.find((b) => mx >= b.x - 2 && mx <= b.x + b.w + 2);
    if (!hit) {
      histTip.hidden = true;
      drawHistogramChart(appMeta?.price_histogram || [], -1);
      return;
    }
    drawHistogramChart(appMeta?.price_histogram || [], hit.idx);
    histTip.innerHTML = `
      <strong>${fmtAZN(hit.bin.min)} – ${fmtAZN(hit.bin.max)} AZN</strong><br/>
      Mənzil sayı: ${hit.bin.count}
    `;
    histTip.style.left = `${((hit.x + hit.w / 2) / 560) * rect.width}px`;
    histTip.style.top = `${(hit.y / 290) * rect.height}px`;
    histTip.hidden = false;
  });
  histCanvas.addEventListener("mouseleave", () => {
    histTip.hidden = true;
    drawHistogramChart(appMeta?.price_histogram || [], -1);
  });
}

/* ---------- Dataset ---------- */
function renderDatasetMeta(meta) {
  const ds = meta.dataset;
  $("dsTotalRows").textContent = fmtAZN(ds.rows);
  $("dsSplit").textContent = `${ds.train_rows} təlim / ${ds.test_rows} test`;
  $("dsAvgPrice").textContent = `${fmtAZN(ds.avg_price)} AZN`;
  $("dsMedianPrice").textContent = `Median: ${fmtAZN(ds.median_price)} AZN`;
  $("dsPriceRange").textContent = `${Math.round(ds.min_price / 1000)}k – ${Math.round(ds.max_price / 1000)}k`;
  $("dsAvgPpm").textContent = `Orta m²: ${fmtAZN(ds.avg_ppm)} AZN`;
  $("dsTrainedAt").textContent = `Son təlim: ${meta.trained_at}`;
}

async function loadDatasetRows() {
  const district = $("dsFilterDistrict").value || "all";
  const building = $("dsFilterBuilding").value || "all";
  const qs = new URLSearchParams({ district, building_type: building, limit: "30" });
  try {
    const res = await fetch(`/api/dataset?${qs.toString()}`);
    const data = await res.json();
    $("datasetCountLabel").textContent = `Uyğun gələn: ${data.total_matching} sətir (ilk ${data.rows.length} nümunə göstərilir)`;
    $("datasetBody").innerHTML = data.rows
      .map(
        (r) => `
        <tr>
          <td><strong>${r.district}</strong></td>
          <td>${r.area_sqm} m²</td>
          <td>${r.rooms}</td>
          <td>${r.floor}/${r.total_floors}</td>
          <td>${r.building_type}</td>
          <td>${r.renovation}</td>
          <td>${r.metro_distance_min} dəq</td>
          <td>${r.has_deed === 1 ? "Var" : "Yox"}</td>
          <td><strong>${fmtAZN(r.price_azn)}</strong></td>
          <td>${fmtAZN(r.price_per_sqm)}</td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    showBanner("error", `Dataset yüklənərkən xəta: ${err.message}`);
  }
}

async function handleRetrain() {
  const btn = $("retrainBtn");
  const spinner = $("retrainSpinner");
  const nSamples = Number($("retrainSamples").value) || 2000;
  btn.disabled = true;
  spinner.hidden = false;
  showBanner(null, "");

  try {
    const res = await fetch("/api/retrain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ n_samples: nSamples }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Təlim xətası");

    appMeta = data.metadata;
    renderAnalytics(appMeta);
    renderDatasetMeta(appMeta);
    $("headerModelText").textContent = `${appMeta.best_model.name} · R² ${appMeta.best_model.r2.toFixed(3)}`;
    $("footerMeta").textContent = `Son təlim: ${appMeta.trained_at} · ${appMeta.dataset.rows} nümunə`;
    await loadDatasetRows();
    await runPrediction(false);
    showBanner("info", `Modellər ${nSamples} sətir üzərində uğurla yenidən öyrədildi! Ən yaxşı: ${appMeta.best_model.name} (R²=${appMeta.best_model.r2}).`);
  } catch (err) {
    showBanner("error", `Yenidən öyrətmə xətası: ${err.message}`);
  } finally {
    btn.disabled = false;
    spinner.hidden = true;
  }
}

/* ---------- Bootstrap ---------- */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initFormListeners();
  initChartTooltips();
  renderHistory();
  loadMetadata();
});
