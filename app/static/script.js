/* BikeDemand AI — Frontend Controller */
"use strict";

(() => {
  const UCI_SCALES = Object.freeze({
    temp: { max: 41.0, unit: "°C", label: "Temperature" },
    atemp: { max: 50.0, unit: "°C", label: "Feels-Like Temperature" },
    hum: { max: 100.0, unit: "%", label: "Relative Humidity" },
    windspeed: { max: 67.0, unit: "km/h", label: "Wind Speed" },
  });

  const DISCRETE_BOUNDS = Object.freeze({
    season: { min: 1, max: 4, label: "Season" },
    mnth: { min: 1, max: 12, label: "Month" },
    hr: { min: 0, max: 23, label: "Hour of Day" },
    holiday: { min: 0, max: 1, label: "Public Holiday" },
    weekday: { min: 0, max: 6, label: "Day of Week" },
    workingday: { min: 0, max: 1, label: "Working Day" },
    weathersit: { min: 1, max: 4, label: "Weather Condition" },
  });

  const SCENARIO_PRESETS = Object.freeze({
    "morning-rush": {
      season: 2,
      mnth: 6,
      hr: 8,
      weekday: 2,
      holiday: 0,
      workingday: 1,
      weathersit: 1,
      temp: 22.0,
      atemp: 24.0,
      hum: 55,
      windspeed: 12.0,
    },
    "weekend-afternoon": {
      season: 2,
      mnth: 7,
      hr: 15,
      weekday: 6,
      holiday: 0,
      workingday: 0,
      weathersit: 1,
      temp: 28.0,
      atemp: 31.0,
      hum: 45,
      windspeed: 10.0,
    },
    "rainy-winter": {
      season: 4,
      mnth: 12,
      hr: 18,
      weekday: 4,
      holiday: 0,
      workingday: 1,
      weathersit: 3,
      temp: 5.0,
      atemp: 4.0,
      hum: 88,
      windspeed: 24.0,
    },
  });

  let fullDatasetSha = "";

  function $(id) {
    return document.getElementById(id);
  }

  function formatNumber(val, decimals = 2) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "—";
    }
    return Number(val).toFixed(decimals);
  }

  function formatWape(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "—";
    }
    const num = Number(val);
    return `${(num * 100).toFixed(2)}%`;
  }

  function truncateSha(sha) {
    if (!sha || sha === "unknown") {
      return "unknown";
    }
    if (sha.length <= 18) {
      return sha;
    }
    return `${sha.slice(0, 10)}…${sha.slice(-8)}`;
  }

  function showBanner(bannerEl, message) {
    if (!bannerEl) {
      return;
    }
    bannerEl.textContent = message;
    bannerEl.hidden = false;
  }

  function clearBanner(bannerEl) {
    if (!bannerEl) {
      return;
    }
    bannerEl.textContent = "";
    bannerEl.hidden = true;
  }

  function clearFieldErrors() {
    const invalidEls = document.querySelectorAll('[aria-invalid="true"]');
    invalidEls.forEach((el) => el.removeAttribute("aria-invalid"));
  }

  function markFieldInvalid(fieldId) {
    const el = $(fieldId);
    if (el) {
      el.setAttribute("aria-invalid", "true");
    }
  }

  function monthToSeason(month) {
    if (month >= 3 && month <= 5) {
      return 1; // Spring
    }
    if (month >= 6 && month <= 8) {
      return 2; // Summer
    }
    if (month >= 9 && month <= 11) {
      return 3; // Fall
    }
    return 4; // Winter (Dec, Jan, Feb)
  }

  function handleDateHelperChange() {
    const dateInput = $("date-helper");
    if (!dateInput || !dateInput.value) {
      return;
    }

    const parts = dateInput.value.split("-").map(Number);
    if (parts.length !== 3 || parts.some((n) => Number.isNaN(n))) {
      return;
    }

    const [year, month, day] = parts;
    const localDate = new Date(year, month - 1, day);
    if (Number.isNaN(localDate.getTime())) {
      return;
    }

    const weekday = localDate.getDay(); // 0=Sun..6=Sat
    const season = monthToSeason(month);
    const holidayVal = Number($("holiday")?.value ?? 0);
    const isWeekday = weekday >= 1 && weekday <= 5;
    const workingday = isWeekday && holidayVal === 0 ? 1 : 0;

    $("mnth").value = String(month);
    $("weekday").value = String(weekday);
    $("season").value = String(season);
    $("workingday").value = String(workingday);
    clearPresetActiveState();
  }

  function updateNormalizedPreviews() {
    Object.entries(UCI_SCALES).forEach(([field, meta]) => {
      const inputEl = $(field);
      const previewEl = $(`norm-${field}-preview`);
      if (!inputEl || !previewEl) {
        return;
      }

      const raw = Number(inputEl.value);
      if (inputEl.value.trim() === "" || !Number.isFinite(raw)) {
        previewEl.textContent = "invalid";
        return;
      }

      if (raw < 0 || raw > meta.max) {
        previewEl.textContent = "out of range";
        return;
      }

      previewEl.textContent = (raw / meta.max).toFixed(4);
    });
  }

  function clearPresetActiveState() {
    document.querySelectorAll(".btn-preset").forEach((btn) => {
      btn.classList.remove("is-active");
    });
  }

  function applyPreset(presetKey, buttonEl) {
    const preset = SCENARIO_PRESETS[presetKey];
    if (!preset) {
      return;
    }

    Object.entries(preset).forEach(([key, value]) => {
      const el = $(key);
      if (el) {
        el.value = String(value);
      }
    });

    const dateHelper = $("date-helper");
    if (dateHelper) {
      dateHelper.value = "";
    }

    clearPresetActiveState();
    if (buttonEl) {
      buttonEl.classList.add("is-active");
    }

    clearFieldErrors();
    clearBanner($("form-error-banner"));
    updateNormalizedPreviews();
  }

  function buildAndValidatePayload() {
    clearFieldErrors();
    const errors = [];
    const payload = { input_unit_mode: "metric" };

    Object.entries(DISCRETE_BOUNDS).forEach(([field, bounds]) => {
      const el = $(field);
      const rawStr = el ? el.value.trim() : "";
      const num = Number(rawStr);
      if (
        rawStr === "" ||
        !Number.isFinite(num) ||
        !Number.isInteger(num) ||
        num < bounds.min ||
        num > bounds.max
      ) {
        markFieldInvalid(field);
        errors.push(`${bounds.label} must be an integer between ${bounds.min} and ${bounds.max}.`);
      } else {
        payload[field] = num;
      }
    });

    Object.entries(UCI_SCALES).forEach(([field, meta]) => {
      const el = $(field);
      const rawStr = el ? el.value.trim() : "";
      const num = Number(rawStr);
      if (rawStr === "" || !Number.isFinite(num) || num < 0 || num > meta.max) {
        markFieldInvalid(field);
        errors.push(`${meta.label} must be between 0.0 and ${meta.max} ${meta.unit}.`);
      } else {
        payload[field] = num;
      }
    });

    return { payload, errors };
  }

  function extractApiErrorMessage(data, fallbackStatus) {
    if (!data) {
      return `Request failed with HTTP ${fallbackStatus}.`;
    }
    if (typeof data.detail === "string") {
      return data.detail;
    }
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) => {
          const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "input";
          return `${loc}: ${item.msg || "Invalid value"}`;
        })
        .join(" | ");
    }
    return `Request failed with HTTP ${fallbackStatus}.`;
  }

  function setPredictLoading(isLoading) {
    const btn = $("predict-btn");
    const label = $("predict-btn-label");
    if (!btn || !label) {
      return;
    }
    btn.disabled = isLoading;
    btn.setAttribute("aria-busy", isLoading ? "true" : "false");
    label.textContent = isLoading ? "Computing Forecast…" : "Predict Demand";
  }

  function renderPredictionResult(data) {
    $("result-placeholder").hidden = true;
    $("result-output").hidden = false;

    $("res-predicted-rentals").textContent = String(data.predicted_rentals);
    $("res-raw-prediction").textContent = `${Number(data.raw_prediction).toFixed(2)} bikes/hr`;
    $("res-model-version").textContent = data.model_version || "unknown";
    $("res-prediction-id").textContent = data.prediction_id || "—";

    const normGrid = $("res-normalized-grid");
    normGrid.innerHTML = "";
    const normInputs = data.normalized_inputs || {};
    Object.entries(normInputs).forEach(([key, value]) => {
      const chip = document.createElement("div");
      chip.className = "norm-chip";

      const keySpan = document.createElement("span");
      keySpan.className = "norm-chip-key";
      keySpan.textContent = key;

      const valSpan = document.createElement("span");
      valSpan.className = "norm-chip-val";
      valSpan.textContent =
        typeof value === "number" && !Number.isInteger(value)
          ? value.toFixed(4)
          : String(value);

      chip.append(keySpan, valSpan);
      normGrid.appendChild(chip);
    });
  }

  async function handleFormSubmit(event) {
    event.preventDefault();
    const errorBanner = $("form-error-banner");
    clearBanner(errorBanner);

    const { payload, errors } = buildAndValidatePayload();
    if (errors.length > 0) {
      showBanner(errorBanner, errors.join(" "));
      return;
    }

    setPredictLoading(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      let body = null;
      try {
        body = await response.json();
      } catch {
        body = null;
      }

      if (!response.ok) {
        showBanner(errorBanner, extractApiErrorMessage(body, response.status));
        return;
      }

      renderPredictionResult(body);
      fetchMetrics();
    } catch (err) {
      showBanner(
        errorBanner,
        `Network error while contacting /predict: ${err instanceof Error ? err.message : "Unknown error"}`
      );
    } finally {
      setPredictLoading(false);
    }
  }

  async function fetchHealth() {
    const badge = $("health-badge");
    const textEl = $("health-status-text");
    if (!badge || !textEl) {
      return;
    }

    try {
      const response = await fetch("/health");
      const data = await response.json();

      badge.classList.remove("status-loading", "status-healthy", "status-unhealthy");
      if (response.ok && data.model_loaded) {
        badge.classList.add("status-healthy");
        const ver = data.model_version ? ` · ${data.model_version}` : "";
        textEl.textContent = `Healthy${ver}`;
      } else {
        badge.classList.add("status-unhealthy");
        textEl.textContent = `Unavailable${data.detail ? ` · ${data.detail}` : ""}`;
      }
    } catch {
      badge.classList.remove("status-loading", "status-healthy");
      badge.classList.add("status-unhealthy");
      textEl.textContent = "Unavailable · API unreachable";
    }
  }

  function extractSplitMetrics(evaluationMetrics, candidates) {
    if (!evaluationMetrics || typeof evaluationMetrics !== "object") {
      return {};
    }
    for (const key of candidates) {
      if (evaluationMetrics[key] && typeof evaluationMetrics[key] === "object") {
        return evaluationMetrics[key];
      }
    }
    return {};
  }

  async function fetchModelInfo() {
    const errorBanner = $("telemetry-error-banner");
    try {
      const response = await fetch("/model-info");
      if (!response.ok) {
        const errBody = await response.json().catch(() => null);
        throw new Error(extractApiErrorMessage(errBody, response.status));
      }

      const data = await response.json();
      $("info-model-type").textContent = data.model_type || "unknown";
      $("info-model-version").textContent = data.model_version || "unknown";
      $("info-training-ts").textContent = data.training_timestamp_utc || "unknown";

      fullDatasetSha = data.dataset_sha256 || "";
      const shaEl = $("info-dataset-sha");
      shaEl.textContent = truncateSha(fullDatasetSha);
      shaEl.title = fullDatasetSha;

      const copyBtn = $("copy-sha-btn");
      if (copyBtn) {
        copyBtn.disabled = !fullDatasetSha || fullDatasetSha === "unknown";
      }

      const evalMetrics = data.evaluation_metrics || {};
      const valMetrics = extractSplitMetrics(evalMetrics, ["validation", "val", "valid"]);
      const testMetrics = extractSplitMetrics(evalMetrics, ["test", "holdout_test", "held_out_test"]);

      $("val-mae").textContent = formatNumber(valMetrics.mae ?? evalMetrics.val_mae);
      $("val-rmse").textContent = formatNumber(valMetrics.rmse ?? evalMetrics.val_rmse);
      $("val-r2").textContent = formatNumber(valMetrics.r2 ?? evalMetrics.val_r2, 4);
      $("val-wape").textContent = formatWape(valMetrics.wape ?? evalMetrics.val_wape);

      $("test-mae").textContent = formatNumber(testMetrics.mae ?? evalMetrics.test_mae);
      $("test-rmse").textContent = formatNumber(testMetrics.rmse ?? evalMetrics.test_rmse);
      $("test-r2").textContent = formatNumber(testMetrics.r2 ?? evalMetrics.test_r2, 4);
      $("test-wape").textContent = formatWape(testMetrics.wape ?? evalMetrics.test_wape);

      const apiLimitEl = $("model-limitations-api");
      if (apiLimitEl && data.limitations_summary) {
        apiLimitEl.textContent = `Active Model Note: ${data.limitations_summary}`;
        apiLimitEl.hidden = false;
      }
    } catch (err) {
      $("info-model-type").textContent = "Unavailable";
      $("info-model-version").textContent = "Unavailable";
      $("info-training-ts").textContent = "Unavailable";
      $("info-dataset-sha").textContent = "Unavailable";
      showBanner(
        errorBanner,
        `Unable to load model metadata (/model-info): ${err instanceof Error ? err.message : "Unknown error"}`
      );
    }
  }

  async function fetchMetrics() {
    try {
      const response = await fetch("/metrics");
      if (!response.ok) {
        return;
      }
      const data = await response.json();

      $("ops-total-requests").textContent = String(data.total_requests ?? 0);
      $("ops-success-preds").textContent = String(data.successful_predictions ?? 0);

      const errPct = Number(data.error_rate ?? 0) * 100;
      $("ops-error-rate").textContent = `${errPct.toFixed(2)}%`;

      const lat = data.latency_ms || {};
      $("ops-latency").textContent = `${formatNumber(lat.mean, 1)} / ${formatNumber(lat.p95, 1)} ms`;

      const drift = data.drift_assessment || {};
      $("ops-drift-status").textContent = drift.status || "UNKNOWN";

      const dist = data.prediction_distribution || {};
      $("ops-pred-mean").textContent =
        dist.count > 0 ? `${formatNumber(dist.mean, 1)} / hr` : "No samples yet";

      const noteEl = $("ops-storage-note");
      if (noteEl) {
        const liveNote = data.live_error_metrics?.note || "";
        const storageNote = data.storage_note || "";
        noteEl.textContent = [liveNote, storageNote].filter(Boolean).join(" ");
      }
    } catch {
      // Keep existing telemetry values if transient poll fails
    }
  }

  function applyChartFallback(imgEl) {
    const mediaBox = imgEl.closest(".chart-media");
    if (!mediaBox || mediaBox.querySelector(".chart-fallback")) {
      return;
    }

    const title = imgEl.getAttribute("data-fallback-title") || "Chart";
    imgEl.remove();

    const fallback = document.createElement("div");
    fallback.className = "chart-fallback";

    const strong = document.createElement("strong");
    strong.textContent = title;

    const msg = document.createElement("span");
    msg.textContent = "Visualisation not generated yet. Run the training/evaluation pipeline to populate /figures/.";

    fallback.append(strong, msg);
    mediaBox.appendChild(fallback);
  }

  function initChartFallbacks() {
    document.querySelectorAll(".chart-media img").forEach((imgEl) => {
      imgEl.addEventListener("error", () => applyChartFallback(imgEl));
      if (imgEl.complete && imgEl.naturalWidth === 0) {
        applyChartFallback(imgEl);
      }
    });
  }

  async function handleCopySha() {
    const btn = $("copy-sha-btn");
    if (!btn || !fullDatasetSha) {
      return;
    }
    try {
      await navigator.clipboard.writeText(fullDatasetSha);
      const original = btn.textContent;
      btn.textContent = "Copied!";
      window.setTimeout(() => {
        btn.textContent = original;
      }, 1600);
    } catch {
      // Fallback: select or ignore silently if clipboard blocked
    }
  }

  function init() {
    const form = $("prediction-form");
    if (form) {
      form.addEventListener("submit", handleFormSubmit);
    }

    const dateHelper = $("date-helper");
    if (dateHelper) {
      dateHelper.addEventListener("change", handleDateHelperChange);
    }

    const holidayEl = $("holiday");
    if (holidayEl) {
      holidayEl.addEventListener("change", () => {
        if (holidayEl.value === "1") {
          $("workingday").value = "0";
        }
      });
    }

    Object.keys(UCI_SCALES).forEach((field) => {
      const el = $(field);
      if (el) {
        el.addEventListener("input", updateNormalizedPreviews);
        el.addEventListener("change", updateNormalizedPreviews);
      }
    });

    document.querySelectorAll(".btn-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyPreset(btn.getAttribute("data-preset"), btn);
      });
    });

    const refreshBtn = $("refresh-telemetry-btn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", () => {
        clearBanner($("telemetry-error-banner"));
        fetchHealth();
        fetchModelInfo();
        fetchMetrics();
      });
    }

    const copyBtn = $("copy-sha-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", handleCopySha);
    }

    initChartFallbacks();
    updateNormalizedPreviews();
    fetchHealth();
    fetchModelInfo();
    fetchMetrics();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
