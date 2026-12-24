(function () {
  "use strict";

  // ---------- tiny DOM helpers (text-only, no innerHTML) ----------

  function byId(id) {
    return document.getElementById(id);
  }

  function setText(id, value) {
    const node = byId(id);
    if (node) node.textContent = value == null ? "" : String(value);
  }

  function setHidden(id, hidden) {
    const node = byId(id);
    if (node) node.hidden = !!hidden;
  }

  function makeEl(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function numValue(id, fallback) {
    const node = byId(id);
    if (!node) return fallback;
    if (node.value === "" || node.value == null) return fallback;
    const value = Number(node.value);
    return Number.isFinite(value) ? value : fallback;
  }

  function fmt(value, digits) {
    if (value == null || value === "") return "—";
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    return number.toFixed(digits == null ? 2 : digits);
  }

  function fmtAny(value, digits) {
    if (value == null) return "—";
    if (typeof value === "number") {
      return Number.isFinite(value) ? value.toFixed(digits == null ? 4 : digits) : "—";
    }
    if (typeof value === "boolean") return value ? "true" : "false";
    if (typeof value === "string") return value;
    return textOf(value);
  }

  function textOf(value) {
    if (value == null) return "";
    if (typeof value === "string") return value;
    if (typeof value === "number" || typeof value === "boolean") return String(value);
    if (Array.isArray(value)) return value.map(textOf).filter(Boolean).join("；");
    if (typeof value === "object") {
      return Object.keys(value)
        .map(function (key) { return key + "：" + textOf(value[key]); })
        .filter(Boolean)
        .join("；");
    }
    return String(value);
  }

  function listText(value) {
    if (value == null) return "";
    if (Array.isArray(value)) return value.map(String).join(", ");
    return String(value);
  }

  function pickField(obj, keys) {
    if (!obj || typeof obj !== "object") return null;
    for (let i = 0; i < keys.length; i += 1) {
      const candidate = obj[keys[i]];
      if (candidate != null) return candidate;
    }
    return null;
  }

  // ---------- toast + inline banner ----------

  let toastTimer = null;

  function toast(message) {
    const node = byId("toast");
    if (!node) return;
    node.textContent = message == null ? "" : String(message);
    node.hidden = false;
    if (toastTimer) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(function () { node.hidden = true; }, 3600);
  }

  function renderBanner(containerId, title, lines, kind) {
    const box = byId(containerId);
    if (!box) return;
    clear(box);
    box.className = "reject" + (kind === "warn" ? " warnbox" : "");
    const cleanLines = (lines || []).filter(function (line) { return line != null && line !== ""; });
    if (!title && !cleanLines.length) {
      box.hidden = true;
      return;
    }
    if (title) box.appendChild(makeEl("strong", null, title));
    for (const line of cleanLines) box.appendChild(makeEl("div", null, line));
    box.hidden = false;
  }

  function hideBanner(containerId) {
    const box = byId(containerId);
    if (!box) return;
    clear(box);
    box.hidden = true;
  }

  function setStatus(id, text, kind) {
    const node = byId(id);
    if (!node) return;
    node.textContent = text == null ? "" : String(text);
    node.className = "status" + (kind ? " " + kind : "");
  }

  // ---------- fetch helpers ----------

  async function parseResponse(response) {
    let data = null;
    try {
      data = await response.json();
    } catch (error) {
      data = null;
    }
    if (!response.ok) {
      const message = data && (data.error || data.message)
        ? String(data.error || data.message)
        : "HTTP " + response.status;
      throw new Error(message);
    }
    return data || {};
  }

  async function getJson(url) {
    let response;
    try {
      response = await fetch(url, { headers: { Accept: "application/json" } });
    } catch (error) {
      throw new Error("无法连接本机服务：" + (error && error.message ? error.message : String(error)));
    }
    return parseResponse(response);
  }

  async function postJson(url, body) {
    let response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(body || {})
      });
    } catch (error) {
      throw new Error("无法连接本机服务：" + (error && error.message ? error.message : String(error)));
    }
    return parseResponse(response);
  }

  // ---------- state ----------

  const state = {
    info: null,
    liquids: {},
    /** @type {null | { bond?: number, radius_px?: number, apex?: number }} */
    syntheticTrust: null,
    file: null,
    sfeRows: []
  };

  // ---------- tabs ----------

  const TABS = [
    { button: "tabIft", panel: "panelIft" },
    { button: "tabSfe", panel: "panelSfe" },
    { button: "tabUq", panel: "panelUq" }
  ];

  function selectTab(buttonId) {
    for (const tab of TABS) {
      const active = tab.button === buttonId;
      const btn = byId(tab.button);
      if (btn) {
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      }
      const panel = byId(tab.panel);
      if (panel) panel.hidden = !active;
    }
  }

  function initTabs() {
    for (const tab of TABS) {
      const btn = byId(tab.button);
      if (!btn) continue;
      btn.addEventListener("click", function () { selectTab(tab.button); });
    }
  }

  // ---------- /api/science/info ----------

  async function loadInfo() {
    try {
      const info = await getJson("/api/science/info");
      state.info = info;
      const version = info && info.drop3d_version ? String(info.drop3d_version) : "未知";
      const srText = info && info.sr_available ? "SR 可用" : "SR 不可用";
      const badge = byId("coreInfo");
      if (badge) {
        badge.textContent = "Drop-3D " + version + " · " + srText;
        badge.className = "badge " + (info && info.sr_available ? "ok" : "warn");
      }
      populateDensityPresets(info && info.density_presets);
      populateLiquids(info && info.probe_liquids);
      initSfeRows();
    } catch (error) {
      const badge = byId("coreInfo");
      if (badge) {
        badge.textContent = "核心信息不可用";
        badge.className = "badge bad";
      }
      toast("读取科学核心信息失败：" + error.message);
    }
  }

  function populateDensityPresets(presets) {
    const sel = byId("densityPreset");
    if (!sel) return;
    clear(sel);
    const placeholder = makeEl("option", null, "自定义（手动填写 Δρ）");
    placeholder.value = "";
    sel.appendChild(placeholder);
    if (presets && typeof presets === "object") {
      for (const key of Object.keys(presets)) {
        const item = presets[key] || {};
        const label = key + " · " + fmt(item.density, 3) + (item.source ? " · " + item.source : "");
        const option = makeEl("option", null, label);
        option.value = key;
        sel.appendChild(option);
      }
    }
    sel.addEventListener("change", function () {
      const item = presets && presets[sel.value];
      const input = byId("iftDeltaRho");
      if (item && item.density != null && input) input.value = String(item.density);
    });
  }

  function populateLiquids(probeLiquids) {
    state.liquids = {};
    if (probeLiquids && typeof probeLiquids === "object") {
      for (const key of Object.keys(probeLiquids)) {
        const item = probeLiquids[key];
        if (item && typeof item === "object") state.liquids[key] = item;
      }
    }
  }

  // ---------- IFT tab: calibration toggle ----------

  function setCalibMode(needle) {
    const needleBtn = byId("calibNeedle");
    const directBtn = byId("calibDirect");
    if (needleBtn) {
      needleBtn.classList.toggle("active", needle);
      needleBtn.setAttribute("aria-pressed", needle ? "true" : "false");
    }
    if (directBtn) {
      directBtn.classList.toggle("active", !needle);
      directBtn.setAttribute("aria-pressed", needle ? "false" : "true");
    }
    setHidden("calibNeedleBox", !needle);
    setHidden("calibDirectBox", needle);
  }

  function initCalibration() {
    const needleBtn = byId("calibNeedle");
    const directBtn = byId("calibDirect");
    if (needleBtn) needleBtn.addEventListener("click", function () { setCalibMode(true); });
    if (directBtn) directBtn.addEventListener("click", function () { setCalibMode(false); });
    setCalibMode(true);
  }

  function resetIftDefaults() {
    const values = {
      densityPreset: "",
      iftDeltaRho: "998.2",
      needleDia: "1.5",
      needlePx: "60",
      pxSize: "0.025",
      iftGravity: "9.80665",
      iftUScale: "1",
      iftUDeltaRho: "0.5"
    };
    for (const id of Object.keys(values)) {
      const node = byId(id);
      if (node) node.value = values[id];
    }
    setCalibMode(true);
    toast("已恢复默认参数");
  }

  function describeSize(size) {
    if (size == null) return "";
    if (Array.isArray(size) && size.length >= 2) return size[0] + " × " + size[1] + " px";
    if (typeof size === "string") return size;
    if (typeof size === "object") {
      if (size.width != null && size.height != null) return size.width + " × " + size.height + " px";
      if (size.w != null && size.h != null) return size.w + " × " + size.h + " px";
      return textOf(size);
    }
    return String(size);
  }

  function showIftImage(dataUrl) {
    const img = byId("iftImage");
    if (!img || !dataUrl) return;
    img.src = dataUrl;
    img.hidden = false;
    setHidden("iftEmpty", true);
  }

  // ---------- IFT tab: synthetic sample + upload ----------

  async function loadSyntheticSample() {
    setStatus("iftQuality", "生成合成示例…", "review");
    try {
      const res = await postJson("/api/science/pendant/sample", {});
      if (!res || res.ok === false) throw new Error((res && res.error) || "生成合成示例失败");
      state.file = null;
      state.syntheticTrust = res.truth && typeof res.truth === "object" ? res.truth : null;
      if (res.image) showIftImage(String(res.image));
      setHidden("iftSynthTag", false);
      const truth = state.syntheticTrust || {};
      const apexText = Array.isArray(truth.apex) && truth.apex.length >= 2
        ? "(" + fmt(truth.apex[0], 1) + ", " + fmt(truth.apex[1], 1) + ")"
        : (truth.apex != null ? fmt(truth.apex, 2) : "");
      setText(
        "iftTruth",
        "合成真值：Bo " + fmt(truth.bond, 3) + " · R0 " + fmt(truth.radius_px, 2) + " px" +
          (apexText ? " · apex " + apexText : "")
      );
      setText(
        "iftSize",
        res.width != null && res.height != null
          ? "合成图像 " + res.width + " × " + res.height + " px"
          : "合成悬滴示例"
      );
      setStatus("iftQuality", "已载入合成示例", "review");
    } catch (error) {
      setStatus("iftQuality", "示例载入失败", "bad");
      toast("载入合成悬滴示例失败：" + error.message);
    }
  }

  function initUpload() {
    const uploadBtn = byId("iftUpload");
    const fileInput = byId("iftFile");
    if (uploadBtn && fileInput) {
      uploadBtn.addEventListener("click", function () { fileInput.click(); });
      fileInput.addEventListener("change", function () {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        state.file = file;
        state.syntheticTrust = null;
        setHidden("iftSynthTag", true);
        setText("iftTruth", "");
        const reader = new FileReader();
        reader.onload = function () {
          showIftImage(String(reader.result));
        };
        reader.onerror = function () { toast("读取图像失败"); };
        reader.readAsDataURL(file);
        const kb = Math.max(1, Math.round(file.size / 1024));
        setText("iftSize", file.name + " · " + kb + " KB");
        setStatus("iftQuality", "已导入图像，待测量", "review");
      });
    }
  }

  // ---------- IFT tab: measurement ----------

  function calibratedPxSize() {
    const needleMode = byId("calibNeedle") && byId("calibNeedle").classList.contains("active");
    if (needleMode) {
      const dia = numValue("needleDia", NaN);
      const px = numValue("needlePx", NaN);
      if (Number.isFinite(dia) && Number.isFinite(px) && dia > 0 && px > 0) return dia / px;
      return null;
    }
    const direct = numValue("pxSize", NaN);
    return Number.isFinite(direct) && direct > 0 ? direct : null;
  }

  function buildIftParams() {
    const needleMode = byId("calibNeedle") && byId("calibNeedle").classList.contains("active");
    const params = {
      delta_rho: numValue("iftDeltaRho", null),
      gravity_m_s2: numValue("iftGravity", null),
      u_px_size_frac: numValue("iftUScale", null),
      u_delta_rho: numValue("iftUDeltaRho", null),
      u_radius_px: 0.5,
      u_bond: 0.01,
      needleMode: needleMode,
      needle_diameter_mm: numValue("needleDia", null),
      needle_px: numValue("needlePx", null),
      px_size_mm: calibratedPxSize()
    };
    if (params.u_px_size_frac != null) params.u_px_size_frac = params.u_px_size_frac / 100;
    if (params.delta_rho == null || params.gravity_m_s2 == null) {
      throw new Error("请填写有效的 Δρ 与重力加速度");
    }
    if (needleMode) {
      if (params.needle_diameter_mm == null || params.needle_px == null || params.needle_diameter_mm <= 0 || params.needle_px <= 0) {
        throw new Error("请填写有效的针外径与针像素宽");
      }
    } else if (params.px_size_mm == null) {
      throw new Error("请填写有效的比例尺 (mm/px)");
    }
    return params;
  }

  async function runIft() {
    hideBanner("iftReject");
    let params;
    try {
      params = buildIftParams();
    } catch (error) {
      renderBanner("iftReject", "参数无效", [error.message]);
      return;
    }
    if (!state.file && !state.syntheticTrust) {
      toast("请先导入悬滴图像，或载入合成悬滴示例");
      return;
    }

    const runBtn = byId("iftRun");
    if (runBtn) runBtn.disabled = true;
    setStatus("iftQuality", "测量中…", "review");
    try {
      let res;
      if (state.file) {
        const form = new FormData();
        form.append("file", state.file);
        form.append("delta_rho", String(params.delta_rho));
        if (params.needleMode) {
          form.append("needle_diameter_mm", String(params.needle_diameter_mm));
          form.append("needle_px", String(params.needle_px));
        } else {
          form.append("px_size_mm", String(params.px_size_mm));
        }
        form.append("gravity_m_s2", String(params.gravity_m_s2));
        if (params.u_px_size_frac != null) form.append("u_px_size_frac", String(params.u_px_size_frac));
        if (params.u_delta_rho != null) form.append("u_delta_rho", String(params.u_delta_rho));
        form.append("u_radius_px", String(params.u_radius_px));
        form.append("u_bond", String(params.u_bond));
        let response;
        try {
          response = await fetch("/api/science/pendant", { method: "POST", body: form });
        } catch (error) {
          throw new Error("无法连接本机服务：" + (error && error.message ? error.message : String(error)));
        }
        res = await parseResponse(response);
      } else {
        const truth = state.syntheticTrust || {};
        const body = {
          synthetic: true,
          bond: truth.bond != null ? truth.bond : 0.35,
          radius_px: truth.radius_px != null ? truth.radius_px : 130,
          delta_rho: params.delta_rho,
          px_size_mm: params.px_size_mm != null ? params.px_size_mm : 0.00714,
          gravity_m_s2: params.gravity_m_s2
        };
        if (params.u_px_size_frac != null) body.u_px_size_frac = params.u_px_size_frac;
        if (params.u_delta_rho != null) body.u_delta_rho = params.u_delta_rho;
        body.u_radius_px = params.u_radius_px;
        body.u_bond = params.u_bond;
        res = await postJson("/api/science/pendant", body);
      }
      renderIftResult(res);
    } catch (error) {
      setStatus("iftQuality", "测量失败", "bad");
      renderBanner("iftReject", "测量失败", [error.message]);
    } finally {
      if (runBtn) runBtn.disabled = false;
    }
  }

  function renderChecks(checks) {
    const host = byId("iftGatesBody");
    if (!host) return;
    clear(host);
    if (!checks || !checks.length) {
      host.appendChild(makeEl("p", "hint", "本次结果未返回有效性门控明细。"));
      return;
    }
    const wrap = makeEl("div", "tablewrap");
    const table = makeEl("table", "tbl");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    const headers = ["门控项", "通过", "实测值", "阈值", "说明", "依据 / 代码", "级别"];
    for (const header of headers) headRow.appendChild(makeEl("th", null, header));
    thead.appendChild(headRow);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    for (const check of checks) {
      const tr = document.createElement("tr");
      tr.appendChild(makeEl("td", null, check.name != null ? check.name : "—"));
      const passedCell = document.createElement("td");
      if (check.passed == null) {
        passedCell.appendChild(makeEl("span", "badge", "—"));
      } else {
        passedCell.appendChild(makeEl("span", "badge " + (check.passed ? "ok" : "bad"), check.passed ? "通过" : "未通过"));
      }
      tr.appendChild(passedCell);
      tr.appendChild(makeEl("td", "r", fmtAny(check.value, 4)));
      tr.appendChild(makeEl("td", "r", fmtAny(check.threshold, 4)));
      const msg = check.message != null ? check.message : check.detail;
      tr.appendChild(makeEl("td", "wrap", msg != null ? String(msg) : "—"));
      const prov = check.code != null ? check.code : check.provenance;
      tr.appendChild(makeEl("td", "wrap", prov != null ? String(prov) : "—"));
      tr.appendChild(makeEl("td", null, check.severity != null ? String(check.severity) : "—"));
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    host.appendChild(wrap);
  }

  function renderIftResult(res) {
    const validity = res && res.validity && typeof res.validity === "object" ? res.validity : null;
    const fit = res && res.fit && typeof res.fit === "object" ? res.fit : {};
    const unc = res && res.uncertainty && typeof res.uncertainty === "object" ? res.uncertainty : null;
    const publishable = !!(res && res.ok && validity && validity.ok && res.gamma_mN_m != null);

    if (res && res.preview) showIftImage(String(res.preview));
    if (res && res.is_synthetic) setHidden("iftSynthTag", false);
    if (res && res.image_size != null) {
      const sizeText = describeSize(res.image_size);
      if (sizeText) setText("iftSize", "图像 " + sizeText);
    }

    setStatus("iftQuality", publishable ? "有效 · 已发布" : "已拒绝", publishable ? "ok" : "bad");
    setText("iftGamma", publishable ? fmt(res.gamma_mN_m, 2) : "—");

    // GUM / MC interval
    let intervalText = "—";
    let relativeText = "—";
    let uncNote = "";
    if (publishable && unc) {
      const reported = unc.reported_interval && typeof unc.reported_interval === "object" ? unc.reported_interval : null;
      const lo = reported && reported.lo != null ? reported.lo : unc.lo;
      const hi = reported && reported.hi != null ? reported.hi : unc.hi;
      if (lo != null && hi != null) intervalText = "[" + fmt(lo, 2) + ", " + fmt(hi, 2) + "]";
      const rel = unc.relative;
      if (typeof rel === "number" && Number.isFinite(rel)) {
        const pct = rel <= 1 ? rel * 100 : rel;
        relativeText = fmt(pct, 2) + "%";
      }
      const parts = [];
      if (unc.method) parts.push("方法：" + String(unc.method));
      if (unc.k != null) parts.push("k = " + fmt(unc.k, 2));
      if (reported && reported.source) parts.push("区间来源：" + String(reported.source));
      if (unc.warnings && unc.warnings.length) parts.push("提示：" + listText(unc.warnings));
      if (unc.gum_interval_refused) parts.push("GUM 区间被拒绝，已改用蒙特卡洛区间。");
      uncNote = parts.join(" · ");
    }
    setText("iftInterval", intervalText);
    setText("iftRelative", relativeText);
    const uncNoteNode = byId("iftUncNote");
    if (uncNoteNode) {
      uncNoteNode.textContent = uncNote;
      uncNoteNode.hidden = !uncNote;
    }

    // fit diagnostics
    setText("iftBo", fmtAny(fit.bond, 4));
    setText("iftR0", fmtAny(fit.radius_px, 2));
    setText("iftRms", fmtAny(fit.rms_px, 3));
    setText("iftPs", fmtAny(fit.shape_parameter, 4));
    const fitApexText = fit.apex_x != null && fit.apex_y != null
      ? "(" + fmt(fit.apex_x, 1) + ", " + fmt(fit.apex_y, 1) + ")"
      : (fit.apex != null ? fmtAny(fit.apex, 2) : null);
    setText(
      "iftApex",
      fitApexText != null || fit.n_points != null
        ? (fitApexText != null ? fitApexText : "—") + " / " + fmtAny(fit.n_points, 0)
        : "—"
    );

    renderChecks(validity ? validity.checks : null);
    const details = byId("iftGates");
    if (details) details.open = !publishable;

    if (!publishable) {
      const lines = [];
      if (res && res.error) lines.push("错误：" + String(res.error));
      if (res && res.error_codes && listText(res.error_codes)) lines.push("错误代码：" + listText(res.error_codes));
      const reliability = (res && res.reliability_class) || (validity && validity.reliability_class);
      if (reliability) lines.push("可靠度分级：" + String(reliability));
      if (validity && validity.verdict) lines.push("判定：" + textOf(validity.verdict));
      if (validity && validity.reason) lines.push("原因：" + textOf(validity.reason));
      if (validity && validity.error_codes && listText(validity.error_codes)) {
        lines.push("门控错误代码：" + listText(validity.error_codes));
      }
      if (res && res.validity_text) lines.push(String(res.validity_text));
      if (fit && fit.ok === false) {
        lines.push("拟合诊断：" + (fit.error ? String(fit.error) : "未收敛") + (fit.error_code ? " (" + String(fit.error_code) + ")" : ""));
      }
      if (!lines.length) lines.push("本次结果未通过有效性门控，不发布数值。");
      renderBanner("iftReject", res && res.ok === false ? "测量已拒绝" : "有效性门控未通过，未发布 γ", lines);
    } else {
      hideBanner("iftReject");
    }
  }

  // ---------- SFE tab ----------

  function liquidSummary(key) {
    const item = state.liquids[key];
    if (!item) return "—";
    const parts = [];
    if (item.total != null) parts.push("γ " + fmt(item.total, 1));
    if (item.disp != null) parts.push("d " + fmt(item.disp, 1));
    if (item.polar != null) parts.push("p " + fmt(item.polar, 1));
    if (item.acid != null || item.base != null) {
      parts.push("酸/基 " + fmt(item.acid, 2) + "/" + fmt(item.base, 2));
    }
    if (item.lw != null) parts.push("LW " + fmt(item.lw, 1));
    return parts.join(" · ") || "—";
  }

  function liquidSource(key) {
    const item = state.liquids[key];
    if (!item) return "";
    const parts = [];
    if (item.source) parts.push(String(item.source));
    if (item.is_apolar) parts.push("非极性");
    return parts.join(" · ");
  }

  function findLiquidKey(exactKey, hints) {
    const keys = Object.keys(state.liquids);
    if (keys.indexOf(exactKey) >= 0) return exactKey;
    for (const key of keys) {
      const item = state.liquids[key] || {};
      const haystack = (String(item.name || "") + " " + key).toLowerCase();
      for (const hint of hints) {
        if (haystack.indexOf(hint.toLowerCase()) >= 0) return key;
      }
    }
    return null;
  }

  function initSfeRows() {
    const keys = Object.keys(state.liquids);
    state.sfeRows = [];
    const defaults = [
      ["water", ["水", "water"]],
      ["diiodomethane", ["二碘甲烷", "diiodomethane"]],
      ["ethylene_glycol", ["乙二醇", "ethylene glycol"]]
    ];
    for (const def of defaults) {
      const key = findLiquidKey(def[0], def[1]);
      if (key) state.sfeRows.push({ key: key, angle: "" });
    }
    if (!state.sfeRows.length) {
      for (const key of keys.slice(0, 3)) state.sfeRows.push({ key: key, angle: "" });
    }
    renderSfeRows();
  }

  function renderSfeRows() {
    const tbody = byId("sfeRows");
    if (!tbody) return;
    clear(tbody);
    const keys = Object.keys(state.liquids);

    state.sfeRows.forEach(function (row, index) {
      const tr = document.createElement("tr");

      // liquid select
      const tdSel = document.createElement("td");
      const sel = makeEl("select", "inp");
      sel.setAttribute("aria-label", "探针液体");
      for (const key of keys) {
        const item = state.liquids[key] || {};
        const option = makeEl("option", null, item.name ? String(item.name) : key);
        option.value = key;
        sel.appendChild(option);
      }
      if (row.key && keys.indexOf(row.key) >= 0) {
        sel.value = row.key;
      } else if (keys.length) {
        row.key = keys[0];
        sel.value = keys[0];
      }
      sel.addEventListener("change", function () {
        row.key = sel.value;
        renderSfeRows();
      });
      tdSel.appendChild(sel);
      tr.appendChild(tdSel);

      // literature params
      const tdParam = makeEl("td", "wrap", liquidSummary(row.key));
      if (row.key) tdParam.title = liquidSource(row.key);
      tr.appendChild(tdParam);

      // angle input
      const tdAngle = document.createElement("td");
      const angleInput = makeEl("input", "inp");
      angleInput.type = "number";
      angleInput.step = "any";
      angleInput.value = row.angle == null ? "" : String(row.angle);
      angleInput.setAttribute("aria-label", "接触角 (度)");
      angleInput.addEventListener("input", function () { row.angle = angleInput.value; });
      tdAngle.appendChild(angleInput);
      tr.appendChild(tdAngle);

      // remove
      const tdRemove = document.createElement("td");
      const removeBtn = makeEl("button", "white small", "移除");
      removeBtn.type = "button";
      removeBtn.addEventListener("click", function () {
        state.sfeRows.splice(index, 1);
        renderSfeRows();
      });
      tdRemove.appendChild(removeBtn);
      tr.appendChild(tdRemove);

      tbody.appendChild(tr);
    });

    setText("sfeCount", state.sfeRows.length + " 行");
  }

  function addSfeRow() {
    const keys = Object.keys(state.liquids);
    if (!keys.length) {
      toast("尚未读取到探针液体列表");
      return;
    }
    const used = state.sfeRows.map(function (row) { return row.key; });
    let key = null;
    for (const candidate of keys) {
      if (used.indexOf(candidate) < 0) { key = candidate; break; }
    }
    if (!key) key = keys[0];
    state.sfeRows.push({ key: key, angle: "" });
    renderSfeRows();
  }

  function fillSfeExample() {
    const examples = [
      { key: "water", angle: 75, hints: ["水", "water"] },
      { key: "diiodomethane", angle: 45, hints: ["二碘甲烷", "diiodomethane"] },
      { key: "ethylene_glycol", angle: 52, hints: ["乙二醇", "ethylene glycol"] }
    ];
    let filled = 0;
    let missing = 0;
    for (const example of examples) {
      const key = findLiquidKey(example.key, example.hints);
      if (!key) { missing += 1; continue; }
      let row = null;
      for (const candidate of state.sfeRows) {
        if (candidate.key === key) { row = candidate; break; }
      }
      if (!row) {
        row = { key: key, angle: "" };
        state.sfeRows.push(row);
      }
      row.angle = String(example.angle);
      filled += 1;
    }
    renderSfeRows();
    if (!filled) {
      toast("当前探针液体列表缺少示例液体，请手动填写角度");
    } else if (missing) {
      toast("已填入 " + filled + " 个示例角度（另有 " + missing + " 种液体不可用）");
    } else {
      toast("已填入示例角度（示例数值，非实测）");
    }
  }

  async function runSfe() {
    hideBanner("sfeError");
    const angles = [];
    const liquids = [];
    for (const row of state.sfeRows) {
      if (!row.key || row.angle === "" || row.angle == null) continue;
      const angle = Number(row.angle);
      if (!Number.isFinite(angle)) continue;
      liquids.push(row.key);
      angles.push(angle);
    }
    if (liquids.length < 2) {
      renderBanner("sfeError", "输入不足", ["至少需要 2 个有效液体与对应接触角。"]);
      setStatus("sfeStatus", "等待计算", "review");
      return;
    }
    const runBtn = byId("sfeRun");
    if (runBtn) runBtn.disabled = true;
    setStatus("sfeStatus", "计算中…", "review");
    try {
      const res = await postJson("/api/science/sfe", { angles: angles, liquids: liquids });
      if (!res || res.ok === false) throw new Error((res && res.error) || "表面自由能计算失败");
      renderSfeResult(res);
    } catch (error) {
      setStatus("sfeStatus", "计算失败", "bad");
      renderBanner("sfeError", "计算失败", [error.message]);
    } finally {
      if (runBtn) runBtn.disabled = false;
    }
  }

  function describeSpread(spread) {
    if (spread == null) return null;
    if (typeof spread === "number") {
      return { value: fmt(spread, 2) + " mN/m", note: "", pairs: [] };
    }
    if (typeof spread !== "object") {
      return { value: String(spread), note: "", pairs: [] };
    }
    const primaryKeys = ["range", "spread", "span", "width", "max_minus_min", "value"];
    const pairs = [];
    let primary = null;
    for (const key of Object.keys(spread)) {
      const value = spread[key];
      if (value == null) continue;
      if (typeof value === "number" || typeof value === "string") {
        pairs.push([key, typeof value === "number" ? fmt(value, 2) : String(value)]);
        if (primary == null && primaryKeys.indexOf(key) >= 0) primary = value;
      }
    }
    const valueText = primary != null
      ? (typeof primary === "number" ? fmt(primary, 2) + " mN/m" : String(primary))
      : "—";
    return { value: valueText, note: typeof spread.note === "string" ? spread.note : "", pairs: pairs };
  }

  function renderSfeResult(res) {
    const models = res && res.models && typeof res.models === "object" ? res.models : {};
    const tbody = byId("sfeModels");
    if (tbody) {
      clear(tbody);
      const order = ["owrk", "wu", "van oss-good", "fowkes", "zisman"];
      const keys = Object.keys(models).filter(function (key) {
        return key.charAt(0) !== "_" && key !== "metadata";
      });
      keys.sort(function (a, b) {
        const ia = order.indexOf(a.toLowerCase());
        const ib = order.indexOf(b.toLowerCase());
        if (ia < 0 && ib < 0) return a < b ? -1 : 1;
        if (ia < 0) return 1;
        if (ib < 0) return -1;
        return ia - ib;
      });
      for (const key of keys) {
        const entry = models[key];
        const tr = document.createElement("tr");
        tr.appendChild(makeEl("td", null, (entry && entry.model) || key));
        if (entry && typeof entry === "object" && entry.ok !== false) {
          tr.appendChild(makeEl("td", "r", fmt(entry.total, 2)));
          tr.appendChild(makeEl("td", "r", fmt(entry.dispersive, 2)));
          tr.appendChild(makeEl("td", "r", fmt(entry.polar, 2)));
          tr.appendChild(makeEl("td", "r", fmt(entry.acid, 2)));
          tr.appendChild(makeEl("td", "r", fmt(entry.base, 2)));
          tr.appendChild(makeEl("td", "r", fmt(entry.rms_deg, 2)));
          const noteParts = [];
          if (entry.n_liquids != null) noteParts.push(entry.n_liquids + " 种液体");
          if (entry.warnings && entry.warnings.length) noteParts.push(listText(entry.warnings));
          if (entry.error) noteParts.push(String(entry.error));
          tr.appendChild(makeEl("td", "wrap", noteParts.join(" · ") || "—"));
        } else {
          for (let i = 0; i < 6; i += 1) tr.appendChild(makeEl("td", "r", "—"));
          const errorText = entry && entry.error ? String(entry.error) : "无结果";
          tr.appendChild(makeEl("td", "wrap", errorText));
        }
        tbody.appendChild(tr);
      }
      if (!keys.length) {
        const tr = document.createElement("tr");
        const td = makeEl("td", "wrap", "接口未返回模型结果");
        td.colSpan = 8;
        tr.appendChild(td);
        tbody.appendChild(tr);
      }
    }

    const spreadBox = byId("sfeSpread");
    const spread = describeSpread(res ? res.spread : null);
    if (spread && spreadBox) {
      setText("sfeSpreadValue", spread.value);
      setText("sfeSpreadNote", spread.note || "不同表面能模型给出不同 γ_total，模型间差异可用于判断结果敏感度。");
      const facts = byId("sfeSpreadFacts");
      if (facts) {
        clear(facts);
        for (const pair of spread.pairs) {
          const row = document.createElement("div");
          row.appendChild(document.createTextNode(pair[0] + " "));
          row.appendChild(makeEl("b", null, pair[1]));
          facts.appendChild(row);
        }
      }
      spreadBox.hidden = false;
    } else if (spreadBox) {
      spreadBox.hidden = true;
    }

    const advisory = byId("sfeRecommended");
    if (advisory) {
      clear(advisory);
      const rec = res ? res.recommended : null;
      if (rec == null || rec === "") {
        advisory.hidden = true;
      } else {
        advisory.appendChild(makeEl("h4", null, "推荐与建议"));
        if (typeof rec === "string") {
          advisory.appendChild(makeEl("p", null, rec));
        } else if (typeof rec === "object") {
          for (const key of Object.keys(rec)) {
            advisory.appendChild(makeEl("p", null, key + "：" + textOf(rec[key])));
          }
        } else {
          advisory.appendChild(makeEl("p", null, String(rec)));
        }
        advisory.hidden = false;
      }
    }

    setStatus("sfeStatus", "计算完成", "ok");
  }

  // ---------- UQ tab: uncertainty ----------

  function renderContributions(container, contributions) {
    if (!container) return;
    clear(container);
    let rows = [];
    if (Array.isArray(contributions)) {
      rows = contributions;
    } else if (contributions && typeof contributions === "object") {
      for (const key of Object.keys(contributions)) {
        const value = contributions[key];
        if (value && typeof value === "object") {
          rows.push(Object.assign({ name: key }, value));
        } else {
          rows.push({ name: key, value: value });
        }
      }
    }
    if (!rows.length) {
      const tr = document.createElement("tr");
      const td = makeEl("td", "wrap", "接口未返回贡献明细");
      td.colSpan = 2;
      tr.appendChild(td);
      container.appendChild(tr);
      return;
    }
    for (const row of rows) {
      const tr = document.createElement("tr");
      const name = pickField(row, ["name", "label", "source", "key", "term"]);
      tr.appendChild(makeEl("td", null, name != null ? String(name) : "—"));
      const detailParts = [];
      for (const key of Object.keys(row)) {
        if (key === "name" || key === "label" || key === "source" || key === "key" || key === "term") continue;
        const value = row[key];
        if (value == null) continue;
        if (key === "value" && typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1) {
          detailParts.push(fmt(value * 100, 1) + "% (" + fmtAny(value, 4) + ")");
        } else {
          detailParts.push(key + " " + fmtAny(value, 4));
        }
      }
      tr.appendChild(makeEl("td", "wrap", detailParts.join(" · ") || "—"));
      container.appendChild(tr);
    }
  }

  async function runUq() {
    hideBanner("uqError");
    const runBtn = byId("uqRun");
    if (runBtn) runBtn.disabled = true;
    setStatus("uqStatus", "计算中…", "review");
    try {
      const body = {
        delta_rho: numValue("uqDeltaRho", null),
        radius_px: numValue("uqRadiusPx", null),
        px_size_mm: numValue("uqPxSize", null),
        bond: numValue("uqBond", null),
        k: numValue("uqK", null),
        gravity_m_s2: numValue("uqGravity", null),
        u_delta_rho_frac: numValue("uqUDeltaRhoPct", null),
        u_radius_frac: numValue("uqURadiusPct", null),
        u_px_size_frac: numValue("uqUPxPct", null),
        u_bond_frac: numValue("uqUBondPct", null),
        u_gravity_frac: numValue("uqUGravityPct", null),
        monte_carlo: !!(byId("uqMc") && byId("uqMc").checked),
        mc_draws: numValue("uqNSamples", null),
        n_samples: numValue("uqNSamples", null)
      };
      const fracKeys = ["u_delta_rho_frac", "u_radius_frac", "u_px_size_frac", "u_bond_frac", "u_gravity_frac"];
      for (const key of fracKeys) {
        if (body[key] != null) body[key] = body[key] / 100;
      }
      const res = await postJson("/api/science/uncertainty", body);
      if (!res || res.ok === false) throw new Error((res && res.error) || "不确定度计算失败");
      renderUqResult(res);
    } catch (error) {
      setStatus("uqStatus", "计算失败", "bad");
      renderBanner("uqError", "计算失败", [error.message]);
    } finally {
      if (runBtn) runBtn.disabled = false;
    }
  }

  function renderUqResult(res) {
    const gum = res && res.gum && typeof res.gum === "object" ? res.gum : null;
    const mc = res && res.monte_carlo != null ? res.monte_carlo : null;

    const value = pickField(gum, ["value", "gamma", "gamma_mN_m", "mean"]);
    const std = pickField(gum, ["std", "u_c", "uc", "combined_std", "standard_uncertainty"]);
    const k = pickField(gum, ["k", "coverage_factor"]);
    let expanded = pickField(gum, ["expanded", "U", "expanded_uncertainty", "U_expanded", "half_width"]);
    if (expanded == null && std != null && k != null) {
      const numericStd = Number(std);
      const numericK = Number(k);
      if (Number.isFinite(numericStd) && Number.isFinite(numericK)) expanded = numericStd * numericK;
    }
    const relative = pickField(gum, ["relative", "relative_uncertainty", "rel"]);

    setText(
      "uqGumValue",
      value != null ? fmt(value, 2) + " ± " + fmt(expanded, 2) : expanded != null ? "± " + fmt(expanded, 2) : "—"
    );
    let relativeText = "—";
    if (typeof relative === "number" && Number.isFinite(relative)) {
      const pct = relative <= 1 ? relative * 100 : relative;
      relativeText = fmt(pct, 2) + "%";
    }
    setText("uqGumRel", relativeText);
    setText("uqGumK", fmtAny(k, 2));
    setText("uqGumStd", fmtAny(std, 4));

    renderContributions(byId("uqContrib"), gum ? gum.contributions : null);

    const mcHost = byId("uqMcFacts");
    if (mcHost) {
      clear(mcHost);
      if (mc === false || mc == null) {
        mcHost.appendChild(makeEl("div", null, "未启用 Monte Carlo 对照"));
      } else if (typeof mc === "object") {
        const mcMean = pickField(mc, ["value", "mean", "gamma", "median", "gamma_mN_m"]);
        const mcStd = pickField(mc, ["std", "sd", "standard_deviation"]);
        const mcK = pickField(mc, ["k", "coverage_factor"]);
        const mcN = pickField(mc, ["n_samples", "n", "samples"]);
        let mcLo = pickField(mc, ["lo", "low", "lower", "p2_5"]);
        let mcHi = pickField(mc, ["hi", "high", "upper", "p97_5"]);
        const mcInterval = pickField(mc, ["interval", "reported_interval"]);
        if (mcInterval && typeof mcInterval === "object") {
          if (mcLo == null && mcInterval.lo != null) mcLo = mcInterval.lo;
          if (mcHi == null && mcInterval.hi != null) mcHi = mcInterval.hi;
        }
        const addRow = function (label, valueText) {
          const row = document.createElement("div");
          row.appendChild(document.createTextNode(label + " "));
          row.appendChild(makeEl("b", null, valueText));
          mcHost.appendChild(row);
        };
        if (mcMean != null) addRow("均值", fmt(mcMean, 2) + " mN/m");
        if (mcStd != null) addRow("标准差", fmt(mcStd, 4) + " mN/m");
        if (mcLo != null && mcHi != null) addRow("区间", "[" + fmt(mcLo, 2) + ", " + fmt(mcHi, 2) + "] mN/m");
        if (mcK != null) addRow("k", fmtAny(mcK, 2));
        if (mcN != null) addRow("样本数", fmtAny(mcN, 0));
        const mcWarnings = mc.warnings;
        if (mcWarnings && mcWarnings.length) addRow("提示", listText(mcWarnings));
        if (!mcHost.childNodes.length) addRow("Monte Carlo", textOf(mc));
      } else {
        mcHost.appendChild(makeEl("div", null, String(mc)));
      }
    }

    const warnings = [];
    if (gum && gum.warnings && gum.warnings.length) warnings.push("GUM：" + listText(gum.warnings));
    if (mc && typeof mc === "object" && mc.warnings && mc.warnings.length) {
      warnings.push("MC：" + listText(mc.warnings));
    }
    if (warnings.length) {
      renderBanner("uqWarn", "提示", warnings, "warn");
    } else {
      hideBanner("uqWarn");
    }

    hideBanner("uqError");
    setHidden("uqResult", false);
    setStatus("uqStatus", "计算完成", "ok");
  }

  // ---------- UQ tab: dynamics hazards ----------

  function hazardSeverityMeta(severity) {
    const raw = severity == null ? "" : String(severity).toLowerCase();
    if (raw === "blocking") return { cls: "blocking", badge: "bad", label: "阻断" };
    if (raw === "serious") return { cls: "serious", badge: "warn", label: "严重" };
    if (raw === "advisory") return { cls: "advisory", badge: "info", label: "提示" };
    return { cls: "", badge: "", label: raw ? String(severity) : "提示" };
  }

  function verdictClass(verdict) {
    const text = textOf(verdict).toLowerCase();
    if (/block|reject|fail|unsafe|禁止|不可|阻止|失败/.test(text)) return "bad";
    if (/warn|caution|review|serious|注意|警告|谨慎|存疑/.test(text)) return "warn";
    return "";
  }

  async function runHazards() {
    hideBanner("hzError");
    const runBtn = byId("hzRun");
    if (runBtn) runBtn.disabled = true;
    setStatus("hzStatus", "检查中…", "review");
    try {
      const body = {
        scenario: (byId("hzScenario") && byId("hzScenario").value) || "oscillating",
        fps: numValue("hzFps", null),
        frequency_hz: numValue("hzFrequency", null),
        frames_per_cycle: numValue("hzFramesPerCycle", null),
        um_per_px: numValue("hzUmPerPx", null),
        temperature_c: numValue("hzTemp", null),
        relative_humidity_pct: numValue("hzRh", null),
        duration_s: numValue("hzDuration", null),
        drop_volume_ul: numValue("hzVolume", null),
        tilt_rate_deg_s: numValue("hzTilt", null),
        contact_line_resolved: !!(byId("hzContactLine") && byId("hzContactLine").checked),
        refilled: !!(byId("hzRefilled") && byId("hzRefilled").checked),
        axisymmetric_fit_used: !!(byId("hzAxisym") && byId("hzAxisym").checked)
      };
      const res = await postJson("/api/science/dynamics/hazards", body);
      if (!res || res.ok === false) throw new Error((res && res.error) || "风险检查失败");
      renderHazards(res);
    } catch (error) {
      setStatus("hzStatus", "检查失败", "bad");
      renderBanner("hzError", "检查失败", [error.message]);
    } finally {
      if (runBtn) runBtn.disabled = false;
    }
  }

  function renderHazards(res) {
    const verdictBox = byId("hzVerdict");
    if (verdictBox) {
      clear(verdictBox);
      const verdict = res ? res.verdict : null;
      const cls = verdictClass(verdict);
      verdictBox.className = "verdictbar" + (cls ? " " + cls : "");
      verdictBox.appendChild(makeEl("strong", null, "判定："));
      verdictBox.appendChild(document.createTextNode(" " + (textOf(verdict) || "—")));
      verdictBox.hidden = false;
    }

    const list = byId("hzList");
    if (list) {
      clear(list);
      const hazards = res && Array.isArray(res.hazards) ? res.hazards : [];
      if (!hazards.length) {
        list.appendChild(makeEl("p", "hint", "未发现风险条目。"));
      }
      for (const hazard of hazards) {
        const meta = hazardSeverityMeta(hazard && hazard.severity);
        const card = makeEl("div", "haz" + (meta.cls ? " " + meta.cls : ""));
        const title = makeEl("h4", null, hazard && hazard.name != null ? String(hazard.name) : "风险项");
        title.appendChild(makeEl("span", "badge" + (meta.badge ? " " + meta.badge : ""), meta.label));
        card.appendChild(title);
        if (hazard && hazard.message) card.appendChild(makeEl("p", null, String(hazard.message)));
        const facts = makeEl("div", "facts");
        const addFact = function (label, valueText) {
          if (valueText == null || valueText === "") return;
          const row = document.createElement("div");
          row.appendChild(document.createTextNode(label + " "));
          row.appendChild(makeEl("b", null, valueText));
          facts.appendChild(row);
        };
        if (hazard && hazard.provenance) addFact("依据", textOf(hazard.provenance));
        if (hazard && hazard.value != null) addFact("当前值", fmtAny(hazard.value, 4));
        if (hazard && hazard.threshold != null) addFact("阈值", fmtAny(hazard.threshold, 4));
        if (facts.childNodes.length) card.appendChild(facts);
        list.appendChild(card);
      }
    }

    setStatus("hzStatus", "检查完成", "ok");
  }

  // ---------- wiring + boot ----------

  function init() {
    initTabs();
    initCalibration();
    initUpload();

    const sampleBtn = byId("iftSample");
    if (sampleBtn) sampleBtn.addEventListener("click", loadSyntheticSample);
    const resetBtn = byId("iftReset");
    if (resetBtn) resetBtn.addEventListener("click", resetIftDefaults);
    const runBtn = byId("iftRun");
    if (runBtn) runBtn.addEventListener("click", runIft);

    const addBtn = byId("sfeAdd");
    if (addBtn) addBtn.addEventListener("click", addSfeRow);
    const exampleBtn = byId("sfeFillExample");
    if (exampleBtn) exampleBtn.addEventListener("click", fillSfeExample);
    const sfeRunBtn = byId("sfeRun");
    if (sfeRunBtn) sfeRunBtn.addEventListener("click", runSfe);

    const uqRunBtn = byId("uqRun");
    if (uqRunBtn) uqRunBtn.addEventListener("click", runUq);
    const hzRunBtn = byId("hzRun");
    if (hzRunBtn) hzRunBtn.addEventListener("click", runHazards);

    setStatus("iftQuality", "等待测量");
    const gatesBody = byId("iftGatesBody");
    if (gatesBody) gatesBody.appendChild(makeEl("p", "hint", "尚未测量。"));
    renderSfeRows();

    loadInfo();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
