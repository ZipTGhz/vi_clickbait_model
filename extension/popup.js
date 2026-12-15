/* Browser action popup. UI changes go through the same settings and message contract as the page. */
document.addEventListener("DOMContentLoaded", async () => {
  "use strict";
  const C = ClickbaitContract, P = ClickbaitPresentation;
  const byId = id => document.getElementById(id);
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  const backend = byId("engine-status"), backendText = byId("engine-status-text");
  const state = byId("cp-clean-score"), pageDetails = byId("cp-details"), rescan = byId("btn-rescan");
  const cleanBar = byId("clean-bar");
  const form = byId("checker-form"), title = byId("quick-title"), lead = byId("quick-lead");
  const check = byId("btn-quick-check"), result = byId("quick-result-box");
  const enabled = byId("toggle-enabled"), custom = byId("custom-threshold"), slider = byId("slider-sensitivity");
  const maskedSlider = byId("slider-sensitivity-masked");
  const slidersWrap = byId("threshold-sliders-wrap");
  const fullValEl = byId("slider-full-val"), maskedValEl = byId("slider-masked-val");
  const modePill = byId("threshold-mode-pill"), defaultHint = byId("threshold-default-hint");
  const picker = byId("model-select"), modelStatus = byId("model-status");
  const modelBadge = byId("model-badge"), loadingBar = byId("model-loading-bar");
  const modelCard = byId("model-card"), pageCard = byId("page-card");
  const recoveryActions = byId("model-recovery-actions");
  const fallbackBtn = byId("btn-fallback-default"), retryBtn = byId("btn-retry-backend");
  const inputs = {
    enabled, blurClickbait:byId("toggle-blur"), showHoverSummary:byId("toggle-hover"),
    showReadingAssistant:byId("toggle-reading-pill")
  };
  const hasExtension = Boolean(globalThis.chrome?.storage?.local && chrome.runtime?.sendMessage);
  let rawSettings = {}, stored = C.normalizeSettings();
  let requestId = 0, requested = null, pending = false, rescanning = false, healthRevision = 0;
  let session, expiry, quickEpoch, catalogHealth, summaryRevision = 0, pagePending = false;

  const pct = value => Math.round(Number(value) * 100) + "%";

  function selectTab(target, focus = false) {
    for (const tab of tabs) {
      const selected = tab === target;
      tab.setAttribute("aria-selected",String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    for (const panel of panels) {
      panel.hidden = panel.id !== target.getAttribute("aria-controls");
      panel.tabIndex = panel.hidden ? -1 : 0;
    }
    if (focus) target.focus();
  }
  for (const tab of tabs) tab.addEventListener("click",() => selectTab(tab));
  document.querySelector('[role="tablist"]').addEventListener("keydown", event => {
    const index = tabs.indexOf(document.activeElement);
    if (index < 0) return;
    const next = {ArrowLeft:(index+tabs.length-1)%tabs.length,ArrowRight:(index+1)%tabs.length,
      Home:0,End:tabs.length-1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectTab(tabs[next],true);
  });

  const send = (type,extra = {}) => hasExtension
    ? C.sendRuntime({type,...extra},type === "CHECK_BACKEND" ? 3_000 : C.predictionTimeout(stored)+7_000)
    : Promise.resolve({code:"connection",error:C.MESSAGES.connection});

  function syncLoadingIndicator() {
    const selected = C.selectedModel(catalogHealth, stored);
    const busy = pending || pagePending || rescanning;
    const isColdModel = Boolean(selected && selected.status === "not_loaded");
    if (loadingBar) loadingBar.hidden = !busy;
    if (modelCard) modelCard.classList.toggle("is-loading", busy && isColdModel);
    if (busy && isColdModel) {
      backend.classList.add("is-loading");
      modelBadge.className = "model-badge is-loading";
      modelBadge.textContent = "Đang nạp…";
      modelStatus.hidden = false;
      modelStatus.classList.remove("is-error");
      modelStatus.textContent = "Đang nạp " + selected.display_name + " từ bộ nhớ cục bộ và phân tích…";
    } else {
      backend.classList.remove("is-loading");
    }
  }

  function labelThreshold() {
    slider.disabled = maskedSlider.disabled = !custom.checked;
    if (slidersWrap) slidersWrap.hidden = !custom.checked;
    if (fullValEl) fullValEl.textContent = P.format(Number(slider.value), 2);
    if (maskedValEl) maskedValEl.textContent = P.format(Number(maskedSlider.value), 2);
    const policy = C.selectedModel(catalogHealth,stored)?.threshold_policy;
    const defFull = policy ? P.format(policy.full, 2) : "0,40";
    const defMasked = policy ? (policy.masked === null ? "chưa xác minh" : P.format(policy.masked, 2)) : "0,53";
    if (defaultHint) defaultHint.textContent = "Mặc định: " + defFull + " / " + defMasked;
    if (modePill) {
      modePill.textContent = custom.checked ? "Tùy chỉnh" : "Theo mô hình";
      modePill.classList.toggle("is-custom", custom.checked);
    }
    const outEl = byId("sensitivity-label");
    outEl.replaceChildren();
    if (custom.checked) {
      outEl.append(
        P.node("span","nowrap","Có sapo " + P.format(Number(slider.value), 2)),
        document.createTextNode(" · "),
        P.node("span","nowrap","Thiếu sapo " + P.format(Number(maskedSlider.value), 2))
      );
    } else if (policy) {
      const maskedLabel = policy.masked === null
        ? "chưa xác minh"
        : P.format(policy.masked, 2);
      outEl.append(
        P.node("span","nowrap","Có sapo " + P.format(policy.full, 2)),
        document.createTextNode(" · "),
        P.node("span","nowrap","Thiếu sapo " + maskedLabel)
      );
    } else {
      outEl.textContent = "Theo mô hình đang chọn";
    }
  }

  function renderModels() {
    const models = C.catalog(catalogHealth);
    const selected = C.selectedModel(catalogHealth,stored);
    const signature = JSON.stringify([models,selected?.id ?? stored.modelId]);
    if (picker.dataset.catalog !== signature) {
      picker.dataset.catalog = signature;
      picker.replaceChildren();
      if (!selected) {
        const option = P.node("option",null,stored.modelId === C.DEFAULT_MODEL_ID ? "Logistic Regression H d04-v2" : stored.modelId);
        option.value = stored.modelId;
        option.disabled = true;
        picker.append(option);
      }
      for (const model of models) {
        const option = P.node("option",null,model.display_name+(model.status === "unavailable" ? " · Không khả dụng" : ""));
        option.value = model.id;
        option.disabled = model.status === "unavailable";
        picker.append(option);
      }
    }
    picker.value = stored.modelId;
    picker.disabled = !models.some(model => model.status !== "unavailable");

    const showFallback = Boolean(session && (!selected || selected.status === "unavailable")
      && stored.modelId !== C.DEFAULT_MODEL_ID
      && models.some(m => m.id === C.DEFAULT_MODEL_ID && m.status !== "unavailable"));
    const hasModelErr = Boolean(session && (!selected || selected.status === "unavailable"));
    if (fallbackBtn) fallbackBtn.hidden = !showFallback;
    if (recoveryActions) recoveryActions.hidden = !hasModelErr;
    if (modelCard) modelCard.classList.toggle("is-error", hasModelErr);

    modelStatus.classList.remove("is-error");
    if (!session) {
      modelBadge.className = "model-badge";
      modelBadge.textContent = "Chờ kết nối";
      modelStatus.hidden = false;
      modelStatus.textContent = "Đang chờ xác minh danh sách mô hình từ backend local.";
    } else if (!selected) {
      modelBadge.className = "model-badge is-error";
      modelBadge.textContent = "Không khả dụng";
      modelStatus.hidden = false;
      modelStatus.classList.add("is-error");
      modelStatus.textContent = "Mô hình đã chọn không có trên backend này.";
    } else if (selected.status === "unavailable") {
      modelBadge.className = "model-badge is-error";
      modelBadge.textContent = "Không khả dụng";
      modelStatus.hidden = false;
      modelStatus.classList.add("is-error");
      modelStatus.textContent = selected.unavailable_reason || C.MESSAGES.model_unavailable;
    } else if (selected.status === "not_loaded") {
      modelBadge.className = "model-badge";
      modelBadge.textContent = "Sẽ nạp khi dùng";
      modelStatus.hidden = false;
      modelStatus.textContent = "Mô hình sẽ nạp từ bộ nhớ cục bộ ở lượt phân tích đầu tiên.";
    } else {
      modelBadge.className = "model-badge is-loaded";
      modelBadge.textContent = selected.xai_supported ? "Đã nạp · XAI" : "Đã nạp";
      modelStatus.hidden = true;
      modelStatus.textContent = "";
    }
    syncLoadingIndicator();
  }

  function applySettings() {
    for (const [key,input] of Object.entries(inputs)) input.checked = stored[key];
    custom.checked = stored.thresholdMode === "custom";
    applyThresholdValues();
    byId("link-gradio").href = stored.apiUrl;
    check.disabled = pending || !stored.enabled;
    labelThreshold();
    renderModels();
  }

  function applyThresholdValues() {
    const policy = C.selectedModel(catalogHealth,stored)?.threshold_policy;
    const profile = stored.thresholdProfiles[stored.modelId];
    const customStart = value => Math.max(.2,Math.min(.9,value ?? .5));
    const defaultPolicy = stored.modelId === C.DEFAULT_MODEL_ID ? {full:.40,masked:.53} : {};
    slider.value = profile?.full ?? customStart((policy || defaultPolicy).full);
    maskedSlider.value = profile?.masked ?? customStart((policy || defaultPolicy).masked);
  }

  function renderStats() {
    const scope = C.statsScope(stored);
    const stats = (scope === null ? rawSettings.stats : rawSettings.modelStats?.[scope]) || {};
    byId("stat-cb-count").textContent = (stats.clickbaitDetected || 0)+" bài";
    byId("stat-total").textContent = (stats.totalScanned || 0)+" bài";
  }

  function connection(online, code, model) {
    backend.classList.toggle("is-online",Boolean(online));
    backend.classList.toggle("is-offline",!online);
    backendText.textContent = online ? "Backend local đã kết nối" : P.unavailable(code);
    if (model) {
      byId("engine-meta").textContent = model.name+" · "+model.model_version+" · "+model.preprocessing_version;
    } else {
      byId("engine-meta").textContent = online ? "Chọn trạng thái kết nối để đọc phiên bản backend."
        : C.MESSAGES[code] || C.MESSAGES.connection;
    }
  }

  function loseSession(code) {
    session = null;
    pagePending = false;
    clearTimeout(expiry);
    renderModels();
    connection(false,code);
    renderPage(null,code);
    const message = C.MESSAGES[code] || C.MESSAGES.connection;
    if ((requested || quickEpoch) && (pending || quickEpoch || !result.textContent.includes(message))) {
      clearQuick();
      unclassified(message, code);
    }
  }

  function acceptSession(verified) {
    if (session?.epoch === verified.epoch && session.checkedAt > verified.checkedAt) return;
    session = verified;
    catalogHealth = verified.model;
    clearTimeout(expiry);
    expiry = setTimeout(() => loseSession("connection"),C.SESSION_TTL_MS-(Date.now()-session.checkedAt));
    connection(true,null,C.selectedModel(catalogHealth,stored));
    renderModels();
    applyThresholdValues();
    labelThreshold();
  }

  async function checkBackend(showProgress = false) {
    if (backend.disabled) return;
    const revision = ++healthRevision;
    const policy = C.policyKey(stored);
    backend.disabled = true;
    if (showProgress) backendText.textContent = "Đang kiểm tra backend local…";
    try {
      const response = await send("CHECK_BACKEND");
      if (revision !== healthRevision) return;
      if (!C.verifiedReply(response,stored) || response.online !== true) {
        if (response?.code !== "settings_changed") loseSession(response?.ok ? "invalid_response" : response?.code || "connection");
        return;
      }
      const previous = session;
      acceptSession(response.session);
      const model = C.selectedModel(catalogHealth,stored);
      if (quickEpoch && previous && C.identity(previous.model,stored) !== C.identity(session.model,stored)) clearQuick();
      if (!model || model.status === "unavailable") {
        const reason = model?.unavailable_reason || C.MESSAGES.model_unavailable;
        if (requested && (quickEpoch || pending || result.hidden || !result.textContent.includes(reason))) {
          clearQuick();
          unclassified(reason, "model_unavailable");
        }
      } else if (requested && !pending && quickEpoch !== session.epoch) {
        if (quickEpoch) clearQuick();
        void runQuick(requested);
      }
      void querySummary();
    } catch {
      if (revision === healthRevision) loseSession("connection");
    } finally {
      backend.disabled = false;
      if (policy !== C.policyKey(stored)) void checkBackend();
    }
  }

  async function activeTab() {
    const [tab] = await chrome.tabs.query({active:true,currentWindow:true});
    return tab?.id;
  }

  function renderPage(page,code) {
    if (page?.modelId && page.modelId !== stored.modelId) return;
    pagePending = page?.state === "pending";
    state.dataset.state = page?.state || "idle";
    state.classList.remove("is-clean","is-caution","is-clickbait");
    if (pageCard) pageCard.classList.remove("has-warning","is-clean");
    cleanBar.hidden = true;
    byId("cp-domain").textContent = page?.domain || "Trang hiện tại";
    rescan.disabled = rescanning || !page || !stored.enabled;
    if (!stored.enabled || page?.state === "disabled") {
      state.textContent = "Cảnh báo đang tắt";
      pageDetails.textContent = "";
    } else if (!page || page.error) {
      state.textContent = "Chưa phân loại";
      pageDetails.textContent = page?.error || C.MESSAGES[code] || "Mở một trang báo hỗ trợ để quét tiêu đề.";
    } else if (page.state === "pending") {
      const selected = C.selectedModel(catalogHealth, stored);
      const loadingCold = selected && selected.status === "not_loaded";
      state.textContent = loadingCold ? "Đang nạp mô hình…" : "Đang phân tích…";
      pageDetails.textContent = page.totalFound
        ? page.totalFound + " tiêu đề đang chờ kết quả."
        : "Đang chuẩn bị quét trang hiện tại.";
    } else if (page.totalScanned && C.validSession(session,stored) && C.validSession(page.session,stored)
        && page.session.epoch === session.epoch && C.identity(page.session.model,stored) === C.identity(session.model,stored)) {
      const {cleanCount:clean,scoreOnlyCount = 0} = page;
      const classified = page.totalScanned-scoreOnlyCount;
      state.textContent = classified ? page.clickbaitCount+" cảnh báo / "+classified+" bài" : "Đã tính điểm";
      if (classified) {
        state.classList.add(page.clickbaitCount ? "is-caution" : "is-clean");
        if (pageCard) pageCard.classList.add(page.clickbaitCount ? "has-warning" : "is-clean");
      }
      pageDetails.textContent = (classified ? clean+" bài dưới ngưỡng cảnh báo. " : "")+
        (scoreOnlyCount ? scoreOnlyCount+" bài chỉ có điểm (chưa có ngưỡng cho chế độ này)." : "");
      const counts = {clean,caution:page.yellowCount,clickbait:page.clickbaitCount-page.yellowCount};
      for (const [name,count] of Object.entries(counts)) byId("bar-"+name).style.flexGrow = count;
      cleanBar.setAttribute("aria-label",clean+" bài dưới ngưỡng, "+page.clickbaitCount+" bài có cảnh báo");
      cleanBar.hidden = !classified;
    } else {
      state.textContent = "Chưa phân loại";
      pageDetails.textContent = "Chưa có tiêu đề phù hợp để phân loại.";
    }
    syncLoadingIndicator();
  }

  async function querySummary() {
    const revision = ++summaryRevision;
    try {
      if (hasExtension) {
        const tab = await activeTab();
        const response = await chrome.tabs.sendMessage(tab,{type:"GET_PAGE_SUMMARY"});
        if (summaryRevision === revision) renderPage(response?.pageStats);
        return response?.pageStats;
      }
    } catch { /* An unsupported or closed page has no content script. */ }
    if (summaryRevision === revision) renderPage(null);
    return null;
  }

  function clearQuick() {
    requestId++;
    pending = false;
    quickEpoch = null;
    result.hidden = true;
    result.replaceChildren();
    form.removeAttribute("aria-busy");
    check.disabled = !stored.enabled;
    check.textContent = "Phân tích tiêu đề";
    syncLoadingIndicator();
  }

  function quickError(message, kind = "error") {
    result.hidden = false;
    result.removeAttribute("data-loading");
    result.setAttribute("role","alert");
    const card = P.node("div","quick-error-card");
    const head = P.node("div","quick-error-head");
    const titleMap = {
      model_unavailable: ["Mô hình không khả dụng", "Thiếu tệp"],
      connection: ["Mất kết nối backend local", "Offline"],
      invalid_input: ["Dữ liệu chưa hợp lệ", "Kiểm tra lại"],
      error: ["Không thể phân tích", "Lỗi"]
    };
    const [headingText, pillText] = titleMap[kind] || titleMap.error;
    head.append(P.node("span","quick-error-title",headingText), P.node("span","quick-error-pill",pillText));
    card.append(head, P.node("p","quick-error-msg vn-acb-result-error",message));
    if (kind === "model_unavailable" || kind === "connection") {
      const actions = P.node("div","quick-error-actions");
      if (kind === "model_unavailable" && stored.modelId !== C.DEFAULT_MODEL_ID) {
        const fb = P.node("button","btn btn-primary btn-compact","Quay về LR H mặc định");
        fb.type = "button";
        fb.addEventListener("click", () => void save({modelId:C.DEFAULT_MODEL_ID,thresholdProfiles:stored.thresholdProfiles}));
        actions.append(fb);
      }
      const retry = P.node("button","btn btn-secondary btn-compact","Kiểm tra lại");
      retry.type = "button";
      retry.addEventListener("click", () => void checkBackend(true));
      actions.append(retry);
      card.append(actions);
    }
    result.replaceChildren(card);
  }

  function unclassified(message, kind = "connection") {
    quickError("Chưa phân loại. "+message, kind);
  }

  async function runQuick(value) {
    const id = ++requestId;
    pending = true;
    const selected = C.selectedModel(catalogHealth, stored);
    const loadingCold = selected && selected.status === "not_loaded";
    check.disabled = true;
    check.textContent = loadingCold ? "Đang nạp mô hình…" : "Đang phân tích…";
    form.setAttribute("aria-busy","true");
    result.hidden = false;
    result.setAttribute("role","status");
    result.dataset.loading = "";
    const loadingMsg = loadingCold
      ? "Đang nạp " + selected.display_name + " từ bộ nhớ cục bộ và phân tích…"
      : "Đang phân tích tiêu đề…";
    const bar = P.node("div", "loading-bar");
    bar.append(P.node("span", "loading-bar-indeterminate"));
    result.replaceChildren(P.node("p","vn-acb-result-muted",loadingMsg), bar);
    syncLoadingIndicator();
    try {
      const response = await send(C.PREDICT.single,value);
      if (id !== requestId) return;
      if (C.replyResult(response,stored)) {
        healthRevision++;
        acceptSession(response.session);
        quickEpoch = response.session.epoch;
        result.removeAttribute("data-loading");
        result.replaceChildren();
        P.renderPrediction(result,response.result,{showMeter:true});
        void querySummary();
      } else {
        const code = response?.ok ? "invalid_response" : response?.code || "connection";
        if (!["invalid_input","settings_changed","disabled","model_unavailable"].includes(code)) {
          healthRevision++;
          loseSession(code);
        } else {
          unclassified(response?.error || C.MESSAGES[code] || C.MESSAGES.backend_error, code);
          if (code === "model_unavailable") void checkBackend();
        }
      }
    } catch {
      if (id === requestId) {
        healthRevision++;
        loseSession("connection");
      }
    } finally {
      if (id === requestId) {
        pending = false;
        check.disabled = !stored.enabled;
        check.textContent = "Phân tích tiêu đề";
        form.removeAttribute("aria-busy");
        syncLoadingIndicator();
      }
    }
  }

  async function save(values) {
    byId("settings-status").textContent = "";
    if (!hasExtension) return;
    try {
      await chrome.storage.local.set(values);
    } catch {
      applySettings();
      byId("settings-status").textContent = "Không thể lưu thiết lập. Thử lại.";
    }
  }

  if (hasExtension) rawSettings = await chrome.storage.local.get(null).catch(() => ({}));
  stored = C.normalizeSettings(rawSettings);
  applySettings();
  renderStats();
  picker.addEventListener("change",() => void save({modelId:picker.value,thresholdProfiles:stored.thresholdProfiles}));
  if (fallbackBtn) {
    fallbackBtn.addEventListener("click", () => void save({modelId:C.DEFAULT_MODEL_ID,thresholdProfiles:stored.thresholdProfiles}));
  }
  if (retryBtn) {
    retryBtn.addEventListener("click", () => void checkBackend(true));
  }
  for (const [key,input] of Object.entries(inputs)) {
    input.addEventListener("change",() => {
      const values = {[key]:input.checked};
      if (key === "blurClickbait") values.blurExplicitChoice = true;
      void save(values);
    });
  }
  function saveThresholds() {
    const profile = {mode:custom.checked ? "custom" : "model",full:Number(slider.value),masked:Number(maskedSlider.value)};
    labelThreshold();
    void save({thresholdProfiles:{...stored.thresholdProfiles,[stored.modelId]:profile}});
  }
  custom.addEventListener("change",saveThresholds);
  for (const input of [slider,maskedSlider]) {
    input.addEventListener("input",labelThreshold);
    input.addEventListener("change",saveThresholds);
  }
  byId("btn-reset-thresholds").addEventListener("click",() => {
    const profiles = {...stored.thresholdProfiles};
    delete profiles[stored.modelId];
    void save({thresholdProfiles:profiles});
  });
  backend.addEventListener("click",() => void checkBackend(true));

  rescan.addEventListener("click",async () => {
    rescanning = true;
    rescan.disabled = true;
    state.dataset.state = "pending";
    state.textContent = "Đang phân tích…";
    cleanBar.hidden = true;
    syncLoadingIndicator();
    try {
      if (hasExtension) {
        const tab = await activeTab();
        await chrome.tabs.sendMessage(tab,{type:"RESCAN",waitForSummary:true});
      }
    } catch { /* querySummary supplies the unsupported-page state. */ }
    finally {
      rescanning = false;
      syncLoadingIndicator();
      await querySummary();
      void checkBackend();
    }
  });

  byId("btn-open-demo").addEventListener("click",async () => {
    if (hasExtension) await chrome.tabs.create({url:stored.apiUrl+"/demo-news"}).catch(() => {
      pageDetails.textContent = "Không thể mở báo thử nghiệm.";
    });
  });
  byId("btn-reset-stats").addEventListener("click",async () => {
    if (!hasExtension) return;
    try {
      await chrome.storage.local.set({stats:{totalScanned:0,clickbaitDetected:0,minutesSaved:0},modelStats:{}});
      byId("stats-status").textContent = "Đã đặt lại số liệu.";
    } catch {
      byId("stats-status").textContent = "Không thể đặt lại số liệu.";
    }
  });

  if (hasExtension) {
    chrome.runtime.onMessage.addListener((message,sender) => {
      if (message.type === "PAGE_SUMMARY_CHANGED" && sender.tab?.id != null) {
        void activeTab().then(tab => { if (tab === sender.tab.id) void querySummary(); }).catch(() => {});
      }
    });
    chrome.storage.onChanged.addListener((changes,area) => {
      if (area !== "local") return;
      if (changes.stats || changes.modelStats) {
        for (const key of ["stats","modelStats"]) if (changes[key]) rawSettings[key] = changes[key].newValue;
        renderStats();
        void querySummary();
      }
      const keys = Object.keys(C.SETTINGS).filter(key => Object.hasOwn(changes,key));
      if (!keys.length) return;
      const before = C.policyKey(stored);
      for (const key of keys) {
        if (changes[key].newValue === undefined) delete rawSettings[key];
        else rawSettings[key] = changes[key].newValue;
      }
      stored = C.normalizeSettings(rawSettings);
      if (before !== C.policyKey(stored)) {
        session = null;
        clearTimeout(expiry);
        healthRevision++;
        summaryRevision++;
        renderStats();
        renderPage({state:"pending",totalFound:0});
        byId("engine-meta").textContent = "Đang xác minh mô hình…";
      }
      if (!stored.enabled || keys.includes("enabled")) {
        requested = null;
        clearQuick();
      } else if (before !== C.policyKey(stored) && requested) {
        void runQuick(requested);
      } else if (before !== C.policyKey(stored)) {
        void checkBackend();
      }
      applySettings();
      if (keys.includes("enabled") || before !== C.policyKey(stored)) void querySummary();
    });
  }

  form.addEventListener("submit",event => {
    event.preventDefault();
    if (pending || !stored.enabled) return;
    const headline = title.value.trim(), paragraph = lead.value.trim();
    const badTitle = !headline || headline.length > 500, badLead = paragraph.length > 2500;
    if (badTitle || badLead) {
      const invalid = badTitle ? title : lead;
      invalid.setAttribute("aria-invalid","true");
      invalid.focus();
      quickError(C.MESSAGES.invalid_input, "invalid_input");
      return;
    }
    title.removeAttribute("aria-invalid");
    lead.removeAttribute("aria-invalid");
    requested = {title:headline,lead_paragraph:paragraph};
    void runQuick(requested);
  });
  for (const input of [title,lead]) {
    input.addEventListener("input",() => {
      input.removeAttribute("aria-invalid");
      requested = null;
      clearQuick();
    });
    input.addEventListener("keydown",event => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        form.requestSubmit();
      }
    });
  }
  void checkBackend(true);
  void querySummary();
  if (hasExtension) setInterval(() => void checkBackend(),C.HEALTH_POLL_MS);
});
