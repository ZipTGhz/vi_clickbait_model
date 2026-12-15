(() => {
  "use strict";

  const MODEL = "Logistic Regression";
  const DEFAULT_MODEL_ID = "logistic-regression";
  const LOCAL_URL = "http://127.0.0.1:7860";
  const SESSION_PROTOCOL = "verified-lr-session-1";
  const HEALTH_POLL_MS = 5_000;
  const SESSION_TTL_MS = 8_000;
  const PREDICT = Object.freeze({batch:"VERIFIED_PREDICT_BATCH",single:"VERIFIED_PREDICT_SINGLE",analyze:"VERIFIED_FETCH_ARTICLE_SAPO"});
  const NEWS_DOMAINS = [
    "vnexpress.net", "kenh14.vn", "24h.com.vn", "baomoi.com", "tuoitre.vn",
    "thanhnien.vn", "vietnamnet.vn", "saostar.vn", "dantri.com.vn", "cafef.vn",
    "znews.vn", "soha.vn", "vtcnews.vn", "bongdaplus.vn"
  ];
  const SETTINGS = Object.freeze({
    enabled: true,
    blurClickbait: false,
    blurExplicitChoice: false,
    showHoverSummary: true,
    showReadingAssistant: true,
    modelId: DEFAULT_MODEL_ID,
    thresholdMode: "model",
    thresholdProfiles: null,
    sensitivity: 0.5,
    apiUrl: LOCAL_URL,
    whitelistedDomains: []
  });
  const MESSAGES = Object.freeze({
    invalid_input: "Dữ liệu chưa hợp lệ. Kiểm tra tiêu đề, sapo hoặc ngưỡng.",
    model_unavailable: "Mô hình local chưa khả dụng.",
    timeout: "Backend local chưa trả lời trong thời gian chờ.",
    connection: "Chưa kết nối được backend local.",
    invalid_response: "Backend trả dữ liệu không khớp hợp đồng.",
    backend_changed: "Phiên backend đã đổi. Vui lòng quét lại.",
    disabled: "Cảnh báo đang tắt.",
    unsupported_url: "URL ngoài phạm vi báo đang hỗ trợ.",
    backend_error: "Backend local báo lỗi."
  });
  const validThreshold = (value) => Number.isFinite(value) && value >= 0.2 && value <= 0.9;
  const validModelThreshold = value => Number.isFinite(value) && value >= 0 && value <= 1;
  const validModelId = value => typeof value === "string" && /^[a-z0-9][a-z0-9-]{0,63}$/.test(value);
  const UNVERIFIED_THRESHOLD = "Chưa xác minh ngưỡng khi thiếu sapo. Có thể dùng ngưỡng tùy chỉnh.";

  function localEndpoint(value) {
    try {
      const url = new URL(value);
      if (url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname)
          && url.port === "7860" && url.pathname === "/" && !url.username && !url.password
          && !url.search && !url.hash) return url.origin;
    } catch (_) { /* Invalid URL uses the known local default. */ }
    return LOCAL_URL;
  }

  function normalizeSettings(raw = {}) {
    const previous = "lr-h-d04-v2";
    const retired = id => id === "ensemble-4" || id === "lr-h-legacy";
    const modelId = validModelId(raw.modelId) && raw.modelId !== previous && !retired(raw.modelId)
      ? raw.modelId : DEFAULT_MODEL_ID;
    const sensitivity = validThreshold(raw.sensitivity) ? raw.sensitivity : SETTINGS.sensitivity;
    const legacy = !retired(raw.modelId) && raw.thresholdProfiles == null && raw.thresholdMode === "custom" && validThreshold(raw.sensitivity);
    const thresholdProfiles = Object.fromEntries(Object.entries(raw.thresholdProfiles || {}).filter(([id,profile]) =>
      !retired(id) && validModelId(id) && ["model","custom"].includes(profile?.mode) &&
      validThreshold(profile.full) && validThreshold(profile.masked)));
    if (thresholdProfiles[previous]) {
      thresholdProfiles[DEFAULT_MODEL_ID] ??= thresholdProfiles[previous];
      delete thresholdProfiles[previous];
    }
    if (legacy) thresholdProfiles[modelId] = {mode:"custom",full:sensitivity,masked:sensitivity};
    const profile = thresholdProfiles[modelId];
    return {
      ...SETTINGS, ...raw, modelId, thresholdProfiles, legacyThreshold:legacy,
      thresholdMode:profile?.mode ?? "model",
      blurClickbait: raw.blurExplicitChoice === true && raw.blurClickbait === true,
      blurExplicitChoice: raw.blurExplicitChoice === true,
      sensitivity:profile?.full ?? sensitivity,
      apiUrl: localEndpoint(raw.apiUrl),
      whitelistedDomains: Array.isArray(raw.whitelistedDomains) ? raw.whitelistedDomains : []
    };
  }

  function policyBody(settings) {
    if (settings.thresholdMode !== "custom") return {};
    if (settings.legacyThreshold) return {sensitivity:settings.sensitivity};
    const {full,masked} = settings.thresholdProfiles[settings.modelId];
    return {thresholds:{full,masked}};
  }

  function effectiveOverride(settings,mode) {
    const body = policyBody(settings);
    return body.thresholds?.[mode] ?? body.sensitivity;
  }

  function policyKey(settings) {
    return JSON.stringify([settings.apiUrl, settings.modelId ?? DEFAULT_MODEL_ID,
      settings.thresholdMode, effectiveOverride(settings,"full") ?? null, effectiveOverride(settings,"masked") ?? null]);
  }

  function statsScope(settings) {
    if (settings.modelId === DEFAULT_MODEL_ID && settings.thresholdMode === "model") return null;
    const full = effectiveOverride(settings,"full") ?? null, masked = effectiveOverride(settings,"masked") ?? null;
    return JSON.stringify(full === masked ? [settings.modelId,full] : [settings.modelId,full,masked]);
  }

  function enabledFor(settings, host = "") {
    return settings.enabled && !settings.whitelistedDomains.includes(host.replace(/^www\./, ""));
  }

  function allowedNewsURL(value) {
    try {
      const u = new URL(value);
      return ["http:", "https:"].includes(u.protocol) && !u.username && !u.password && !u.port
        && NEWS_DOMAINS.some(host => u.hostname === host || u.hostname.endsWith("." + host));
    } catch (_) { return false; }
  }

  function validHealth(data) {
    const validBase = data?.status === "ok" && data.default_model === MODEL
      && typeof data.backend_instance === "string" && /^[0-9a-f]{32}$/.test(data.backend_instance)
      && typeof data.model_version === "string" && data.model_version.length > 0
      && typeof data.preprocessing_version === "string" && data.preprocessing_version.length > 0
      && typeof data.threshold_policy?.name === "string"
      && validThreshold(data.threshold_policy.full) && validThreshold(data.threshold_policy.masked);
    if (!validBase || data.models === undefined) return validBase;
    if (data.default_model_id !== DEFAULT_MODEL_ID || !Array.isArray(data.models) || !data.models.every(model =>
      validModelId(model?.id) && [model.name,model.display_name,model.model_version,model.preprocessing_version,
        model.threshold_policy?.name].every(value => typeof value === "string" && value.length > 0)
      && validModelThreshold(model.threshold_policy.full)
      && (model.threshold_policy.masked === null || validModelThreshold(model.threshold_policy.masked))
      && ["loaded","not_loaded","unavailable"].includes(model.status)
      && (model.status === "unavailable" ? typeof model.unavailable_reason === "string" : model.unavailable_reason === null)
    ) || new Set(data.models.map(model => model.id)).size !== data.models.length) return false;
    const model = selectedModel(data,{modelId:DEFAULT_MODEL_ID});
    const policy = data.threshold_policy;
    return model?.name === MODEL && model.status === "loaded" && model.model_version === data.model_version
      && model.preprocessing_version === data.preprocessing_version && model.threshold_policy.name === policy.name
      && model.threshold_policy.full === policy.full && model.threshold_policy.masked === policy.masked;
  }

  function catalog(health) {
    if (!health) return [];
    // Earlier backends only advertise LR via the flat health fields.
    return health.models ?? [{id:DEFAULT_MODEL_ID,name:health.default_model,display_name:"Logistic Regression",
      model_version:health.model_version,preprocessing_version:health.preprocessing_version,
      status:"loaded",unavailable_reason:null,threshold_policy:health.threshold_policy}];
  }

  function selectedModel(health,settings) {
    return catalog(health).find(model => model.id === (settings.modelId ?? DEFAULT_MODEL_ID));
  }

  function identity(health, settings) {
    const model = selectedModel(health,settings);
    const policy = model?.threshold_policy;
    return JSON.stringify([policyKey(settings),health.backend_instance,model?.id,model?.name,
      model?.model_version,model?.preprocessing_version,policy?.name,policy?.full,policy?.masked,policy?.source]);
  }

  const validScore = result => Number.isFinite(result?.score) && result.score >= 0 && result.score <= 1;

  function validDecision(result) {
    return validScore(result)
      && validModelThreshold(result.effective_threshold)
      && result.is_clickbait === (result.score >= result.effective_threshold)
      && result.label === (result.is_clickbait ? "clickbait" : "non-clickbait");
  }

  function scoreOnly(result) {
    return validScore(result) && result.effective_threshold === null && result.threshold_source === "unverified"
      && result.is_clickbait === null && result.label === null;
  }

  function validResult(r, health, settings) {
    const model = selectedModel(health,settings);
    if (!model || model.status === "unavailable" || !["full","masked"].includes(r?.input_mode)) return false;
    const policy = model.threshold_policy;
    const override = effectiveOverride(settings,r.input_mode);
    const expected = override ?? policy[r.input_mode];
    const source = override != null ? "explicit_override" : expected === null ? "unverified" : "model_default";
    if (expected === null ? !scoreOnly(r) : !validDecision(r)) return false;
    return r.requested_model === model.name && r.effective_model === model.name
      && (r.model_id === model.id || (health.models === undefined && r.model_id === undefined))
      && r.model_version === model.model_version && r.preprocessing_version === model.preprocessing_version
      && r.fallback_reason === null && r.score_calibrated === false && r.threshold_source === source
      && r.threshold_policy === policy.name
      && (policy.source === undefined || r.threshold_policy_reference === policy.source)
      && r.effective_threshold === expected;
  }

  function validSession(session, settings, now = Date.now()) {
    return session?.protocol === SESSION_PROTOCOL && validHealth(session.model)
      && session.policyKey === policyKey(settings) && typeof session.epoch === "string" && session.epoch.length > 0
      && Number.isFinite(session.checkedAt) && session.checkedAt <= now && now-session.checkedAt < SESSION_TTL_MS;
  }

  function verifiedReply(reply, settings) {
    return reply?.ok === true && reply.engine === engine(settings) && validSession(reply.session,settings);
  }

  const engine = settings => settings.modelId === DEFAULT_MODEL_ID ? "server_lr" : "server_model";
  const requestBody = (settings,health) => ({...policyBody(settings),
    ...(health.models || settings.modelId !== DEFAULT_MODEL_ID ? {model_choice:settings.modelId} : {})});
  const predictionTimeout = settings => settings.modelId === DEFAULT_MODEL_ID ? 4_000 : 24_000;

  function replyResult(reply, settings) {
    return verifiedReply(reply,settings) && validResult(reply.result,reply.session.model,settings)
      && reply.result.backend_instance === reply.session.model.backend_instance;
  }

  function replyBatch(reply, settings, items) {
    if (!verifiedReply(reply,settings) || reply.backendInstance !== reply.session.model.backend_instance
        || !Array.isArray(reply.results) || reply.results.length !== items.length) return false;
    const ids = new Set(items.map(item => item.id));
    return ids.size === items.length
      && reply.results.every(result => validResult(result,reply.session.model,settings) && ids.delete(result.id))
      && ids.size === 0;
  }

  async function sendRuntime(message,timeout) {
    let timer;
    try {
      return await Promise.race([
        chrome.runtime.sendMessage(message),
        new Promise(resolve => { timer = setTimeout(() => resolve({ok:false,code:"timeout",error:MESSAGES.timeout}),timeout); })
      ]);
    } catch {
      return {ok:false,code:"connection",error:MESSAGES.connection};
    } finally {
      clearTimeout(timer);
    }
  }

  function verdict(result) {
    if (scoreOnly(result)) return "Chưa có ngưỡng cảnh báo";
    return result.is_clickbait ? "Có dấu hiệu clickbait" : "Dưới ngưỡng cảnh báo";
  }

  function level(result) {
    if (scoreOnly(result)) return "unclassified";
    return result.is_clickbait ? (result.badge_level === "red" ? "red" : "yellow") : "green";
  }

  function decisionMeta(result) {
    const input = result.input_mode === "full" ? "Có sapo" : "Thiếu sapo";
    const policy = result.threshold_source === "explicit_override" ? "Tùy chỉnh" : result.threshold_policy;
    const threshold = scoreOnly(result) ? UNVERIFIED_THRESHOLD
      : "Ngưỡng " + result.effective_threshold.toFixed(2).replace(".", ",") + " (" + policy + ")";
    return [
      result.effective_model + " · " + result.model_version + " · " + result.preprocessing_version,
      input + " · " + threshold,
      "Điểm phân loại " + result.score.toFixed(4).replace(".", ",") + " · Chưa hiệu chỉnh"
    ];
  }

  const branches = { shared_tfidf: "TF-IDF chung", title_tfidf: "TF-IDF tiêu đề", hc: "Thủ công" };
  function xaiEvidence(result) {
    const xai = result.xai;
    if (result.effective_model !== MODEL || xai?.method !== "linear_logit_contribution") return null;
    const valid = (rows, direction) => (Array.isArray(rows) ? rows : [])
      .filter(row => typeof row?.feature === "string" && Object.hasOwn(branches, row.branch)
        && Number.isFinite(row.contribution) && direction * row.contribution > 0)
      .slice(0, 4);
    return {positive:valid(xai.positive,1),negative:valid(xai.negative,-1)};
  }

  function xaiRows(result) {
    const evidence = xaiEvidence(result);
    if (!evidence) return [];
    return [...evidence.positive,...evidence.negative].map(row =>
      (row.contribution > 0 ? "+" : "") + row.contribution.toFixed(3)
      + " · " + branches[row.branch] + " · " + row.feature);
  }

  globalThis.ClickbaitContract = Object.freeze({
    MODEL, DEFAULT_MODEL_ID, LOCAL_URL, SETTINGS, MESSAGES, SESSION_PROTOCOL, HEALTH_POLL_MS, SESSION_TTL_MS, PREDICT,
    UNVERIFIED_THRESHOLD, normalizeSettings, policyBody, policyKey, enabledFor, allowedNewsURL, validHealth, identity,
    catalog, selectedModel, engine, requestBody, predictionTimeout, statsScope,
    validDecision, scoreOnly, validResult, validSession, verifiedReply, replyResult, replyBatch, sendRuntime,
    verdict, level, decisionMeta, xaiEvidence, xaiRows
  });
})();
