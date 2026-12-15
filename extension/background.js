"use strict";
importScripts("contract.js", "backend.js");
const C = ClickbaitContract;
const { BackendError, createBackendClient } = ClickbaitBackend;
const api = createBackendClient();
const seenByTab = new Map();
const tabRequests = new Map();
let effects = Promise.resolve(), revision = 0;
const batchTypes = new Set([C.PREDICT.batch,"PREDICT_BATCH"]);

function queueEffect(run) {
  effects = effects.catch(() => {}).then(run);
  return effects;
}

chrome.tabs.onRemoved.addListener(id => {
  seenByTab.delete(id);
  tabRequests.delete(id);
});
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  if (changes.stats?.newValue?.totalScanned === 0 || changes.modelStats?.newValue &&
      Object.keys(changes.modelStats.newValue).length === 0) seenByTab.clear();
  if (["modelId","thresholdProfiles","thresholdMode","sensitivity","apiUrl","enabled","whitelistedDomains"]
      .some(key => Object.hasOwn(changes,key))) {
    revision++;
    const tabs = [...tabRequests.keys()];
    tabRequests.clear();
    void queueEffect(() => Promise.allSettled(tabs.map(tabId => chrome.action.setBadgeText({tabId,text:""}))));
  }
});

chrome.runtime.onInstalled.addListener(async () => {
  const old = await chrome.storage.local.get(null);
  const settings = C.normalizeSettings(old);
  await chrome.storage.local.set({
    thresholdMode: settings.thresholdMode,
    sensitivity: settings.sensitivity,
    apiUrl: settings.apiUrl,
    blurClickbait: settings.blurClickbait,
    modelId: settings.modelId,
    ...(old.thresholdProfiles != null || settings.legacyThreshold ? {thresholdProfiles:settings.thresholdProfiles} : {})
  });
});

async function countResults(items, results, tabId, tabUrl, settings, current) {
  const scope = C.statsScope(settings);
  let state = seenByTab.get(tabId);
  if (!state || state.url !== tabUrl) {
    state = {url:tabUrl,scopes:new Map()};
    seenByTab.set(tabId,state);
  }
  const keys = state.scopes.get(scope) || new Set();
  const byId = new Map(items.map(item => [item.id,item]));
  const newKeys = new Set();
  let clickbaitDetected = 0;
  for (const result of results) {
    if (result.is_clickbait === null) continue;
    const item = byId.get(result.id);
    const key = JSON.stringify([item.title,item.lead_paragraph]);
    if (keys.has(key) || newKeys.has(key)) continue;
    newKeys.add(key);
    if (result.is_clickbait) clickbaitDetected++;
  }
  if (!newKeys.size) return;
  const {stats = {}, modelStats = {}} = await chrome.storage.local.get(["stats","modelStats"]);
  if (!current()) return;
  const previous = scope === null ? stats : modelStats[scope] || {};
  const counts = {...previous,totalScanned:(previous.totalScanned || 0)+newKeys.size,
    clickbaitDetected:(previous.clickbaitDetected || 0)+clickbaitDetected};
  await chrome.storage.local.set(scope === null ? {stats:counts} : {modelStats:{...modelStats,[scope]:counts}});
  for (const key of newKeys) {
    keys.add(key);
    if (keys.size > 1500) keys.delete(keys.values().next().value);
  }
  state.scopes.delete(scope);
  state.scopes.set(scope,keys);
  if (state.scopes.size > 16) state.scopes.delete(state.scopes.keys().next().value);
}

function hostOf(url) {
  try { return new URL(url).hostname; } catch (_) { return ""; }
}

async function route(message, sender) {
  const initialRevision = revision;
  const settings = C.normalizeSettings(await chrome.storage.local.get(null));
  const type = message?.type;
  const tabId = sender.tab?.id;
  const superseded = () => ({ok:false,code:"settings_changed",error:"Đã đổi thiết lập. Đang chờ lượt quét mới."});
  if (initialRevision !== revision) return superseded();
  if (type === "CHECK_BACKEND") {
    const session = await api.health(settings);
    if (initialRevision !== revision) return superseded();
    return {ok:true,online:true,model:session.model,session,engine:C.engine(settings)};
  }
  if (type === "CLEAR_TAB_BADGE" && tabId != null) {
    const {expiredCheckedAt} = message;
    const leaseExpired = Number.isFinite(expiredCheckedAt);
    if (!leaseExpired) tabRequests.delete(tabId);
    await queueEffect(() => {
      const published = tabRequests.get(tabId)?.publishedSession;
      if (leaseExpired && published?.checkedAt > expiredCheckedAt && api.isCurrent(published,settings)) return;
      return chrome.action.setBadgeText({tabId,text:""});
    }).catch(() => {});
    return {ok:true};
  }
  const host = hostOf(sender.tab?.url);
  if (!C.enabledFor(settings,host)) throw new BackendError("disabled");
  const batch = batchTypes.has(type);
  const token = {};
  if (batch && tabId != null) tabRequests.set(tabId,token);
  const current = () => revision === initialRevision && (!batch || tabId == null || tabRequests.get(tabId) === token);
  let answer;
  if (batch) {
    try { answer = await api.batch(message.items,settings); }
    catch (error) {
      if (!current()) return superseded();
      throw error;
    }
  } else if (type === C.PREDICT.single || type === "PREDICT_SINGLE") {
    const {session,...result} = await api.single(message.title,message.lead_paragraph,settings);
    answer = {result,session,engine:C.engine(settings)};
  } else if (type === C.PREDICT.analyze || type === "FETCH_ARTICLE_SAPO") {
    const {session,...result} = await api.analyze(message.url,settings);
    answer = {result,session,engine:C.engine(settings)};
  } else if (type === "SUBMIT_FEEDBACK") {
    return { ok:(await api.feedback(message.payload,settings)).status === "saved" };
  } else {
    throw new BackendError("invalid_input");
  }
  if (!current()) return superseded();
  if (batch && tabId != null) {
    // Stats/badge failures must not suppress a valid classification.
    await queueEffect(async () => {
      const verified = () => current() && api.isCurrent(answer.session,settings);
      if (!verified()) return;
      await countResults(message.items,answer.results,tabId,sender.tab?.url,settings,verified).catch(() => {});
      const count = answer.results.filter(r => r.is_clickbait).length;
      await chrome.action.setBadgeBackgroundColor({tabId,color:"#b83227"}).catch(() => {});
      if (verified()) {
        await chrome.action.setBadgeText({tabId,text:count ? String(count) : ""}).catch(() => {});
        token.publishedSession = answer.session;
      }
    });
  }
  if (!current()) return superseded();
  if (!api.isCurrent(answer.session,settings)) throw new BackendError("backend_changed");
  return { ok:true,...answer };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type === "PAGE_SUMMARY_CHANGED") return false;
  route(message,sender).then(sendResponse).catch(error => {
    const code = error instanceof BackendError ? error.code : "backend_error";
    sendResponse({ok:false,online:false,engine:"unavailable",code,
      error:error instanceof BackendError ? error.message : C.MESSAGES[code]});
  });
  return true;
});
