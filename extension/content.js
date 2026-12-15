/* Owned badges and reading assistance. The host's article content stays in place. */
(() => {
  "use strict";
  if (window.__VN_ACB_INITIALIZED__) return;
  window.__VN_ACB_INITIALIZED__ = true;
  if ((["localhost","127.0.0.1"].includes(location.hostname) && location.pathname==="/demo-news")
      || (location.protocol==="file:" && location.pathname.endsWith("/demo_news.html"))) {
    document.documentElement.dataset.vnAcbActive = "1";
  }
  const C = ClickbaitContract, P = ClickbaitPresentation, Articles = ClickbaitArticles;
  const HOST = location.hostname;
  const OWNED = "[data-vn-acb-owned]";
  const SETTING_KEYS = Object.keys(C.SETTINGS);
  let rawSettings = {}, settings = C.normalizeSettings();
  let generation = 0, timer, forcedScan = false, panel, leaveTimer;
  let previousFingerprint = "", state = "idle", summary = {};
  let session, expires, activeScan, checking = false;
  const views = new Map(), nodeIds = new WeakMap(), revealed = new WeakMap(), minimized = new WeakSet();
  const listeners = new Set();
  let nextId = 0;

  function button(className,text,handler) {
    const node = P.node("button",className,text);
    node.type = "button";
    node.addEventListener("click",handler);
    return node;
  }

  function mark(node) {
    node.dataset.vnAcbOwned = "";
    return node;
  }

  function inputKey(item) {
    return JSON.stringify([item.title,item.lead,item.url,item.kind]);
  }

  function collect() {
    return Articles.collect(document,location).filter(item => item.kind !== "detail" || settings.showReadingAssistant)
      .map(item => {
        if (!nodeIds.has(item.titleEl)) nodeIds.set(item.titleEl,String(++nextId));
        return {...item,id:nodeIds.get(item.titleEl)};
      });
  }

  function fingerprint(items) {
    return JSON.stringify(items.map(item => [item.id,inputKey(item)]));
  }

  function closePanel(restore = false) {
    clearTimeout(leaveTimer);
    if (!panel) return;
    const {box,trigger,observer} = panel;
    panel = null;
    observer.disconnect();
    box.remove();
    trigger.setAttribute("aria-expanded","false");
    trigger.removeAttribute("aria-controls");
    if (restore && trigger.isConnected) trigger.focus({preventScroll:true});
  }

  function removeView(view) {
    if (panel?.view === view) closePanel();
    view.item.titleEl.classList.remove("vn-acb-blurred-title");
    view.nodes.forEach(node => node.remove());
  }

  function clearViews() {
    for (const view of views.values()) removeView(view);
    views.clear();
    previousFingerprint = "";
  }

  function positionPanel() {
    if (!panel) return;
    const {box,trigger} = panel;
    const anchor = trigger.getBoundingClientRect();
    const left = Math.max(8,Math.min(anchor.left,innerWidth-box.offsetWidth-8));
    const below = anchor.bottom+6, above = anchor.top-box.offsetHeight-6;
    const preferredTop = innerHeight-below >= box.offsetHeight || above < 8 ? below : above;
    const top = Math.max(8,Math.min(preferredTop,innerHeight-box.offsetHeight-8));
    box.style.left = left+"px";
    box.style.top = top+"px";
  }

  function scheduleClose() {
    clearTimeout(leaveTimer);
    if (panel?.hover) {
      leaveTimer = setTimeout(() => {
        if (panel?.hover && !panel.box.matches(":hover") && !panel.trigger.matches(":hover")
            && !panel.box.contains(document.activeElement)) closePanel();
      },220);
    }
  }

  function detailsPanel(view, trigger, hover = false) {
    if (!canUse(view)) return;
    if (panel?.view === view && panel.trigger === trigger) {
      if (!hover) {
        if (!panel.hover) closePanel(true);
        else {
          panel.hover = false;
          panel.box.querySelector("button").focus({preventScroll:true});
        }
      }
      return;
    }
    closePanel();
    const level = C.level(view.pred);
    const box = mark(P.node("section","vn-acb-tooltip vn-acb-tooltip-level-"+level+" vn-acb-visible"));
    box.id = "vn-acb-explanation-"+view.item.id;
    box.tabIndex = -1;
    box.setAttribute("aria-label","Giải thích cảnh báo tiêu đề");
    box.setAttribute("role","region");
    box.addEventListener("mouseenter",() => clearTimeout(leaveTimer));
    box.addEventListener("mouseleave",scheduleClose);
    const close = button("vn-acb-tt-close","✕",() => closePanel(!panel?.hover));
    close.setAttribute("aria-label","Đóng");
    close.title = "Đóng (Esc)";
    const rendered = P.renderPrediction(box,view.pred,{showMeter:true,closeButton:close,showEscHint:true});

    const actions = P.node("div","vn-acb-card-actions");
    if (view.pred.input_mode === "masked" && C.allowedNewsURL(view.item.url)) {
      const fetchSapo = button("vn-acb-tt-btn","Đọc sapo từ URL",async () => {
        fetchSapo.disabled = true;
        fetchSapo.textContent = "Đang đọc URL…";
        const reply = await C.sendRuntime({type:C.PREDICT.analyze,url:view.item.url},C.predictionTimeout(settings)+12_000);
        if (views.get(view.item.id) !== view || panel?.box !== box || !box.isConnected) return;
        const fromUrl = P.node("div","vn-acb-card-url");
        fromUrl.setAttribute("role","status");
        fromUrl.append(P.node("strong",null,"Phân tích riêng nội dung từ URL"));
        if (C.replyResult(reply,settings) && reply.session.epoch === session?.epoch) {
          acceptSession(reply.session);
          P.renderPrediction(fromUrl,reply.result,{showTitle:true});
        } else if (reply?.code === "unsupported_url" || reply?.code === "invalid_input") {
          fromUrl.append(P.node("p",null,reply.error));
        } else {
          unavailable(reply?.ok ? "invalid_response" : reply?.code || "connection",reply?.error);
          return;
        }
        actions.before(fromUrl);
        fetchSapo.remove();
        close.focus({preventScroll:true});
      });
      actions.append(fetchSapo);
    }
    const feedbackStatus = P.node("span","vn-acb-feedback-status");
    feedbackStatus.setAttribute("role","status");
    const feedback = button("vn-acb-tt-btn","Báo nhầm",async () => {
      feedback.disabled = true;
      feedbackStatus.textContent = "Đang gửi…";
      let reply;
      try {
        reply = await chrome.runtime.sendMessage({type:"SUBMIT_FEEDBACK",payload:{
          url:view.item.url,title:view.item.title,lead_paragraph:view.item.lead,
          predicted_label:view.pred.label,user_suggested_label:view.pred.is_clickbait ? "non-clickbait" : "clickbait"
        }});
      } catch { /* The same retry state covers a closed or disconnected worker. */ }
      feedbackStatus.textContent = reply?.ok ? "Đã gửi phản hồi" : "Gửi thất bại. Thử lại.";
      feedback.disabled = Boolean(reply?.ok);
    });
    feedback.setAttribute("aria-label","Báo nhầm phân loại cho backend local");
    if (C.validDecision(view.pred)) actions.append(feedback,feedbackStatus);
    const techDetails = rendered?.querySelector(".vn-acb-result-tech");
    if (actions.childNodes.length) {
      if (techDetails) techDetails.before(actions);
      else box.append(actions);
    }
    const observer = new ResizeObserver(positionPanel);
    panel = {view,trigger,box,hover,observer};
    trigger.setAttribute("aria-expanded","true");
    trigger.setAttribute("aria-controls",box.id);
    document.body.append(box);
    observer.observe(box);
    positionPanel();
    if (!hover) box.focus({preventScroll:true});
  }

  function render(item,pred,stage,code,error,backendInstance) {
    const key = JSON.stringify([inputKey(item),pred?.score,pred?.effective_threshold,
      pred?.effective_model,pred?.model_version,pred?.threshold_source,pred?.preprocessing_version,
      backendInstance,stage,code,error,settings.blurClickbait,settings.showHoverSummary]);
    const existing = views.get(item.id);
    const placement = item.placement || item.titleEl;
    if (existing?.key === key && existing.nodes[0].previousElementSibling === placement) return;
    if (existing) removeView(existing);
    const view = {item,pred,key,nodes:[]};
    views.set(item.id,view);
    const text = pred ? P.badgeLabel(pred) : stage === "pending" ? "Đang phân tích…" : "Chưa phân loại";
    const level = pred ? C.level(pred) : stage;
    const tagClass = "vn-acb-badge vn-acb-badge-"+level;
    const tag = mark(pred ? button(tagClass,text,event => detailsPanel(view,event.currentTarget))
      : P.node("span",tagClass,text));
    if (pred) {
      tag.prepend(P.node("span","vn-acb-dot"));
      tag.setAttribute("aria-label",text+". "+pred.effective_model+". Điểm phân loại chưa hiệu chỉnh. "+C.verdict(pred));
      tag.setAttribute("aria-expanded","false");
      if (settings.showHoverSummary) {
        tag.addEventListener("mouseenter",() => {
          clearTimeout(leaveTimer);
          if (!panel || panel.hover) detailsPanel(view,tag,true);
        });
        tag.addEventListener("mouseleave",scheduleClose);
      }
    } else if (error) {
      tag.title = error;
    }
    placement.insertAdjacentElement("afterend",tag);
    view.nodes.push(tag);

    if (pred && settings.blurClickbait && pred.is_clickbait && revealed.get(item.titleEl) !== inputKey(item)) {
      item.titleEl.classList.add("vn-acb-blurred-title");
      const show = mark(button("vn-acb-badge vn-acb-reveal","Xem lại tiêu đề",() => {
        revealed.set(item.titleEl,inputKey(item));
        item.titleEl.classList.remove("vn-acb-blurred-title");
        show.remove();
        item.titleEl.focus();
        if (document.activeElement !== item.titleEl) tag.focus();
      }));
      tag.insertAdjacentElement("afterend",show);
      view.nodes.push(show);
    }

    if (item.kind === "detail") {
      const pill = mark(P.node("aside","vn-acb-reading-pill vn-acb-pill-level-"+level));
      pill.setAttribute("aria-label","Trợ lý đọc bài");
      const header = P.node("div","vn-acb-pill-header");
      const title = P.node("div","vn-acb-pill-title-wrap");
      const svgNS = "http://www.w3.org/2000/svg";
      const shield = document.createElementNS(svgNS, "svg");
      shield.setAttribute("class","vn-acb-pill-shield");
      shield.setAttribute("width","15");
      shield.setAttribute("height","15");
      shield.setAttribute("viewBox","0 0 24 24");
      shield.setAttribute("fill","none");
      shield.setAttribute("stroke","currentColor");
      shield.setAttribute("stroke-width","1.5");
      shield.setAttribute("stroke-linecap","round");
      shield.setAttribute("stroke-linejoin","round");
      shield.setAttribute("aria-hidden","true");
      const p1 = document.createElementNS(svgNS,"path");
      p1.setAttribute("d","M12 2.5 4.5 5.5v5.7c0 4.9 3.2 9.3 7.5 10.6 4.3-1.3 7.5-5.7 7.5-10.6V5.5L12 2.5Z");
      const p2 = document.createElementNS(svgNS,"path");
      p2.setAttribute("d","M8.5 12.2h7");
      p2.setAttribute("stroke","#e05a4f");
      shield.append(p1,p2);
      title.append(shield, document.createTextNode("Trợ lý đọc báo"));
      const status = P.node("span","vn-acb-pill-status vn-acb-level-"+level);
      status.append(P.node("span","vn-acb-dot"),document.createTextNode(text));
      title.append(status);
      const body = P.node("div","vn-acb-pill-body");
      body.id = "vn-acb-reading-"+item.id;
      const toggle = button("vn-acb-pill-min-btn","",() => {
        if (minimized.has(item.titleEl)) minimized.delete(item.titleEl);
        else minimized.add(item.titleEl);
        if (panel?.view === view) closePanel();
        syncMinimized();
      });
      function syncMinimized() {
        body.hidden = minimized.has(item.titleEl);
        pill.classList.toggle("vn-acb-minimized",body.hidden);
        toggle.setAttribute("aria-expanded",String(!body.hidden));
        toggle.setAttribute("aria-label",body.hidden ? "Mở trợ lý đọc báo" : "Thu gọn trợ lý đọc báo");
        toggle.textContent = body.hidden ? "▴" : "▾";
      }
      toggle.setAttribute("aria-controls",body.id);
      syncMinimized();
      header.append(title,toggle);
      pill.append(header,body);
      if (pred) {
        const modeTxt = pred.input_mode === "full" ? "Có sapo" : "Thiếu sapo";
        const threshTxt = Number.isFinite(pred.effective_threshold)
          ? " · Ngưỡng " + P.format(pred.effective_threshold, 2)
          : " · Chưa có ngưỡng";
        body.append(P.node("p","vn-acb-pill-meta",pred.effective_model + " · " + modeTxt + threshTxt));
        const actions = P.node("div","vn-acb-pill-actions");
        const open = button("vn-acb-pill-btn",C.xaiEvidence(pred) ? "Xem giải thích XAI" : "Xem phân tích",
          event => detailsPanel(view,event.currentTarget));
        open.setAttribute("aria-expanded","false");
        actions.append(open);
        body.append(actions);
      } else if (stage === "pending") {
        const bar = P.node("div","vn-acb-pill-loading-bar");
        bar.append(P.node("span","vn-acb-pill-loading-fill"));
        body.append(P.node("p","vn-acb-pill-meta","Đang phân tích bài viết bằng mô hình local…"), bar);
      } else if (error) {
        body.append(P.node("p","vn-acb-pill-meta",error));
      }
      document.body.append(pill);
      view.nodes.push(pill);
    }
  }

  function updateSummary(items,results,error,code,metrics) {
    const count = results.filter(result => result.is_clickbait).length;
    const yellowCount = results.filter(result => C.level(result) === "yellow").length;
    const scoreOnlyCount = results.filter(C.scoreOnly).length;
    summary = {domain:HOST,totalFound:items.length,totalScanned:results.length,clickbaitCount:count,
      cleanCount:results.length-count-scoreOnlyCount,scoreOnlyCount,yellowCount,error,code,state,
      modelId:settings.modelId,engineMode:error ? "unavailable" : results.length ? C.engine(settings) : "idle",metrics};
    void chrome.runtime.sendMessage({type:"PAGE_SUMMARY_CHANGED"}).catch(() => {});
    if (state !== "pending") {
      for (const listener of listeners) {
        if (listener.generation > generation) continue;
        listeners.delete(listener);
        listener.respond({ok:true,pageStats:summary});
      }
    }
  }

  async function clearToolbarBadge(expiredCheckedAt) {
    try { await chrome.runtime.sendMessage({type:"CLEAR_TAB_BADGE",expiredCheckedAt}); }
    catch { /* The worker may have been reloaded. */ }
  }

  function resetSession() {
    session = null;
    clearTimeout(expires);
    expires = undefined;
    document.documentElement.removeAttribute("data-vn-acb-blur");
  }

  function sameSession(left,right) {
    return left.epoch === right.epoch && C.identity(left.model,settings) === C.identity(right.model,settings);
  }

  function acceptSession(verified) {
    if (session && !sameSession(session,verified)) clearViews();
    else if (session && session.checkedAt > verified.checkedAt) return;
    session = verified;
    clearTimeout(expires);
    expires = setTimeout(() => expireSession(verified),C.SESSION_TTL_MS-(Date.now()-verified.checkedAt));
  }

  function expireSession(lease = session) {
    if (!lease || lease !== session) return;
    if (activeScan !== generation) {
      unavailable("connection");
      return;
    }
    if (expires === undefined) return;
    clearTimeout(expires);
    expires = undefined;
    // Withdraw old results while the generation waits for its own bounded, verified reply.
    document.documentElement.removeAttribute("data-vn-acb-blur");
    clearViews();
    const items = collect();
    for (const item of items) render(item,null,"pending");
    void clearToolbarBadge(lease.checkedAt);
    updateSummary(items,[],null,null,{});
  }

  function unavailable(code,error = C.MESSAGES[code] || C.MESSAGES.backend_error,items = collect()) {
    resetSession();
    if (state === "unavailable" && summary.code === code && fingerprint(items) === previousFingerprint) return;
    generation++;
    clearViews();
    previousFingerprint = fingerprint(items);
    for (const item of items) render(item,null,"unavailable",code,error);
    state = "unavailable";
    void clearToolbarBadge();
    updateSummary(items,[],error,code,{});
  }

  function canUse(view) {
    if (views.get(view.item.id) !== view || !view.pred) return false;
    if (!chrome.runtime?.id) unavailable("connection");
    else if (C.validSession(session,settings)) return true;
    else expireSession();
    return false;
  }

  async function verifyBackend() {
    if (checking || document.hidden || !C.enabledFor(settings,HOST)) return;
    if (state === "ready" && !summary.totalFound) return;
    if (!chrome.runtime?.id) {
      unavailable("connection");
      return;
    }
    checking = true;
    const revision = generation;
    const reply = await C.sendRuntime({type:"CHECK_BACKEND"},3_000);
    checking = false;
    if (revision !== generation) return;
    if (!C.verifiedReply(reply,settings) || reply.online !== true) {
      if (reply?.code === "settings_changed") return;
      unavailable(reply?.ok ? "invalid_response" : reply?.code || "connection",reply?.error);
      return;
    }
    if (session && session.checkedAt > reply.session.checkedAt) return;
    const model = C.selectedModel(reply.session.model,settings);
    if (!model || model.status === "unavailable") {
      unavailable("model_unavailable",model?.unavailable_reason || C.MESSAGES.model_unavailable);
      return;
    }
    const hadSession = Boolean(session);
    const changed = !hadSession || !sameSession(session,reply.session);
    if (changed && hadSession) generation++;
    acceptSession(reply.session);
    if (state === "unavailable" || (changed && (hadSession || state !== "pending"))) schedule(true);
  }

  async function scan(force = false) {
    const start = performance.now();
    if (!C.enabledFor(settings,HOST)) {
      generation++;
      resetSession();
      clearViews();
      clearToolbarBadge();
      state = "disabled";
      updateSummary([],[],C.MESSAGES.disabled,"disabled",{});
      return;
    }
    if (!force && state === "pending") return;
    const items = collect();
    const fingerprintNow = fingerprint(items);
    const scanMs = performance.now()-start;
    if (!force && fingerprintNow === previousFingerprint && state !== "idle") return;
    previousFingerprint = fingerprintNow;
    const expectedGeneration = ++generation;
    const present = new Map(items.map(item => [item.id,item]));
    for (const [id,view] of views) {
      if (!present.has(id) || inputKey(present.get(id)) !== inputKey(view.item)) {
        removeView(view);
        views.delete(id);
      }
    }
    if (!items.length) {
      state = "ready";
      clearToolbarBadge();
      updateSummary([],[],null,null,{});
      return;
    }
    state = "pending";
    updateSummary(items,[],null,null,{});
    for (const item of items) {
      if (!views.has(item.id)) render(item,null,"pending");
    }

    activeScan = expectedGeneration;
    const reply = await C.sendRuntime({type:C.PREDICT.batch,
      items:items.map(item => ({id:item.id,title:item.title,lead_paragraph:item.lead}))},
      5_000+Math.ceil(items.length/100)*C.predictionTimeout(settings));
    if (activeScan === expectedGeneration) activeScan = undefined;
    if (expectedGeneration !== generation) return;
    if (reply?.code === "settings_changed") {
      unavailable(reply.code,reply.error);
      return;
    }

    if (!C.replyBatch(reply,settings,items) || (session && !sameSession(session,reply.session) &&
        reply.session.checkedAt <= session.checkedAt)) {
      unavailable(reply?.ok ? "invalid_response" : reply?.code || "connection",reply?.error);
      return;
    }
    acceptSession(reply.session);
    document.documentElement.toggleAttribute("data-vn-acb-blur",settings.blurClickbait);
    previousFingerprint = fingerprintNow;
    const results = reply.results;
    const byId = new Map(results.map(result => [result.id,result]));
    const current = collect();
    const changed = fingerprint(current) !== fingerprintNow;
    for (const item of current) {
      const submitted = present.get(item.id);
      if (submitted && inputKey(item) === inputKey(submitted)) {
        render(item,byId.get(item.id),"ready",null,null,reply.backendInstance);
      }
    }
    state = "ready";
    const metrics = {scanMs,endToEndMs:performance.now()-start,...reply?.metrics};
    updateSummary(items,results,null,null,metrics);
    performance.measure("vn-acb-scan",{start,end:performance.now(),detail:{
      found:items.length,classified:results.length,...metrics
    }});
    const measurements = performance.getEntriesByName("vn-acb-scan","measure");
    if (measurements.length > 100) performance.clearMeasures("vn-acb-scan");
    if (changed) schedule();
  }

  function schedule(force = false) {
    forcedScan ||= force;
    if (timer) return;
    timer = setTimeout(() => {
      timer = null;
      const force = forcedScan;
      forcedScan = false;
      void scan(force);
    },140);
  }

  function owned(node) {
    const el = node.nodeType === 1 ? node : node.parentElement;
    return Boolean(el?.closest(OWNED));
  }

  function pageMutation(record) {
    if (owned(record.target)) return false;
    if (record.attributeName === "class") {
      const siteClasses = value => (value || "").split(/\s+/).filter(name => name &&
        name !== "vn-acb-blurred-title").join(" ");
      return siteClasses(record.oldValue) !== siteClasses(record.target.getAttribute("class"));
    }
    if (record.type !== "childList") return true;
    return [...record.addedNodes,...record.removedNodes].some(node => !owned(node));
  }

  chrome.storage.onChanged.addListener((changes,area) => {
    if (area !== "local" || !SETTING_KEYS.some(key => Object.hasOwn(changes,key))) return;
    for (const key of SETTING_KEYS) {
      if (!changes[key]) continue;
      if (changes[key].newValue === undefined) delete rawSettings[key];
      else rawSettings[key] = changes[key].newValue;
    }
    const replacement = C.normalizeSettings(rawSettings);
    if (SETTING_KEYS.every(key => JSON.stringify(replacement[key]) === JSON.stringify(settings[key]))) return;
    generation++;
    settings = replacement;
    resetSession();
    clearViews();
    if (C.enabledFor(settings,HOST)) {
      void clearToolbarBadge();
      const items = collect();
      state = "pending";
      for (const item of items) render(item,null,"pending");
      updateSummary(items,[],null,null,{});
      schedule(true);
    } else {
      clearTimeout(timer);
      timer = null;
      forcedScan = false;
      clearToolbarBadge();
      state = "disabled";
      updateSummary([],[],C.MESSAGES.disabled,"disabled",{});
    }
  });

  chrome.runtime.onMessage.addListener((message,sender,respond) => {
    if (message.type === "GET_PAGE_SUMMARY") {
      if (session && !C.validSession(session,settings)) expireSession();
      respond({ok:true,pageStats:{...summary,session:C.validSession(session,settings) ? session : null}});
    }
    if (message.type === "RESCAN") {
      schedule(true);
      if (message.waitForSummary) {
        listeners.add({generation:generation+1,respond});
        return true;
      }
      respond({ok:true});
    }
    return false;
  });
  document.addEventListener("pointerdown",event => {
    if (panel && !panel.box.contains(event.target) && !panel.trigger.contains(event.target)) closePanel();
  });
  document.addEventListener("keydown",event => {
    if (event.key !== "Escape" || !panel) return;
    if (panel.box.contains(event.target) || panel.trigger.contains(event.target)) {
      event.preventDefault();
      closePanel(true);
    } else closePanel();
  });
  window.addEventListener("scroll",positionPanel,{passive:true});
  window.addEventListener("resize",positionPanel,{passive:true});
  window.addEventListener("vn-acb-rescan",() => schedule(false));
  document.addEventListener("visibilitychange",() => {
    if (!document.hidden) {
      if (session && !C.validSession(session,settings)) expireSession();
      void verifyBackend();
    }
  });

  (async () => {
    rawSettings = await chrome.storage.local.get(null).catch(() => ({}));
    settings = C.normalizeSettings(rawSettings);
    for (const node of document.querySelectorAll(OWNED+",.vn-acb-badge,.vn-acb-reading-pill,#vn-acb-hovercard")) node.remove();
    for (const title of document.querySelectorAll(".vn-acb-blurred-title")) {
      title.classList.remove("vn-acb-blurred-title");
    }
    resetSession();
    const observer = new MutationObserver(records => {
      if (records.some(pageMutation)) schedule(false);
    });
    observer.observe(document.body,{subtree:true,childList:true,characterData:true,attributes:true,attributeOldValue:true,
      attributeFilter:["href","title","aria-label","data-acb-sapo","hidden","aria-hidden","class"]});
    setInterval(() => {
      if (!document.hidden && C.enabledFor(settings,HOST) && state === "ready" && summary.totalScanned) schedule(true);
    },30_000);
    setInterval(() => void verifyBackend(),C.HEALTH_POLL_MS);
    void scan(true);
  })();
})();
