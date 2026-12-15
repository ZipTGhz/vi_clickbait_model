/* Standalone local preview for explicitly marked sample articles. */
(() => {
  "use strict";
  const C = ClickbaitContract, P = ClickbaitPresentation;
  const find = selector => document.querySelector(selector);
  const title = find("#detail-h1"), sapo = find("#detail-sapo"), detail = find("#demo-detail-result");
  const status = find("#ext-detect-text"), start = find("#preview-start"), blur = find("#fallback-blur-toggle");
  const blurWrap = find("#fallback-blur-Wrap");
  const thresholds = find("#preview-thresholds");
  const overrideFields = {full:find("#preview-threshold-full"),masked:find("#preview-threshold-masked")};
  const articles = Array.from(document.querySelectorAll(".news-card")).map((card,index) => ({
    id:String(index),card,link:card.querySelector(".article-link"),lead:card.querySelector(".description").textContent.trim()
  }));
  const items = articles.map(({id,link,lead}) => ({id,title:link.textContent.trim(),lead_paragraph:lead}));
  const results = new Map();
  const previews = [];
  const revealed = new Set();
  let selected = 0, activeRequest;
  const hasExtension = () => document.documentElement.dataset.vnAcbActive === "1";

  function btn(text, onClick) {
    const button = P.node("button","demo-action",text);
    button.type = "button";
    button.addEventListener("click",onClick);
    return button;
  }

  function clearPreview() {
    for (const node of previews) node.remove();
    previews.length = 0;
    for (const {link} of articles) link.classList.remove("demo-blurred");
    detail.replaceChildren();
  }

  function extensionReady() {
    if (!hasExtension()) return;
    activeRequest?.abort();
    clearPreview();
    blurWrap.hidden = true;
    start.hidden = true;
    thresholds.hidden = true;
    status.textContent = "Tiện ích đang quản lý cảnh báo trên trang mẫu";
  }

  function feedback(item,result) {
    const status = P.node("span","demo-feedback");
    status.setAttribute("role","status");
    const button = btn("Báo nhầm",async () => {
      button.disabled = true;
      try {
        const response = await fetch("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({url:location.href,title:item.title,lead_paragraph:item.lead_paragraph,
            predicted_label:result.label,user_suggested_label:result.is_clickbait ? "non-clickbait" : "clickbait"}),
          signal:AbortSignal.timeout(3000)});
        if (!response.ok) throw new Error("Feedback failed");
        status.textContent = "Đã gửi phản hồi.";
      } catch {
        status.textContent = "Gửi thất bại. Thử lại.";
        button.disabled = false;
      }
    });
    button.setAttribute("aria-label","Báo nhầm phân loại cho backend local");
    detail.append(button,status);
  }

  function renderDetail() {
    detail.replaceChildren();
    detail.removeAttribute("data-level");
    const item = items[selected], result = results.get(item.id);
    if (hasExtension() || !result) return;
    detail.dataset.level = C.level(result);
    P.renderPrediction(detail,result,{showMeter:true});
    feedback(item,result);
  }

  function syncSelectedCard() {
    for (const [index, {card}] of articles.entries()) {
      card.classList.toggle("is-selected", index === selected);
    }
  }

  const hcNames = {
    title_char_len:"Độ dài tiêu đề",title_word_count:"Số từ trong tiêu đề",
    lead_char_len:"Độ dài sapo",lead_word_count:"Số từ trong sapo",
    has_question:"Dấu chấm hỏi",has_exclamation:"Dấu chấm than",has_quotes:"Dấu trích dẫn",
    has_ellipsis:"Dấu bỏ lửng",num_digits:"Số chữ số",has_number:"Có chữ số",
    all_caps_count:"Từ viết hoa toàn bộ",upper_ratio:"Tỷ lệ ký tự viết hoa"
  };

  function compactXaiLine(result) {
    const groups = C.xaiEvidence(result);
    if (!groups) return "";
    const formatRow = (sign, row) => {
      const label = row.branch === "hc"
        ? (hcNames[row.feature] || row.feature)
        : "“" + row.feature.replaceAll("_", " ") + "”";
      return sign + label;
    };
    const parts = [...new Set(groups.positive.slice(0, 3).map(row => formatRow("+", row)))];
    if (!parts.length) {
      parts.push(...new Set(groups.negative.slice(0, 2).map(row => formatRow("−", row))));
    }
    return parts.length ? "XAI: " + parts.join(", ") : "";
  }

  function renderPreview() {
    clearPreview();
    for (const {id,card,link} of articles) {
      const result = results.get(id);
      if (!result) continue;
      const badge = P.node("span","vn-acb-badge vn-acb-badge-"+C.level(result),P.badgeLabel(result));
      badge.prepend(P.node("span","vn-acb-dot"));
      const metaRow = card.querySelector(".meta-row");
      if (metaRow) {
        metaRow.append(badge);
        previews.push(badge);
      }
      const strip = P.node("div","demo-preview-strip");
      const xaiText = compactXaiLine(result);
      if (xaiText) strip.append(P.node("span","demo-xai-inline",xaiText));
      const explanation = P.node("details","demo-explanation");
      explanation.append(P.node("summary",null,"Xem giải thích chi tiết"));
      P.renderPrediction(explanation,result,{showMeter:true});
      strip.append(explanation);
      card.append(strip);
      previews.push(strip);
      if (blur.checked && result.is_clickbait && !revealed.has(id)) {
        link.classList.add("demo-blurred");
        const show = btn("Xem lại tiêu đề",() => {
          revealed.add(id);
          link.classList.remove("demo-blurred");
          show.remove();
          link.focus();
        });
        link.after(show);
        previews.push(show);
      }
    }
    renderDetail();
  }

  for (const [index,{link}] of articles.entries()) {
    link.addEventListener("click",event => {
      event.preventDefault();
      selected = index;
      syncSelectedCard();
      title.textContent = items[index].title;
      sapo.textContent = items[index].lead_paragraph;
      renderDetail();
      window.dispatchEvent(new Event("vn-acb-rescan"));
    });
  }
  syncSelectedCard();
  blur.addEventListener("change",renderPreview);
  start.addEventListener("click",async () => {
    if (hasExtension()) return extensionReady();
    for (const input of Object.values(overrideFields)) if (!input.reportValidity()) return;
    const pair = Object.fromEntries(Object.entries(overrideFields).map(([mode,input]) =>
      [mode,input.value ? input.valueAsNumber : null]));
    const custom = Object.values(pair).some(value => value !== null);
    const settings = custom ? {...C.SETTINGS,thresholdMode:"custom",
      thresholdProfiles:{[C.DEFAULT_MODEL_ID]:pair}} : C.SETTINGS;
    start.disabled = true;
    status.textContent = "Đang phân tích mẫu…";
    const controller = new AbortController();
    activeRequest = controller;
    const signal = AbortSignal.any([controller.signal,AbortSignal.timeout(5000)]);
    try {
      const healthResponse = await fetch("/api/health",{signal});
      const health = healthResponse.ok ? await healthResponse.json() : null;
      if (!C.validHealth(health)) throw new Error("Backend unavailable");
      const response = await fetch("/api/predict_batch",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({items,...C.policyBody(settings)}),signal});
      const data = response.ok ? await response.json() : null;
      if (data?.backend_instance !== health.backend_instance || data?.results?.length !== items.length
          || !items.every(item => data.results.some(result => result.id === item.id && C.validResult(result,health,settings)))) {
        throw new Error("Response unavailable");
      }
      if (hasExtension()) return extensionReady();
      results.clear();
      for (const result of data.results) results.set(result.id,result);
      status.textContent = "LR local · "+results.size+" mẫu đã phân loại";
      blurWrap.hidden = false;
      renderPreview();
    } catch {
      if (!hasExtension()) {
        results.clear();
        clearPreview();
        blurWrap.hidden = true;
        status.textContent = "Backend không khả dụng · Chưa phân loại";
      }
    } finally {
      activeRequest = null;
      start.disabled = false;
    }
  });
  const observer = new MutationObserver(extensionReady);
  observer.observe(document.documentElement,{attributes:true,attributeFilter:["data-vn-acb-active"]});
  if (location.protocol === "file:" && !hasExtension()) {
    start.hidden = true;
    thresholds.hidden = true;
    status.textContent = "Mở báo mẫu qua Web App để chạy bản xem trước";
  }
  extensionReady();
})();
