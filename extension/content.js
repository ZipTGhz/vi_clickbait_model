/**
 * Content Script — Anti-Clickbait VN
 * Thực thi Tầng 1 (In-Page Ambient Badges & Hovercard) và Tầng 2 (Reading Assistant)
 * trên các báo điện tử Việt Nam và trang thử nghiệm (/demo-news).
 */

(() => {
  if (window.__VN_ACB_INITIALIZED__) return;
  window.__VN_ACB_INITIALIZED__ = true;
  document.documentElement.dataset.vnAcbActive = "1";

  let currentSettings = {
    enabled: true,
    blurClickbait: false,
    showHoverSummary: true,
    showReadingAssistant: true,
    sensitivity: 0.50,
    whitelistedDomains: []
  };

  const pageArticlesMap = new Map();
  let pageStats = {
    domain: window.location.hostname.replace(/^www\./, "") || "localhost",
    totalScanned: 0,
    clickbaitCount: 0,
    yellowCount: 0,
    cleanCount: 0,
    engineMode: "local_ml"
  };

  const supportsPopover =
    typeof HTMLElement !== "undefined" &&
    Object.hasOwn(HTMLElement.prototype, "popover");
  const supportsAnchor =
    typeof CSS !== "undefined" &&
    typeof CSS.supports === "function" &&
    CSS.supports("position-area: block-end");

  let tooltipEl = null;
  let tooltipHideTimer = null;
  let activeAnchorEl = null;
  let activeArticleId = null;
  let readingPillEl = null;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function createSvgIcon(name, size = 14) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.5");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");

    const paths = {
      shield: [
        "M12 2.5L4.5 5.5V11.2C4.5 16.1 7.7 20.5 12 21.8C16.3 20.5 19.5 16.1 19.5 11.2V5.5L12 2.5Z",
        "M8.5 12.2H15.5"
      ],
      "pen-line": [
        "M12 20h9",
        "M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"
      ],
      flag: [
        "M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z",
        "M4 22v-7"
      ],
      check: ["M20 6 9 17l-5-5"],
      "rotate-ccw": [
        "M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8",
        "M3 3v5h5"
      ],
      "chevron-down": ["M6 9l6 6 6-6"],
      "chevron-up": ["M18 15l-6-6-6 6"]
    };

    for (const d of paths[name] || []) {
      const p = document.createElementNS(ns, "path");
      p.setAttribute("d", d);
      svg.appendChild(p);
    }
    return svg;
  }

  function formatBadgeLabel(pred) {
    const pct = Math.round(Number(pred.prob_clickbait || 0) * 100);
    if (pred.badge_level === "red") return `Giật tít · ${pct}%`;
    if (pred.badge_level === "yellow") return `Chú ý · ${pct}%`;
    return "Trung lập";
  }

  function formatVerdict(pred) {
    if (pred.badge_level === "red") return "Giật tít cao";
    if (pred.badge_level === "yellow") return "Có yếu tố gây tò mò";
    return "Tiêu đề trung lập";
  }

  /**
   * 1. HOVERCARD POPOVER DÙNG CHUNG TRÊN TRANG
   */
  function ensureTooltipElement() {
    if (tooltipEl) return tooltipEl;

    tooltipEl = document.createElement("div");
    tooltipEl.id = "vn-acb-hovercard";
    tooltipEl.className = "vn-acb-tooltip";
    tooltipEl.setAttribute("role", "tooltip");
    if (supportsPopover) {
      tooltipEl.setAttribute("popover", "manual");
    } else {
      tooltipEl.style.display = "none";
    }

    tooltipEl.addEventListener("mouseenter", () => {
      if (tooltipHideTimer) clearTimeout(tooltipHideTimer);
    });
    tooltipEl.addEventListener("mouseleave", () => {
      hideTooltip();
    });
    tooltipEl.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        const trigger = activeAnchorEl;
        hideTooltipNow();
        if (trigger) trigger.focus();
      }
    });

    document.body.appendChild(tooltipEl);
    return tooltipEl;
  }

  function positionTooltipFallback(tt, anchorEl) {
    const rect = anchorEl.getBoundingClientRect();
    const ttWidth = 344;
    const ttHeight = tt.offsetHeight || 220;

    let left = rect.left;
    if (left + ttWidth > window.innerWidth - 16) {
      left = window.innerWidth - ttWidth - 16;
    }
    if (left < 12) left = 12;

    let top = rect.bottom + 8;
    if (top + ttHeight > window.innerHeight - 16) {
      top = Math.max(12, rect.top - ttHeight - 8);
    }

    tt.style.inset = "auto";
    tt.style.margin = "0";
    tt.style.left = `${left}px`;
    tt.style.top = `${top}px`;
  }

  function clearActiveAnchor() {
    if (activeAnchorEl) {
      activeAnchorEl.setAttribute("aria-expanded", "false");
      if (supportsAnchor) {
        activeAnchorEl.style.removeProperty("anchor-name");
      }
      activeAnchorEl = null;
    }
  }

  function hideTooltipNow() {
    if (tooltipHideTimer) {
      clearTimeout(tooltipHideTimer);
      tooltipHideTimer = null;
    }
    clearActiveAnchor();
    if (!tooltipEl) return;

    if (supportsPopover) {
      try {
        if (tooltipEl.matches(":popover-open")) {
          tooltipEl.hidePopover();
        }
      } catch (_) {
        // Bỏ qua nếu element đã bị gỡ khỏi DOM
      }
    } else {
      tooltipEl.classList.remove("vn-acb-visible");
      setTimeout(() => {
        if (tooltipEl && !tooltipEl.classList.contains("vn-acb-visible")) {
          tooltipEl.style.display = "none";
        }
      }, 180);
    }
  }

  function hideTooltip() {
    if (tooltipHideTimer) clearTimeout(tooltipHideTimer);
    tooltipHideTimer = setTimeout(() => {
      hideTooltipNow();
    }, 180);
  }

  function renderTooltipContent(tt, item, pred) {
    const level = ["red", "yellow", "green"].includes(pred.badge_level)
      ? pred.badge_level
      : "green";
    const pct = Math.round(Number(pred.prob_clickbait || 0) * 100);
    const ratio = Math.max(Number(pred.prob_clickbait || 0), 0.04);

    tt.className = `vn-acb-tooltip vn-acb-level-${level}`;

    const header = el("div", "vn-acb-tt-header");
    const verdict = el("div", "vn-acb-tt-verdict");
    verdict.append(
      el("span", "vn-acb-dot"),
      document.createTextNode(formatVerdict(pred))
    );
    header.append(verdict, el("span", "vn-acb-tt-score", `${pct}%`));

    const meter = el("div", "vn-acb-tt-meter");
    const fill = el("div", "vn-acb-tt-meter-fill");
    fill.style.setProperty("--vn-acb-ratio", String(ratio));
    meter.appendChild(fill);

    const nodes = [header, meter];

    const reasonsList = (pred.reasons_vi || []).slice(0, 2);
    if (reasonsList.length > 0) {
      const reasonsWrap = el("div", "vn-acb-tt-reasons");
      for (const reason of reasonsList) {
        reasonsWrap.appendChild(el("p", "vn-acb-tt-reason-item", reason));
      }
      nodes.push(reasonsWrap);
    }

    const triggers = pred.trigger_words || [];
    const chipsWrap = el("div", "vn-acb-tt-chips");
    if (triggers.length > 0) {
      for (const trig of triggers) {
        chipsWrap.appendChild(el("span", "vn-acb-tt-chip", trig.word));
      }
    } else {
      chipsWrap.appendChild(
        el("span", "vn-acb-tt-muted", "Không phát hiện từ khóa kích động")
      );
    }
    nodes.push(chipsWrap);

    const sapoBox = el("div", "vn-acb-tt-sapo");
    const sapoText = el("div", "vn-acb-tt-sapo-text", pred.quick_summary || "");
    sapoText.id = "vn-acb-tt-sapo-text";
    sapoBox.append(
      el("div", "vn-acb-tt-sapo-label", "Tóm tắt nội dung (Sapo)"),
      sapoText
    );
    nodes.push(sapoBox);

    const showDeclickbaitBtn =
      (pred.is_clickbait || pred.badge_level === "yellow") &&
      pred.declickbait_title &&
      pred.declickbait_title !== item.originalTitle;

    if (showDeclickbaitBtn) {
      const actions = el("div", "vn-acb-tt-actions");

      const neutralBtn = el("button", "vn-acb-tt-btn vn-acb-tt-btn-primary");
      neutralBtn.type = "button";
      neutralBtn.append(
        createSvgIcon("pen-line", 14),
        el("span", "", "Đổi tiêu đề trung lập")
      );
      neutralBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (item.titleEl) {
          item.titleEl.textContent = pred.declickbait_title;
          item.titleEl.classList.add("vn-acb-rewritten");
          item.titleEl.classList.remove("vn-acb-blurred-title");
          neutralBtn.replaceChildren(
            createSvgIcon("check", 14),
            el("span", "", "Đã đổi tiêu đề")
          );
          neutralBtn.disabled = true;
        }
      });

      const reportBtn = el("button", "vn-acb-tt-btn");
      reportBtn.type = "button";
      reportBtn.append(
        createSvgIcon("flag", 14),
        el("span", "", "Báo nhầm")
      );
      reportBtn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        reportBtn.disabled = true;
        let ok = false;
        try {
          const resp = await chrome.runtime.sendMessage({
            type: "SUBMIT_FEEDBACK",
            payload: {
              url: item.linkUrl || window.location.href,
              title: item.originalTitle,
              lead_paragraph: item.leadText || "",
              predicted_label: pred.label,
              user_suggested_label: pred.is_clickbait ? "non-clickbait" : "clickbait"
            }
          });
          ok = Boolean(resp && resp.ok);
        } catch (_) {
          ok = false;
        }
        if (ok) {
          reportBtn.replaceChildren(
            createSvgIcon("check", 14),
            el("span", "", "Đã gửi")
          );
        } else {
          reportBtn.disabled = false;
          reportBtn.replaceChildren(
            createSvgIcon("flag", 14),
            el("span", "", "Lỗi gửi (Offline)")
          );
        }
      });

      actions.append(neutralBtn, reportBtn);
      nodes.push(actions);
    }

    tt.replaceChildren(...nodes);
  }

  async function showTooltipForArticle(articleId, anchorEl) {
    if (!currentSettings.showHoverSummary) return;
    const item = pageArticlesMap.get(articleId);
    if (!item || !item.prediction) return;

    if (tooltipHideTimer) {
      clearTimeout(tooltipHideTimer);
      tooltipHideTimer = null;
    }

    const tt = ensureTooltipElement();
    activeArticleId = articleId;
    renderTooltipContent(tt, item, item.prediction);

    clearActiveAnchor();
    activeAnchorEl = anchorEl;
    activeAnchorEl.setAttribute("aria-expanded", "true");

    if (supportsAnchor && supportsPopover) {
      anchorEl.style.setProperty("anchor-name", "--vn-acb-anchor");
    }

    if (supportsPopover) {
      try {
        if (!tt.matches(":popover-open")) {
          tt.showPopover();
        }
      } catch (_) {
        // Fallback nếu phần tử chưa gắn vào document
      }
      if (!supportsAnchor) {
        positionTooltipFallback(tt, anchorEl);
      }
    } else {
      tt.style.display = "block";
      positionTooltipFallback(tt, anchorEl);
      requestAnimationFrame(() => tt.classList.add("vn-acb-visible"));
    }

    if (
      (!item.leadText || item.leadText.length < 15) &&
      item.linkUrl &&
      item.linkUrl.startsWith("http") &&
      !item.sapoFetched
    ) {
      item.sapoFetched = true;
      const sapoEl = tt.querySelector("#vn-acb-tt-sapo-text");
      if (sapoEl) {
        sapoEl.textContent = "Đang trích xuất Sapo từ bài viết...";
      }
      try {
        const resp = await chrome.runtime.sendMessage({
          type: "FETCH_ARTICLE_SAPO",
          url: item.linkUrl,
          title: item.originalTitle
        });
        if (activeArticleId !== articleId) return;
        if (resp && resp.ok && resp.result) {
          item.prediction = resp.result;
          item.leadText = resp.result.quick_summary;
          renderTooltipContent(tt, item, resp.result);
        } else {
          const currentSapoEl = document.getElementById("vn-acb-tt-sapo-text");
          if (currentSapoEl) {
            currentSapoEl.textContent = item.prediction.quick_summary || "";
          }
        }
      } catch (_) {
        if (activeArticleId === articleId) {
          const currentSapoEl = document.getElementById("vn-acb-tt-sapo-text");
          if (currentSapoEl) {
            currentSapoEl.textContent = item.prediction.quick_summary || "";
          }
        }
      }
    }
  }

  /**
   * 2. THU THẬP CÁC BÀI BÁO TRÊN TRANG CHỦ / CHUYÊN MỤC (TẦNG 1)
   */
  function collectArticleElements() {
    const candidates = [];
    const seenTitleNodes = new Set();

    const headlineLinks = document.querySelectorAll(
      "[data-acb-title], h1 a, h2 a, h3 a, h4 a, .title-news a, .article-title a, .story__heading a, .knswli-title a, a.title, a.tit, a.post-title, a.article-title, .title a, .tit a"
    );

    headlineLinks.forEach((linkEl) => {
      if (seenTitleNodes.has(linkEl)) return;
      if (linkEl.closest(".vn-acb-reading-pill") || linkEl.closest(".vn-acb-tooltip")) return;

      const text = (linkEl.textContent || "").replace(/\s+/g, " ").trim();
      if (text.length < 26 || text.split(/\s+/).length < 6) return;

      seenTitleNodes.add(linkEl);

      const card =
        linkEl.closest("[data-acb-article], article, .item-news, .box-category-item, .knswli, .news-item, .story, .news, .item, li, .card") ||
        linkEl.parentElement?.parentElement;

      let leadText = "";
      if (card) {
        const sapoAttr = card.getAttribute("data-acb-sapo");
        if (sapoAttr) {
          leadText = sapoAttr.trim();
        } else {
          const descEl = card.querySelector(
            "[data-acb-sapo], .description, .sapo, .summary, .article-excerpt, .knswli-sapo, .story__summary, p"
          );
          if (descEl && descEl !== linkEl && !descEl.contains(linkEl)) {
            leadText = (descEl.textContent || "").replace(/\s+/g, " ").trim();
          }
        }
      }

      candidates.push({
        titleEl: linkEl,
        containerEl: linkEl.parentElement || linkEl,
        originalTitle: text,
        leadText,
        linkUrl: linkEl.href || ""
      });
    });

    return candidates.slice(0, 60);
  }

  /**
   * 3. QUÉT VÀ GẮN NHÃN TÍN HIỆU (TẦNG 1) VỚI rAF BATCHING
   */
  function renderBadgeForItem(item, pred) {
    const level = ["red", "yellow", "green"].includes(pred.badge_level)
      ? pred.badge_level
      : "green";

    const badge = document.createElement("button");
    badge.type = "button";
    badge.className = `vn-acb-badge vn-acb-badge-${level}`;
    badge.setAttribute("aria-expanded", "false");
    badge.setAttribute("aria-label", `Mức độ giật tít: ${formatBadgeLabel(pred)}`);

    badge.append(
      el("span", "vn-acb-dot"),
      el("span", "", formatBadgeLabel(pred))
    );

    if (currentSettings.blurClickbait && pred.is_clickbait) {
      item.titleEl.classList.add("vn-acb-blurred-title");
    }

    badge.addEventListener("mouseenter", () => {
      void showTooltipForArticle(item.id, badge);
    });
    badge.addEventListener("focus", () => {
      void showTooltipForArticle(item.id, badge);
    });
    badge.addEventListener("mouseleave", () => {
      hideTooltip();
    });
    badge.addEventListener("blur", (event) => {
      if (tooltipEl && event.relatedTarget && tooltipEl.contains(event.relatedTarget)) {
        return;
      }
      hideTooltip();
    });
    badge.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      void showTooltipForArticle(item.id, badge);
    });
    badge.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        hideTooltipNow();
      }
    });

    const insertTarget = item.titleEl.closest("a") || item.titleEl;
    insertTarget.insertAdjacentElement("afterend", badge);
    item.badgeEl = badge;
  }

  async function scanAndAnnotatePage() {
    hideTooltipNow();
    document.querySelectorAll(".vn-acb-badge").forEach(node => node.remove());
    document.querySelectorAll(".vn-acb-blurred-title").forEach(node => {
      node.classList.remove("vn-acb-blurred-title");
    });
    pageArticlesMap.clear();

    if (!currentSettings.enabled) return;
    const domain = window.location.hostname.replace(/^www\./, "");
    if ((currentSettings.whitelistedDomains || []).includes(domain)) return;

    const articles = collectArticleElements();
    if (articles.length === 0) return;

    const batchPayload = [];
    articles.forEach((art, idx) => {
      const id = `acb_art_${idx}`;
      pageArticlesMap.set(id, { ...art, id, prediction: null, badgeEl: null });
      batchPayload.push({
        id,
        title: art.originalTitle,
        lead_paragraph: art.leadText || ""
      });
    });

    try {
      const response = await chrome.runtime.sendMessage({
        type: "PREDICT_BATCH",
        items: batchPayload
      });
      if (!response || !response.ok || !response.results) return;

      let cbCount = 0;
      let yellowCount = 0;
      let cleanCount = 0;

      const BATCH_SIZE = 20;
      for (let i = 0; i < response.results.length; i += BATCH_SIZE) {
        const chunk = response.results.slice(i, i + BATCH_SIZE);
        await new Promise((resolve) => {
          requestAnimationFrame(() => {
            for (const pred of chunk) {
              const item = pageArticlesMap.get(pred.id);
              if (!item) continue;
              item.prediction = pred;

              if (pred.badge_level === "red") cbCount++;
              else if (pred.badge_level === "yellow") yellowCount++;
              else cleanCount++;

              renderBadgeForItem(item, pred);
            }
            resolve();
          });
        });
        if (globalThis.scheduler?.yield) {
          await globalThis.scheduler.yield();
        }
      }

      pageStats = {
        domain: domain || "demo-news",
        totalScanned: response.results.length,
        clickbaitCount: cbCount,
        yellowCount,
        cleanCount,
        engineMode: response.engine || "local_ml"
      };
    } catch (_) {
      // Bỏ qua khi context bị hủy
    }
  }

  /**
   * 4. TẦNG 2: TRỢ LÝ ĐỌC BÀI CHI TIẾT (READING ASSISTANT)
   */
  async function initReadingAssistantIfDetailPage() {
    if (readingPillEl) {
      readingPillEl.remove();
      readingPillEl = null;
    }
    if (!currentSettings.enabled || !currentSettings.showReadingAssistant) return;
    const domain = window.location.hostname.replace(/^www\./, "");
    if ((currentSettings.whitelistedDomains || []).includes(domain)) return;

    const h1El = document.querySelector(
      "[data-acb-detail-title], h1.title-detail, h1.article-title, h1.the-article-title, h1.kbwc-title, h1.detail-title, h1"
    );
    const sapoEl = document.querySelector(
      "[data-acb-detail-sapo], p.description, h2.sapo, div.sapo, h2.detail-sapo, .singular-sapo, .article-sapo, .summary, .cms-desc"
    );

    if (!h1El || (!h1El.hasAttribute("data-acb-detail-title") && h1El.querySelector("a"))) return;
    const titleText = (h1El.textContent || "").replace(/\s+/g, " ").trim();
    if (titleText.length < 20) return;
    const leadText = sapoEl ? (sapoEl.textContent || "").replace(/\s+/g, " ").trim() : "";

    try {
      const resp = await chrome.runtime.sendMessage({
        type: "PREDICT_SINGLE",
        title: titleText,
        lead_paragraph: leadText
      });
      if (!resp || !resp.ok || !resp.result) return;
      renderReadingPill(h1El, titleText, leadText, resp.result);
    } catch (_) {
      // Bỏ qua khi không kết nối được service worker
    }
  }

  function renderReadingPill(h1El, originalTitle, leadText, pred) {
    if (readingPillEl) readingPillEl.remove();

    const level = ["red", "yellow", "green"].includes(pred.badge_level)
      ? pred.badge_level
      : "green";

    const pill = document.createElement("aside");
    pill.className = "vn-acb-reading-pill";
    pill.setAttribute("aria-label", "Trợ lý đọc báo");

    const header = el("div", "vn-acb-pill-header");
    const titleWrap = el("div", "vn-acb-pill-title-wrap");
    const statusBadge = el("span", `vn-acb-pill-status vn-acb-level-${level}`);
    statusBadge.append(
      el("span", "vn-acb-dot"),
      el("span", "", formatBadgeLabel(pred))
    );
    titleWrap.append(
      createSvgIcon("shield", 16),
      el("span", "", "Trợ lý đọc báo"),
      statusBadge
    );

    const minBtn = el("button", "vn-acb-pill-min-btn");
    minBtn.type = "button";
    minBtn.setAttribute("aria-expanded", "true");
    minBtn.setAttribute("aria-label", "Thu gọn trợ lý đọc báo");
    minBtn.appendChild(createSvgIcon("chevron-down", 16));

    header.append(titleWrap, minBtn);

    const bodyEl = el("div", "vn-acb-pill-body");
    const reasonText = (pred.reasons_vi && pred.reasons_vi[0]) || "";
    if (reasonText) {
      bodyEl.appendChild(el("p", "vn-acb-pill-reason", reasonText));
    }

    if (pred.is_clickbait && pred.declickbait_title) {
      const rewriteBox = el("div", "vn-acb-pill-rewrite");
      rewriteBox.append(
        el("span", "vn-acb-pill-rewrite-label", "Tiêu đề trung lập sát nội dung"),
        el("span", "vn-acb-pill-rewrite-text", pred.declickbait_title)
      );
      bodyEl.appendChild(rewriteBox);
    }

    const actions = el("div", "vn-acb-pill-actions");
    let isReplaced = false;

    if (pred.is_clickbait && pred.declickbait_title) {
      const declickBtn = el("button", "vn-acb-pill-btn vn-acb-primary");
      declickBtn.type = "button";
      declickBtn.append(
        createSvgIcon("pen-line", 14),
        el("span", "", "Đổi tiêu đề bài")
      );
      declickBtn.addEventListener("click", () => {
        if (!isReplaced) {
          h1El.textContent = pred.declickbait_title;
          h1El.classList.add("vn-acb-rewritten");
          declickBtn.replaceChildren(
            createSvgIcon("rotate-ccw", 14),
            el("span", "", "Khôi phục tiêu đề gốc")
          );
          isReplaced = true;
        } else {
          h1El.textContent = originalTitle;
          h1El.classList.remove("vn-acb-rewritten");
          declickBtn.replaceChildren(
            createSvgIcon("pen-line", 14),
            el("span", "", "Đổi tiêu đề bài")
          );
          isReplaced = false;
        }
      });
      actions.appendChild(declickBtn);
    }

    const fbBtn = el("button", "vn-acb-pill-btn");
    fbBtn.type = "button";
    fbBtn.append(
      createSvgIcon("flag", 14),
      el("span", "", "Báo nhầm")
    );
    fbBtn.addEventListener("click", async () => {
      fbBtn.disabled = true;
      let ok = false;
      try {
        const resp = await chrome.runtime.sendMessage({
          type: "SUBMIT_FEEDBACK",
          payload: {
            url: window.location.href,
            title: originalTitle,
            lead_paragraph: leadText,
            predicted_label: pred.label,
            user_suggested_label: pred.is_clickbait ? "non-clickbait" : "clickbait"
          }
        });
        ok = Boolean(resp && resp.ok);
      } catch (_) {
        ok = false;
      }
      if (ok) {
        fbBtn.replaceChildren(
          createSvgIcon("check", 14),
          el("span", "", "Đã gửi phản hồi")
        );
      } else {
        fbBtn.disabled = false;
        fbBtn.replaceChildren(
          createSvgIcon("flag", 14),
          el("span", "", "Lỗi gửi (Offline)")
        );
      }
    });
    actions.appendChild(fbBtn);

    bodyEl.appendChild(actions);
    pill.append(header, bodyEl);
    document.body.appendChild(pill);
    readingPillEl = pill;

    function toggleMinimize() {
      const minimized = pill.classList.toggle("vn-acb-minimized");
      bodyEl.hidden = minimized;
      minBtn.setAttribute("aria-expanded", String(!minimized));
      minBtn.setAttribute(
        "aria-label",
        minimized ? "Mở rộng trợ lý đọc báo" : "Thu gọn trợ lý đọc báo"
      );
      minBtn.replaceChildren(createSvgIcon(minimized ? "chevron-up" : "chevron-down", 16));
    }

    minBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleMinimize();
    });

    pill.addEventListener("click", () => {
      if (pill.classList.contains("vn-acb-minimized")) {
        toggleMinimize();
      }
    });
  }

  /**
   * 5. LẮNG NGHE LỆNH TỪ POPUP (TẦNG 3) & KHỞI ĐỘNG
   */
  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg.type === "GET_PAGE_SUMMARY") {
      sendResponse({ ok: true, pageStats });
      return false;
    } else if (msg.type === "SETTINGS_UPDATED") {
      currentSettings = { ...currentSettings, ...msg.settings };
      (async () => {
        await scanAndAnnotatePage();
        await initReadingAssistantIfDetailPage();
        sendResponse({ ok: true, pageStats });
      })();
      return true;
    }
    return false;
  });

  window.addEventListener("vn-acb-rescan", () => {
    void scanAndAnnotatePage();
    void initReadingAssistantIfDetailPage();
  });

  (async () => {
    try {
      const stored = await chrome.storage.local.get(null);
      currentSettings = { ...currentSettings, ...stored };
    } catch (_) {
      // Dùng thiết lập mặc định
    }
    await scanAndAnnotatePage();
    await initReadingAssistantIfDetailPage();
  })();
})();
