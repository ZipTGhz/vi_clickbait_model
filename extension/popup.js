/**
 * Logic điều khiển Tầng 3: Action Popup — Anti-Clickbait VN
 */

document.addEventListener("DOMContentLoaded", async () => {
  const toggleEnabled = document.getElementById("toggle-enabled");
  const toggleBlur = document.getElementById("toggle-blur");
  const toggleHover = document.getElementById("toggle-hover");
  const toggleReadingPill = document.getElementById("toggle-reading-pill");
  const sliderSensitivity = document.getElementById("slider-sensitivity");
  const sensitivityLabel = document.getElementById("sensitivity-label");

  const statCbCount = document.getElementById("stat-cb-count");
  const statTimeSaved = document.getElementById("stat-time-saved");
  const engineStatus = document.getElementById("engine-status");
  const engineStatusText = document.getElementById("engine-status-text");

  const cpDomain = document.getElementById("cp-domain");
  const cpCleanScore = document.getElementById("cp-clean-score");
  const cleanBar = document.getElementById("clean-bar");
  const barClean = document.getElementById("bar-clean");
  const barCaution = document.getElementById("bar-caution");
  const barClickbait = document.getElementById("bar-clickbait");
  const cpDetails = document.getElementById("cp-details");
  const btnRescan = document.getElementById("btn-rescan");
  const btnOpenDemo = document.getElementById("btn-open-demo");
  const btnResetStats = document.getElementById("btn-reset-stats");

  const tablist = document.querySelector('[role="tablist"]');
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  const checkerForm = document.getElementById("checker-form");
  const quickTitle = document.getElementById("quick-title");
  const quickLead = document.getElementById("quick-lead");
  const btnQuickCheck = document.getElementById("btn-quick-check");
  const quickResultBox = document.getElementById("quick-result-box");

  const hasChromeExt =
    typeof chrome !== "undefined" &&
    Boolean(chrome.storage?.local) &&
    Boolean(chrome.runtime?.sendMessage);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function formatVerdict(result) {
    const level = result.badge_level;
    if (level === "red") return "Giật tít cao";
    if (level === "yellow") return "Có yếu tố gây tò mò";
    if (level === "green") return "Tiêu đề trung lập";
    const raw = String(result.verdict_vi || "").trim();
    if (!raw) return "Kết quả phân tích";
    return raw.charAt(0).toUpperCase() + raw.slice(1).toLowerCase();
  }

  // 1. Điều khiển Tabs chuẩn WAI-ARIA & focusgroup
  function selectTab(targetTab, { focus = false } = {}) {
    const targetPanelId = targetTab.dataset.panel;
    for (const tab of tabs) {
      const selected = tab === targetTab;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      tab.toggleAttribute("focusgroupstart", selected);
    }

    for (const panel of panels) {
      const active = panel.id === targetPanelId;
      panel.hidden = active ? false : "until-found";
      if (active) {
        panel.tabIndex = 0;
      } else {
        panel.removeAttribute("tabindex");
      }
    }

    if (focus) {
      targetTab.focus();
    }
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => selectTab(tab));
  }

  if (tablist) {
    tablist.addEventListener("keydown", (event) => {
      const currentIdx = tabs.indexOf(document.activeElement);
      if (currentIdx === -1) return;

      let nextIdx = -1;
      if (event.key === "ArrowRight") {
        nextIdx = (currentIdx + 1) % tabs.length;
      } else if (event.key === "ArrowLeft") {
        nextIdx = (currentIdx - 1 + tabs.length) % tabs.length;
      } else if (event.key === "Home") {
        nextIdx = 0;
      } else if (event.key === "End") {
        nextIdx = tabs.length - 1;
      }

      if (nextIdx !== -1) {
        event.preventDefault();
        selectTab(tabs[nextIdx], { focus: true });
      }
    });
  }

  for (const panel of panels) {
    panel.addEventListener("beforematch", () => {
      const matchingTab = tabs.find(t => t.dataset.panel === panel.id);
      if (matchingTab) selectTab(matchingTab);
    });
  }

  // 2. Helper hiển thị số liệu & trạng thái
  function updateSensitivityLabel(val) {
    const pct = Math.round(val * 100);
    let modeText = "Cân bằng";
    if (val <= 0.42) modeText = "Nghiêm ngặt";
    else if (val >= 0.60) modeText = "Thoải mái";
    sensitivityLabel.textContent = `${modeText} · ${pct}%`;
  }

  function renderStats(stats) {
    const cb = (stats && stats.clickbaitDetected) || 0;
    const mins = (stats && stats.minutesSaved) || 0;
    statCbCount.textContent = `${cb} bài`;
    statTimeSaved.textContent = `${mins} phút`;
  }

  function renderPageSummary(ps) {
    cpDomain.textContent = ps.domain || "Trang hiện tại";
    const total = Number(ps.totalScanned || 0);
    const clickbait = Number(ps.clickbaitCount || 0);
    const caution = Number(ps.yellowCount || 0);
    const clean = Math.max(0, Number(ps.cleanCount ?? total - clickbait - caution));

    cpCleanScore.classList.remove("is-clean", "is-caution", "is-clickbait");

    if (total > 0) {
      const cleanRatio = Math.round((clean / total) * 100);
      cpCleanScore.textContent = `Độ sạch ${cleanRatio}%`;
      if (cleanRatio >= 75) cpCleanScore.classList.add("is-clean");
      else if (cleanRatio >= 50) cpCleanScore.classList.add("is-caution");
      else cpCleanScore.classList.add("is-clickbait");

      cleanBar.hidden = false;
      barClean.style.flexGrow = String(clean);
      barCaution.style.flexGrow = String(caution);
      barClickbait.style.flexGrow = String(clickbait);
      cleanBar.setAttribute(
        "aria-label",
        `Trong ${total} tiêu đề: ${clean} trung lập, ${caution} gây tò mò, ${clickbait} giật tít`
      );

      const cbSpan = el("strong", "", `${clickbait} giật tít`);
      const cautionSpan = el("strong", "", `${caution} gây tò mò`);
      cpDetails.replaceChildren(
        document.createTextNode(`Đã quét ${total} tiêu đề · `),
        cbSpan,
        document.createTextNode(" · "),
        cautionSpan
      );
    } else {
      cpCleanScore.textContent = "0 bài";
      cleanBar.hidden = true;
      cpDetails.textContent = "Không tìm thấy danh sách tiêu đề bài báo trên trang này";
    }
  }

  function renderUnsupportedPage() {
    cpDomain.textContent = "Trang ngoài danh sách tự động";
    cpCleanScore.classList.remove("is-clean", "is-caution", "is-clickbait");
    cpCleanScore.textContent = "Chưa quét";
    cleanBar.hidden = true;
    cpDetails.textContent =
      "Mở một báo điện tử Việt Nam hoặc chọn Báo thử nghiệm để xem phân tích trực tiếp";
  }

  // 3. Nạp cấu hình & thống kê
  const defaultStored = {
    enabled: true,
    blurClickbait: false,
    showHoverSummary: true,
    showReadingAssistant: true,
    sensitivity: 0.50,
    apiUrl: "http://127.0.0.1:7860",
    stats: { totalScanned: 0, clickbaitDetected: 0, minutesSaved: 0 }
  };

  let stored = defaultStored;
  if (hasChromeExt) {
    try {
      stored = await chrome.storage.local.get(defaultStored);
    } catch (_) {
      stored = defaultStored;
    }
  } else {
    // Dữ liệu xem trước khi mở trực tiếp popup.html ngoài ngữ cảnh Extension
    stored = {
      ...defaultStored,
      stats: { totalScanned: 48, clickbaitDetected: 14, minutesSaved: 21 }
    };
  }

  const linkGradio = document.getElementById("link-gradio");
  const apiUrl = (stored.apiUrl || "http://127.0.0.1:7860").replace(/\/+$/, "");
  if (linkGradio) {
    linkGradio.href = apiUrl;
  }

  toggleEnabled.checked = Boolean(stored.enabled);
  toggleBlur.checked = Boolean(stored.blurClickbait);
  toggleHover.checked = Boolean(stored.showHoverSummary);
  toggleReadingPill.checked = Boolean(stored.showReadingAssistant);
  sliderSensitivity.value = Number(stored.sensitivity || 0.50);
  updateSensitivityLabel(Number(stored.sensitivity || 0.50));
  renderStats(stored.stats);

  // 4. Kiểm tra kết nối Backend AI Server
  async function checkBackendStatus() {
    if (!hasChromeExt) {
      engineStatus.classList.add("is-offline");
      engineStatusText.textContent = "Local ML Engine · Sẵn sàng offline";
      return;
    }
    try {
      const resp = await chrome.runtime.sendMessage({ type: "CHECK_BACKEND" });
      engineStatus.classList.remove("is-online", "is-offline");
      if (resp && resp.online) {
        engineStatus.classList.add("is-online");
        engineStatusText.textContent = "AI Server Online · TF-IDF + Logistic Regression";
      } else {
        engineStatus.classList.add("is-offline");
        engineStatusText.textContent = "Local ML Engine · Hoạt động offline";
      }
    } catch (_) {
      engineStatus.classList.remove("is-online");
      engineStatus.classList.add("is-offline");
      engineStatusText.textContent = "Local ML Engine · Hoạt động offline";
    }
  }

  // 5. Truy vấn thống kê của tab đang mở
  async function queryActiveTabSummary() {
    if (!hasChromeExt) {
      renderPageSummary({
        domain: "vnexpress.net",
        totalScanned: 24,
        clickbaitCount: 4,
        yellowCount: 5,
        cleanCount: 15
      });
      return;
    }

    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab || !tab.id) {
        renderUnsupportedPage();
        return;
      }

      const resp = await chrome.tabs.sendMessage(tab.id, { type: "GET_PAGE_SUMMARY" });
      if (!resp || !resp.ok || !resp.pageStats) {
        renderUnsupportedPage();
      } else {
        renderPageSummary(resp.pageStats);
      }
    } catch (_) {
      renderUnsupportedPage();
    }

    try {
      const latest = await chrome.storage.local.get("stats");
      if (latest && latest.stats) renderStats(latest.stats);
    } catch (_) {
      // Bỏ qua lỗi đọc lại storage
    }
  }

  async function saveAndBroadcastSettings() {
    const newSettings = {
      enabled: toggleEnabled.checked,
      blurClickbait: toggleBlur.checked,
      showHoverSummary: toggleHover.checked,
      showReadingAssistant: toggleReadingPill.checked,
      sensitivity: Number(sliderSensitivity.value)
    };

    if (!hasChromeExt) return;

    try {
      await chrome.storage.local.set(newSettings);
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab && tab.id) {
        const resp = await chrome.tabs.sendMessage(tab.id, {
          type: "SETTINGS_UPDATED",
          settings: newSettings
        });
        if (resp && resp.pageStats) {
          renderPageSummary(resp.pageStats);
        } else {
          await queryActiveTabSummary();
        }
        const latest = await chrome.storage.local.get("stats");
        if (latest && latest.stats) renderStats(latest.stats);
      }
    } catch (_) {
      // Tab hiện tại không chạy content script
    }
  }

  toggleEnabled.addEventListener("change", () => void saveAndBroadcastSettings());
  toggleBlur.addEventListener("change", () => void saveAndBroadcastSettings());
  toggleHover.addEventListener("change", () => void saveAndBroadcastSettings());
  toggleReadingPill.addEventListener("change", () => void saveAndBroadcastSettings());

  sliderSensitivity.addEventListener("input", () => {
    updateSensitivityLabel(Number(sliderSensitivity.value));
  });
  sliderSensitivity.addEventListener("change", () => void saveAndBroadcastSettings());

  btnRescan.addEventListener("click", () => void saveAndBroadcastSettings());

  btnOpenDemo.addEventListener("click", async () => {
    if (!hasChromeExt) return;
    try {
      await chrome.tabs.create({ url: `${apiUrl}/demo-news` });
    } catch (_) {
      // Bỏ qua
    }
  });

  btnResetStats.addEventListener("click", async () => {
    const zeroStats = { totalScanned: 0, clickbaitDetected: 0, minutesSaved: 0 };
    if (hasChromeExt) {
      try {
        await chrome.storage.local.set({ stats: zeroStats });
      } catch (_) {
        // Bỏ qua
      }
    }
    renderStats(zeroStats);
  });

  // 6. Phân tích tiêu đề nhanh (Tab 2)
  function renderQuickResult(result) {
    const level = ["red", "yellow", "green"].includes(result.badge_level)
      ? result.badge_level
      : "green";
    const pct = Math.round(Number(result.prob_clickbait || 0) * 100);
    const ratio = Math.max(Number(result.prob_clickbait || 0), 0.04);

    quickResultBox.className = `quick-result-box is-level-${level}`;
    quickResultBox.setAttribute("role", "status");
    quickResultBox.hidden = false;

    const header = el("div", "qr-header");
    const verdictWrap = el("div", "qr-verdict");
    verdictWrap.append(
      el("span", "qr-dot"),
      document.createTextNode(formatVerdict(result))
    );
    header.append(verdictWrap, el("span", "qr-score", `${pct}%`));

    const meter = el("div", "qr-meter");
    const fill = el("div", "qr-meter-fill");
    fill.style.setProperty("--score", String(ratio));
    meter.appendChild(fill);

    const nodes = [header, meter];

    const reasonText = (result.reasons_vi && result.reasons_vi[0]) || "";
    if (reasonText) {
      nodes.push(el("p", "qr-reason", reasonText));
    }

    const triggers = result.trigger_words || [];
    if (triggers.length > 0) {
      const triggersWrap = el("div", "qr-triggers");
      for (const trig of triggers) {
        triggersWrap.appendChild(el("span", "qr-chip", trig.word));
      }
      nodes.push(triggersWrap);
    }

    if (result.is_clickbait && result.declickbait_title) {
      const rewriteBox = el("div", "qr-rewrite");
      rewriteBox.append(
        el("span", "qr-rewrite-label", "Gợi ý tiêu đề trung lập"),
        el("span", "qr-rewrite-text", result.declickbait_title)
      );
      nodes.push(rewriteBox);
    }

    quickResultBox.replaceChildren(...nodes);
  }

  function renderQuickError(message) {
    quickResultBox.className = "quick-result-box";
    quickResultBox.setAttribute("role", "alert");
    quickResultBox.hidden = false;
    quickResultBox.replaceChildren(el("p", "qr-error", message));
  }

  quickTitle.addEventListener("input", () => {
    if (quickTitle.value.trim()) {
      quickTitle.removeAttribute("aria-invalid");
    }
  });

  checkerForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const title = (quickTitle.value || "").trim();
    const lead = (quickLead.value || "").trim();

    if (!title) {
      quickTitle.setAttribute("aria-invalid", "true");
      quickTitle.focus();
      renderQuickError("Vui lòng nhập tiêu đề bài báo cần kiểm tra");
      return;
    }

    quickTitle.removeAttribute("aria-invalid");
    btnQuickCheck.disabled = true;
    btnQuickCheck.textContent = "Đang phân tích...";

    try {
      let resp;
      if (hasChromeExt) {
        resp = await chrome.runtime.sendMessage({
          type: "PREDICT_SINGLE",
          title,
          lead_paragraph: lead
        });
      } else {
        resp = {
          ok: true,
          result: {
            is_clickbait: true,
            prob_clickbait: 0.84,
            badge_level: "red",
            trigger_words: [{ word: "bất ngờ" }, { word: "xôn xao" }],
            reasons_vi: ["Chứa cụm từ kích thích tò mò và bỏ lửng chủ thể."],
            declickbait_title: lead || "Thông tin sự việc được cơ quan chức năng xác nhận"
          }
        };
      }

      if (resp && resp.ok && resp.result) {
        renderQuickResult(resp.result);
      } else {
        renderQuickError("Không thể phân tích tiêu đề lúc này");
      }
    } catch (_) {
      renderQuickError("Mất kết nối tới bộ xử lý phân tích");
    } finally {
      btnQuickCheck.disabled = false;
      btnQuickCheck.textContent = "Phân tích tiêu đề";
    }
  });

  // Hỗ trợ Ctrl/Cmd + Enter trong ô nhập liệu
  for (const textarea of [quickTitle, quickLead]) {
    textarea.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        checkerForm.requestSubmit();
      }
    });
  }

  void checkBackendStatus();
  void queryActiveTabSummary();
});
