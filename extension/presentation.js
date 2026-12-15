/* DOM-only presentation shared by the popup and extension-owned article panels. */
(() => {
  "use strict";
  const C = ClickbaitContract;
  const branchNames = {
    shared_tfidf: "TF-IDF tiêu đề và sapo",
    title_tfidf: "TF-IDF riêng cho tiêu đề",
    hc: "Đặc trưng thủ công"
  };
  const hcNames = {
    title_char_len:"Độ dài tiêu đề",title_word_count:"Số từ trong tiêu đề",
    lead_char_len:"Độ dài sapo",lead_word_count:"Số từ trong sapo",
    has_question:"Dấu chấm hỏi",has_exclamation:"Dấu chấm than",has_quotes:"Dấu trích dẫn",
    has_ellipsis:"Dấu bỏ lửng",num_digits:"Số cụm chữ số",has_number:"Có chữ số",
    all_caps_count:"Từ viết hoa toàn bộ",upper_ratio:"Tỷ lệ ký tự viết hoa"
  };

  function node(tag, className, text) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined) item.textContent = text;
    return item;
  }

  function format(value, digits) {
    return value.toFixed(digits).replace(".",",");
  }

  function scorePercent(result) {
    return C.validDecision(result) || C.scoreOnly(result) ? Math.round(result.score * 100)+"%" : "";
  }

  function badgeLabel(result) {
    const score = scorePercent(result);
    if (!score) return "Chưa phân loại";
    const label = {green:"Trung lập",yellow:"Chú ý",red:"Giật tít",unclassified:"Chưa phân loại"}[C.level(result)];
    return label+" · "+score;
  }

  function unavailable(code) {
    if (code === "model_unavailable") return "Mô hình không khả dụng";
    if (["connection","timeout","backend_error","invalid_response","backend_changed"].includes(code)) {
      return "Backend không khả dụng";
    }
    return "Chưa phân loại";
  }

  function renderPrediction(parent, result, {showTitle = false, showMeter = false, closeButton = null, showEscHint = false} = {}) {
    const scoreOnly = C.scoreOnly(result);
    if (!C.validDecision(result) && !scoreOnly) return parent.appendChild(node("p","vn-acb-result-muted","Chưa phân loại"));
    const level = C.level(result);
    const input = result.input_mode === "full" ? "Có sapo" : "Thiếu sapo";
    const thresholdValue = scoreOnly ? "Chưa xác minh" : format(result.effective_threshold,2);
    const content = node("div","vn-acb-result vn-acb-result-"+level);

    const heading = node("div","vn-acb-tt-header vn-acb-level-"+level+(closeButton ? " vn-acb-card-bar" : ""));
    const headLeft = node("div","vn-acb-tt-head-left");
    const verdictRow = node("div","vn-acb-tt-verdict-row");
    const verdict = node("div","vn-acb-tt-verdict");
    verdict.append(node("span","vn-acb-dot"),document.createTextNode(C.verdict(result)));
    verdictRow.append(verdict);
    if (closeButton) {
      verdictRow.append(node("span","vn-acb-tt-score",scorePercent(result)));
    }
    const metaP = node("p","vn-acb-result-model");
    metaP.append(
      document.createTextNode(result.effective_model + " · " + input + " · "),
      node("span","vn-acb-nowrap", scoreOnly ? "Chưa có ngưỡng" : "Ngưỡng " + thresholdValue)
    );
    headLeft.append(verdictRow, metaP);
    heading.append(headLeft);
    if (closeButton) {
      heading.append(closeButton);
    } else {
      heading.append(node("span","vn-acb-tt-score",scorePercent(result)));
    }
    content.append(heading);

    if (showMeter) {
      const meterWrap = node("div","vn-acb-tt-meter-wrap");
      const meter = node("div","vn-acb-tt-meter vn-acb-level-"+level);
      meter.setAttribute("aria-hidden","true");
      const fill = node("div","vn-acb-tt-meter-fill");
      fill.style.setProperty("--vn-acb-ratio",result.score);
      meter.append(fill);
      if (!scoreOnly && Number.isFinite(result.effective_threshold)) {
        const tick = node("span","vn-acb-tt-meter-tick");
        tick.style.left = (result.effective_threshold * 100).toFixed(2) + "%";
        meter.append(tick);
      }
      const caption = node("div","vn-acb-tt-meter-caption");
      caption.append(
        node("span",null,"Điểm phân loại chưa hiệu chỉnh"),
        node("span","vn-acb-tt-meter-thresh",scoreOnly ? "Không vẽ vạch ngưỡng" : "Ngưỡng: "+thresholdValue)
      );
      meterWrap.append(meter,caption);
      content.append(meterWrap);
    }
    if (showTitle && result.preprocessing?.raw_title) {
      content.append(node("p","vn-acb-result-title",result.preprocessing.raw_title));
    }

    const scores = node("dl","vn-acb-result-scores");
    for (const [label,value] of [["Điểm phân loại",format(result.score,4)],
        ["Ngưỡng cảnh báo",thresholdValue]]) {
      const box = node("div");
      box.append(node("dt",null,label),node("dd",null,value));
      scores.append(box);
    }

    const groups = C.xaiEvidence(result);
    const details = node("details","vn-acb-result-tech");
    const summaryEl = node("summary");
    summaryEl.append(node("span","vn-acb-tech-summary-label",groups ? "Chi tiết kỹ thuật và đóng góp vào logit" : "Chi tiết kỹ thuật"));
    if (showEscHint) summaryEl.append(node("span","vn-acb-esc-hint","Esc để đóng"));
    details.append(summaryEl);
    const [model, threshold] = C.decisionMeta(result);
    details.append(node("p",null,model),node("p",null,threshold+" · "+result.threshold_source));
    if (showMeter) {
      details.append(scores);
    } else {
      content.append(scores,node("p","vn-acb-result-muted","Chưa hiệu chỉnh · "+input));
      content.append(node("p","vn-acb-result-muted","Cảnh báo về cách đặt tiêu đề. Độ xác thực cần được kiểm tra riêng."));
    }
    if (scoreOnly) content.append(node("p","vn-acb-result-muted",C.UNVERIFIED_THRESHOLD));

    if (groups) {
      const evidence = node("div","vn-acb-result-evidence");
      evidence.append(node("strong",null,"Dấu hiệu mô hình sử dụng (XAI)"));
      const chips = node("div","vn-acb-xai-chips");
      for (const [sign, cls, rows] of [["+","is-pos",groups.positive],["−","is-neg",groups.negative]]) {
        const labels = [...new Set(rows.map(row => row.branch==="hc"
          ? hcNames[row.feature] || row.feature : "“"+row.feature.replaceAll("_"," ")+"”"))].slice(0,3);
        for (const text of labels) {
          chips.append(node("span","vn-acb-xai-chip "+cls,sign+" "+text));
        }
      }
      if (chips.childNodes.length) evidence.append(chips);
      else evidence.append(node("p","vn-acb-result-muted","Không có đặc trưng nổi bật trong lượt này."));
      content.append(evidence);
      const rows = [...groups.positive,...groups.negative];
      if (rows.length) {
        const table = node("ul","vn-acb-xai-list");
        for (const row of rows) {
          const contribution = (row.contribution>0 ? "+" : "")+format(row.contribution,3);
          const featureLabel = row.branch === "hc"
            ? (hcNames[row.feature] || row.feature)
            : row.feature.replaceAll("_", " ");
          table.append(node("li",null,featureLabel+" · "+branchNames[row.branch]+" · "+contribution));
        }
        details.append(node("strong",null,"Đóng góp vào logit"),table);
      }
    } else {
      content.append(node("p","vn-acb-result-muted","Mô hình này chưa hỗ trợ giải thích theo đặc trưng."));
    }
    if (result.input_mode === "full" && result.quick_summary) {
      const summary = node("div","vn-acb-result-note is-sapo");
      summary.append(node("strong",null,"Tóm tắt sapo"),node("p",null,result.quick_summary));
      content.append(summary);
    }
    content.append(details);
    parent.append(content);
    return content;
  }

  globalThis.ClickbaitPresentation = Object.freeze({node,format,scorePercent,badgeLabel,unavailable,renderPrediction});
})();
