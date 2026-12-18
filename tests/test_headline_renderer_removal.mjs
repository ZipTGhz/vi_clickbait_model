import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {createContext, runInContext} from "node:vm";

class Element {
  constructor(tag, text = "") {
    this.tag = tag;
    this.textContent = text;
    this.childNodes = [];
    this.className = "";
    this.style = {setProperty() {}};
  }
  append(...nodes) { this.childNodes.push(...nodes); }
  appendChild(node) { this.append(node); return node; }
  setAttribute() {}
  get text() { return this.textContent + this.childNodes.map(node => node.text).join(""); }
  get classes() { return this.className + " " + this.childNodes.map(node => node.classes).join(" "); }
}

test("Extension rendering ignores a cached legacy suggestion but preserves sapo and XAI", () => {
  const document = {createElement: tag => new Element(tag), createTextNode: content => new Element("#text", content)};
  const env = createContext({document, URL});
  for (const filename of ["contract.js", "presentation.js"]) {
    const source = new URL("../extension/" + filename, import.meta.url);
    runInContext(readFileSync(source, "utf8"), env, {filename});
  }
  const result = {
    score:0.82, is_clickbait:true, label:"clickbait", effective_threshold:0.4,
    effective_model:"Logistic Regression", model_id:"logistic-regression", model_version:"logistic-regression-v1",
    preprocessing_version:"vi-v2", input_mode:"full", threshold_source:"model_default",
    quick_summary:"Ban tổ chức công bố thời gian tiếp nhận hồ sơ.",
    preprocessing:{raw_title:"Bất ngờ: Ban tổ chức công bố thời gian tiếp nhận hồ sơ!"},
    rewrite_method:"heuristic", declickbait_title:"LEGACY HEADLINE MUST NEVER BE RENDERED",
    xai:{method:"linear_logit_contribution", positive:[{feature:"bất_ngờ", branch:"title_tfidf", contribution:0.6}],
         negative:[], intercept:-0.04, logit:0.56, reconstructed_logit:0.56}
  };
  for (const mode of [{showTitle:true}, {showMeter:true}]) {
    const host = new Element("aside");
    env.ClickbaitPresentation.renderPrediction(host, result, mode);
    assert.match(host.text,/82%/);
    assert.match(host.text,/Điểm giật tít/);
    assert.doesNotMatch(host.text,/chưa hiệu chỉnh|xác suất|độ tin cậy/i);
    assert.match(host.text,/Đóng góp vào logit/);
    assert.match(host.text,/Ban tổ chức công bố thời gian tiếp nhận hồ sơ/);
    assert.doesNotMatch(host.text,/LEGACY HEADLINE|Gợi ý tiêu đề|NaN%/);
    assert.doesNotMatch(host.classes,/\bis-rewrite\b/);
  }
});
