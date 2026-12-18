"""Regression coverage for reading-mode thresholds and evidence rendering."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import ENGINE, api_app, gradio_app
from src.inference import PHOBERT
from src.lr_bundle import LR_NAME, InvalidInput, ModelUnavailable
from src.web_presentation import build_verdict_card_html, validation_tables
from src.web_ui import build_web_ui, parse_threshold


class ReadingModeTests(unittest.TestCase):
    def test_headline_rewriting_fields_are_inert_across_inference_routes(self):
        title = "Bất ngờ: Bến xe trung tâm mở cửa trở lại!"
        lead = "Ban tổ chức công bố lịch tiếp nhận hồ sơ trong tháng tới."
        item = {"title": title, "lead_paragraph": lead}
        url = "https://kenh14.vn/kiem-thu-215261213171827069.chn"
        with TestClient(api_app) as client, patch(
            "app.extract_article_from_url", return_value={**item, "source": "fixture", "url": url}
        ):
            single = client.post("/api/predict", json=item)
            batch = client.post("/api/predict_batch", json={"items": [{**item, "id": "article-1"}]})
            extracted = client.post("/api/analyze_url", json={"url": url})
        for response in (single, batch, extracted):
            self.assertEqual(response.status_code, 200, response.text)
        for result in (ENGINE.predict_single(title, lead), single.json(), batch.json()["results"][0], extracted.json()):
            self.assertTrue(result["is_clickbait"])
            self.assertEqual(result["declickbait_title"], "")
            self.assertEqual(result["rewrite_method"], "heuristic")  # Deprecated wire marker.
            self.assertEqual(result["preprocessing"]["raw_title"], title)
            self.assertEqual(result["effective_threshold"], 0.40)
            self.assertEqual(result["xai"]["method"], "linear_logit_contribution")

    def test_legacy_suggestion_payload_is_ignored_by_web_presentation(self):
        result = ENGINE.predict_single("Bất ngờ: Bến xe trung tâm mở cửa trở lại!",
                                       "Ban tổ chức công bố lịch tiếp nhận hồ sơ trong tháng tới.")
        self.assertTrue(result["is_clickbait"])
        result.update(declickbait_title="TIÊU ĐỀ CŨ KHÔNG ĐƯỢC HIỂN THỊ", rewrite_method="heuristic")
        html = build_verdict_card_html(result)
        self.assertNotIn("TIÊU ĐỀ CŨ KHÔNG ĐƯỢC HIỂN THỊ", html)
        self.assertNotIn("acb-declickbait", html)
        self.assertIn("Đóng góp có dấu vào logit", html)

    def test_explicit_override_crosses_threshold_but_keeps_real_contributions(self):
        # Synthetic, unlabelled UI fixture, evaluated with the sealed LR asset.
        title = "Cầu mới qua sông mở cửa ngày mai"
        sapo = "Bản tin từ phóng viên địa phương."
        model_default = ENGINE.predict_single(title, sapo, sensitivity=parse_threshold(""))
        custom = ENGINE.predict_single(title, sapo, sensitivity=parse_threshold("0,50"))
        self.assertLess(0.40, model_default["score"])
        self.assertLess(model_default["score"], 0.50)
        self.assertEqual(model_default["score"], custom["score"])
        self.assertEqual(model_default["xai"], custom["xai"])
        self.assertTrue(model_default["is_clickbait"])
        self.assertFalse(custom["is_clickbait"])
        default_view = build_verdict_card_html(model_default)
        custom_view = build_verdict_card_html(custom)
        self.assertIn("Có dấu hiệu clickbait", default_view)
        self.assertIn("Dưới ngưỡng cảnh báo", custom_view)
        self.assertIn("model_default", default_view)
        self.assertIn("explicit_override", custom_view)
        for view in (default_view, custom_view):
            self.assertIn('aria-label="Điểm giật tít"', view)
            self.assertIn('<dt>Điểm giật tít</dt>', view)
            self.assertNotIn("chưa hiệu chỉnh", view.lower())
            self.assertIn("Làm tăng điểm", view)
            self.assertIn("Làm giảm điểm", view)
            self.assertIn("logistic-regression-v1", view)
            self.assertIn("Đóng góp có dấu vào logit", view)

    def test_blank_threshold_and_untrusted_text(self):
        self.assertIsNone(parse_threshold(" \u2003 "))
        for value in ("0", "0,19", "0.91", "nan", "inf", "abc"):
            with self.subTest(value=value), self.assertRaises(InvalidInput):
                parse_threshold(value)
        for value, expected in (("0,20", 0.2), ("0.90", 0.9)):
            self.assertEqual(parse_threshold(value), expected)
        result = ENGINE.predict_single("Một bản tin <mẫu-thử>")
        view = build_verdict_card_html(result)
        self.assertIn("Thiếu sapo", view)
        self.assertIn("0,53", view)
        self.assertIn("Một bản tin &lt;mẫu-thử&gt;", view)
        self.assertNotIn("<mẫu-thử>", view)

    def test_research_tables_identify_validation_sources(self):
        tables = list(validation_tables())
        self.assertEqual(len(tables), 3)
        for label, _, path in tables:
            self.assertIn("Validation N = 505", label)
            self.assertNotIn("test.csv", path)
        if tables[-1][1] is not None:
            frame = tables[-1][1]
            balanced = frame.loc[frame["Chính sách"] == "Balanced"]
            actual = set(zip(balanced["Sapo"], balanced["Ngưỡng"], balanced["TN"],
                             balanced["FP"], balanced["FN"], balanced["TP"], strict=True))
            self.assertEqual(actual, {("Có", .40, 279, 69, 21, 136), ("Che", .53, 280, 68, 26, 131)})

    def test_simulator_dual_thresholds_for_mixed_articles(self):
        title = "Cầu mới qua sông mở cửa ngày mai"
        view = build_web_ui(ENGINE, None, [[title, "Bản tin từ phóng viên địa phương."], [title, ""]])
        simulate = next(block.fn for block in view.fns.values() if block.api_name == "extension_demo_selected")
        html = simulate(False, "0,81", "0,38")
        self.assertIn("Có sapo · Ngưỡng 0,81 (Tùy chỉnh)", html)
        self.assertIn("Thiếu sapo · Ngưỡng 0,38 (Tùy chỉnh)", html)
        self.assertIn("1 cảnh báo trên 2 mẫu đã phân loại", html)

    def test_compare_browser_preserves_api_score(self):
        callbacks = {block.fn.__name__: block.fn for block in gradio_app.fns.values()
                     if block.fn and hasattr(block.fn, "__name__")}
        args = ([LR_NAME], "Một bản tin mẫu", "", "0,40", LR_NAME, "0,53", "Tùy chỉnh", {})
        api, _ = callbacks["compare_selected"](*args)
        browser, _ = callbacks["compare_browser"](*args)
        expected = api["value"].rename(columns={"Điểm chưa hiệu chỉnh": "Điểm giật tít"})
        self.assertIn("Điểm chưa hiệu chỉnh", api["value"])
        self.assertTrue(browser["value"].equals(expected))

    def test_research_unavailable_model_stays_unavailable(self):
        compare = next(block.fn for block in gradio_app.fns.values() if block.api_name == "compare")
        with patch.object(ENGINE, "predict_single",
                          side_effect=ModelUnavailable(PHOBERT, "fixture thiếu backbone")) as predict:
            scores, details = compare([PHOBERT], "Tiêu đề thử nghiệm", "", "")
        predict.assert_called_once_with(
            title="Tiêu đề thử nghiệm", lead_paragraph="", model_choice=PHOBERT, sensitivity=None,
        )
        self.assertEqual(scores.to_dict("records"), [{"Mô hình": PHOBERT, "Trạng thái": "Không khả dụng"}])
        self.assertIn("Mô hình không khả dụng", details)
        self.assertNotIn("Điểm phân loại", details)
        self.assertNotIn("Điểm giật tít", details)
