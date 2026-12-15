"""The health, single, batch and URL endpoints expose a consistent backend session."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from experiments.lr_runtime_benchmark import no_fit


class BackendIdentityTests(unittest.TestCase):
    def test_session_stamp_on_actual_routes(self):
        with no_fit():
            import app
            with TestClient(app.app) as http:
                health=http.get("/api/health").json()
                article={"title":"Quỹ vừa công bố báo cáo quý","lead_paragraph":""}
                single=http.post("/api/predict",json=article).json()
                batch=http.post("/api/predict_batch",json={"items":[{"id":"x",**article}]}).json()
                with patch.object(app,"extract_article_from_url",return_value={
                    "url":"https://example.invalid/demo","source":"fixture",**article}):
                    url=http.post("/api/analyze_url",json={"url":"https://example.invalid/demo"}).json()
                self.assertRegex(health["backend_instance"],r"^[a-f0-9]{32}$")
                for result in (single,batch,url):
                    self.assertEqual(result["backend_instance"],health["backend_instance"])
                self.assertEqual(single["score"],batch["results"][0]["score"])
                self.assertEqual(single["score"],url["score"])
                for result in (single,batch["results"][0],url):
                    self.assertEqual((result["input_mode"],result["effective_threshold"]),("masked",.53))
                    self.assertEqual(result["threshold_source"],"model_default")
                    self.assertEqual(result["effective_model"],health["default_model"])


if __name__=="__main__":
    unittest.main(verbosity=2)
