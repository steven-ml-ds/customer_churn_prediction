import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from churn_prediction.api import create_app
from churn_prediction.serving import save_model_bundle, train_selected_model
from tests.test_serving import make_training_frame


PREDICT_PAYLOAD = {
    "gender": "Female",
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
    "tenure": 3,
    "phone_service": "Yes",
    "multiple_lines": "No",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "online_backup": "No",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "streaming_movies": "Yes",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 89.9,
    "total_charges": 269.7,
}


class ApiTest(unittest.TestCase):
    def test_health_reports_missing_model(self):
        client = TestClient(create_app(model_path=Path("/tmp/not-a-real-churn-model.joblib")))

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["model_loaded"])

    def test_predict_returns_503_when_model_is_missing(self):
        client = TestClient(create_app(model_path=Path("/tmp/not-a-real-churn-model.joblib")))

        response = client.post("/predict", json=PREDICT_PAYLOAD)

        self.assertEqual(response.status_code, 503)

    def test_predict_returns_churn_prediction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.joblib"
            save_model_bundle(train_selected_model(make_training_frame()), model_path)
            client = TestClient(create_app(model_path=model_path))

            response = client.post("/predict", json=PREDICT_PAYLOAD)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertGreaterEqual(body["churn_probability"], 0.0)
        self.assertLessEqual(body["churn_probability"], 1.0)
        self.assertIn(body["prediction"], [0, 1])
        self.assertIn(body["risk_label"], ["low", "high"])

    def test_predict_validates_payload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.joblib"
            save_model_bundle(train_selected_model(make_training_frame()), model_path)
            client = TestClient(create_app(model_path=model_path))

            response = client.post("/predict", json={"gender": "Female"})

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
