import unittest
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from road_damage.api import MAX_BYTES, create_app


class Detector:
    def predict(self, image, confidence):
        assert image.mode == "RGB"
        return [{"class_id": 0, "label": "pothole", "confidence": confidence, "xyxy": [1, 1, 4, 4]}]


class APITests(unittest.TestCase):
    def test_readiness_distinguishes_service_and_model(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(client.post("/predict").status_code, 503)

    def test_image_requests_and_error_cases(self):
        with TestClient(create_app(Detector())) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            data = BytesIO()
            Image.new("RGB", (10, 10)).save(data, format="PNG")
            result = client.post("/predict?confidence=0.4", content=data.getvalue(), headers={"content-type": "image/png"})
            self.assertEqual(result.json()["detections"][0]["confidence"], 0.4)
            self.assertEqual(client.post("/predict", content=b"x").status_code, 415)
            self.assertEqual(client.post("/predict", content=b"x", headers={"content-type": "image/png"}).status_code, 422)
            self.assertEqual(client.post("/predict", content=b"x" * (MAX_BYTES + 1), headers={"content-type": "image/png"}).status_code, 413)
