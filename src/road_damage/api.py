"""Local image inference with explicit model readiness and input limits."""

from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query, Request
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000
IMAGE_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}


class YoloDetector:
    def __init__(self, weights):
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        self.lock = Lock()

    def predict(self, image, confidence):
        with self.lock:
            result = self.model.predict(source=image, conf=confidence, verbose=False, device="cpu")[0]
        boxes = result.boxes
        return [{"class_id": int(class_id), "label": result.names[int(class_id)], "confidence": float(score),
                 "xyxy": [float(value) for value in coords]}
                for class_id, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)]


def create_app(detector=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = detector
        if detector is None and (weights := os.getenv("ROAD_DAMAGE_WEIGHTS")):
            path = Path(weights).resolve()
            if path.suffix != ".pt" or not path.is_file():
                raise RuntimeError("ROAD_DAMAGE_WEIGHTS must point to a local, trusted .pt checkpoint.")
            app.state.detector = YoloDetector(path)
        yield

    app = FastAPI(title="Road Damage Detection API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(request: Request):
        if request.app.state.detector is None:
            raise HTTPException(503, "No detector checkpoint is configured.")
        return {"status": "ready"}

    @app.post("/predict")
    async def predict(request: Request, confidence: float = Query(0.25, gt=0, le=1)):
        detector = request.app.state.detector
        if detector is None:
            raise HTTPException(503, "No detector checkpoint is configured.")
        content_type = request.headers.get("content-type", "").partition(";")[0].lower()
        if content_type not in IMAGE_TYPES:
            raise HTTPException(415, "Send JPEG, PNG, or WebP image bytes.")
        buffer = BytesIO()
        async for chunk in request.stream():
            if buffer.tell() + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds the 5 MiB upload limit.")
            buffer.write(chunk)
        buffer.seek(0)
        try:
            with Image.open(buffer) as source:
                if source.format != IMAGE_TYPES[content_type]:
                    raise HTTPException(415, "The declared content type does not match the image.")
                if source.width * source.height > MAX_PIXELS:
                    raise HTTPException(413, "Image exceeds the pixel limit.")
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, "Invalid or unsafe image.") from exc
        result = await run_in_threadpool(detector.predict, image, confidence)
        return {"width": image.width, "height": image.height, "detections": result}

    return app
