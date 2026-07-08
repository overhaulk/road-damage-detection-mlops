# Road Damage Detection MLOps Pipeline

Object detection project for pothole and road damage detection using YOLOv8, Colab training, MLflow experiment tracking, and deployment planning.

## Overview

This project trains a YOLOv8 model to detect potholes in road images. It is structured as an MLOps-style project rather than only a notebook experiment: the workflow includes dataset validation, train/validation/test handling, model evaluation, MLflow tracking, artifact logging, and API deployment planning.

## Notebook

- [Road damage YOLOv8 MLOps Colab notebook](notebooks/road_damage_yolov8_mlops_colab.ipynb)

## Dataset

Dataset source: Roboflow YOLOv8 export for road pothole detection.

Class:

```text
pothole
```

The original local export was train-only, so the notebook creates validation and test splits from the training folder for the starter experiment. For stronger evaluation, a future version should use a proper Roboflow train/validation/test export.

See [dataset notes](docs/DATASET.md).

## Methods

- YOLOv8 object detection
- Dataset structure inspection
- Automatic `data.yaml` path repair
- Train/validation/test split creation for train-only exports
- Test-set evaluation
- MLflow experiment tracking with SQLite backend
- Model artifact logging
- ONNX export
- FastAPI deployment sketch

## Results

YOLOv8 baseline test metrics:

| Metric | Value |
|---|---:|
| mAP50 | 0.8141 |
| mAP50-95 | 0.4547 |
| Precision | 0.8074 |
| Recall | 0.7366 |

Validation details:

```text
Test images: 134
Instances: 262
GPU: Tesla T4
Ultralytics: 8.4.84
```

## MLOps Highlights

- Uses MLflow to log experiment parameters, metrics, plots, and model artifacts.
- Uses SQLite-backed MLflow tracking instead of the deprecated filesystem-only backend.
- Keeps dataset and model artifacts out of GitHub.
- Includes deployment planning with FastAPI.

## Limitations

- The current split is generated from a train-only export.
- Real road environments include shadows, blur, different road surfaces, occlusion, and camera angle variation.
- More robust evaluation should use a separate held-out dataset or a proper Roboflow split.

## Next Improvements

- Export a proper train/validation/test dataset from Roboflow.
- Compare YOLOv8n, YOLOv8s, and YOLOv8m.
- Add MLflow run comparison screenshots.
- Add FastAPI endpoint implementation.
- Dockerize the API.
- Add latency and confidence monitoring.

## Tech Stack

- Python
- Ultralytics YOLOv8
- PyTorch
- MLflow
- SQLite
- OpenCV
- FastAPI
- Google Colab

## Resume Bullet

Developed an end-to-end road damage detection pipeline using YOLOv8, Roboflow dataset exports, MLflow experiment tracking, dataset path validation, model artifact logging, and FastAPI deployment planning.

## License

Code is released under the MIT License. Dataset usage must follow the original dataset license and terms.
