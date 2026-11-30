# Road Damage Detection with YOLOv8

The historical notebook split has measurable visual overlap. Replaying its seed-42 split on all 1,346 export images flagged nine cross-split candidate pairs, including five test images close to training examples. The reported 0.8141 mAP50 describes that split only. [Inspect the pairs](evaluation/visual-overlap.json)


A pothole detector experiment with dataset validation, a repeatable training entry point, and a local FastAPI image inference service. The original Colab notebook records the training and test run. The source package adds tooling to reuse the workflow with your own licensed splits and trusted checkpoint.

[Evaluation demo](https://overhaulk.github.io/road-damage-detection-mlops/) · [CI](https://github.com/overhaulk/road-damage-detection-mlops/actions) · [Releases](https://github.com/overhaulk/road-damage-detection-mlops/releases) · [Original notebook](road_damage_yolov8_mlops_colab.ipynb)

## Recorded baseline

The Colab test run used YOLOv8n on 134 images with 262 pothole annotations.

| Metric | Result |
| --- | ---: |
| mAP50 | 0.8141 |
| mAP50–95 | 0.4547 |
| Precision | 0.8074 |
| Recall | 0.7366 |

The gap between mAP50 and mAP50–95 matters for this task because stricter overlap thresholds penalize loosely placed boxes. The notebook derived its test set from the original training export. Road, camera, and time independence were not established, so the numbers describe that split only. [Dataset provenance](DATASET.md) · [Recorded metrics](evaluation/notebook-baseline.json).

## Validate and train

Use Python 3.11 or later. Obtain an authorized YOLO export and a trusted local YOLOv8 initialization checkpoint.

```bash
python -m pip install -e ".[api,test,model]"
road-damage-data /path/to/dataset
python scripts/train.py /path/to/dataset --weights /path/to/yolov8n.pt --device cpu
python -m unittest discover -s tests -v
```

The validator requires distinct train, validation, and test directories and checks exact cross-split duplicates, missing labels, and normalized box geometry. Training records test metrics beside its output checkpoint. The historical notebook remains available for the Colab workflow, including MLflow setup and ONNX export.

## Serve a checkpoint

Set `ROAD_DAMAGE_WEIGHTS` to a trusted local `.pt` file, then run `uvicorn road_damage.api:create_app --factory`. For a container deployment:

```bash
docker build -t road-damage .
docker run --rm -p 127.0.0.1:8000:8000 -e ROAD_DAMAGE_WEIGHTS=/weights/best.pt -v "/path/to/weights:/weights:ro" road-damage
curl http://127.0.0.1:8000/ready
curl -H "Content-Type: image/jpeg" --data-binary @road.jpg "http://127.0.0.1:8000/predict?confidence=0.25"
```

`/health` checks the process, `/ready` checks model availability, and `/predict` returns image dimensions and boxes with labels and confidence. The API limits upload bytes and decoded pixels. The hosted page displays both recorded evaluations. The source release excludes the dataset and trained pothole checkpoint. Container CI uses a randomly initialized YOLOv8n checkpoint to test the request path independently of detector accuracy.

## Source and limitations

- [`src/road_damage`](src/road_damage/) contains dataset checks and FastAPI inference.
- [`scripts/train.py`](scripts/train.py) provides the training and test entry point.
- [`tests`](tests/) covers dataset split validation, upload limits, readiness, and error handling.

The next evaluation needs several independently captured roads and a stronger training baseline. The training workflow checks both exact duplicates and visual similarity candidates. Project-authored code is in [LICENSE](LICENSE). Ultralytics and its weights have separate [license terms](https://www.ultralytics.com/license). Check the terms before redistributing a model or serving it publicly.

## External road experiment

A fresh YOLOv8n trained from random initialization for five CPU epochs at 192 pixels on 96 training images, with 24 validation images. The script samples one variant per original filename and selects the checkpoint using validation. It then evaluates all 22 RGB frames in Rui Fan's stereo dataset 1. Each nonzero mask component of at least 16 pixels becomes a bounding box, yielding 22 annotated boxes. The visual overlap screen flagged no pairs across these splits.

| Held-out source | Images | Boxes | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fan stereo, dataset 1 | 22 | 22 | 0 | 0 | 0 | 0 |

This small model failed on the external sequence. Training budget, initialization, image scale and source all differ from the historical run. The difference between scores cannot quantify leakage or a domain shift in isolation. These 22 related frames do not establish performance across roads.

To reproduce, install the project with `pip install -e ".[model,api]"`. Supply the original train export and the upstream `dataset1` directory at revision `a6cc8e7354da4503b0ee03d15058df131a645195`, then run:

```sh
python scripts/external_trial.py /path/to/original/train /path/to/dataset1 ./external-run
```

The output directory must be new. The run writes the selected checkpoint and `external-results.json`. Fan et al. describe the source in *Pothole Detection Based on Disparity Transformation and Road Surface Modeling* (2019). [Source data and citations](https://github.com/ruirangerfan/stereo_pothole_datasets/tree/a6cc8e7354da4503b0ee03d15058df131a645195) · [Recorded evaluation](evaluation/external-results.json)

## Audit and serving decisions

Run `python scripts/audit_original_split.py PATH_TO_TRAIN_IMAGES` after an editable install with the API or test dependencies. It compares 64-bit grayscale difference hashes at Hamming distance four or less. A match calls for visual review. Crops, rotations and adjacent road scenes can still escape detection. The training script stops on flagged pairs before loading a model.

The API counts streamed request bytes before buffering each chunk, then checks decoded image dimensions. These limits address different sources of memory usage. The lock around the shared Ultralytics detector serializes inference within one process. Each additional worker loads its own detector.

Codex assisted with the service, overlap audit, regression tests and documentation.
