# Dataset Notes

## Dataset Source

The project uses a Roboflow road pothole detection dataset exported in YOLOv8 format.

Local source metadata:

```text
workspace: roczhang
project: road-pothole-detection-1jy10
version: 1
license: CC BY 4.0
```

## Repository Policy

The dataset zip and image/label files are not included in this repository.

Reasons:

- Datasets can be large.
- Dataset licensing is separate from code licensing.
- The repository should stay lightweight.

## Expected YOLO Structure

```text
data/
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
  data.yaml
```

If only `train/images` and `train/labels` exist, the notebook creates validation and test splits for the starter experiment.

## External test source

The external CPU trial uses all 22 RGB frames and matched pixel masks from Fan stereo dataset 1. See the [experiment and mask conversion](README.md#external-road-experiment).
