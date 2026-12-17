# Gas leak detection: YOLOv8m-seg ONNX model v1.1 (demo, 16/12/2026)

One grey thermal image in; the gas objects out, each with a box, a confidence and a mask.
v1.1 uses the same model file as v1 (`Deploy/yolo-v1`) and adds the notebook, the Python scripts and the C++ program.

## Contents

| Path | Content |
|---|---|
| `model/yolo_gas_1024.onnx` | The model (104 MB). Download, see below. |
| `model/check_report.json` | Check of the ONNX file against Ultralytics, and the measured results. |
| `data/test100/` | 100 test images (512 × 512, grey) with correct masks (0 / 255): 60 with gas, 40 without gas (`*_noleak.png`). `frames.csv` lists them. Download, see below. |
| `inference_demo.ipynb` | Notebook: one image, step by step, with figures. |
| `python/` | `main.py` (one or more images), `run_test.py` (a whole folder, with scores). See [`python/README.md`](python/README.md). |
| `cpp/` | C++ source. See [`cpp/README.md`](cpp/README.md). |
| `requirements.txt` | Python packages. |

## Download

The model and the test images are not in git. Download them from Google Drive:

| File | Link | Put it in |
|---|---|---|
| `yolo_gas_1024.onnx` (104 MB) | [Google Drive](https://drive.google.com/file/d/1n8P2FzlAm9owCIMHvy6sjRtvJwOOr7dQ/view?usp=sharing) | `model/yolo_gas_1024.onnx` |
| `test100.zip` (12 MB) | [Google Drive](https://drive.google.com/file/d/1cMeQeDfYWOSDjux5Fiff235zC0ts1-tU/view?usp=sharing) | unzip into `data/`, giving `data/test100/images/`, `masks/`, `frames.csv` |

## Quick start

Run from this folder, after the download.

```bash
pip install -r requirements.txt
python python/run_test.py                    # all 100 test images -> results/test100/
python python/main.py data/test100/images/scene_1058.png --out out
jupyter notebook inference_demo.ipynb        # step by step
build/Release/gasyolo.exe model/yolo_gas_1024.onnx data/test100/images/scene_1058.png result.png   # C++, after building it (cpp/README.md)
```

Python and C++ run on an NVIDIA GPU when CUDA is set up, otherwise on the CPU. How to do that: the two READMEs above.

## Model

Input `grey`: float32 (1, 1, 512, 512), grey values 0–255. Use grey (white-hot) thermal images, not colour palettes.

| Output | Type | Meaning |
|---|---|---|
| `boxes` | float32 (K, 4) | x1, y1, x2, y2 of each object, in pixels of the 512 × 512 input. K = 0: no gas. |
| `scores` | float32 (K,) | Confidence of each object, 0.5 to 1, highest first. |
| `masks` | uint8 (K, 512, 512) | 1 = gas, one mask per object. |
| `mask` | uint8 (512, 512) | All objects together. |

These outputs are final. Inside the model: resize to 1024, keep objects with confidence > 0.5, NMS (IoU 0.7), merge
overlapping boxes into one object, drop objects under 50 pixels.

## JSON result (notebook and Python scripts)

```json
{
  "detected": true,
  "area_ratio": 0.02655,
  "objects": [{"bbox": [220, 300, 126, 99], "score": 0.9781, "area_px": 6961, "centroid": [287, 346]}],
  "mask": [[0, 0, ...], ...],
  "meta": {"model": "YOLOv8m-seg, input resized to 1024", "conf": 0.5, "nms_iou": 0.7, "min_px": 50, "latency_ms": 334.0}
}
```

| Field | Meaning |
|---|---|
| `detected` | At least one gas object. |
| `area_ratio` | Share of the image covered by gas. |
| `objects` | Per object: `bbox` (x, y, width, height), `score` (confidence), `area_px` (gas pixels), `centroid` (x, y). |
| `mask` | 0/1 gas mask, H × W. |
| `meta` | Model, thresholds, `latency_ms` (time of the model call). |

## Results (measured on CPU, synthetic images)

| Set | Gas images found | IoU / precision / recall | False alarms on gas-free images |
|---|---|---|---|
| MVM test 160 gas + 160 gas-free (main result) | 154/160 | 91.81 / 95.97 / 95.50 | 0/160 |
| test100: 60 gas + 40 gas-free (demo) | 60/60 | 97.03 / 98.52 / 98.46 | 0/40 |

- test100 is an easy demo set: strong, clearly visible gas, picked from a separate render (scenes never used in
  training) by the highest temperature contrast. Use the MVM test row as the result of the model.
- Speed per image: about 280 ms on CPU (Intel i7-14700KF); on an RTX 4070, 50 ms in Python (median over test100)
  and 24–56 ms with the C++ program (two images).
- All images are synthetic; the model has not been checked on real camera images.
