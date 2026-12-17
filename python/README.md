# Python scripts

Run all commands from the package folder (the folder that holds `model/`, `data/`, `python/`).

## Install

```bash
pip install -r requirements.txt
```

## Test one or more images: `main.py`

```bash
python python/main.py data/test100/images/scene_1058.png --out out
```

```
running on CPUExecutionProvider
data/test100/images/scene_1058.png: 1 object(s), 297.0 ms
  gas 0.98  bbox [220, 300, 126, 99]  6961 px
```

For each image it writes `out/<name>.json` (result, see the main README) and `out/<name>.png` (gas in red, a yellow
box and `gas <confidence>` per object). Several images: `python python/main.py data/test100/images/*.png --out out`.

## Test a whole folder: `run_test.py`

```bash
python python/run_test.py                                   # data/test100 -> results/test100
python python/run_test.py --data <folder> --out <output folder>
```

`<folder>` holds `images/` and, if you have them, the correct masks in `masks/` (same names, 0 / 255).
Output folder:

| File | Content |
|---|---|
| `overlay/` | Images with the gas in red and the boxes. |
| `mask/` | Predicted gas masks, 0 / 255. |
| `json/` | Result of each image (without the mask list). |
| `per_image.csv` | One row per image: objects, top confidence, gas pixels, IoU / precision / recall. |
| `summary.json` | Totals: gas images found, false alarms, IoU / precision / recall over all gas pixels. |

On `data/test100` (CPU, about 30 s): 60/60 gas images found, 0/40 false alarms, IoU 97.03, precision 98.52,
recall 98.46. Running again into the same folder overwrites it.

## Use in your own code

```python
import cv2
from main import GasDetector                  # python/main.py

detector = GasDetector()                      # load the model once
grey = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)
result = detector.detect(grey)                # dict: detected, area_ratio, objects, mask, meta
for o in result["objects"]:
    print(o["score"], o["bbox"])              # bbox = x, y, width, height in pixels
```

## GPU

The scripts use an NVIDIA GPU when `onnxruntime-gpu` is installed, otherwise the CPU (about 280 ms per image).
The first line of the output says which (`CUDAExecutionProvider` or `CPUExecutionProvider`).

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]==1.32.0"
```

`[cuda,cudnn]` also installs the CUDA 13 and cuDNN 9 libraries the package needs; `main.py` loads them. Needs an
NVIDIA driver for CUDA 13 (`nvidia-smi` shows `CUDA Version: 13.x`). Without `[cuda,cudnn]` you get
`cublasLt64_13.dll ... is missing` and the CPU is used.

Measured on an RTX 4070: `run_test.py` on test100 takes 50 ms per image (median), with the same results as on the CPU.
