"""Gas leak detection with the YOLO ONNX model: command-line version of inference_demo.ipynb.

    python python/main.py data/test100/images/scene_1058.png
    python python/main.py data/test100/images/*.png --out out

For each image it prints the objects and writes <name>.json (same fields as the notebook's result.json) and
<name>.png (gas in red, a yellow box and "gas <confidence>" per object) into --out.
In your own code: create one GasDetector and call detect() for each image.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent.parent / "model" / "yolo_gas_1024.onnx"
SIZE = 512  # the model input is grey 512 x 512


class GasDetector:
    def __init__(self, model_path=MODEL):
        # GPU if onnxruntime-gpu and CUDA are installed, else CPU.
        # preload_dlls loads the CUDA/cuDNN DLLs of pip install "onnxruntime-gpu[cuda,cudnn]"
        if "CUDAExecutionProvider" in ort.get_available_providers() and hasattr(ort, "preload_dlls"):  # ORT >= 1.21
            ort.preload_dlls()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.meta = self.session.get_modelmeta().custom_metadata_map

    def detect(self, grey):
        """grey: uint8 image (H, W). Returns the result dict of the notebook."""
        h, w = grey.shape
        start = time.perf_counter()
        x = cv2.resize(grey, (SIZE, SIZE)).astype(np.float32)[None, None]
        boxes, scores, masks, mask = self.session.run(None, {"grey": x})
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        boxes = boxes * [w / SIZE, h / SIZE, w / SIZE, h / SIZE]  # back to the image size
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        objects = []
        for (x1, y1, x2, y2), conf, m in zip(boxes, scores, masks):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            ys, xs = np.nonzero(m)
            objects.append({"bbox": [round(x1), round(y1), round(x2 - x1), round(y2 - y1)], "score": round(float(conf), 4),
                            "area_px": int(m.sum()), "centroid": [round(xs.mean()), round(ys.mean())]})
        return {
            "detected": len(objects) > 0,
            "area_ratio": round(float(mask.mean()), 5),
            "objects": objects,
            "mask": mask.tolist(),
            "meta": {"model": self.meta["model"], "conf": float(self.meta["conf"]), "nms_iou": float(self.meta["nms_iou"]),
                     "min_px": int(self.meta["min_px"]), "latency_ms": latency_ms},
        }


def draw(grey, result):
    """Grey image with the gas in red and a yellow box + "gas <confidence>" per object (BGR, for cv2.imwrite)."""
    view = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    gas = np.array(result["mask"], dtype=bool)
    view[gas] = view[gas] // 2 + [0, 0, 127]
    for o in result["objects"]:
        x0, y0, bw, bh = o["bbox"]
        cv2.rectangle(view, (x0, y0), (x0 + bw, y0 + bh), (0, 255, 255), 2)
        cv2.putText(view, f"gas {o['score']:.2f}", (x0, max(y0 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                    cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", help="grey thermal image(s)")
    parser.add_argument("--out", default="out", help="folder for the .json and .png results (default: out)")
    parser.add_argument("--model", default=MODEL, help="ONNX model (default: model/yolo_gas_1024.onnx)")
    args = parser.parse_args()

    detector = GasDetector(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("running on", detector.session.get_providers()[0])
    for path in args.images:
        grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if grey is None:
            print(f"cannot read {path}")
            continue
        result = detector.detect(grey)
        name = Path(path).stem
        (out / f"{name}.json").write_text(json.dumps(result))
        cv2.imwrite(str(out / f"{name}.png"), draw(grey, result))
        print(f"{path}: {len(result['objects'])} object(s), {result['meta']['latency_ms']} ms")
        for o in result["objects"]:
            print(f"  gas {o['score']:.2f}  bbox {o['bbox']}  {o['area_px']} px")


if __name__ == "__main__":
    main()
