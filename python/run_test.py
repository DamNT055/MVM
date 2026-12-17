"""Run the gas model on every image of a test folder and write all results to one output folder.

    python python/run_test.py                                   # data/test100 -> results/test100
    python python/run_test.py --data data/test100 --out results/test100

Output folder:
    overlay/<name>.png   image with the gas in red and a yellow box + "gas <confidence>" per object
    mask/<name>.png      predicted gas mask, 0 / 255
    json/<name>.json     result of main.py without the "mask" list (the mask is in mask/)
    per_image.csv        one row per image: objects, top confidence, gas pixels, and IoU / precision / recall
    summary.json         totals over the folder
IoU, precision and recall need <data>/masks/<name>.png (ground truth, 0 / 255); without it they are left empty.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from main import GasDetector, draw

PACKAGE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=PACKAGE / "data" / "test100", type=Path, help="folder with images/ (and masks/)")
    parser.add_argument("--out", default=PACKAGE / "results" / "test100", type=Path, help="output folder")
    args = parser.parse_args()

    images = sorted((args.data / "images").glob("*.png"))
    if not images:
        raise SystemExit(f"no .png images in {args.data / 'images'}")
    for sub in ("overlay", "mask", "json"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    detector = GasDetector()
    print(f"{len(images)} images, running on {detector.session.get_providers()[0]}")
    rows, tp_all, fp_all, fn_all = [], 0, 0, 0
    for i, path in enumerate(images, 1):
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        result = detector.detect(grey)
        pred = np.array(result["mask"], dtype=bool)
        cv2.imwrite(str(args.out / "overlay" / path.name), draw(grey, result))
        cv2.imwrite(str(args.out / "mask" / path.name), pred.astype(np.uint8) * 255)
        (args.out / "json" / f"{path.stem}.json").write_text(json.dumps({k: v for k, v in result.items() if k != "mask"}))

        row = {"image": path.name, "objects": len(result["objects"]),
               "top_score": result["objects"][0]["score"] if result["objects"] else 0.0,
               "gas_px": int(pred.sum()), "truth_px": "", "iou": "", "precision": "", "recall": "",
               "latency_ms": result["meta"]["latency_ms"]}
        truth_path = args.data / "masks" / path.name
        if truth_path.exists():
            truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE) > 0
            tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
            row["truth_px"] = int(truth.sum())
            if truth.any():  # scores only for images with gas; gas-free images count as false alarms or not
                row.update(iou=round(100 * tp / (tp + fp + fn), 2), precision=round(100 * tp / max(tp + fp, 1), 2),
                           recall=round(100 * tp / (tp + fn), 2))
                tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        rows.append(row)
        print(f"[{i}/{len(images)}] {path.name}: {row['objects']} object(s), IoU {row['iou'] or '-'}")

    with open(args.out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    gas = [r for r in rows if r["truth_px"] not in ("", 0)]
    free = [r for r in rows if r["truth_px"] == 0]
    summary = {
        "images": len(rows),
        "images_with_objects": sum(r["objects"] > 0 for r in rows),
        "gas_images": len(gas),
        "gas_images_found": sum(r["objects"] > 0 for r in gas),
        "gas_free_images": len(free),
        "false_alarms": sum(r["objects"] > 0 for r in free),
        # pooled over all gas images: every pixel counts once
        "iou": round(100 * tp_all / max(tp_all + fp_all + fn_all, 1), 2) if gas else None,
        "precision": round(100 * tp_all / max(tp_all + fp_all, 1), 2) if gas else None,
        "recall": round(100 * tp_all / max(tp_all + fn_all, 1), 2) if gas else None,
        "median_latency_ms": round(float(np.median([r["latency_ms"] for r in rows])), 1),
        "device": detector.session.get_providers()[0],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
