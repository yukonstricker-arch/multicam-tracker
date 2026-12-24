"""Measures plate reading on the public OpenALPR benchmark (photos of real cars, one read each).

    git clone https://github.com/openalpr/benchmarks
    python benchmark.py benchmarks/endtoend/us benchmarks/endtoend/eu

Each photo goes through the same steps as a camera frame: find vehicles, find the plate, read it.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from tracker.detection import VEHICLES
from tracker.plates import PlateReader, canonical


def main(folders):
    cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
    model = YOLO(cfg["detector_weights"])
    reader = PlateReader(cfg["plates"], cfg["device"])
    for folder in folders:
        right = wrong = missed = no_vehicle = 0
        for ann in sorted(Path(folder).glob("*.txt")):
            fields = ann.read_text().split()
            frame = cv2.imread(str(ann.with_name(fields[0])))
            x, y, w, h, truth = *map(int, fields[1:5]), fields[5]
            res = model.predict(frame, conf=cfg["min_det_conf"], classes=list(VEHICLES), verbose=False)[0]
            # The vehicle whose box holds the labelled plate; the smallest one if boxes overlap.
            cx, cy = x + w / 2, y + h / 2
            boxes = [b for b in res.boxes.xyxy.cpu().numpy() if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
            if not boxes:
                no_vehicle += 1
                continue
            read = reader.read(frame, min(boxes, key=lambda b: np.prod(b[2:] - b[:2])))
            if read is None:
                missed += 1
            elif canonical(read[0]) == canonical(truth):
                right += 1
            else:
                wrong += 1
                print(f"  {ann.stem}: read {read[0]} ({read[1]:.2f}), should be {truth}")
        total = right + wrong + missed + no_vehicle
        print(f"{folder}: {total} photos, {right} right ({right / total:.1%}), {wrong} wrong, "
              f"{missed} not read, {no_vehicle} no vehicle found. "
              f"When it gives an answer it is right {right / max(right + wrong, 1):.1%} of the time.")


if __name__ == "__main__":
    main(sys.argv[1:])
