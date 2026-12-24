"""Per-camera detection + tracking (YOLO + ByteTrack). One model instance per camera keeps tracker state separate."""
from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

PERSON = 0
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Track:
    track_id: int
    cls: int
    label: str
    conf: float
    box: np.ndarray  # x1, y1, x2, y2


class CameraDetector:
    def __init__(self, weights, device, min_conf):
        self.model = YOLO(weights)
        self.device = None if device == "auto" else device
        self.min_conf = min_conf

    def track(self, frame):
        res = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=self.min_conf,
            classes=[PERSON, *VEHICLES], device=self.device, verbose=False,
        )[0]
        out = []
        if res.boxes is None or res.boxes.id is None:
            return out
        for box, tid, cls, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().tolist(),
                                       res.boxes.cls.int().tolist(), res.boxes.conf.tolist()):
            label = "person" if cls == PERSON else VEHICLES.get(cls, "vehicle")
            out.append(Track(tid, cls, label, conf, box))
        return out
