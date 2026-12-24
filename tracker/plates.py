"""License plate reading with multi-frame voting.

A single OCR read is often wrong (8/B, 0/O, 1/I). We collect every read for a vehicle track
and only confirm a plate once enough reads agree, character by character.
"""
import re
from collections import Counter, defaultdict

import cv2
import easyocr
import numpy as np

# Characters OCR commonly confuses; normalised before voting.
CONFUSIONS = str.maketrans({"O": "0", "Q": "0", "I": "1", "|": "1"})


class PlateReader:
    def __init__(self, cfg, device, plate_weights=None):
        gpu = device != "cpu"
        self.ocr = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.plate_model = None
        if plate_weights:
            from ultralytics import YOLO
            self.plate_model = YOLO(plate_weights)
        self.min_votes = cfg["min_votes"]
        self.min_conf = cfg["min_ocr_conf"]
        self.pattern = re.compile(cfg["pattern"])
        self.reads = defaultdict(list)  # (cam, track_id) -> [(text, conf)]
        self.confirmed = {}             # (cam, track_id) -> plate text

    def _plate_regions(self, crop):
        if self.plate_model is not None:
            res = self.plate_model(crop, verbose=False)[0]
            return [crop[int(y1):int(y2), int(x1):int(x2)]
                    for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy()]
        h = crop.shape[0]
        return [crop[h // 2:]]  # plates sit in the lower half of a vehicle

    @staticmethod
    def _clean(text):
        return re.sub(r"[^A-Z0-9]", "", text.upper()).translate(CONFUSIONS)

    def observe(self, cam_id, track_id, frame, box):
        """Feed one vehicle sighting. Returns the plate string the moment it becomes confirmed."""
        key = (cam_id, track_id)
        if key in self.confirmed:
            return None
        x1, y1, x2, y2 = box.astype(int)
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0 or crop.shape[1] < 60:
            return None
        for region in self._plate_regions(crop):
            if region.size == 0:
                continue
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for _, text, conf in self.ocr.readtext(gray, allowlist="ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"):
                t = self._clean(text)
                if conf >= self.min_conf and self.pattern.match(t):
                    self.reads[key].append((t, conf))
        return self._try_confirm(key)

    def _try_confirm(self, key):
        reads = self.reads[key]
        if len(reads) < self.min_votes:
            return None
        # Vote on length first, then each character position, weighted by OCR confidence.
        length = Counter(len(t) for t, _ in reads).most_common(1)[0][0]
        same_len = [(t, c) for t, c in reads if len(t) == length]
        if len(same_len) < self.min_votes:
            return None
        plate = ""
        for i in range(length):
            votes = defaultdict(float)
            for t, c in same_len:
                votes[t[i]] += c
            best, score = max(votes.items(), key=lambda kv: kv[1])
            if score / sum(votes.values()) < 0.6:  # position still disputed, wait for more reads
                return None
            plate += best
        self.confirmed[key] = plate
        del self.reads[key]
        return plate

    def forget(self, cam_id, live_ids):
        for key in [k for k in self.reads if k[0] == cam_id and k[1] not in live_ids]:
            del self.reads[key]
