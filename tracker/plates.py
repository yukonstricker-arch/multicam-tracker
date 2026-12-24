"""License plate reading with multi-frame voting.

A detector model finds the plate inside each vehicle, then an OCR model trained on plates reads
it. Lettering elsewhere on the vehicle is never read. Single reads can still be wrong, so we
collect every read for a vehicle track and only confirm a plate once enough of them agree,
character by character.
"""
import re
import time
from collections import Counter, defaultdict

import numpy as np

# Characters that look the same on many plates. Only used to compare plates, never to rewrite them.
LOOKALIKES = str.maketrans({"O": "0", "Q": "0", "I": "1"})


def clean(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def canonical(text):
    """Key for comparing plates, so ABO123 and AB0123 count as the same plate."""
    return clean(text).translate(LOOKALIKES)


class PlateReader:
    def __init__(self, cfg, device="auto", alpr=None):
        if alpr is None:
            from fast_alpr import ALPR
            providers = ["CPUExecutionProvider"] if device == "cpu" else None
            alpr = ALPR(detector_model=cfg["detector_model"], ocr_model=cfg["ocr_model"],
                        detector_conf_thresh=cfg["min_plate_conf"],
                        detector_providers=providers, ocr_providers=providers)
        self.alpr = alpr
        self.min_votes = cfg["min_votes"]
        self.min_conf = cfg["min_ocr_conf"]
        self.pattern = re.compile(cfg["pattern"])
        self.reads = defaultdict(list)  # (cam, track_id) -> [(text, conf)]
        self.confirmed = {}             # (cam, track_id) -> plate text
        self.seen = {}                  # (cam, track_id) -> last time the vehicle was visible
        self.timeout = cfg["track_timeout"]

    def read(self, frame, box):
        """One read of one vehicle: (text, conf), or None if no plate is readable."""
        x1, y1, x2, y2 = box.astype(int)
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0 or crop.shape[1] < 60:
            return None
        best = None
        for r in self.alpr.predict(np.ascontiguousarray(crop)):
            if r.ocr is None or not r.ocr.text:
                continue
            text = clean(r.ocr.text)
            conf = float(np.mean(r.ocr.confidence))
            if conf >= self.min_conf and self.pattern.match(text) and (best is None or conf > best[1]):
                best = text, conf
        return best

    def observe(self, cam_id, track_id, frame, box):
        """Feed one vehicle sighting. Returns the plate string the moment it becomes confirmed."""
        key = (cam_id, track_id)
        self.seen[key] = time.time()
        if key in self.confirmed:
            return None
        read = self.read(frame, box)
        if read is None:
            return None
        self.reads[key].append(read)
        return self._try_confirm(key)

    def _try_confirm(self, key):
        reads = self.reads[key]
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
        """Drop vehicles only after they've been gone a while, so a flicker doesn't log a plate twice."""
        now = time.time()
        for key in [k for k, seen in self.seen.items()
                    if k[0] == cam_id and k[1] not in live_ids and now - seen > self.timeout]:
            for store in (self.seen, self.reads, self.confirmed):
                store.pop(key, None)
