"""Cross-camera person re-identification.

Each local track (camera, track_id) builds an averaged appearance embedding over its first
frames before any decision is made. A global gallery holds one identity per real person.
Matching rules, in order:
  1. Operator corrections win: a track is never linked to an identity marked as a wrong match.
  2. A local track already linked keeps its identity, even through short detection dropouts.
  3. Otherwise match by cosine similarity, but only when the best match is clearly better than
     the runner-up. Close calls are marked uncertain instead of guessed.
Identities learn: their embedding is an EMA of every confident sighting.
"""
import time
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Embedder:
    """OSNet person re-ID via ONNX Runtime; colour histograms if the model is missing."""

    def __init__(self, weights, device):
        self.session = None
        try:
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device != "cpu" else ["CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(Path(weights)), providers=[
                p for p in providers if p in ort.get_available_providers()])
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            self.batch = inp.shape[0] if isinstance(inp.shape[0], int) else None
            print(f"[reid] using {weights}")
        except Exception as e:  # noqa: BLE001
            print(f"[reid] deep re-ID unavailable ({e}); falling back to colour histograms (much weaker)")

    def __call__(self, frame, boxes):
        if not len(boxes):
            return np.empty((0, 0))
        if self.session is not None:
            feats = self._deep(frame, boxes)
        else:
            feats = np.stack([self._hist(frame, b) for b in boxes])
        return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)

    def _deep(self, frame, boxes):
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = b.astype(int)
            crop = frame[max(y1, 0):y2, max(x1, 0):x2]
            if crop.size == 0:
                crop = np.zeros((256, 128, 3), np.uint8)
            crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (128, 256)).astype(np.float32) / 255
            crops.append(((crop - MEAN) / STD).transpose(2, 0, 1))
        x = np.stack(crops)
        size = self.batch or len(x)
        out = []
        for i in range(0, len(x), size):  # model has a fixed batch size: pad the last chunk
            chunk = x[i:i + size]
            n = len(chunk)
            if n < size:
                chunk = np.concatenate([chunk, np.zeros((size - n, *chunk.shape[1:]), np.float32)])
            out.append(self.session.run(None, {self.input_name: chunk})[0][:n])
        return np.concatenate(out).astype(np.float32)

    @staticmethod
    def _hist(frame, box):
        x1, y1, x2, y2 = box.astype(int)
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h = hsv.shape[0]
        parts = [hsv[: h // 2], hsv[h // 2:]]  # upper / lower clothing
        return np.concatenate([cv2.calcHist([p], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten() for p in parts])


class Gallery:
    def __init__(self, cfg, db):
        self.cfg = cfg
        self.db = db
        self.identities = db.load_identities()  # gid -> {"emb": np.ndarray, "last": ts}
        self.links = {}                         # (cam, track_id) -> gid
        self.tracks = {}                        # (cam, track_id) -> {"n", "sum", "seen"}

    def assign(self, cam_id, track_id, emb):
        """Returns (gid or None, status). status: 'linked' | 'new' | 'uncertain' | 'warming'."""
        key = (cam_id, track_id)
        now = time.time()
        t = self.tracks.setdefault(key, {"n": 0, "sum": np.zeros_like(emb), "seen": now})
        t["n"] += 1
        t["sum"] += emb
        t["seen"] = now

        if key in self.links:
            gid = self.links[key]
            self._learn(gid, emb)
            return gid, "linked"
        if t["n"] < self.cfg["min_track_frames"]:
            return None, "warming"

        # Decide on the track's averaged look, not one noisy frame.
        avg = t["sum"] / (np.linalg.norm(t["sum"]) + 1e-9)
        banned = self.db.forbidden_gids(cam_id, track_id)
        # One person can't be two live tracks on the same camera at once.
        busy = {g for (c, tid), g in self.links.items()
                if c == cam_id and tid != track_id and now - self.tracks.get((c, tid), {"seen": 0})["seen"] < 0.5}
        scores = sorted(
            ((float(avg @ ident["emb"]), gid) for gid, ident in self.identities.items()
             if ident["emb"].shape == avg.shape and gid not in banned and gid not in busy and now - ident["last"] < self.cfg["max_gap_seconds"]),
            reverse=True,
        )
        if scores and scores[0][0] >= self.cfg["match_threshold"]:
            if len(scores) > 1 and scores[0][0] - scores[1][0] < self.cfg["ambiguity_margin"]:
                return None, "uncertain"
            gid = scores[0][1]
            self.links[key] = gid
            self._learn(gid, avg)
            return gid, "linked"
        # Not similar to anyone: only create a new identity once the track has proved stable.
        if t["n"] < self.cfg["min_track_frames"] * 2:
            return None, "warming"
        gid = self.db.new_identity(avg)
        self.identities[gid] = {"emb": avg, "last": now}
        self.links[key] = gid
        return gid, "new"

    def _learn(self, gid, emb):
        ident = self.identities.setdefault(gid, {"emb": emb, "last": time.time()})
        a = self.cfg["gallery_ema"]
        e = a * ident["emb"] + (1 - a) * emb
        ident["emb"] = e / (np.linalg.norm(e) + 1e-9)
        ident["last"] = time.time()

    def flush(self):
        self.db.save_identities(self.identities)

    def forget(self, cam_id, live_ids):
        """Drop tracks only after they've been gone a while, so a missed detection doesn't reset an ID."""
        now = time.time()
        for key in [k for k, t in self.tracks.items()
                    if k[0] == cam_id and k[1] not in live_ids and now - t["seen"] > self.cfg["track_timeout"]]:
            self.tracks.pop(key, None)
            self.links.pop(key, None)

    def merge(self, keep, drop):
        """Operator says two identities are the same person."""
        if keep == drop or keep not in self.identities:
            return
        gone = self.identities.pop(drop, None)
        if gone is not None and gone["emb"].shape == self.identities[keep]["emb"].shape:
            self._learn(keep, gone["emb"])
        for k, g in self.links.items():
            if g == drop:
                self.links[k] = keep
