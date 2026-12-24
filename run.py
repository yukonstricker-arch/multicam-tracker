"""Entry point: one worker thread per camera, a shared re-ID gallery, and the dashboard.

    python run.py                 # uses config.yaml
    python run.py --config other.yaml
"""
import argparse
import threading
import time
import traceback
from pathlib import Path

import cv2
import yaml

from tracker.camera import Camera
from tracker.dashboard import create_app
from tracker.db import DB
from tracker.detection import PERSON, CameraDetector
from tracker.plates import PlateReader
from tracker.reid import Embedder, Gallery

COLORS = {"linked": (80, 200, 80), "new": (255, 180, 0), "uncertain": (0, 200, 255), "warming": (150, 150, 150)}


def save_snapshot(frame, box, folder, name):
    x1, y1, x2, y2 = box.astype(int)
    crop = frame[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size:
        cv2.imwrite(str(folder / name), crop)
        return name
    return None


def worker(cam, cfg, db, gallery, gallery_lock, embedder, embed_lock, plates, plate_lock, state, snaps):
    det = CameraDetector(cfg["detector_weights"], cfg["device"], cfg["min_det_conf"])
    last_seq, n = -1, 0
    logged = set()  # (track, gid) pairs already written to the DB
    while True:
        seq, frame = cam.read()
        if frame is None or seq == last_seq:
            time.sleep(0.005)
            continue
        last_seq, n = seq, n + 1
        if n % cfg["detect_every_n_frames"]:
            continue

        tracks = det.track(frame)
        live = {t.track_id for t in tracks}
        people = [t for t in tracks if t.cls == PERSON]
        vehicles = [t for t in tracks if t.cls != PERSON]
        annotated = frame.copy()

        if people:
            with embed_lock:
                embs = embedder(frame, [t.box for t in people])
            for t, emb in zip(people, embs):
                with gallery_lock:
                    gid, status = gallery.assign(cam.id, t.track_id, emb)
                if gid is not None and (t.track_id, gid) not in logged:
                    logged.add((t.track_id, gid))
                    snap = save_snapshot(frame, t.box, snaps, f"p{gid}_{cam.id}_{t.track_id}.jpg")
                    db.add_sighting(cam.id, t.track_id, "person", gid=gid, status=status, snapshot=snap)
                label = f"#{gid}" if gid is not None else status
                draw(annotated, t.box, label, COLORS[status])

        for t in vehicles:
            with plate_lock:
                plate = plates.observe(cam.id, t.track_id, frame, t.box)
                read = plates.confirmed.get((cam.id, t.track_id))
            if plate:
                plate = db.fix_plate(plate)  # apply learned corrections
                plates.confirmed[(cam.id, t.track_id)] = plate
                note = db.on_watchlist(plate)
                snap = save_snapshot(frame, t.box, snaps, f"v{plate}_{cam.id}_{t.track_id}.jpg")
                db.add_sighting(cam.id, t.track_id, "plate", plate=plate,
                                status="watchlist" if note is not None else "", snapshot=snap)
                print(f"[{cam.id}] plate {plate}" + (f"  WATCHLIST: {note}" if note is not None else ""))
                read = plate
            draw(annotated, t.box, f"{t.label} {read or '...'}", (255, 100, 100))

        with gallery_lock:
            gallery.forget(cam.id, live)
        with plate_lock:
            plates.forget(cam.id, live)
        state[cam.id]["annotated"] = annotated


def keep_running(cam, *args):
    """One bad frame must not silently end a camera: log the error and start its worker again."""
    while True:
        try:
            worker(cam, *args)
        except Exception:  # noqa: BLE001
            print(f"[{cam.id}] worker crashed, restarting\n{traceback.format_exc()}")
            time.sleep(2)


def draw(img, box, text, color):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config, encoding="utf-8"))

    db = DB(cfg["database"])
    snaps = Path(cfg["snapshots_dir"])
    snaps.mkdir(parents=True, exist_ok=True)
    gallery = Gallery(cfg["reid"], db)
    embedder = Embedder(cfg["reid_weights"], cfg["device"])
    plates = PlateReader(cfg["plates"], cfg["device"])
    locks = threading.Lock(), threading.Lock(), threading.Lock()
    state = {}
    CameraDetector(cfg["detector_weights"], cfg["device"], cfg["min_det_conf"])  # download once, before the threads start

    for c in cfg["cameras"]:
        cam = Camera(c["id"], c["source"]).start()
        state[cam.id] = {"annotated": None}
        threading.Thread(target=keep_running, daemon=True, name=f"work-{cam.id}",
                         args=(cam, cfg, db, gallery, locks[0], embedder, locks[1], plates, locks[2], state, snaps)).start()

    def flush_loop():
        while True:
            time.sleep(10)
            with locks[0]:
                gallery.flush()
    threading.Thread(target=flush_loop, daemon=True).start()

    d = cfg["dashboard"]
    print(f"Dashboard: http://{d['host']}:{d['port']}")
    create_app(state, db, gallery, locks[0], snaps.resolve()).run(host=d["host"], port=d["port"], threaded=True)


if __name__ == "__main__":
    main()
