"""Threaded camera reader: always holds the newest frame, reconnects on failure."""
import re
import threading
import time

import cv2


class Camera:
    def __init__(self, cam_id, source):
        self.id = cam_id
        self.source = int(source) if str(source).isdigit() else source
        self.is_file = isinstance(self.source, str) and not self.source.lower().startswith(("rtsp", "http"))
        self.safe_source = re.sub(r"//[^/]*@", "//***@", str(source))  # never log camera passwords
        self._frame = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"cam-{cam_id}")

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self._stop.set()

    def read(self):
        """Returns (seq, frame). seq increases whenever a new frame arrives."""
        with self._lock:
            return self._seq, self._frame

    def _run(self):
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                print(f"[{self.id}] cannot open {self.safe_source}, retrying in 5s")
                time.sleep(5)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    if self.is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop test clips
                        continue
                    print(f"[{self.id}] stream dropped, reconnecting")
                    break
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                if self.is_file:
                    time.sleep(1 / fps)  # play files at real speed
            cap.release()
