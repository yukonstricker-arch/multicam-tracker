"""Logic tests. They need no camera, GPU or model downloads: python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from tracker.camera import Camera  # noqa: E402
from tracker.db import DB  # noqa: E402
from tracker.plates import PlateReader  # noqa: E402
from tracker.reid import Gallery  # noqa: E402

FRAME, BOX = np.zeros((200, 200, 3), np.uint8), np.array([0, 0, 200, 200.0])
PLATES = {"min_votes": 3, "min_ocr_conf": 0.7, "pattern": "^[A-Z0-9]{4,10}$", "track_timeout": 3.0}
REID = {"match_threshold": 0.6, "ambiguity_margin": 0.06, "track_timeout": 3.0, "min_track_frames": 2,
        "gallery_ema": 0.9, "max_gap_seconds": 1800}


def reader(*texts, conf=0.95):
    reads = iter(texts)
    return PlateReader(PLATES, alpr=NS(predict=lambda _: [NS(ocr=NS(text=next(reads), confidence=[conf]))]))


def vec(*xs):
    v = np.array(xs, np.float32)
    return v / np.linalg.norm(v)


class Plates(unittest.TestCase):
    def test_outvotes_a_misread(self):
        r = reader("ABC128", "ABC123", "ABC123")
        self.assertEqual([r.observe("c", 1, FRAME, BOX) for _ in range(3)], [None, None, "ABC123"])

    def test_no_guess_when_reads_disagree(self):
        r = reader("AAAA", "BBBB", "CCCC")
        self.assertEqual([r.observe("c", 1, FRAME, BOX) for _ in range(3)], [None] * 3)

    def test_ignores_low_confidence(self):
        self.assertIsNone(reader("ABC123", conf=0.4).read(FRAME, BOX))

    def test_flicker_keeps_plate_but_long_absence_drops_it(self):
        r = reader(*["ABC123"] * 3)
        for _ in range(3):
            r.observe("c", 1, FRAME, BOX)
        r.forget("c", set())
        self.assertIn(("c", 1), r.confirmed)
        r.seen[("c", 1)] -= 10
        r.forget("c", set())
        self.assertNotIn(("c", 1), r.confirmed)


class Database(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.db"
        self.db = DB(self.path)

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def follow(self, gallery, cam, track, emb, frames=4):
        for _ in range(frames):
            result = gallery.assign(cam, track, emb)
        return result

    def test_watchlist_matches_lookalikes(self):
        self.db.watch("abo-123", "test")
        self.assertEqual(self.db.on_watchlist("AB0123"), "test")
        self.assertIsNone(self.db.on_watchlist("XYZ999"))

    def test_plate_fix_applies_to_old_and_new(self):
        self.db.add_sighting("c", 1, "plate", plate="ABC128")
        self.db.add_plate_fix("abc128", "abc123")
        self.assertEqual(self.db.fix_plate("ABC128"), "ABC123")
        self.assertEqual(self.db.q("SELECT plate FROM sightings", one=True)["plate"], "ABC123")

    def test_same_person_links_across_cameras(self):
        g = Gallery(REID, self.db)
        a, _ = self.follow(g, "cam1", 1, vec(1, 0, 0))
        self.assertEqual(self.follow(g, "cam2", 7, vec(1, 0.2, 0)), (a, "linked"))
        self.assertNotEqual(self.follow(g, "cam2", 8, vec(0, 0, 1))[0], a)

    def test_close_call_is_uncertain(self):
        g = Gallery(REID, self.db)
        self.follow(g, "cam1", 1, vec(1, 0.6, 0))
        g.identities[99] = {"emb": vec(1, -0.6, 0), "last": g.identities[1]["last"]}
        self.assertEqual(self.follow(g, "cam2", 1, vec(1, 0, 0)), (None, "uncertain"))

    def test_wrong_match_is_banned_until_restart(self):
        g = Gallery(REID, self.db)
        a, _ = self.follow(g, "cam1", 1, vec(1, 0, 0))
        self.follow(g, "cam2", 1, vec(1, 0, 0))
        self.db.split_sighting("cam2", 1, a)
        g.links.pop(("cam2", 1))
        self.assertNotEqual(self.follow(g, "cam2", 1, vec(1, 0, 0))[0], a)
        again = DB(self.path)  # track numbers start over, so the ban must not carry over
        self.assertEqual(again.forbidden_gids("cam2", 1), set())
        again.conn.close()

    def test_merge(self):
        g = Gallery(REID, self.db)
        a, _ = self.follow(g, "cam1", 1, vec(1, 0, 0))
        b, _ = self.follow(g, "cam1", 2, vec(0, 1, 0))
        g.merge(a, b)
        self.assertEqual(self.follow(g, "cam1", 2, vec(0, 1, 0))[0], a)
        self.assertNotIn(b, g.identities)


class CameraSource(unittest.TestCase):
    def test_password_is_hidden_from_logs(self):
        cam = Camera("c", "rtsp://admin:hunter2@10.0.0.5/live")
        self.assertNotIn("hunter2", cam.safe_source)
        self.assertIn("10.0.0.5", cam.safe_source)


if __name__ == "__main__":
    unittest.main()
