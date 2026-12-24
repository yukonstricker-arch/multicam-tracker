"""SQLite storage: sightings, plates, identities, and operator corrections (the system's 'memory')."""
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .plates import canonical, clean

SCHEMA = """
CREATE TABLE IF NOT EXISTS identities (gid INTEGER PRIMARY KEY AUTOINCREMENT, emb BLOB, last REAL, label TEXT);
CREATE TABLE IF NOT EXISTS sightings (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, cam TEXT, track INTEGER,
    kind TEXT, gid INTEGER, plate TEXT, status TEXT, snapshot TEXT);
CREATE TABLE IF NOT EXISTS plate_fixes (wrong TEXT PRIMARY KEY, right TEXT);
CREATE TABLE IF NOT EXISTS forbidden_links (cam TEXT, track INTEGER, gid INTEGER);
CREATE TABLE IF NOT EXISTS watchlist (plate TEXT PRIMARY KEY, note TEXT);
CREATE INDEX IF NOT EXISTS ix_sight_gid ON sightings(gid);
CREATE INDEX IF NOT EXISTS ix_sight_plate ON sightings(plate);
"""


class DB:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            # Track numbers restart at 1 on every run, so old bans would hit unrelated people.
            self.conn.execute("DELETE FROM forbidden_links")
            self.conn.commit()

    def q(self, sql, args=(), one=False):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            rows = cur.fetchall()
            return (rows[0] if rows else None) if one else rows

    # identities
    def load_identities(self):
        return {r["gid"]: {"emb": np.frombuffer(r["emb"], dtype=np.float32).copy(), "last": r["last"]}
                for r in self.q("SELECT gid, emb, last FROM identities")}

    def new_identity(self, emb):
        with self.lock:
            cur = self.conn.execute("INSERT INTO identities (emb, last) VALUES (?, ?)",
                                    (emb.astype(np.float32).tobytes(), time.time()))
            self.conn.commit()
            return cur.lastrowid

    def save_identities(self, idents):
        with self.lock:
            self.conn.executemany("UPDATE identities SET emb=?, last=? WHERE gid=?",
                                  [(v["emb"].astype(np.float32).tobytes(), v["last"], g) for g, v in idents.items()])
            self.conn.commit()

    # corrections
    def forbidden_gids(self, cam, track):
        return {r["gid"] for r in self.q("SELECT gid FROM forbidden_links WHERE cam=? AND track=?", (cam, track))}

    def fix_plate(self, plate):
        r = self.q("SELECT right FROM plate_fixes WHERE wrong=?", (plate,), one=True)
        return r["right"] if r else plate

    def add_plate_fix(self, wrong, right):
        wrong, right = clean(wrong), clean(right)
        self.q("INSERT OR REPLACE INTO plate_fixes VALUES (?, ?)", (wrong, right))
        self.q("UPDATE sightings SET plate=? WHERE plate=?", (right, wrong))

    def merge_identities(self, keep, drop):
        self.q("UPDATE sightings SET gid=? WHERE gid=?", (keep, drop))
        self.q("DELETE FROM identities WHERE gid=?", (drop,))

    def split_sighting(self, cam, track, wrong_gid):
        self.q("INSERT INTO forbidden_links VALUES (?, ?, ?)", (cam, track, wrong_gid))
        self.q("UPDATE sightings SET gid=NULL, status='split' WHERE cam=? AND track=? AND gid=?",
               (cam, track, wrong_gid))

    # events
    def add_sighting(self, cam, track, kind, gid=None, plate=None, status="", snapshot=None):
        self.q("INSERT INTO sightings (ts, cam, track, kind, gid, plate, status, snapshot) VALUES (?,?,?,?,?,?,?,?)",
               (time.time(), cam, track, kind, gid, plate, status, snapshot))

    def watch(self, plate, note=""):
        self.q("INSERT OR REPLACE INTO watchlist VALUES (?, ?)", (clean(plate), note))

    def on_watchlist(self, plate):
        """The note for a watched plate, or None. Lookalikes such as O and 0 count as equal."""
        for r in self.q("SELECT plate, note FROM watchlist"):
            if canonical(r["plate"]) == canonical(plate):
                return r["note"]
        return None
