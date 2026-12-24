"""Local web dashboard: live feeds, plate log, person journeys, and correction buttons."""
import json
import time

import cv2
from flask import Flask, Response, abort, jsonify, request, send_from_directory

PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Multicam Tracker</title>
<style>
body{font:14px system-ui;margin:0;background:#111;color:#eee}header{padding:12px 16px;background:#1b1b1b}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:8px;padding:8px}
.grid img{width:100%;border-radius:6px;background:#000}main{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:8px 16px}
table{width:100%;border-collapse:collapse}td,th{padding:4px 6px;border-bottom:1px solid #333;text-align:left}
.warn{color:#ff6b6b;font-weight:600}.unc{color:#f5c542}input,button{background:#222;color:#eee;border:1px solid #444;padding:4px 8px}
img.snap{height:48px}
</style></head><body><header><b>Multicam Tracker</b></header>
<div class=grid id=feeds></div>
<main>
<section><h3>Plates</h3>
<form onsubmit="return post('/api/fix_plate',{wrong:w.value,right:r.value})">Fix misread: <input id=w placeholder=wrong> → <input id=r placeholder=right> <button>Save</button></form>
<form onsubmit="return post('/api/watch',{plate:wp.value,note:wn.value})">Watchlist: <input id=wp placeholder=plate> <input id=wn placeholder=note> <button>Add</button></form>
<table id=plates></table></section>
<section><h3>People</h3>
<form onsubmit="return post('/api/merge',{keep:+mk.value,drop:+md.value})">Same person: keep <input id=mk size=4> merge <input id=md size=4> <button>Merge</button></form>
<table id=people></table></section>
</main>
<script>
const cams=%CAMS%;feeds.innerHTML=cams.map(c=>`<div><div>${c}</div><img src="/stream/${c}"></div>`).join('');
function post(u,b){fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}).then(load);return false}
function esc(s){return String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';')}
function t(ts){return new Date(ts*1000).toLocaleTimeString()}
function snap(s){return s?`<img class=snap src="/snap/${s}">`:''}
async function load(){
 const d=await (await fetch('/api/events')).json();
 plates.innerHTML='<tr><th>Time</th><th>Cam</th><th>Plate</th><th></th></tr>'+d.plates.map(p=>
  `<tr><td>${t(p.ts)}</td><td>${p.cam}</td><td class="${p.status=='watchlist'?'warn':''}">${esc(p.plate)}</td><td>${snap(p.snapshot)}</td></tr>`).join('');
 people.innerHTML='<tr><th>ID</th><th>Cameras (in order)</th><th>Last</th><th></th></tr>'+d.people.map(p=>
  `<tr><td>#${p.gid}</td><td>${p.path}</td><td>${t(p.last)}</td><td>${snap(p.snapshot)}
   <button onclick="post('/api/split',{cam:'${p.last_cam}',track:${p.last_track},gid:${p.gid}})">Wrong match</button></td></tr>`).join('');
}
load();setInterval(load,3000);
</script></body></html>"""


def create_app(state, db, gallery, gallery_lock, snapshots_dir):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return PAGE.replace("%CAMS%", json.dumps(list(state.keys())))

    @app.get("/stream/<cam>")
    def stream(cam):
        if cam not in state:
            abort(404)

        def gen():
            while True:
                frame = state.get(cam, {}).get("annotated")
                if frame is not None:
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                time.sleep(0.07)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    @app.get("/snap/<path:name>")
    def snap(name):
        return send_from_directory(snapshots_dir, name)

    @app.get("/api/events")
    def events():
        plates = [dict(r) for r in db.q(
            "SELECT ts, cam, plate, status, snapshot FROM sightings WHERE kind='plate' ORDER BY ts DESC LIMIT 100")]
        people = []
        for r in db.q("SELECT gid, MAX(ts) last FROM sightings WHERE kind='person' AND gid IS NOT NULL "
                      "GROUP BY gid ORDER BY last DESC LIMIT 100"):
            rows = db.q("SELECT cam, track, snapshot FROM sightings WHERE gid=? ORDER BY ts", (r["gid"],))
            path = []
            for x in rows:
                if not path or path[-1] != x["cam"]:
                    path.append(x["cam"])
            people.append({"gid": r["gid"], "last": r["last"], "path": " → ".join(path),
                           "last_cam": rows[-1]["cam"], "last_track": rows[-1]["track"],
                           "snapshot": rows[-1]["snapshot"]})
        return jsonify(plates=plates, people=people)

    @app.post("/api/fix_plate")
    def fix_plate():
        b = request.json
        if not b["wrong"].strip() or not b["right"].strip():
            abort(400)
        db.add_plate_fix(b["wrong"], b["right"])
        return jsonify(ok=True)

    @app.post("/api/watch")
    def watch():
        b = request.json
        if not b["plate"].strip():
            abort(400)
        db.watch(b["plate"], b.get("note", ""))
        return jsonify(ok=True)

    @app.post("/api/merge")
    def merge():
        b = request.json
        with gallery_lock:
            if b["keep"] == b["drop"] or b["keep"] not in gallery.identities:
                abort(400)
            db.merge_identities(b["keep"], b["drop"])
            gallery.merge(b["keep"], b["drop"])
        return jsonify(ok=True)

    @app.post("/api/split")
    def split():
        b = request.json
        with gallery_lock:
            db.split_sighting(b["cam"], b["track"], b["gid"])
            gallery.links.pop((b["cam"], b["track"]), None)
        return jsonify(ok=True)

    return app
