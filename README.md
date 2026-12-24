# Multicam Tracker

Reads license plates and follows people across several cameras at once. Everything runs on your own computer, with a live dashboard in the browser.

![The dashboard with three demo cameras](docs/dashboard.jpg)

*Demo clips made from public sample photos. The plate is made up and painted onto the car.*

## What it does

- **Several cameras at once.** Webcams, RTSP cameras and video files, each on its own thread. Dropped streams reconnect.
- **Reads plates.** One model finds the plate, a second one reads it. A plate is only saved after 3 reads agree.
- **Follows people between cameras.** Each person is matched by how they look, not by their face. If two people are too close to call, it says "uncertain" and does not guess.
- **Takes corrections.** Fix a misread plate, merge two IDs that are the same person, or undo a wrong match, all from the dashboard.
- **Watchlist.** Get an alert when a plate you added shows up.

## Plate reading accuracy

Measured on the public [OpenALPR benchmark](https://github.com/openalpr/benchmarks), using one photo per car:

| Photos | Read correctly | Wrong | No answer |
| --- | --- | --- | --- |
| US cars (222) | 198 (89%) | 18 | 6 |
| European cars (108) | 105 (97%) | 3 | 0 |
| **All (330)** | **303 (92%)** | **21** | **6** |

O, Q and 0 count as the same character here, and so do I and 1, because many plates print them the same way. These are clear photos taken fairly close up, so expect lower numbers at night, from far away or with motion blur. The plate models are pretrained, and I can't rule out that they saw some of these photos in training.

To run it yourself:

```
git clone https://github.com/openalpr/benchmarks
python benchmark.py benchmarks/endtoend/us benchmarks/endtoend/eu
```

## Run it

You need Python 3.10 or newer and a few GB of free disk space, mostly for PyTorch.

```
git clone https://github.com/yukonstricker-arch/multicam-tracker
cd multicam-tracker
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

On Mac or Linux, use `source .venv/bin/activate` instead of the `.venv\Scripts\activate` line.

Then open http://127.0.0.1:8080. It uses your webcam by default. Press Ctrl+C to stop. The first start takes longer because it downloads the detection and plate models.

## Add your cameras

Each camera in `config.yaml` can be a webcam number, a video file or an RTSP link. RTSP links contain the camera's password, so put them in a copy that git ignores:

```
copy config.yaml config.local.yaml
python run.py --config config.local.yaml
```

The dashboard has no login. Leave `host` on `127.0.0.1` so only your own computer can open it.

## How it works

| Step | Tool |
| --- | --- |
| Find people and vehicles, follow them within one camera | YOLO11 + ByteTrack |
| Find and read plates | [fast-alpr](https://github.com/ankandrew/fast-alpr), then a vote per character across frames |
| Match people between cameras | OSNet, compared against one shared list of everyone seen |
| Store sightings and corrections | SQLite |
| Dashboard | Flask |

A person's stored look updates each time they are matched. Plate fixes and merged IDs are kept after a restart. "Wrong match" lasts until you restart.

## Tests

The tests need no camera and no model downloads:

```
python -m unittest discover tests
```

## Limits

- People are matched mostly by body and clothing. Someone who changes clothes can get a new ID, and people dressed alike can be mixed up.
- Person matching has only been tried on a webcam and demo clips. It has no accuracy score yet.
- Treat every match as a lead to check, not as proof.

Many places have laws about recording people and plates. Tell people they are being recorded and only keep what you need. Photos and the database stay in `data/`, which git ignores.

## Credits and license

Released under [AGPL-3.0](LICENSE), the license of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which this uses. The OSNet file in `models/` comes from [anriha/osnet_x0_25_msmt17](https://huggingface.co/anriha/osnet_x0_25_msmt17) (MIT). The demo photos come from Ultralytics and the OpenALPR benchmark.
