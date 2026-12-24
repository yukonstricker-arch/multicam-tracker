# Multicam Tracker

Reads license plates and follows people across several cameras at once, with a local web dashboard.

![The dashboard with two demo cameras](docs/dashboard.jpg)

*Demo: two short clips made from the sample photo that ships with Ultralytics, not real camera footage. `EMSES` is a mistake: it read the lettering on the bus as a plate. See Limits.*

## Run

You need Python 3.10 or newer and a few GB of free disk space, mostly for PyTorch.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

On Mac or Linux, use `source .venv/bin/activate` for the second line.

Then open http://127.0.0.1:8080. It uses your webcam by default. Press Ctrl+C to stop.

The first start is slow because it downloads the YOLO and EasyOCR models. The person matching model (OSNet) is already in `models/`. A GPU helps a lot with more than 2 cameras.

## Add your cameras

Each camera in `config.yaml` can be a webcam number, a video file or an RTSP link. RTSP links contain the camera's password, so put them in a copy that git ignores:

```
copy config.yaml config.local.yaml
python run.py --config config.local.yaml
```

The dashboard has no login. Leave `host` on `127.0.0.1` so only your own computer can open it.

## What stays out of git

`.gitignore` skips `data/` (the database and photos of people and plates), `videos/`, logs and `config.local.yaml`.

## How it works

- **Per camera:** a reader thread keeps the newest frame; a worker runs YOLO + ByteTrack to detect and track people and vehicles.
- **Plates:** EasyOCR reads each vehicle many times. A plate only counts once `min_votes` reads agree character by character, which removes most single-frame misreads. For better accuracy set `plate_weights` to a YOLO plate-detector model.
- **People across cameras:** each person track gets an OSNet appearance embedding and is matched to a shared gallery. If two identities score too close together, the person is marked `uncertain` rather than guessed.
- **Learning:** identity embeddings update with every confident sighting. Your corrections in the dashboard are saved and enforced from then on:
  - *Fix misread*: maps a wrong plate to the right one, both for past records and future reads.
  - *Same person*: merges two IDs.
  - *Wrong match*: splits a sighting off and bans that link.
- **Watchlist:** plates you add get flagged in the log and printed to the console.

## Limits

No system like this is error-free. Re-ID breaks down when people change clothes, are partly hidden, or look alike, and plates fail at night, at steep angles, with motion blur, or at low resolution. Without a plate detector model in `plate_weights`, it also reads other lettering on vehicles as plates. Tune `match_threshold` and `ambiguity_margin` on your own footage, and treat matches as leads to check, not proof.

Recording people and plates is regulated (GDPR, CCPA, BIPA and local CCTV laws). Post signage, keep data only as long as you need it, and keep it on private systems.

## Credits

The OSNet model file comes from [anriha/osnet_x0_25_msmt17](https://huggingface.co/anriha/osnet_x0_25_msmt17) (MIT). Detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so check its terms before sharing or selling anything built on this.
