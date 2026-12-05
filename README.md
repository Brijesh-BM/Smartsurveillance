# Car + Person Detection (YOLO26 Nano)

Detects and tracks cars and people in images, video files and a live webcam,
using the trained model `car_person_best.pt`. Every session is saved in a
history. Runs on the CPU; no NVIDIA GPU is needed.

## Project structure

```
CarPersonDetection/
├── car_person_best.pt    trained model (never modified by the app)
├── best.pt               the original copy of the same model
├── main.py               start here: reads the command and runs a mode
├── requirements.txt
├── detector/
│   ├── config.py         settings: confidence, tracking, class names, colours
│   ├── model.py          loads the model, detects, draws boxes
│   ├── tracker.py        ByteTrack object tracking
│   ├── classifier.py     MobileNetV3 person classifier (needs trained weights)
│   ├── person_classification.py  crops persons, reuses results per track ID
│   ├── sources.py        image, video and webcam modes
│   ├── session.py        timing and status of one session
│   ├── stats.py          counting rules
│   ├── history.py        SQLite database
│   ├── reports.py        JSON reports and CSV export
│   ├── history_cli.py    prints the history
│   └── errors.py
├── models/               person_classifier.pt goes here (not trained yet)
├── samples/              example files
├── outputs/
│   ├── images/  videos/  webcam/
├── detection_history/
│   ├── history.db
│   └── reports/          one JSON report per session, CSV exports
└── venv/                 Python environment
```

## Setup (PowerShell, in the project folder)

```powershell
python -m venv venv                   # skip if venv already exists
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is blocked, skip it and use `.\venv\Scripts\python.exe` in place
of `python` in the commands below.

## Detection

```powershell
python main.py image samples\sample_car.jpg
python main.py video "C:\path\to\video.mp4"
python main.py webcam
```

## Tracking (adds an ID to every object)

```powershell
python main.py video "C:\path\to\video.mp4" --track
python main.py webcam --track --name "Front door"
```

- Image window: press any key to close. Video and webcam: `q` or `Esc`.
- **Webcam sessions are recorded** to `outputs/webcam/`.
- Result names contain the original name and the time, so nothing is
  overwritten. Saved videos have no sound.

| Option | Meaning |
|---|---|
| `--track` | Video/webcam: track objects with ByteTrack |
| `--conf 0.5` | Minimum confidence (default 0.25) |
| `--no-show` | Image/video: only save, open no window |
| `--camera 1` | Webcam: use another camera |
| `--name "..."` | Webcam: name of the session |
| `--model PATH` | Use another `.pt` file |
| `--classify` | Classify each person (needs a trained classifier, see below) |
| `--accurate` | Video/webcam: 960 px input + test-time augmentation. Finds more people, about 5x slower (images always use it) |
| `--ignore-zone X1,Y1,X2,Y2` | Ignore detections in an area, as fractions 0-1 of the frame (e.g. a billboard). Can be repeated |

Example for `tt1.mp4` (removes the billboard people):
`python main.py video samples\tt1.mp4 --track --accurate --ignore-zone 0.25,0.33,0.38,0.58`

With `--track`, `--conf` is the confidence needed to start an ID. A known
object may keep its ID with a weaker box (down to 0.1), so lower scores can
appear.

## History

```powershell
python main.py history list
python main.py history list --type video
python main.py history list --date 2026-11-30
python main.py history list --from 2026-11-01 --to 2026-11-30 --type webcam
python main.py history show latest
python main.py history show SESSION_ID
python main.py history export
python main.py history export --type image --output my_history.csv
```

The start of a session ID is enough if only one session matches. `export`
saves in `detection_history/reports/` unless `--output` is given.

### What the numbers mean

| Number | Meaning |
|---|---|
| Image: cars / persons | Objects in that image |
| Video, webcam: total detections | Boxes added up over all frames (one car in 100 frames = 100) |
| Unique counts | Number of tracking IDs. Only with `--track`, otherwise empty |
| Processing seconds | Reading, detecting and saving (without loading the model) |
| Session seconds | From start time to end time |

Unique counts are estimates. An object that is hidden, leaves, or moves too
far between frames gets a new ID, so counts can be too high. Time-lapse videos
cannot be tracked reliably. ID numbers can have gaps, because ByteTrack also
uses numbers for objects it never confirms.

A hidden object keeps its ID for `TRACK_BUFFER_SECONDS` (2 s) in
`detector/config.py`. This is converted to frames with the video's frame rate
(the webcam uses `WEBCAM_PROCESSING_FPS`, 15), so 2 s means the same at 10, 25
or 60 fps. Longer keeps IDs through longer occlusions, but risks giving an old
ID to a different object.

### Status

| Status | When |
|---|---|
| Completed | Image/video finished; webcam closed with `q`, `Esc` or its window |
| Stopped | Video stopped early, or Ctrl+C in any mode |
| Failed | An error, or the program was closed or killed while running |

Completed and Stopped sessions get a JSON report. A session that is still
running is listed as Failed until it ends. Mistyped commands are not logged.

## Person classification (Cleaner / Peon / Other)

**Status: not usable yet.** The code is ready, but there is no trained
classifier. `--classify` stops with an explanation until
`models/person_classifier.pt` exists. ImageNet weights cannot recognise these
job roles, so none are used.

How it works when a trained file exists:

```
frame -> YOLO -> ByteTrack -> Person box -> crop -> MobileNetV3 -> label
                              Car box    -> unchanged
```

- Only `Person` boxes are cropped and classified, never cars.
- With `--track`, each ID is classified at most 5 times (every 10 frames) and
  the averaged result is reused. Without tracking, every person box is classified.
- Labels look like `ID 5 | Person | Cleaner | 0.87`; the score is the
  classifier's. Below 0.5, or for crops under 32 pixels, the normal label is
  shown. Settings: `CLASSIFY_*` and `CLASSIFIER_*` in `detector/config.py`.

What is needed first:

1. Labelled person crops, ideally from your own cameras, in folders such as
   `dataset/train/Cleaner`, `dataset/train/Peon`, `dataset/train/Other`, with
   matching `dataset/val/...` folders. Hundreds per class are a good start.
   Keep crops of the same person out of both train and val.
2. A MobileNetV3 trained on them (`mobilenet_v3_large` or `mobilenet_v3_small`
   from torchvision), using `preprocess()` from `detector/classifier.py`.
3. The result saved with `torch.save` as a dict:

```python
{
    "architecture": "mobilenet_v3_large",
    "class_names": ["Cleaner", "Other", "Peon"],  # output index order
    "image_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "state_dict": model.state_dict(),
}
```

Classification results are shown in the video, but not yet stored in the
history or reports.

## Class names

The names stored in the model file are swapped, so `detector/config.py` sets
`CLASS_NAMES = {0: "Person", 1: "Car"}`. The explanation is in that file. If
you retrain with corrected labels, set `CLASS_NAMES = None`.

## Troubleshooting

| Message | What to do |
|---|---|
| Model file not found | Put `car_person_best.pt` in the project folder |
| Webcam not available | Close Teams/Zoom/Camera, check Windows camera privacy settings, try `--camera 1` |
| File not found / unsupported / not readable | Check the path; use quotes if it contains spaces |
| A required package is missing / needs 'lap' | Activate the venv and run the `pip install` command above |
| History not saved: file is not a database | `history.db` is damaged; move it away and a new one is created |

Video can process slower than real time on a CPU; the saved file still has the
original frame rate.
