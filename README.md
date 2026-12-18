# Smart Surveillance: Car, Person and Vehicle Detection (YOLO26)

Detects and tracks cars and people (own trained model) and vehicles with
number plates (COCO model + Indian plate model) in images, video files and a
live webcam. Every session is saved in a history with reports. Runs on the
CPU; no NVIDIA GPU is needed.

## Project status

All numbers below were measured on this laptop (Ryzen 5 7530U, CPU only).
"tt3" = `samples/tt3.mp4`, 31 s of 4K Mumbai traffic. Hand counts were done by
looking at the frames, on one 5.6 s clip, so treat them as indications.

| Feature | Status | Measured |
|---|---|---|
| Car/Person detection (image, video, webcam) | Works | Own model: test mAP50 0.66. Accurate mode (images, `--accurate`): Person mAP50 0.49 -> 0.56 |
| Tracking with IDs (ByteTrack) | Works | Known-position test clips: 0 ID switches for smooth motion; IDs break on reversal, long occlusion, crowds |
| History, JSON reports, CSV export, search | Works | `tools/check_project.py` |
| Vehicle detection: car/bus/truck/motorcycle/bicycle | Works, limited | One box per vehicle (0 duplicates on the clip; before the fix SUVs got a Car and a Truck box). Auto-rickshaws have no class: shown as Car/Truck (~10 of 33 on the clip). A road sign was detected as a truck |
| Vehicle counting (`--track`) | Works, approximate | Clip 1 (end of tt3): 33 counted vs ~29 real (2 false, 2 counted twice). Clip 2 (start, crowded autos): 37 counted; too crowded to count by hand. A road sign is detected as a vehicle in both (use `--ignore-zone`) |
| Vehicle colour | Works, approximate | 19 clear cars/trucks on both clips: 10 right, 6 wrong, 3 Unknown (~53%) |
| Number plate detection (Indian) | Works | Held-out Indian photos: recall 0.97, precision 0.99. tt3: ~80 plates followed |
| Number plate reading | Works, cautious | tt3: 4 plates confirmed, all correct; most plates stay unconfirmed |
| Direction, time in view, line crossings | Works | Direction/line checked in unit tests; not hand-verified on video |
| Speed, video | 4K is slow | tt3 (31 s of 4K, 928 frames) with vehicles + tracking + plates, CPU otherwise idle: 729 s normal (about 1.3 frames/s); 374 s with `--frame-step 2`, but only 2 plates confirmed instead of 4. Without plates: 281 s with `--max-width 1920 --frame-step 2` |
| Speed, webcam | Car/Person: near real time; vehicles + plates: about 5 FPS | CPU idle, 60 frames: Car/Person tracking 13.4 FPS (16-20 FPS in earlier runs); vehicles + tracking + plates 5.2 FPS. Frames are no longer enlarged to 1280 px. Try it: `python main.py webcam --detector vehicles --track --plates` (FPS is shown on screen) |
| Speed in km/h | Not available | Needs camera calibration and a known distance |
| Web / desktop app "Drishti" (`run.py`) | Works | Live engine, HTTP API, history, CSV tested end to end; the page was opened in Edge and checked with screenshots and scripted checks. The desktop window (pywebview) itself was not tested (see "Web app" below) |
| Person role (Cleaner/Peon/Other) | **Future work** | Code ready, no training data; hidden from `--help` |
| Vehicle make/model | **Future work** | No suitable data/model; hidden from `--help` |

**Check everything:** `python tools/check_project.py` (a few minutes; uses a
temporary folder, does not touch your outputs or history).

**Make a zip to share/submit:** `python tools/make_submission.py` (code,
models, samples; without venv, your runs and the training dataset). The
training dataset can be downloaded again from
huggingface.co/datasets/witvix/indian-truck-license-plates-sample into
`datasets/indian_truck_plates` (non-commercial licence).

**Licences:** Ultralytics YOLO is AGPL-3.0. The Indian plate model was trained
on CC-BY-NC-4.0 data, so it may only be used non-commercially.

## Screenshots

The Drishti web app (shown here on a 4K traffic clip that is not in the repository; start it with `python run.py --source tt2.mp4`):

![Live detection](docs/live.png)

| History | Analytics | Settings |
|---|---|---|
| ![History](docs/history.png) | ![Analytics](docs/analytics.png) | ![Settings](docs/settings.png) |

## Get the project

```powershell
git clone https://github.com/Brijesh-BM/Smartsurveillance.git
cd Smartsurveillance
```

The repository already contains the three small models the app needs
(`car_person_best.pt`, `models/vehicles/yolo26n.pt`,
`models/plates/alpr_26n_india.pt`) and small samples (`tt2.mp4`,
two photos). Try it: `python run.py --source tt2.mp4`.

You can also upload your own video or image inside the app (Upload button).
The 4K video `tt3.mp4` (194 MB) used for the measurements in this README is
too big for GitHub, so it is not included; `tools/check_project.py` needs it
for its video checks. EasyOCR downloads its own reading model the first time
you read plates.

## License

The code is under the **GNU AGPL-3.0** (see `LICENSE`), because it is built on
Ultralytics YOLO, which uses the same licence. The Indian plate model
(`alpr_26n_india.pt`) was trained on CC-BY-NC data, so the project as a whole
is for **non-commercial use only**.

## Project structure

```
Smartsurveillance/   (your local folder can have any name)
├── car_person_best.pt    trained model (never modified by the app)
├── main.py               start here: reads the command and runs a mode
├── requirements.txt      + requirements-vehicles.txt (plate reading)
├── detector/
│   ├── config.py         settings: confidence, tracking, class names, colours
│   ├── model.py          loads the model, detects, draws boxes
│   ├── tracker.py        ByteTrack / BoT-SORT object tracking
│   ├── classifier.py     MobileNetV3 person classifier (needs trained weights)
│   ├── person_classification.py  crops persons, reuses results per track ID
│   ├── vehicle_detector.py       COCO vehicle detector (car/bus/truck/bike)
│   ├── vehicle_color.py          rule-based vehicle colour
│   ├── vehicle_classifier.py     make/model interface (no trained model yet)
│   ├── license_plate_detector.py number-plate detector
│   ├── plate_tracker.py          plate IDs, plate-to-vehicle votes
│   ├── plate_ocr.py              EasyOCR + Indian plate format rules
│   ├── vehicle_pipeline.py       runs the vehicle modules together
│   ├── vehicle_analytics.py      counts, direction, dwell, line crossings
│   ├── safe_load.py              checks downloaded .pt files before loading
│   ├── sources.py        image, video and webcam modes
│   ├── session.py        timing and status of one session
│   ├── stats.py          counting rules
│   ├── history.py        SQLite database
│   ├── reports.py        JSON reports and CSV export
│   ├── history_cli.py    prints the history
│   └── errors.py
├── tools/train_plate_detector.py  fine-tunes the plate detector
├── run.py + web/                  Drishti web/desktop app (see "Web app")
├── tests/test_web.py              checks of the web app logic
├── tools/check_project.py         end-to-end check of every feature (PASS/FAIL)
├── tools/make_submission.py       builds a zip of the project to share
├── tests/test_core.py    automated checks
├── models/               vehicles/, plates/, easyocr/ (+ person_classifier.pt later)
├── datasets/             training data (not in git)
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

Example for `tt1.mp4` (not included in the repository; removes the billboard people):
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

## Future work: person classification (Cleaner / Peon / Other)

Not part of the working features (the `--classify` option is hidden from
`--help`). Everything below describes what is needed to finish it.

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

## Vehicle analytics

Separate from your Car/Person model, which stays the default.

| `--detector` | What runs |
|---|---|
| `carperson` (default) | Your `car_person_best.pt`, exactly as before |
| `vehicles` | Official Ultralytics **YOLO26 COCO** model: Car, Bus, Truck, Motorcycle, Bicycle |
| `combined` | Persons from your model + vehicles from COCO. A car found by both is kept once |

```powershell
python main.py video samples\tt3.mp4 --detector vehicles --track
python main.py video samples\tt3.mp4 --detector vehicles --track --plates --count-line 0,0.72,1,0.72
python main.py video samples\tt3.mp4 --detector vehicles --track --max-width 1920 --frame-step 2
python main.py image photo.jpg --detector combined --plates
python main.py history vehicles --session latest
python main.py history vehicles --plate MH02
```

| Option | Meaning |
|---|---|
| `--plates` | Find number plates (red boxes) and read them with EasyOCR. In video, reading needs `--track` |
| `--count-line X1,Y1,X2,Y2` | With `--track`: count vehicles crossing this line (A->B / B->A) |
| `--accurate` | Use the larger `yolo26s` vehicle model (about 3x slower) |
| `--moving-camera` | With `--track`: handheld/dashcam footage. Compensates camera motion (BoT-SORT + optical flow). Leave off for fixed CCTV: it hurt there in tests |
| `--max-width 1920` | Video: shrink frames first (faster). **Not allowed with `--plates`**: it caused a wrong plate reading |
| `--frame-step 2` | Video: process every 2nd frame (faster); output keeps real speed |

Labels look like `ID 7 Car 0.91 | Red | MH02FJ5185`. `plate ?` means a plate
was seen but could not be read reliably.

**Plate tracking (video/webcam with `--track --plates`):** every plate gets
its own ID (`P12`), separate from vehicle IDs, and is followed frame by frame.

| On screen | Meaning |
|---|---|
| Green `P12 MH02AB1234` | Confirmed: 2+ readings at different moments agree |
| Orange `P12 ~MH02AB1234` | Best reading so far, **not confirmed** (may be wrong) |
| Red `P12 ?` | Plate seen, nothing readable yet |
| `PLATES READ` panel (top left) | Every confirmed plate so far, with its vehicle ID |

Only confirmed (green) plates are saved in history and reports as read.

- **Owner vehicle:** decided by votes over frames (the smallest vehicle box
  containing the plate, at least 3 frames, 60% of the votes), so one wrong
  frame cannot attach a plate to the wrong vehicle.
- **OCR:** runs on the detector's own plate box (not the smoothed tracking
  box), at least 3 times, then only when the view is 15% larger/sharper.
- **Combining readings:** a character-by-character vote. A text is reported
  only if 2+ readings taken at least 10 frames apart agree (readings close in
  time repeat the same mistakes), or one reading is very clear (confidence
  >= 0.8) and needed no corrections. Otherwise the plate stays "Unreadable".
- **Plates without a detected vehicle** (often autos) are tracked and read too.
- **Counting:** a vehicle counts only if seen for 0.25 s or more, and two track
  IDs with the same plate text count as one vehicle (`same_vehicle_as`).

**Tests:** `python -m unittest discover -s tests -v` checks the plate rules,
voting, colours, counting, line crossing, model-file safety and the history
database upgrade (runs in under a second, no camera or video needed).

**Models (in `models/`, checked before loading):**

| File | Source | Trained on |
|---|---|---|
| `vehicles/yolo26n.pt`, `yolo26s.pt` | github.com/ultralytics/assets (v8.4.0) | COCO (no auto-rickshaw class) |
| `plates/alpr_26n.pt` | huggingface.co/ishaqinu/yolo26n-license-plate-detection (AGPL-3.0) | Roboflow "License Plate Recognition" v11, mixed countries, **not Indian-specific** |
| `plates/alpr_26n_india.pt` (**used**) | The above, fine-tuned here with `tools/train_plate_detector.py` | + 376 Indian truck photos (CC-BY-NC: **non-commercial use only**) |
| `easyocr/*.pth` | EasyOCR's GitHub releases (downloaded on first use) | General English text |

**What the results mean:**
- **Colour** is a rule-based OpenCV estimate of the body area, not a trained
  model. Returns Unknown when the crop is small, dark or mixed. Not estimated
  for motorcycles and bicycles (the rider dominates).
- **Plate text** is kept only if it fits an Indian format (e.g. `MH02AB1234`,
  `23BH1234AB`) with at most one letter/digit fix. Readings of one tracked
  vehicle are combined; a weaker reading never replaces a stronger one.
  Matching the format does **not** prove a plate is genuine.
- **Direction** is movement in the picture (left/right/up/down the frame).
- **Dwell** is how long the vehicle was in view.
- **Speed (km/h) is not calculated.** Pixel movement cannot be turned into
  km/h without camera calibration (perspective) and a known real distance.

**Indian plate fine-tuning (`tools/train_plate_detector.py`):** retrains the
plate detector on `datasets/indian_truck_plates` (Hugging Face
`witvix/indian-truck-license-plates-sample`: 470 photos, 589 plates, mostly
trucks/buses/vans, 43% at night). Licence **CC-BY-NC-4.0**: the resulting
`models/plates/alpr_26n_india.pt` may only be used **non-commercially**. The
script splits the photos 80/10/10 (fixed seed), measures the model before and
after on the same held-out test photos, and never trains on them.

```powershell
python tools/train_plate_detector.py --epochs 40     # CPU, takes hours
python tools/train_plate_detector.py --evaluate-only
```

**Needs more data or training:** Indian plate detection (fine-tune the plate
model on Indian plates), better OCR for Indian fonts (fine-tune or a plate
OCR model), an auto-rickshaw class (retrain or fine-tune the vehicle model),
and make/model recognition (labelled crops of Indian vehicles; see
`detector/vehicle_classifier.py`).

Install for this feature: `easyocr` is installed **without** its
`opencv-python-headless` dependency, which would break the video windows:

```powershell
python -m pip install --no-deps easyocr==1.7.2
python -m pip install -r requirements-vehicles.txt
```

## Web app "Drishti" (desktop window / browser)

```powershell
pip install -r requirements-web.txt          # after requirements.txt and requirements-vehicles.txt
python run.py                                 # opens a desktop window; plates + car/person
python run.py --mode combined --source samples\tt3.mp4
python run.py --web                           # only the server, open http://127.0.0.1:8000
Launch_Drishti.bat                            # double-click version
```

A dashboard on top of the same models: playlist of videos/photos/webcam/RTSP,
seek and speed, a monitoring zone you draw, live plate cards, history,
analytics and CSV export. It only listens on `127.0.0.1` (this computer).

**Play a video straight away**: `python run.py --source tt3.mp4` (just the name is
enough, with or without `.mp4`; it is found in `samples/`) starts playing as soon as
the window opens. A wrong name stops with the list of files in `samples/`.

**The page**: a sidebar (Live Detection, Playlist, History, Analytics, Export,
and under Sources: Videos, Images, Live Stream, YouTube, Settings), four stat cards,
the video with a colour key under it, and the latest plate plus recent plates beside
it. The look is a calm "printed register": warm paper, dark ink, serif headings, the
latest number shown in a plate-style frame. Messages appear as a short note at the
bottom instead of pop-up boxes. The Settings page shows the values the program is
really using (it used to show fixed defaults, so pressing Apply could silently change
them). An alternative top-tabs layout is kept on the git branch `ui-top-tabs-alt`.

**Plate reading in the app** (`web/`): plates are found on a reduced frame
(fast) but read from the full-resolution frame (sharp); reading runs in a
background thread so the video never freezes; junk boxes are filtered (shape,
sharpness, clipped at the edge, not inside a vehicle).

**How sure is a plate? (colour on the video, badge on the card)**

| Tier | Meaning |
|---|---|
| Verified (green) | Two different OCR engines (RapidOCR, then EasyOCR) agree on the text |
| Probable (blue) | RapidOCR confirmed it, the second engine has not confirmed it |
| Disputed (red) | The second engine confirmed a *different* text |
| Candidate (amber) | Best guess so far, not confirmed |

Measured on 40 hand-checked plates of `tt3.mp4` (replay of saved crops):
verified 7 of 7 correct; probable 16 right, 8 wrong; the one disputed plate
was wrong. RapidOCR alone makes systematic mistakes (mostly 4 read as 2), so
"Probable" is **not** a guarantee. A confirmed plate is not overwritten by later
weaker readings. In a single photo the same tiers apply with one reading each;
the two readers then disagree on about 45% of plates, so "Disputed" does not
mean RapidOCR was wrong. The second reader loads in the background at start-up
(about 25 s) and costs about 0.5 s per read; turn it off with the setting
`verify_plates: false`.

**Known limits of the app:**
- YouTube links need `yt-dlp` (it is in `requirements-web.txt`). YouTube changes
  often, so if a link stops working, run `python -m pip install -U yt-dlp`.
- Speed against plates found (the app, `alpr` mode, one 5.6 s 4K clip of tt3, each
  setting run once, so small differences are luck):

  | Every N frames | Width | Plates found | Time for the clip |
  |---|---|---|---|
  | 3 | 1280 | 3 | 23 s |
  | 2 | 1280 | 4 | 29 s |
  | 1 | 1280 | 6 | 45 s |
  | 3 | 1920 | 4 | 29 s |
  | **2** | **1920** | **6** (all different numbers) | **41 s** (**default**) |
  | 1 | 1920 | 7 | 63 s |
  | 1 | 3840 | 7 | 61 s |

  The old default (every 3rd frame, 1280 px) found less than half of what the best
  setting found, so the default is now every 2nd frame at 1920 px: about twice the
  plates for about 1.8 times the time. For a slower but safer result choose "Every
  frame". The true number of plates in the clip was not counted by hand; "7" is the
  most any setting found.
- The page (`web/static`) was checked in Edge (screenshots, scripted checks of
  every screen and the settings form) and its data feeds through the HTTP API.
  The desktop window made by pywebview was not tested; if it does not open,
  the app falls back to a browser window.
- Web history lives in `detection_history/drishti_events.db`, separate from the
  command-line history (`history.db`).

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
