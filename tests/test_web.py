"""Fast checks of the Drishti web app logic (no models, no video).

    python -m unittest discover -s tests -v
"""

import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import config  # noqa: E402

# web.engine creates folders when it is imported: point them at a temp folder first.
_TEMP = Path(tempfile.mkdtemp(prefix="drishti_test_"))
config.OUTPUT_DIR, config.HISTORY_DIR = _TEMP / "outputs", _TEMP / "history"

from detector.plate_ocr import PlateReading  # noqa: E402
from web.database import DrishtiDatabase  # noqa: E402
from web.engine import DrishtiEngine  # noqa: E402
from web.fast_ocr import RollingPlateVoter  # noqa: E402
from web.verify import counts_as_valid, plate_tier  # noqa: E402

CARD = dict(display_text="x", state_name="x", confidence=.5, reads=1, in_zone=True,
            source_name="t", source_type="video", video_time="00:01", crop_url="")


def reading(text, confidence=.9, corrections=0):
    return PlateReading(text, text, confidence, True, corrections)


class Array:
    """Minimal stand-in for a torch tensor: .cpu().numpy()."""

    def __init__(self, data):
        self.data = np.array(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def __len__(self):
        return len(self.data)


class FakeBoxes:
    def __init__(self, boxes, ids):
        self.xyxy, self.conf = Array(boxes), Array([.9] * len(boxes))
        self.cls, self.id = Array([0] * len(boxes)), Array(ids)
        self._count = len(boxes)

    def __len__(self):
        return self._count


def fake_car_person(boxes, ids):
    """A car/person model that always 'sees' the given boxes, and records its input."""
    seen = []
    result = SimpleNamespace(boxes=FakeBoxes(boxes, ids))

    def detect(frame, **kwargs):
        seen.append(frame)
        return [result]

    model = SimpleNamespace(track=detect, predict=detect, predictor=SimpleNamespace(trackers=[1]))
    return SimpleNamespace(model=model, names={0: "Person", 1: "Car"}), seen


class VoterMemoryTests(unittest.TestCase):
    def test_confirmed_plate_is_not_overwritten_by_blurry_readings(self):
        voter = RollingPlateVoter()
        for i in range(3):
            voter.add(reading("MH02AB1234"), i * 3, 300)
        self.assertEqual(voter.summary().text, "MH02AB1234")
        for i in range(5):  # later, blurrier readings of a different text
            voter.add(reading("MH02AB1284", .7), 12 + i * 3, 150)
        summary = voter.summary()
        self.assertEqual((summary.status, summary.text), ("Read", "MH02AB1234"))

    def test_clearly_stronger_text_can_take_over(self):
        voter = RollingPlateVoter()
        for i in range(3):
            voter.add(reading("MH02AB1234"), i * 3, 300)
        voter.summary()
        for i in range(30):
            voter.add(reading("MH02AB1284", .95), 12 + i * 3, 400)
        self.assertEqual(voter.summary().text, "MH02AB1284")

    def test_unconfirmed_stays_unconfirmed(self):
        voter = RollingPlateVoter()
        voter.add(reading("MH02AB1234", .5), 0, 100)
        self.assertEqual(voter.summary().status, "Unreadable")


class TierTests(unittest.TestCase):
    def test_tiers(self):
        read = lambda text: {"status": "Read", "text": text}  # noqa: E731
        self.assertEqual(plate_tier("A", True, read("A")), "verified")
        self.assertEqual(plate_tier("A", True, None), "probable")
        self.assertEqual(plate_tier("A", True, {"status": "Unreadable", "text": None}), "probable")
        self.assertEqual(plate_tier("A", True, read("B")), "disputed")
        self.assertEqual(plate_tier("A", False, None), "")
        self.assertEqual(plate_tier("A", False, read("A")), "verified")  # two readers agree
        self.assertEqual(plate_tier("A", False, read("B")), "")
        self.assertEqual(plate_tier("", True, read("A")), "")

    def test_only_verified_and_probable_count_as_valid(self):
        self.assertEqual([counts_as_valid(t) for t in ("verified", "probable", "disputed", "")],
                         [True, True, False, False])


class EngineTests(unittest.TestCase):
    def engine(self):
        return DrishtiEngine(db=DrishtiDatabase(_TEMP / f"{id(object())}.db"))

    def test_dashboard_counts_only_confirmed_plates(self):
        engine = self.engine()
        for i in (1, 2, 3):
            engine._record_item(track_key=f"P{i}", plate_text=f"MH02AB12{i}4", category="Plate",
                                valid_format=False, **CARD)
        engine._record_item(track_key="CAR1", plate_text="CAR #1", category="Car",
                            valid_format=True, **CARD)
        kpis = engine.get_state_snapshot()["kpis"]
        self.assertEqual((kpis["plates_detected"], kpis["unique_plates"], kpis["valid_pct"]), (3, 0, 0.0))
        engine._record_item(track_key="P1", plate_text="MH02AB1234", category="Plate",
                            valid_format=True, verification="probable", **CARD)
        kpis = engine.get_state_snapshot()["kpis"]
        self.assertEqual((kpis["unique_plates"], kpis["valid_pct"], kpis["verified_plates"]), (1, 33.3, 0))
        engine._record_item(track_key="P2", plate_text="MH47BZ0744", category="Plate",
                            valid_format=True, verification="verified", **CARD)
        engine._record_item(track_key="P3", plate_text="MH47BZ0744", category="Plate",
                            valid_format=True, verification="verified", **CARD)  # same plate again
        self.assertEqual(engine.get_state_snapshot()["kpis"]["verified_plates"], 1)

    def test_settings_shown_in_the_form_are_the_real_ones(self):
        settings = self.engine().get_state_snapshot()["settings"]
        self.assertEqual((settings["frame_step"], settings["plate_conf"], settings["verify_plates"]),
                         (2, 0.36, True))
        self.assertEqual((settings["max_width"],), (1920,))

    def test_car_person_mode_counts_objects(self):
        engine = self.engine()
        engine.pipeline_mode = "carperson"
        for key in ("CAR1", "PER1", "PER2"):
            engine._record_item(track_key=key, plate_text=key, category="Car", valid_format=True, **CARD)
        kpis = engine.get_state_snapshot()["kpis"]
        self.assertEqual((kpis["plates_detected"], kpis["unique_plates"]), (3, 3))

    def test_person_and_plate_cards_do_not_collide(self):
        engine = self.engine()
        engine._car_person, _ = fake_car_person([[10, 10, 50, 60]], [5])
        engine._record_item(track_key="P5", plate_text="MH02AB1234", category="Plate",
                            valid_format=True, **CARD)
        engine._process_carperson_frame(np.zeros((100, 100, 3), np.uint8), True,
                                        source_name="t", source_type="video", video_time="00:01")
        self.assertEqual(sorted(engine._items), ["P5", "PER5"])
        self.assertEqual(engine._items["P5"].plate_text, "MH02AB1234")

    def test_combined_mode_detects_on_the_clean_frame(self):
        engine = self.engine()
        engine._car_person, seen = fake_car_person([[10, 10, 50, 60]], [1])
        clean = np.zeros((100, 100, 3), np.uint8)
        canvas = clean.copy()
        canvas[:, :20] = 255  # stands for plate boxes and labels already drawn
        result = engine._process_carperson_frame(clean, True, source_name="t", source_type="video",
                                                 video_time="00:01", canvas=canvas)
        self.assertIs(seen[0], clean)  # the detector never saw the drawing
        self.assertIs(result, canvas)  # the car box was drawn on top of the plates
        self.assertGreater(int(canvas[10:60, 10:50].sum()), 0)

    def test_new_session_resets_the_car_person_tracker(self):
        engine = self.engine()
        engine._car_person, _ = fake_car_person([[10, 10, 50, 60]], [1])
        engine._reset_session()
        self.assertEqual(engine._car_person.model.predictor.trackers, [])

    def test_ocr_errors_are_counted_not_hidden(self):
        engine = self.engine()
        engine._note_ocr_error("OCR", RuntimeError("model crashed"))
        snapshot = engine.get_state_snapshot()
        self.assertEqual(snapshot["ocr_errors"], 1)
        self.assertIn("model crashed", snapshot["last_ocr_error"])


class FindMediaTests(unittest.TestCase):
    """A short name typed on the command line must find the file in samples/."""

    def test_name_with_and_without_extension_and_case(self):
        from web.server import find_media
        for typed in ("tt2.mp4", "tt2", "samples/tt2.mp4", "TT2.MP4"):
            found = find_media(typed)
            self.assertIsNotNone(found, typed)
            self.assertEqual(found.name.lower(), "tt2.mp4")

    def test_missing_file_gives_none(self):
        from web.server import find_media
        self.assertIsNone(find_media("no_such_video_9.mp4"))


class PageTests(unittest.TestCase):
    """The page (index.html) and its script (app.js) must keep agreeing with each other."""

    STATIC = Path(__file__).resolve().parent.parent / "web" / "static"

    def test_every_element_the_script_asks_for_exists(self):
        html = (self.STATIC / "index.html").read_text(encoding="utf-8")
        script = (self.STATIC / "app.js").read_text(encoding="utf-8")
        wanted = set(re.findall(r'getElementById\("([^"]+)"\)', script))
        present = set(re.findall(r'\bid="([^"]+)"', html))
        self.assertEqual(sorted(wanted - present), [])

    def test_every_view_has_a_page(self):
        html = (self.STATIC / "index.html").read_text(encoding="utf-8")
        views = set(re.findall(r'data-view="([^"]+)"', html))
        panes = set(re.findall(r'id="view-([^"]+)"', html))
        self.assertEqual(sorted(views - panes), [])

    def test_script_has_no_syntax_errors(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        result = subprocess.run([node, "--check", str(self.STATIC / "app.js")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class DatabaseTests(unittest.TestCase):
    def test_old_database_gets_the_verification_column(self):
        path = _TEMP / "old.db"
        db = sqlite3.connect(path)
        db.execute("""CREATE TABLE plate_events (id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL, track_key TEXT NOT NULL, plate_text TEXT NOT NULL,
            display_text TEXT NOT NULL, state_name TEXT NOT NULL, category TEXT NOT NULL,
            valid_format INTEGER NOT NULL DEFAULT 0, confidence REAL NOT NULL DEFAULT 0.0,
            reads INTEGER NOT NULL DEFAULT 1, in_zone INTEGER NOT NULL DEFAULT 1,
            source_name TEXT NOT NULL, source_type TEXT NOT NULL, video_time TEXT NOT NULL,
            crop_url TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE(session_id, track_key))""")
        db.execute("INSERT INTO plate_events VALUES (NULL,'s','P1','MH02AB1234','MH02 AB 1234','Maharashtra',"
                   "'Plate',1,.9,3,1,'old.mp4','video','00:05','','2026-12-14','2026-12-14')")
        db.commit()
        db.close()
        database = DrishtiDatabase(path)
        rows, total = database.list_events()
        self.assertEqual((total, rows[0]["plate_text"], rows[0]["verification"]), (1, "MH02AB1234", ""))
        database.upsert_event(session_id="s", track_key="P2", plate_text="MH02AB1234",
                              display_text="x", state_name="x", category="Plate", valid_format=True,
                              confidence=.9, reads=2, in_zone=True, source_name="t",
                              source_type="video", video_time="00:09", crop_url="",
                              verification="verified")
        self.assertEqual(database.list_events(verified_only=True)[1], 1)
        self.assertIn("verified", database.export_csv())


if __name__ == "__main__":
    unittest.main()
