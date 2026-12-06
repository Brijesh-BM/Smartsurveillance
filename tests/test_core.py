"""Fast checks of the project's own logic (no camera, no video, no YOLO run).

Run from the project folder:
    python -m unittest discover -s tests -v
"""

import io
import pickle
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import config, history  # noqa: E402
from detector.errors import DetectionError  # noqa: E402
from detector.model import Detection, in_ignore_zone  # noqa: E402
from detector.plate_ocr import PlateReading, fit_indian_format  # noqa: E402
from detector.safe_load import check_checkpoint  # noqa: E402
from detector.stats import SessionStats  # noqa: E402
from detector.vehicle_analytics import VehicleAnalytics  # noqa: E402
from detector.vehicle_color import estimate_colour  # noqa: E402
from detector.vehicle_pipeline import PlateVotes  # noqa: E402


class PlateFormatTests(unittest.TestCase):
    def check(self, raw, expected):
        self.assertEqual(fit_indian_format(raw)[0], expected, raw)

    def test_clean_plates(self):
        self.check("MH02ER6027", "MH02ER6027")
        self.check("23BH9715D", "23BH9715D")      # BH series
        self.check("DL3CAB1234", "DL3CAB1234")    # 1-digit district
        self.check("OD02AB1234", "OD02AB1234")    # state code containing O
        self.check("TG09AB1234", "TG09AB1234")    # new Telangana code

    def test_safe_corrections(self):
        self.check("MHO2FX3025", "MH02FX3025")    # O read for 0
        self.check("MH0ZFX3025", "MH02FX3025")    # Z read for 2
        self.check("HH02FJ5185", "MH02FJ5185")    # M read as H in state code
        self.check("23BH97150", "23BH9715D")      # 0 in series letters -> D
        self.check("MHOIDR5033", "MH01DR5033")    # two fixes

    def test_never_forced(self):
        for raw in ("23BH9715O", "MH02IR6027", "KILACHA", "1702E5G", "THOZFJ5185", "HHOZFJ5185", ""):
            self.check(raw, "")


class PlateVoteTests(unittest.TestCase):
    def votes(self, *readings, frame_gap=30):
        v = PlateVotes()
        for i, (text, conf, fixes) in enumerate(readings):
            v.add(PlateReading(text, text, conf, bool(text), fixes), i * frame_gap)
        return v.summary()

    def test_readings_close_in_time_do_not_confirm_each_other(self):
        s = self.votes(("23BH9215D", .6, 0), ("23BH9215D", .6, 0), frame_gap=3)
        self.assertEqual(s["status"], "Unreadable")
        self.assertEqual(s["candidate"], "23BH9215D")   # still shown as "~" candidate

    def test_character_vote_beats_one_misread(self):
        s = self.votes(("23BH9715D", .6, 0), ("23BH9715D", .5, 0), ("23BH9715F", .9, 0))
        self.assertEqual((s["status"], s["text"]), ("Read", "23BH9715D"))

    def test_single_unsure_reading_is_unreadable(self):
        self.assertEqual(self.votes(("23BH9715F", .6, 0))["status"], "Unreadable")

    def test_single_clear_reading_is_accepted(self):
        self.assertEqual(self.votes(("MH47C1651", .92, 0))["text"], "MH47C1651")

    def test_single_corrected_reading_is_not_enough(self):
        self.assertEqual(self.votes(("MH01DR5033", .95, 2))["status"], "Unreadable")

    def test_nothing_seen(self):
        self.assertEqual(PlateVotes().summary()["status"], "Not seen")


class ColourTests(unittest.TestCase):
    @staticmethod
    def patch(bgr, size=(120, 200)):
        return np.full((*size, 3), bgr, np.uint8)

    def test_basic_colours(self):
        self.assertEqual(estimate_colour(self.patch((30, 30, 200)), "Car").name, "Red")
        self.assertEqual(estimate_colour(self.patch((240, 240, 240)), "Car").name, "White")
        self.assertEqual(estimate_colour(self.patch((200, 60, 20)), "Car").name, "Blue")

    def test_unknown_cases(self):
        self.assertEqual(estimate_colour(self.patch((10, 10, 10)), "Car").name, "Unknown")   # night
        self.assertEqual(estimate_colour(self.patch((30, 30, 200), (20, 20)), "Car").name, "Unknown")
        self.assertEqual(estimate_colour(self.patch((30, 30, 200)), "Motorcycle").name, "Unknown")


class AnalyticsTests(unittest.TestCase):
    def run_track(self, analytics, track_id, points, category="Car", plate=None):
        frame = np.zeros((100, 100, 3), np.uint8)
        for x, y in points:
            d = Detection(1, category, .9, (x - 5, y - 5, x + 5, y + 5), track_id=track_id)
            d.plate_summary = plate
            analytics.update(frame, [d])

    def test_line_crossing_and_direction(self):
        a = VehicleAnalytics(frame_rate=10, tracking=True, count_line=(0, .5, 1, .5))
        self.run_track(a, 1, [(50, y) for y in range(10, 90, 10)])
        v = a.vehicles()[0]
        self.assertEqual(v["line_crossings"], ["A->B"])
        self.assertEqual(v["direction"], "moving down the frame")

    def test_short_tracks_not_counted_and_plates_merge(self):
        a = VehicleAnalytics(frame_rate=10, tracking=True)
        plate = {"text": "MH02AB1234", "status": "Read", "score": 1.0, "readings": 2}
        self.run_track(a, 1, [(20, 20)] * 5, plate=plate)
        self.run_track(a, 2, [(60, 60)] * 5, plate=plate)    # same plate: same vehicle
        self.run_track(a, 3, [(80, 80)] * 1)                 # one-frame flicker
        self.assertEqual(a.summary()["unique_vehicles_by_category"], {"Car": 1})
        self.assertEqual(a.summary()["track_ids_by_category"], {"Car": 3})


class SmallHelpersTests(unittest.TestCase):
    def test_ignore_zone(self):
        self.assertTrue(in_ignore_zone((10, 10, 20, 20), 100, 100, [(0, 0, .5, .5)]))
        self.assertFalse(in_ignore_zone((60, 60, 70, 70), 100, 100, [(0, 0, .5, .5)]))

    def test_unique_ids_use_majority_class(self):
        stats = SessionStats(tracking=True)
        for name in ("Car", "Car", "Person"):
            stats.add_frame([Detection(0, name, .9, (0, 0, 1, 1), track_id=7)])
        self.assertEqual(stats.unique_ids("Car"), [7])
        self.assertEqual(stats.unique_ids("Person"), [])
        self.assertIsNone(SessionStats(tracking=False).unique_ids("Car"))


class SafeLoadTests(unittest.TestCase):
    def test_rejects_code_in_pickle(self):
        class Evil:
            def __reduce__(self):
                import os
                return (os.system, ("echo hacked",))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evil.pt"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("archive/data.pkl", pickle.dumps(Evil()))
            with self.assertRaises(DetectionError):
                check_checkpoint(path)

    def test_accepts_real_models(self):
        for path in (config.MODEL_PATH, config.PLATE_MODEL_PATH, config.VEHICLE_MODEL):
            if path.exists():
                check_checkpoint(path)  # must not raise


class HistoryMigrationTests(unittest.TestCase):
    def test_old_database_gets_new_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            old_dir, config.HISTORY_DIR = config.HISTORY_DIR, Path(folder)
            try:
                db = sqlite3.connect(Path(folder) / "history.db")
                db.execute("CREATE TABLE sessions (session_id TEXT PRIMARY KEY, "
                           "detection_type TEXT, source_name TEXT, date TEXT, "
                           "start_time TEXT, tracking INTEGER, status TEXT)")
                db.execute("INSERT INTO sessions VALUES ('old', 'Image', 'a.jpg', "
                           "'2026-11-30', '2026-11-30T10:00', 0, 'Completed')")
                db.commit()
                db.close()  # Windows cannot delete a file that is still open
                rows = history.find_sessions()
                self.assertEqual(rows[0]["session_id"], "old")    # old data kept
                self.assertIn("detector", rows[0])                # new column added
                history.save_vehicles("old", [{"track_id": 1, "category": "Car", "confirmed": True}])
                self.assertEqual(history.find_vehicles(track_id=1)[0]["confirmed"], 1)
            finally:
                config.HISTORY_DIR = old_dir


if __name__ == "__main__":
    unittest.main()
