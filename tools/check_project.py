"""End-to-end check of the whole project. Prints PASS / FAIL for each feature.

Runs in a temporary folder: your real outputs/ and history are not touched.
Takes a few minutes on a CPU (it really runs the models).

    python tools/check_project.py
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)

from detector import config  # noqa: E402

RESULTS = []


def check(name, function):
    start = time.perf_counter()
    try:
        detail = function() or ""
        RESULTS.append((name, "PASS", detail))
    except Exception as error:  # report every failure, keep going
        RESULTS.append((name, "FAIL", f"{type(error).__name__}: {error}"))
    print(f"{RESULTS[-1][1]:<5} {name} ({time.perf_counter() - start:.0f} s) {RESULTS[-1][2]}")


def run_app(*arguments):
    """Run main.py in this process with the given arguments; return (code, output)."""
    import main

    sys.argv = ["main.py", *arguments]
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = main.main()
    return code, output.getvalue()


def latest_report():
    reports = sorted((config.HISTORY_DIR / "reports").glob("*.json"), key=os.path.getmtime)
    return json.loads(reports[-1].read_text(encoding="utf-8"))


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    temp = Path(tempfile.mkdtemp(prefix="project_check_"))
    config.OUTPUT_DIR, config.HISTORY_DIR = temp / "outputs", temp / "detection_history"
    clip = temp / "clip.mp4"

    def models():
        from detector.safe_load import check_checkpoint

        for path in (config.MODEL_PATH, config.VEHICLE_MODEL, config.PLATE_MODEL_PATH):
            expect(path.exists(), f"missing {path}")
            check_checkpoint(path)
        expect(any(config.EASYOCR_DIR.glob("*.pth")), "EasyOCR weights missing")
        return "3 models present and safe"

    def unit_tests():
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                                capture_output=True, text=True)
        expect(result.returncode == 0, result.stderr[-300:])
        return result.stderr.strip().splitlines()[-3]

    def image_carperson():
        code, out = run_app("image", "samples/sample_car.jpg", "--no-show")
        expect(code == 0 and "Car: 1" in out, out[-300:])
        return "sample_car.jpg -> Car: 1"

    def image_vehicles():
        code, out = run_app("image", "samples/sample_car.jpg", "--detector", "vehicles", "--no-show")
        expect(code == 0 and "Car" in out, out[-300:])
        return "COCO model finds the car"

    def make_clip():
        import cv2

        source = cv2.VideoCapture("samples/tt3.mp4")
        expect(source.isOpened(), "samples/tt3.mp4 not found (this big video is not in the git repository; the full check needs it)")
        source.set(cv2.CAP_PROP_POS_FRAMES, 850)
        writer = None
        for _ in range(60):
            ok, frame = source.read()
            expect(ok, "could not read tt3.mp4")
            frame = cv2.resize(frame, (1920, 1080))
            writer = writer or cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"),
                                               30, (1920, 1080))
            writer.write(frame)
        writer.release()
        return "60 frames of tt3.mp4"

    def video_tracking():
        code, out = run_app("video", str(clip), "--track", "--no-show")
        expect(code == 0, out[-300:])
        report = latest_report()
        expect(report["status"] == "Completed" and report["frames_processed"] == 60, report["status"])
        return f"car/person tracking, {report['frames_processed']} frames"

    def video_plates():
        code, out = run_app("video", str(clip), "--detector", "vehicles", "--track",
                            "--plates", "--no-show")
        expect(code == 0, out[-300:])
        report = latest_report()
        analytics = report["vehicle_analytics"]
        expect(analytics["plate_tracks"], "no plates followed")
        expect(report["vehicles"], "no vehicles tracked")
        return (f"{len(report['vehicles'])} vehicle tracks, "
                f"{len(analytics['plate_tracks'])} plates followed")

    def fast_options():
        code, out = run_app("video", str(clip), "--detector", "vehicles", "--track",
                            "--max-width", "960", "--frame-step", "2", "--no-show")
        expect(code == 0 and latest_report()["frames_processed"] == 30, out[-300:])
        return "--max-width 960 --frame-step 2 -> 30 frames"

    def history():
        code, out = run_app("history", "list")
        expect(code == 0 and "session(s)" in out, out[-300:])
        code, out = run_app("history", "vehicles", "--session", "latest")
        expect(code == 0 and "vehicle(s)" in out, out[-300:])
        csv = temp / "export.csv"
        code, out = run_app("history", "export", "--output", str(csv))
        expect(code == 0 and csv.exists(), out[-300:])
        return "list, vehicles, export"

    def errors_handled():
        code, out = run_app("image", "missing.jpg", "--no-show")
        expect(code == 1 and "not found" in out, out[-300:])
        code, out = run_app("image", "samples/sample_car.jpg", "--make-model",
                            "--detector", "vehicles", "--no-show")
        expect(code == 1 and "cannot run yet" in out, out[-300:])
        return "missing file and parked feature refuse clearly"

    web = {}

    def web_engine():
        from fastapi.testclient import TestClient
        from web.server import app, engine  # after the folders above were redirected

        web["client"], web["engine"] = TestClient(app), engine
        engine.ensure_models("alpr")
        return "models loaded"

    def web_wait(limit):
        start = time.time()
        while time.time() - start < limit:
            state = web["client"].get("/api/state").json()
            if state["status"] in ("completed", "error"):
                return state
            time.sleep(1)
        raise AssertionError("the web engine did not finish in time")

    def web_video():
        client = web["client"]
        reply = client.post("/api/source/connect",
                            json={"source_type": "video", "uri": str(clip), "auto_start": True})
        expect(reply.status_code == 200, reply.text)
        state = web_wait(400)
        expect(state["status"] == "completed", state["status_message"])
        expect(state["ocr_errors"] == 0, f"OCR errors: {state['last_ocr_error']}")
        history = client.get("/api/history").json()
        expect(all("verification" in row for row in history["items"]), "verification missing")
        expect(client.get("/api/analytics").status_code == 200, "analytics failed")
        expect("verification" in client.get("/api/export/csv").text.splitlines()[0], "csv header")
        return f"{history['total']} plate cards, no OCR errors"

    def web_combined_image():
        import re

        client, engine = web["client"], web["engine"]
        client.post("/api/settings", json={"pipeline_mode": "combined"})
        engine.ensure_models("combined")
        client.post("/api/source/connect", json={"source_type": "image",
                                                 "uri": "samples/sample_car.jpg", "auto_start": True})
        state = web_wait(300)
        expect(state["status"] == "completed", state["status_message"])
        keys = list(engine._items)
        expect(all(re.fullmatch(r"P\d+|CAR\d+|PER\d+", k) for k in keys), f"odd card keys {keys}")
        plates = sum(1 for k in keys if re.fullmatch(r"P\d+", k))
        expect(state["kpis"]["plates_detected"] == plates, "cars/persons counted as plates")
        expect(any(k.startswith("CAR") for k in keys), "the car was not found")
        engine.shutdown()
        return f"cards {sorted(keys)}"

    for name, function in [
        ("Model files", models), ("Unit tests", unit_tests),
        ("Image, car/person model", image_carperson), ("Image, vehicle model", image_vehicles),
        ("Test clip", make_clip), ("Video tracking", video_tracking),
        ("Video vehicles + plates", video_plates), ("Fast video options", fast_options),
        ("History commands", history), ("Error handling", errors_handled),
        ("Web app: load models", web_engine), ("Web app: live video + API", web_video),
        ("Web app: combined image", web_combined_image),
    ]:
        check(name, function)

    failed = [r for r in RESULTS if r[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed. Temporary files: {temp}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
