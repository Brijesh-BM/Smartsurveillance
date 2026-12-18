from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from detector import config
from detector.errors import DetectionError
from detector.license_plate_detector import PlateDetector
from detector.model import CarPersonDetector
from detector.plate_tracker import crop_quality
from detector.tracker import build_tracker, tracker_settings
from detector.vehicle_detector import COCO_VEHICLES, VehicleDetector
from detector.vehicle_pipeline import PlateVotes
from web.database import DrishtiDatabase
from web.fast_ocr import FastPlateReader, RollingPlateVoter, is_readable_plate_crop
from web.state_names import format_plate_display, resolve_plate_state
from web.verify import VERIFIED, DISPUTED, SecondReader, counts_as_valid, plate_tier

log = logging.getLogger("drishti")
VERIFY_MAX_READS = 6  # second-reader readings per plate (about 0.5 s each)

CROPS_DIR = config.OUTPUT_DIR / "web_crops"
UPLOADS_DIR = config.OUTPUT_DIR / "web_uploads"
for _d in (CROPS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def format_seconds(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def read_image_any(path: str) -> np.ndarray | None:
    frame = cv2.imread(path)
    if frame is not None:
        return frame
    try:
        pil_img = Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


# Which YouTube stream to ask for. Many videos have NO single file with picture and
# sound together: they come as separate "video only" and "audio only" streams. We only
# need the picture, so a video-only stream is fine. H.264 ("avc1") is preferred because
# OpenCV can always decode it; 720 px high keeps it fast on a CPU.
YOUTUBE_FORMAT = (
    "bv[height<=720][vcodec^=avc1][protocol^=http]/bv[height<=720][vcodec^=avc1]"
    "/b[height<=720][vcodec^=avc1]/b[height<=720]/bv[height<=720]/b"
)


def resolve_youtube_stream(url: str) -> str:
    try:
        import yt_dlp  # type: ignore

        ydl_opts = {
            "format": YOUTUBE_FORMAT,
            "quiet": True,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info and "url" in info:
                return str(info["url"])
    except ImportError:
        pass

    yt_dlp_bin = shutil.which("yt-dlp")
    if yt_dlp_bin:
        proc = subprocess.run(
            [yt_dlp_bin, "-f", YOUTUBE_FORMAT, "-g", url],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]

    raise RuntimeError(
        "yt-dlp is required for YouTube URLs. Install with: pip install yt-dlp"
    )


@dataclass
class PlaylistItem:
    id: str
    name: str
    source_type: str  # "video" | "image" | "stream" | "youtube"
    source_uri: str
    display_uri: str
    added_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "source_type": self.source_type,
            "display_uri": self.display_uri,
            "added_at": self.added_at,
        }


@dataclass
class DetectionCardItem:
    track_key: str
    plate_text: str
    display_text: str
    state_name: str
    category: str
    valid_format: bool
    confidence: float
    reads: int
    in_zone: bool
    video_time: str
    crop_url: str
    last_seen: float
    verification: str = ""  # "verified" | "probable" | "disputed" | "" (plates only)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_key": self.track_key,
            "plate_text": self.plate_text,
            "display_text": self.display_text,
            "state_name": self.state_name,
            "category": self.category,
            "valid_format": self.valid_format,
            "confidence": round(self.confidence * 100, 1),
            "reads": self.reads,
            "in_zone": self.in_zone,
            "video_time": self.video_time,
            "crop_url": self.crop_url,
            "verification": self.verification,
        }


@dataclass
class AsyncPlateTrack:
    plate_id: int
    box: tuple[int, int, int, int]
    confidence: float
    voter: RollingPlateVoter = field(default_factory=RollingPlateVoter)
    best_quality: float = 0.0
    last_ocr_frame: int = -(10**9)
    pending_future: Future | None = None
    in_zone: bool = True
    video_time: str = "00:00"
    crop_url: str = ""
    # Second opinion from a different OCR engine (see web/verify.py)
    verify_votes: PlateVotes = field(default_factory=PlateVotes)
    verify_pending: Future | None = None
    last_verify_frame: int = -(10**9)
    verification: str = ""


class DrishtiEngine:
    """Real-time ALPR (RapidOCR + Indian grammar + rolling Bayesian voting) & Car/Person engine."""

    def __init__(self, db: DrishtiDatabase) -> None:
        self.db = db
        self._model_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._ocr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drishti-ocr")
        self._verify_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drishti-verify")
        self._second_reader = SecondReader()
        self.verify_plates = True  # cross-check plates with a second OCR engine
        self._verify_failed = False
        self._second_reader_warming = False
        self._ocr_errors = 0
        self.last_ocr_error: str | None = None

        self._plate_detector: PlateDetector | None = None
        self._vehicle_detector: VehicleDetector | None = None
        self._plate_reader: FastPlateReader | None = None
        self._car_person: CarPersonDetector | None = None
        self.models_loaded = False
        self.model_error: str | None = None
        self.device_label = "CUDA" if "cuda" in config.DEVICE.lower() else "CPU"

        # Settings
        self.pipeline_mode = "alpr"  # "alpr" | "carperson" | "combined"
        self.conf_threshold = config.CONFIDENCE
        self.plate_conf = 0.36
        # Measured on one 5.6 s 4K clip: every 3rd frame at 1280 px found 3 plates; every 2nd
        # frame at 1920 px found 6 (the best setting found 7) in 1.8x the time. See the README.
        self.frame_step = 2
        self.max_width = 1920  # Display & detection width; OCR always crops from original frame
        self.detect_imgsz = 960  # same rule as update_settings(): 960 for width >= 1920
        self.vehicle_gated = True  # Reject plates outside detected vehicles (prevents wall/sign FPs)
        self.zone_filter_only = False
        self.zone_points: list[list[float]] = []

        # Playlist & playback state
        self.playlist: list[PlaylistItem] = []
        self.active_item: PlaylistItem | None = None
        self.session_id = uuid.uuid4().hex[:12]

        self.status = "idle"
        self.status_message = "Ready — select a sample video or upload media"
        self.is_playing = False
        self.playback_speed = 1.0
        self.current_time_sec = 0.0
        self.total_time_sec = 0.0
        self.progress = 0.0
        self.video_width = 0
        self.video_height = 0
        self.source_fps = 30.0
        self.processing_fps = 0.0
        self.latency_ms = 0.0

        # Active tracking telemetry
        self._items: dict[str, DetectionCardItem] = {}
        self._recent_order: list[str] = []
        self._latest_key: str | None = None
        self._total_reads = 0
        self._crop_best_score: dict[str, float] = {}
        self._image_seq = 0

        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._stop_event = threading.Event()
        self._shutting_down = False
        self._seek_fraction: float | None = None
        self._worker_thread: threading.Thread | None = None

    def ensure_models(self, mode: str | None = None) -> None:
        target_mode = mode or self.pipeline_mode
        with self._model_lock:
            if target_mode in ("alpr", "combined"):
                if self._plate_detector is None:
                    self._plate_detector = PlateDetector(config.PLATE_MODEL_PATH)
                    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                    self._plate_detector.model.predict(
                        dummy, conf=0.3, imgsz=320, device=config.DEVICE, verbose=False
                    )
                if self._vehicle_detector is None and config.VEHICLE_MODEL.is_file():
                    self._vehicle_detector = VehicleDetector(accurate=False)
                    self._vehicle_detector.model.predict(
                        np.zeros((320, 320, 3), dtype=np.uint8),
                        conf=0.25,
                        imgsz=320,
                        classes=list(COCO_VEHICLES),
                        device=config.DEVICE,
                        verbose=False,
                    )
                if self._plate_reader is None:
                    self._plate_reader = FastPlateReader()
                    self._plate_reader.read(np.zeros((48, 128, 3), dtype=np.uint8))
                if self.verify_plates and not self._second_reader_warming:
                    # Load the second reader in its own thread now, so it is ready
                    # long before the first plate needs it (it takes ~25 s).
                    self._second_reader_warming = True
                    self._verify_executor.submit(self._warm_second_reader)
            if target_mode in ("carperson", "combined"):
                if self._car_person is None:
                    self._car_person = CarPersonDetector(
                        model_path=config.MODEL_PATH,
                        confidence=self.conf_threshold,
                    )
            self.models_loaded = True
            self.model_error = None

    def warmup_async(self) -> None:
        def _load() -> None:
            try:
                self.ensure_models(self.pipeline_mode)
            except Exception as exc:
                self.model_error = str(exc)

        threading.Thread(target=_load, daemon=True).start()

    def _note_ocr_error(self, where: str, exc: Exception) -> None:
        """Count and log an OCR failure instead of hiding it."""
        with self._state_lock:
            self._ocr_errors += 1
            self.last_ocr_error = f"{where}: {exc}"
            first = self._ocr_errors <= 3
        if first:
            log.warning("%s failed: %s", where, exc, exc_info=True)

    def _warm_second_reader(self) -> None:
        try:
            self._second_reader.warm()
        except Exception as exc:  # not installed: plates simply stay "probable"
            self._note_ocr_error("Second reader", exc)
            self._verify_failed = True

    def _reset_session(self) -> None:
        # Start the car/person tracker from scratch: it is created with persist=True,
        # so without this IDs keep counting up and old tracks attach to the new video.
        predictor = getattr(getattr(self._car_person, "model", None), "predictor", None)
        if predictor is not None:
            predictor.trackers = []
        with self._state_lock:
            self._ocr_errors = 0
            self.last_ocr_error = None
            self.session_id = uuid.uuid4().hex[:12]
            self._items.clear()
            self._recent_order.clear()
            self._latest_key = None
            self._total_reads = 0
            self._crop_best_score.clear()
            self._image_seq = 0

    def add_to_playlist(
        self,
        *,
        name: str,
        source_type: str,
        source_uri: str,
        display_uri: str | None = None,
        auto_start: bool = True,
    ) -> PlaylistItem:
        item = PlaylistItem(
            id=uuid.uuid4().hex[:8],
            name=name,
            source_type=source_type,
            source_uri=source_uri,
            display_uri=display_uri or source_uri,
        )
        with self._state_lock:
            self.playlist.append(item)
        if auto_start:
            self.start_item(item.id)
        return item

    def remove_from_playlist(self, item_id: str) -> None:
        with self._state_lock:
            self.playlist = [p for p in self.playlist if p.id != item_id]
            was_active = self.active_item and self.active_item.id == item_id
        if was_active:
            self.stop_stream()

    def start_item(self, item_id: str) -> None:
        with self._state_lock:
            target = next((p for p in self.playlist if p.id == item_id), None)
        if not target:
            raise KeyError("Playlist item not found")

        self.stop_stream()
        self._reset_session()

        with self._state_lock:
            self.active_item = target
            self.current_time_sec = 0.0
            self.total_time_sec = 0.0
            self.progress = 0.0
            self.status = "playing"
            self.is_playing = True
            self.status_message = f"Loading {target.name}..."

        self._stop_event.clear()
        self._seek_fraction = None
        if target.source_type == "image":
            self._worker_thread = threading.Thread(
                target=self._process_image_item, args=(target,), daemon=True
            )
        else:
            self._worker_thread = threading.Thread(
                target=self._run_video_loop, args=(target,), daemon=True
            )
        self._worker_thread.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        worker = self._worker_thread
        if worker and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=3.0)
        self._worker_thread = None
        with self._state_lock:
            self.is_playing = False
            if self.status == "playing":
                self.status = "paused"

    def shutdown(self) -> None:
        self._shutting_down = True
        self.stop_stream()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._ocr_executor.shutdown(wait=False, cancel_futures=True)
        self._verify_executor.shutdown(wait=False, cancel_futures=True)

    def set_playback(
        self,
        *,
        action: str | None = None,
        seek: float | None = None,
        speed: float | None = None,
    ) -> None:
        with self._state_lock:
            if speed is not None:
                self.playback_speed = max(0.25, min(4.0, float(speed)))
            if action == "play":
                if self.active_item and self.status == "completed":
                    item_id = self.active_item.id
                    threading.Thread(
                        target=self.start_item, args=(item_id,), daemon=True
                    ).start()
                    return
                self.is_playing = True
                if self.active_item:
                    self.status = "playing"
            elif action == "pause":
                self.is_playing = False
                if self.active_item:
                    self.status = "paused"
            elif action == "toggle":
                if self.active_item and self.status == "completed":
                    item_id = self.active_item.id
                    threading.Thread(
                        target=self.start_item, args=(item_id,), daemon=True
                    ).start()
                    return
                self.is_playing = not self.is_playing
                if self.active_item:
                    self.status = "playing" if self.is_playing else "paused"
            if seek is not None:
                self._seek_fraction = max(0.0, min(1.0, float(seek)))

    def set_zone(self, points: list[list[float]], zone_filter_only: bool | None = None) -> None:
        cleaned = [
            [max(0.0, min(1.0, float(pt[0]))), max(0.0, min(1.0, float(pt[1])))]
            for pt in points
            if len(pt) >= 2
        ]
        with self._state_lock:
            self.zone_points = cleaned if len(cleaned) >= 3 else []
            if zone_filter_only is not None:
                self.zone_filter_only = bool(zone_filter_only)
            else:
                self.zone_filter_only = len(self.zone_points) >= 3

    def update_settings(self, payload: dict[str, Any]) -> None:
        mode_changed = False
        with self._state_lock:
            if "pipeline_mode" in payload and payload["pipeline_mode"] in (
                "alpr",
                "carperson",
                "combined",
            ):
                if payload["pipeline_mode"] != self.pipeline_mode:
                    self.pipeline_mode = payload["pipeline_mode"]
                    mode_changed = True
            if "conf_threshold" in payload:
                self.conf_threshold = max(0.05, min(0.95, float(payload["conf_threshold"])))
            if "plate_conf" in payload:
                self.plate_conf = max(0.05, min(0.95, float(payload["plate_conf"])))
            if "frame_step" in payload:
                self.frame_step = max(1, min(10, int(payload["frame_step"])))
            if "max_width" in payload:
                val = int(payload["max_width"])
                self.max_width = max(0, min(3840, val))
                self.detect_imgsz = 960 if val >= 1920 or val == 0 else 640
            if "zone_filter_only" in payload:
                self.zone_filter_only = bool(payload["zone_filter_only"])
            if "verify_plates" in payload:
                self.verify_plates = bool(payload["verify_plates"])
                if self.verify_plates:
                    self._verify_failed = False  # try the second reader again
        if mode_changed:
            self.warmup_async()

    def _point_in_zone(self, cx: float, cy: float, width: int, height: int) -> bool:
        with self._state_lock:
            pts = list(self.zone_points)
        if len(pts) < 3:
            return True
        poly = np.array(
            [[int(p[0] * width), int(p[1] * height)] for p in pts], dtype=np.int32
        )
        return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0

    def _draw_zone_overlay(self, frame: np.ndarray) -> np.ndarray:
        with self._state_lock:
            pts = list(self.zone_points)
        if len(pts) < 3:
            return frame
        h, w = frame.shape[:2]
        poly = np.array(
            [[int(p[0] * w), int(p[1] * h)] for p in pts], dtype=np.int32
        )
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (255, 107, 29))
        cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
        cv2.polylines(frame, [poly], isClosed=True, color=(255, 130, 59), thickness=2)
        for px, py in poly:
            cv2.circle(frame, (int(px), int(py)), 4, (255, 255, 255), -1)
        label_pos = (int(poly[0][0]), max(22, int(poly[0][1]) - 8))
        cv2.putText(
            frame,
            "TOLL / MONITORING ZONE",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 175, 100),
            2,
            cv2.LINE_AA,
        )
        return frame

    def _save_crop(
        self, frame: np.ndarray, box: tuple[int, int, int, int], track_key: str, score: float
    ) -> str:
        prev_score = self._crop_best_score.get(track_key, -1.0)
        if score <= prev_score:
            return ""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        pad_x = max(4, int((x2 - x1) * 0.08))
        pad_y = max(4, int((y2 - y1) * 0.12))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if cx2 <= cx1 or cy2 <= cy1:
            return ""
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return ""
        self._crop_best_score[track_key] = score
        safe_key = track_key.replace(":", "_")
        filename = f"{self.session_id}_{safe_key}.jpg"
        cv2.imwrite(str(CROPS_DIR / filename), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return f"/crops/{filename}?v={int(time.time() * 1000) % 100000}"

    def _record_item(
        self,
        *,
        track_key: str,
        plate_text: str,
        display_text: str,
        state_name: str,
        category: str,
        valid_format: bool,
        confidence: float,
        reads: int,
        in_zone: bool,
        source_name: str,
        source_type: str,
        video_time: str,
        crop_url: str,
        verification: str = "",
    ) -> None:
        with self._state_lock:
            existing = self._items.get(track_key)
            final_crop = crop_url or (existing.crop_url if existing else "")
            item = DetectionCardItem(
                track_key=track_key,
                plate_text=plate_text,
                display_text=display_text,
                state_name=state_name,
                category=category,
                valid_format=valid_format,
                confidence=confidence,
                reads=reads,
                in_zone=in_zone,
                video_time=video_time,
                crop_url=final_crop,
                last_seen=time.time(),
                verification=verification,
            )
            self._items[track_key] = item
            if track_key in self._recent_order:
                self._recent_order.remove(track_key)
            self._recent_order.insert(0, track_key)
            self._latest_key = track_key

        self.db.upsert_event(
            session_id=self.session_id,
            track_key=track_key,
            plate_text=plate_text,
            display_text=display_text,
            state_name=state_name,
            category=category,
            valid_format=valid_format,
            confidence=confidence,
            reads=reads,
            in_zone=in_zone,
            source_name=source_name,
            source_type=source_type,
            video_time=video_time,
            crop_url=final_crop,
            verification=verification,
        )

    def _draw_label(
        self, frame: np.ndarray, box: tuple[int, int, int, int], label: str, color: tuple[int, int, int]
    ) -> None:
        h, w = frame.shape[:2]
        thick = max(2, int(round(w / 720)))
        fscale = max(0.55, w / 1600.0)
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
        ty1 = max(0, y1 - th - 12)
        cv2.rectangle(frame, (x1, ty1), (x1 + tw + 14, ty1 + th + 12), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 7, ty1 + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            (10, 14, 20),
            thick,
            cv2.LINE_AA,
        )

    def _detect_vehicles_fast(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect vehicle bounding boxes at 480px to gate out non-vehicle wall/sign FPs."""
        if self._vehicle_detector is None:
            return []
        res = self._vehicle_detector.model.predict(
            frame,
            conf=0.25,
            imgsz=480,
            classes=list(COCO_VEHICLES),
            agnostic_nms=True,
            device=config.DEVICE,
            verbose=False,
        )[0]
        return [tuple(int(v) for v in xyxy) for xyxy in res.boxes.xyxy.tolist()]

    @staticmethod
    def _plate_inside_any_vehicle(
        plate_box: tuple[int, int, int, int],
        vehicle_boxes: list[tuple[int, int, int, int]],
    ) -> bool:
        if not vehicle_boxes:
            return False
        px1, py1, px2, py2 = plate_box
        cx, cy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        for vx1, vy1, vx2, vy2 in vehicle_boxes:
            vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)
            mx, my = vw * 0.08, vh * 0.08
            if (vx1 - mx) <= cx <= (vx2 + mx) and (vy1 - my) <= cy <= (vy2 + my):
                return True
        return False

    def _detect_plates_fast(
        self, frame: np.ndarray, conf: float, vehicle_boxes: list[tuple[int, int, int, int]] | None = None
    ) -> list[tuple[tuple[int, int, int, int], float]]:
        """Run YOLO plate detection and filter out random wall/sign false positives."""
        assert self._plate_detector is not None
        res = self._plate_detector.model.predict(
            frame,
            conf=conf,
            imgsz=self.detect_imgsz,
            device=config.DEVICE,
            verbose=False,
        )[0]
        fh, fw = frame.shape[:2]
        accepted: list[tuple[tuple[int, int, int, int], float]] = []
        for xyxy, c in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            box = tuple(int(v) for v in xyxy)
            bw, bh = box[2] - box[0], box[3] - box[1]
            # Reject invalid aspect ratios or clipped edge noise
            if bh <= 0 or bw <= 0:
                continue
            aspect = bw / float(bh)
            if aspect < 1.05 or aspect > 6.5:
                continue
            if box[0] < 2 or box[1] < 2 or box[2] > fw - 2 or box[3] > fh - 2:
                continue
            if self.vehicle_gated and vehicle_boxes is not None:
                # Keep plate if inside a vehicle box OR if plate detector is very confident (e.g. auto-rickshaw)
                if not self._plate_inside_any_vehicle(box, vehicle_boxes) and float(c) < 0.78:
                    continue
            accepted.append((box, float(c)))
        return accepted

    @staticmethod
    def _tier_color(verification: str, confirmed: bool) -> tuple[int, int, int]:
        """BGR colour of a plate box: green verified, blue probable, red disputed, amber unsure."""
        if verification == VERIFIED:
            return (94, 197, 34)
        if verification == DISPUTED:
            return (60, 60, 230)
        if confirmed:  # probable: confirmed by the first reader only
            return (255, 190, 70)
        return (59, 175, 255)

    def _record_plate_track(self, t: AsyncPlateTrack, source_name: str, source_type: str) -> None:
        """Save/refresh the card of one plate track, with its verification tier."""
        summary = t.voter.summary()
        text = summary.text or summary.candidate or ""
        if not text:
            return
        second = t.verify_votes.summary() if t.verify_votes.readings else None
        t.verification = plate_tier(text, summary.status == "Read", second)
        self._record_item(
            track_key=f"P{t.plate_id}",
            plate_text=text,
            display_text=format_plate_display(text),
            state_name=resolve_plate_state(text),
            category="Plate",
            valid_format=counts_as_valid(t.verification),
            confidence=max(t.confidence, summary.confidence),
            reads=max(1, summary.readings),
            in_zone=t.in_zone,
            source_name=source_name,
            source_type=source_type,
            video_time=t.video_time,
            crop_url=t.crop_url,
            verification=t.verification,
        )

    def _harvest_async_ocr(
        self,
        tracks: dict[int, AsyncPlateTrack],
        source_name: str,
        source_type: str,
    ) -> None:
        total_reads = 0
        for t in tracks.values():
            changed = False
            if t.pending_future is not None and t.pending_future.done():
                try:
                    reading, frame_num, quality = t.pending_future.result()
                    t.voter.add(reading, frame_num, quality)
                    changed = True
                except Exception as exc:
                    self._note_ocr_error("OCR", exc)
                finally:
                    t.pending_future = None
            if t.verify_pending is not None and t.verify_pending.done():
                try:
                    reading, frame_num = t.verify_pending.result()
                    t.verify_votes.add(reading, frame_num)
                    changed = True
                except Exception as exc:
                    self._note_ocr_error("Second reader", exc)
                    if isinstance(exc, (ImportError, DetectionError)):
                        # Not installed / cannot load: stop trying, plates stay "probable".
                        self._verify_failed = True
                finally:
                    t.verify_pending = None
            if changed:
                self._record_plate_track(t, source_name, source_type)
            total_reads += t.voter.total_readings
        with self._state_lock:
            self._total_reads = total_reads

    def _submit_verify_if_needed(
        self,
        raw_frame: np.ndarray,
        frame_number: int,
        track: AsyncPlateTrack,
        full_box: tuple[int, int, int, int],
    ) -> None:
        """Ask the second OCR engine to read this plate again (slow, so only now and then)."""
        if not self.verify_plates or self._verify_failed or track.verify_pending is not None:
            return
        summary = track.voter.summary()
        if not (summary.text or summary.candidate):
            return  # the first reader has no idea yet: nothing to cross-check
        votes = track.verify_votes
        if len(votes.readings) >= VERIFY_MAX_READS or votes.summary()["status"] == "Read":
            return
        if frame_number - track.last_verify_frame < config.PLATE_INDEPENDENT_FRAMES:
            return  # readings a few frames apart repeat the same mistakes
        rh, rw = raw_frame.shape[:2]
        x1, y1, x2, y2 = full_box
        crop = raw_frame[y1:y2, x1:x2]
        readable, _ = is_readable_plate_crop(crop, full_box, rw, rh)
        if not readable:
            return
        track.last_verify_frame = frame_number
        crop_copy = crop.copy()
        reader = self._second_reader
        track.verify_pending = self._verify_executor.submit(
            lambda: (reader.read(crop_copy), frame_number)
        )

    def _submit_ocr_if_needed(
        self,
        raw_frame: np.ndarray,
        scale_to_raw: float,
        frame_number: int,
        track: AsyncPlateTrack,
        det_box: tuple[int, int, int, int],
    ) -> None:
        if self._plate_reader is None or track.pending_future is not None:
            return
        if track.voter.locked() or track.voter.total_readings >= 10:
            return
        if frame_number - track.last_ocr_frame < 2:
            return
        rh, rw = raw_frame.shape[:2]
        x1, y1, x2, y2 = [int(v * scale_to_raw) for v in det_box]
        pad_x = max(4, int((x2 - x1) * 0.05))
        pad_y = max(4, int((y2 - y1) * 0.08))
        full_box = (max(0, x1 - pad_x), max(0, y1 - pad_y), min(rw, x2 + pad_x), min(rh, y2 + pad_y))
        crop = raw_frame[full_box[1]:full_box[3], full_box[0]:full_box[2]]

        readable, quality = is_readable_plate_crop(crop, full_box, rw, rh)
        if not readable:
            return
        if track.voter.total_readings >= 2 and quality < track.best_quality * 1.08:
            return
        track.best_quality = max(track.best_quality, quality)
        track.last_ocr_frame = frame_number
        crop_copy = crop.copy()
        reader = self._plate_reader

        def _job():
            return reader.read(crop_copy), frame_number, quality

        track.pending_future = self._ocr_executor.submit(_job)

    def _image_tier(self, text: str, crop: np.ndarray) -> str:
        """Tier of a plate read once from a single photo (probable / verified / disputed)."""
        if not text:
            return ""
        second = None
        if self.verify_plates and not self._verify_failed:
            try:
                other = self._second_reader.read(crop)
                if other.valid_format and other.text:
                    second = {"status": "Read", "text": other.text}
            except Exception as exc:  # EasyOCR missing or failed: the plate stays "probable"
                self._note_ocr_error("Second reader", exc)
                if isinstance(exc, (ImportError, DetectionError)):
                    self._verify_failed = True
        return plate_tier(text, True, second)

    def _process_alpr_image(self, frame: np.ndarray, source_name: str) -> np.ndarray:
        annotated = self._draw_zone_overlay(frame.copy())
        h, w = annotated.shape[:2]
        vehicle_boxes = self._detect_vehicles_fast(frame) if self.vehicle_gated else None
        found = self._detect_plates_fast(frame, self.plate_conf, vehicle_boxes)
        for box, pconf in found:
            x1, y1, x2, y2 = box
            in_zone = self._point_in_zone((x1 + x2) / 2, (y1 + y2) / 2, w, h)
            if self.zone_filter_only and not in_zone:
                continue
            crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            readable, _ = is_readable_plate_crop(crop, box, w, h)
            if not readable:
                continue
            self._image_seq += 1
            track_key = f"P{self._image_seq}"
            reading = self._plate_reader.read(crop) if self._plate_reader else None
            raw_text = (reading.text if reading and reading.valid_format else "")
            tier = self._image_tier(raw_text, crop)
            valid = counts_as_valid(tier)
            display = format_plate_display(raw_text) if raw_text else "Unreadable"
            state_name = resolve_plate_state(raw_text) if raw_text else "Unknown"
            with self._state_lock:
                self._total_reads += 1
            color = self._tier_color(tier, bool(raw_text))
            self._draw_label(annotated, box, display, color)
            if raw_text:
                crop_url = self._save_crop(frame, box, track_key, pconf)
                self._record_item(
                    track_key=track_key,
                    plate_text=raw_text,
                    display_text=display,
                    state_name=state_name,
                    category="Plate",
                    valid_format=valid,
                    confidence=max(pconf, reading.ocr_confidence if reading else 0.0),
                    reads=1,
                    in_zone=in_zone,
                    source_name=source_name,
                    source_type="image",
                    video_time="00:00",
                    crop_url=crop_url,
                    verification=tier,
                )
        return annotated

    def _process_carperson_frame(
        self,
        frame: np.ndarray,
        is_tracking: bool,
        *,
        source_name: str,
        source_type: str,
        video_time: str,
        canvas: np.ndarray | None = None,
    ) -> np.ndarray:
        """Detect on `frame` (always the clean picture) and draw on `canvas`.

        In combined mode the canvas already has the plate boxes on it; detecting on
        that picture would let drawn boxes and labels confuse the detector and end
        up inside the saved crops.
        """
        annotated = canvas if canvas is not None else self._draw_zone_overlay(frame.copy())
        h, w = annotated.shape[:2]
        assert self._car_person is not None

        if is_tracking:
            results = self._car_person.model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.conf_threshold,
                imgsz=config.IMAGE_SIZE,
                device=config.DEVICE,
                verbose=False,
            )
        else:
            results = self._car_person.model.predict(
                frame,
                conf=self.conf_threshold,
                imgsz=config.IMAGE_SIZE,
                device=config.DEVICE,
                verbose=False,
            )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return annotated

        names_map = self._car_person.names
        xyxy_list = boxes.xyxy.cpu().numpy().astype(int).tolist()
        conf_list = boxes.conf.cpu().numpy().tolist()
        cls_list = boxes.cls.cpu().numpy().astype(int).tolist()
        if is_tracking and boxes.id is not None:
            id_list = boxes.id.cpu().numpy().astype(int).tolist()
        else:
            id_list = []
            for _ in xyxy_list:
                self._image_seq += 1
                id_list.append(self._image_seq)

        for bbox, conf, cls_id, tid in zip(xyxy_list, conf_list, cls_list, id_list):
            cname = names_map.get(cls_id, f"Class {cls_id}")
            x1, y1, x2, y2 = bbox
            in_zone = self._point_in_zone((x1 + x2) / 2, y1 + (y2 - y1) * 0.75, w, h)
            if self.zone_filter_only and not in_zone:
                continue
            color = (94, 197, 34) if cname == "Car" else (248, 189, 56)
            label = f"{cname.upper()} #{tid}"
            self._draw_label(annotated, tuple(bbox), f"{label} {int(conf * 100)}%", color)
            # CAR12 / PER5: must never equal a plate key such as P5 (they share one table).
            track_key = f"{cname[:3].upper()}{tid}"
            with self._state_lock:
                prev = self._items.get(track_key)
                self._total_reads += 1
                reads = (prev.reads if prev else 0) + 1
            crop_url = self._save_crop(frame, tuple(bbox), track_key, conf)
            self._record_item(
                track_key=track_key,
                plate_text=label,
                display_text=label,
                state_name=cname,
                category=cname,
                valid_format=True,
                confidence=conf,
                reads=reads,
                in_zone=in_zone,
                source_name=source_name,
                source_type=source_type,
                video_time=video_time,
                crop_url=crop_url,
            )
        return annotated

    def _publish_frame(self, frame: np.ndarray) -> None:
        # Scale down only the encoded stream image for fast browser delivery
        display = frame
        if self.max_width and frame.shape[1] > self.max_width:
            scale = self.max_width / frame.shape[1]
            display = cv2.resize(
                frame,
                (self.max_width, max(1, int(frame.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if not ok:
            return
        with self._frame_cond:
            self._latest_jpeg = buf.tobytes()
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _process_image_item(self, item: PlaylistItem) -> None:
        try:
            mode = self.pipeline_mode
            self.ensure_models(mode)
            frame = read_image_any(item.source_uri)
            if frame is None:
                raise RuntimeError(f"Could not read image: {item.name}")
            h, w = frame.shape[:2]

            t0 = time.perf_counter()
            if mode == "carperson":
                annotated = self._process_carperson_frame(
                    frame, False, source_name=item.name, source_type="image", video_time="00:00"
                )
            else:
                annotated = self._process_alpr_image(frame, item.name)
                if mode == "combined":
                    annotated = self._process_carperson_frame(
                        frame, False, source_name=item.name, source_type="image",
                        video_time="00:00", canvas=annotated,
                    )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._state_lock:
                self.video_width, self.video_height = w, h
                self.source_fps = 1.0
                self.progress = 1.0
                self.latency_ms = round(dt_ms, 1)
                self.processing_fps = round(1000.0 / max(1.0, dt_ms), 1)
            self._publish_frame(annotated)
            with self._state_lock:
                self.status = "completed"
                self.is_playing = False
                self.status_message = f"Image processed ({len(self._items)} detections)"
        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.is_playing = False
                self.status_message = str(exc)

    def _open_capture(self, item: PlaylistItem) -> cv2.VideoCapture:
        if item.source_type == "youtube":
            # YouTube's servers sometimes refuse a connection once and accept the next one,
            # so ask for a fresh stream address and try again a few times.
            cap = None
            for attempt in range(4):
                if cap is not None:
                    cap.release()
                    time.sleep(1.5)
                cap = cv2.VideoCapture(resolve_youtube_stream(item.source_uri))
                if cap.isOpened():
                    break
            return cap
        if item.source_type == "stream" and item.source_uri.isdigit():
            return cv2.VideoCapture(int(item.source_uri))
        return cv2.VideoCapture(item.source_uri)

    def _run_video_loop(self, item: PlaylistItem) -> None:
        cap: cv2.VideoCapture | None = None
        try:
            mode = self.pipeline_mode
            self.ensure_models(mode)
            cap = self._open_capture(item)
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open source: {item.display_uri}")

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if src_fps <= 1.0 or src_fps > 120.0:
                src_fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            is_live = item.source_type in ("stream", "youtube") and total_frames <= 0

            from ultralytics.engine.results import Boxes

            plate_bt = build_tracker(
                tracker_settings(
                    config.PLATE_CONFIDENCE,
                    config.PLATE_TRACK_LOW_CONFIDENCE,
                    # The tracker only sees every frame_step-th frame, so 2 s is fewer of them.
                    max(1, round(config.TRACK_BUFFER_SECONDS * src_fps / max(1, self.frame_step))),
                    config.PLATE_MATCH_THRESHOLD,
                    False,
                )
            )
            plate_tracks: dict[int, AsyncPlateTrack] = {}
            last_visible_ids: list[int] = []

            with self._state_lock:
                self.source_fps = round(src_fps, 1)
                self.total_time_sec = (total_frames / src_fps) if total_frames > 0 else 0.0
                self.status = "playing"
                self.status_message = f"Monitoring {item.name}"

            frame_idx = 0
            stream_start = time.time()

            while not self._stop_event.is_set():
                with self._state_lock:
                    seek_frac = self._seek_fraction
                    self._seek_fraction = None
                    playing = self.is_playing
                    speed = self.playback_speed
                    step = self.frame_step

                if seek_frac is not None and total_frames > 0:
                    target_frame = int(seek_frac * max(1, total_frames - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                    frame_idx = target_frame
                    ok, frame = cap.read()
                    if ok:
                        self._update_res(frame)
                        cur_sec = frame_idx / src_fps
                        annotated, last_visible_ids = self._step_video_frame(
                            frame, frame_idx, mode, item, cur_sec, plate_bt, plate_tracks, last_visible_ids, True
                        )
                        self._publish_frame(annotated)
                        with self._state_lock:
                            self.current_time_sec = cur_sec
                            self.progress = frame_idx / max(1, total_frames)

                if not playing:
                    self._harvest_async_ocr(plate_tracks, item.name, item.source_type)
                    time.sleep(0.05)
                    continue

                loop_t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    # Wait briefly for any in-flight OCR before marking complete
                    for t in plate_tracks.values():
                        if t.pending_future is not None:
                            try:
                                t.pending_future.result(timeout=2.0)
                            except Exception:
                                pass
                    self._harvest_async_ocr(plate_tracks, item.name, item.source_type)
                    with self._state_lock:
                        self.status = "completed"
                        self.is_playing = False
                        self.progress = 1.0 if total_frames > 0 else 0.0
                        self.status_message = f"Finished {item.name}"
                    break

                frame_idx += 1
                self._update_res(frame)
                cur_sec = (time.time() - stream_start) if is_live else (frame_idx / src_fps)
                prog = 0.0 if is_live else min(1.0, frame_idx / max(1, total_frames))

                run_det = frame_idx == 1 or (frame_idx % step == 0)
                t0 = time.perf_counter()
                annotated, last_visible_ids = self._step_video_frame(
                    frame, frame_idx, mode, item, cur_sec, plate_bt, plate_tracks, last_visible_ids, run_det
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._publish_frame(annotated)

                elapsed = time.perf_counter() - loop_t0
                target_dt = (1.0 / src_fps) / speed
                if not is_live and elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

                total_dt = max(0.001, time.perf_counter() - loop_t0)
                with self._state_lock:
                    self.current_time_sec = cur_sec
                    self.progress = prog
                    if run_det:
                        self.latency_ms = round(dt_ms, 1)
                    self.processing_fps = round(1.0 / total_dt, 1)

        except Exception as exc:
            with self._state_lock:
                self.status = "error"
                self.is_playing = False
                self.status_message = str(exc)
        finally:
            if cap is not None:
                cap.release()

    def _step_video_frame(
        self,
        raw_frame: np.ndarray,
        frame_idx: int,
        mode: str,
        item: PlaylistItem,
        cur_sec: float,
        plate_bt: Any,
        plate_tracks: dict[int, AsyncPlateTrack],
        last_visible_ids: list[int],
        run_det: bool,
    ) -> tuple[np.ndarray, list[int]]:
        vtime = format_seconds(cur_sec)
        # Work on max_width display resolution for fast drawing & detection,
        # while scaling bounding boxes back to raw_frame for razor-sharp OCR crops.
        rw = raw_frame.shape[1]
        if self.max_width and rw > self.max_width:
            disp_scale = self.max_width / rw
            frame = cv2.resize(
                raw_frame,
                (self.max_width, max(1, int(raw_frame.shape[0] * disp_scale))),
                interpolation=cv2.INTER_AREA,
            )
            scale_to_raw = rw / self.max_width
        else:
            frame = raw_frame
            scale_to_raw = 1.0

        if mode == "carperson":
            if run_det:
                return (
                    self._process_carperson_frame(
                        frame, True, source_name=item.name, source_type=item.source_type, video_time=vtime
                    ),
                    last_visible_ids,
                )
            return self._draw_zone_overlay(frame.copy()), last_visible_ids

        from ultralytics.engine.results import Boxes

        self._harvest_async_ocr(plate_tracks, item.name, item.source_type)
        annotated = self._draw_zone_overlay(frame.copy())
        h, w = annotated.shape[:2]
        rh, rw_full = raw_frame.shape[:2]

        if run_det:
            vehicle_boxes = self._detect_vehicles_fast(frame) if self.vehicle_gated else None
            found = self._detect_plates_fast(frame, config.PLATE_TRACK_LOW_CONFIDENCE, vehicle_boxes)
            data = np.array([[*b, c, 0] for b, c in found], dtype=np.float32).reshape(-1, 6)
            rows = plate_bt.update(Boxes(data, frame.shape[:2]).numpy(), frame)
            visible_ids: list[int] = []
            for r in rows:
                pid = int(r[4])
                box = tuple(int(v) for v in r[:4])
                conf = float(r[5])
                raw_det_box, raw_conf = found[int(r[7])]
                in_zone = self._point_in_zone((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, w, h)
                if self.zone_filter_only and not in_zone:
                    continue

                t = plate_tracks.get(pid)
                if t is None:
                    t = plate_tracks[pid] = AsyncPlateTrack(plate_id=pid, box=box, confidence=conf)
                t.box = box
                t.confidence = conf
                t.in_zone = in_zone
                t.video_time = vtime

                full_box = (
                    max(0, int(raw_det_box[0] * scale_to_raw)),
                    max(0, int(raw_det_box[1] * scale_to_raw)),
                    min(rw_full, int(raw_det_box[2] * scale_to_raw)),
                    min(rh, int(raw_det_box[3] * scale_to_raw)),
                )
                q_score = crop_quality(raw_frame[full_box[1]:full_box[3], full_box[0]:full_box[2]])
                new_crop = self._save_crop(raw_frame, full_box, f"P{pid}", max(q_score, raw_conf))
                if new_crop:
                    t.crop_url = new_crop

                if raw_conf >= self.plate_conf:
                    self._submit_ocr_if_needed(raw_frame, scale_to_raw, frame_idx, t, raw_det_box)
                    self._submit_verify_if_needed(raw_frame, frame_idx, t, full_box)

                self._record_plate_track(t, item.name, item.source_type)
                visible_ids.append(pid)
            last_visible_ids = visible_ids

        # Draw tracked plate boxes on every frame (including intermediate frames)
        for pid in last_visible_ids:
            t = plate_tracks.get(pid)
            if t is None:
                continue
            summary = t.voter.summary()
            raw_text = summary.text or summary.candidate or ""
            valid = summary.status == "Read"
            display = format_plate_display(raw_text) if raw_text else f"VERIFYING #{pid}"
            color = self._tier_color(t.verification, valid)
            if not t.in_zone:
                color = (120, 130, 145)
            self._draw_label(annotated, t.box, display, color)

        if mode == "combined" and run_det:
            annotated = self._process_carperson_frame(
                frame, True, source_name=item.name, source_type=item.source_type,
                video_time=vtime, canvas=annotated,
            )
        return annotated, last_visible_ids

    def _update_res(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        with self._state_lock:
            self.video_width = w
            self.video_height = h

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_cond:
            return self._latest_jpeg

    def iter_mjpeg_frames(self):
        last_seq = -1
        while not self._shutting_down:
            with self._frame_cond:
                if (self._latest_jpeg is None or self._frame_seq == last_seq) and not self._shutting_down:
                    self._frame_cond.wait(timeout=0.5)
                if self._shutting_down:
                    break
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq
            if jpeg is not None:
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            items = list(self._items.values())
            if self.pipeline_mode == "carperson":
                # No plates here: every card is one tracked car or person.
                detected_count = unique_count = len(items)
                valid_pct = 100.0 if items else 0.0
                verified_count = 0
            else:
                # Only plates count as plates (cars/persons in combined mode do not), and
                # "unique plates" are distinct CONFIRMED texts: never a guess.
                plates = [i for i in items if i.category == "Plate"]
                confirmed = [i for i in plates if i.valid_format and i.plate_text]
                detected_count = len(plates)
                unique_count = len({i.plate_text for i in confirmed})
                valid_pct = round(len(confirmed) / len(plates) * 100, 1) if plates else 0.0
                verified_count = len({i.plate_text for i in plates if i.verification == "verified"})

            latest = (
                self._items[self._latest_key].to_dict()
                if self._latest_key and self._latest_key in self._items
                else None
            )
            recent = [
                self._items[k].to_dict()
                for k in self._recent_order[:5]
                if k in self._items
            ]
            return {
                "status": self.status,
                "status_message": self.status_message,
                "is_playing": self.is_playing,
                "playback_speed": self.playback_speed,
                "has_frame": self._latest_jpeg is not None,
                "frame_seq": self._frame_seq,
                "device_label": self.device_label,
                "ocr_errors": self._ocr_errors,
                "last_ocr_error": self.last_ocr_error,
                "verification": {
                    "enabled": self.verify_plates and not self._verify_failed,
                    "failed": self._verify_failed,
                },
                "models_loaded": self.models_loaded,
                "model_error": self.model_error,
                "pipeline_mode": self.pipeline_mode,
                "active_source": self.active_item.to_dict() if self.active_item else None,
                "video": {
                    "width": self.video_width,
                    "height": self.video_height,
                    "source_fps": self.source_fps,
                    "processing_fps": self.processing_fps,
                    "latency_ms": self.latency_ms,
                    "current_time": format_seconds(self.current_time_sec),
                    "total_time": format_seconds(self.total_time_sec),
                    "progress": round(self.progress, 4),
                },
                "kpis": {
                    "plates_detected": detected_count,
                    "unique_plates": unique_count,
                    "total_reads": self._total_reads,
                    "valid_pct": valid_pct,
                    "verified_plates": verified_count,
                },
                "latest_detection": latest,
                "recent_detections": recent,
                "playlist": [p.to_dict() for p in self.playlist],
                "zone": {
                    "points": self.zone_points,
                    "active": len(self.zone_points) >= 3,
                    "zone_filter_only": self.zone_filter_only,
                },
                "settings": {
                    "pipeline_mode": self.pipeline_mode,
                    "conf_threshold": self.conf_threshold,
                    "plate_conf": self.plate_conf,
                    "frame_step": self.frame_step,
                    "max_width": self.max_width,
                    "zone_filter_only": self.zone_filter_only,
                    "verify_plates": self.verify_plates,
                },
            }
