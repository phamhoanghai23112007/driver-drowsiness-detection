"""
video_processor.py
------------------
Đọc webcam/video, chạy pipeline, vẽ overlay, phát âm, lưu CSV/video.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import config as C
from src.detection.alert_system import CRITICAL, DANGER, LEVEL_NAMES, OK, WARNING, SoundPlayer
from src.feature_extraction.face_detector import FaceDetector
from src.inference.pipeline import DrowsinessPipeline

COLORS = {OK: (90, 180, 60), WARNING: (0, 200, 255), DANGER: (0, 130, 255), CRITICAL: (40, 40, 230)}
WHITE, GRAY = (245, 245, 245), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class VideoProcessor:
    """
    Args:
        source: đường dẫn video hoặc số thứ tự webcam (int).
        model: DrowsinessModel hoặc None (chỉ dùng luật).
        calibration_sec: thời gian calibrate đầu buổi.
        baseline: calibration đã lưu của tài xế này (bỏ qua bước calibrate).
        sound: bật âm cảnh báo.
    """

    def __init__(self, source, model=None, calibration_sec: float = C.CALIBRATION_SEC,
                 baseline: dict = None, sound: bool = False):
        self.live = isinstance(source, int)
        self.cap = cv2.VideoCapture(source if self.live else str(source))
        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn video: {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 < fps < 240 else 30.0
        self.n_frames = 0 if self.live else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.detector = FaceDetector()
        self.pipeline = DrowsinessPipeline(model, calibration_sec, baseline)
        self.sound = SoundPlayer(enabled=sound)

    def run(self, save_csv=None, save_video=None, display: bool = True) -> pd.DataFrame:
        rows, writer, i, t_start = [], None, 0, time.perf_counter()
        for p in (save_csv, save_video):
            if p:
                Path(p).parent.mkdir(parents=True, exist_ok=True)
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                # Webcam: thời gian thật. File: thời gian theo FPS của video.
                t = time.perf_counter() - t_start if self.live else i / self.fps
                t0 = time.perf_counter()
                face = self.detector.process(frame, t)
                state = self.pipeline.step(t, None if face is None else face.landmarks)
                state["latency_ms"] = (time.perf_counter() - t0) * 1000
                rows.append(state)
                self.sound.update(t, state["level"])
                i += 1

                if display or save_video:
                    if self.live:
                        frame = cv2.flip(frame, 1)
                    draw_overlay(frame, state, None if face is None else face.landmarks, self.live)
                if save_video:
                    if writer is None:                     # kích thước lấy từ frame thật
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 self.fps, (w, h))
                    writer.write(frame)
                if display:
                    cv2.imshow("Driver drowsiness monitor (Q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        except KeyboardInterrupt:
            print("\nDừng theo yêu cầu.")
        finally:
            self.cap.release()
            self.detector.close()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
        df = pd.DataFrame(rows)
        if save_csv and len(df):
            df.to_csv(save_csv, index=False)
        return df


# ── Overlay ──────────────────────────────────────────────────────────────────
# Chỉ dùng ký tự ASCII: cv2.putText không vẽ được emoji, và OpenCV 4 không vẽ được cả dấu
# độ lẫn tiếng Việt.

def draw_overlay(img: np.ndarray, s: dict, lm=None, mirrored: bool = False) -> None:
    h, w = img.shape[:2]
    k = w / 1280.0                                    # co giãn theo độ phân giải
    color = COLORS[s["level"]]

    if lm is not None:
        pts = lm[C.LEFT_EYE + C.RIGHT_EYE, :2].copy()
        if mirrored:
            pts[:, 0] = w - 1 - pts[:, 0]
        for x, y in pts.astype(int):
            cv2.circle(img, (int(x), int(y)), max(1, round(2 * k)), color, -1, cv2.LINE_AA)

    lines = []
    if s["calibration"] < 1:
        lines.append((f"Calibrating {s['calibration'] * 100:.0f}% - look at the road", WHITE))
    lines.append((f"Eye openness   {s['ear_ratio'] * 100:.0f}%" if s["ear_ratio"] else
                  "Eye openness   --", WHITE))
    lines.append((f"PERCLOS (60s)  {s['perclos']:.0f}%" if s["perclos"] is not None else
                  "PERCLOS (60s)  collecting", WHITE))
    if s["drowsy_prob"] is not None:
        lines.append((f"Drowsy model   {s['drowsy_prob']:.2f}", WHITE))
    lines.append((f"Blinks {s['blinks']}  Microsleeps {s['microsleeps']}  Yawns {s['yawns']}", GRAY))

    pad, lh, pw = int(16 * k), int(34 * k), int(430 * k)
    ph = pad * 2 + lh * len(lines)
    roi = img[0:ph, 0:pw]
    img[0:ph, 0:pw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    for j, (text, c) in enumerate(lines):
        cv2.putText(img, text, (pad, pad + int(lh * (j + 0.7))), FONT, 0.68 * k, c,
                    max(1, round(1.4 * k)), cv2.LINE_AA)

    if s["level"] > OK:
        bh = int(70 * k)
        cv2.rectangle(img, (0, h - bh), (w, h), color, -1)
        text = f"{LEVEL_NAMES[s['level']]}: {s['reason']}"
        (tw, th), _ = cv2.getTextSize(text, FONT, 1.1 * k, max(1, round(2.4 * k)))
        fg = WHITE if s["level"] == CRITICAL else (20, 20, 20)
        cv2.putText(img, text, ((w - tw) // 2, h - (bh - th) // 2), FONT, 1.1 * k, fg,
                    max(1, round(2.4 * k)), cv2.LINE_AA)
