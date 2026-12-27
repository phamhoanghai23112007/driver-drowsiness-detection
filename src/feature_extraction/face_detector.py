"""
face_detector.py
----------------
Wrapper cho MediaPipe Face Landmarker (Tasks API).

Khác bản cũ:
  - Chạy ở VIDEO mode: có tracking giữa các frame. Bản cũ chạy IMAGE mode nên
    tham số min_tracking_confidence không có tác dụng gì.
  - Giữ tọa độ pixel dạng FLOAT. Bản cũ ép về int trước khi tính EAR.
"""

import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"


def ensure_model(path: Path = MODEL_PATH) -> str:
    """Tải model (~4 MB) nếu chưa có. Ghi file tạm rồi đổi tên để không để lại file hỏng."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[FaceDetector] Đang tải model về {path}")
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        os.close(fd)
        try:
            urllib.request.urlretrieve(MODEL_URL, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return str(path)


@dataclass
class FaceResult:
    """Landmark của một khuôn mặt: (478, 3), x/y/z tính bằng pixel, float."""
    landmarks: np.ndarray


class FaceDetector:
    """
    detector.process(frame_bgr, t_sec) -> FaceResult hoặc None nếu không thấy mặt.
    t_sec là thời gian thật của frame; MediaPipe yêu cầu nó phải tăng dần.
    """

    def __init__(self, min_confidence: float = 0.5, max_width: int = 960):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        self.max_width = max_width
        self._last_ms = -1
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=min_confidence,
                min_face_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            ))

    def process(self, frame_bgr: np.ndarray, t_sec: float) -> Optional[FaceResult]:
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > self.max_width:
            small = cv2.resize(frame_bgr, (self.max_width, round(h * self.max_width / w)),
                               interpolation=cv2.INTER_AREA)
        ms = max(int(round(t_sec * 1000)), self._last_ms + 1)
        self._last_ms = ms
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, ms)
        if not result.face_landmarks:
            return None
        # Landmark chuẩn hóa [0,1] nên nhân với kích thước frame GỐC là đủ
        return FaceResult(np.array([(p.x * w, p.y * h, p.z * w)
                                    for p in result.face_landmarks[0]], dtype=np.float32))

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
