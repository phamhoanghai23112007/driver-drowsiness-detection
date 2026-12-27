"""
pipeline.py
-----------
Bộ não của hệ thống: nhận landmark + thời gian, trả về trạng thái tài xế.
Không đụng tới camera, cửa sổ hay âm thanh, nên test được bằng dữ liệu giả lập.

    landmark -> tín hiệu -> calibration -> nhắm mắt / PERCLOS / ngáp / cúi đầu
                                        -> model 60 giây (mỗi 5 giây)
                                        -> mức cảnh báo + lý do
"""

from collections import deque

import numpy as np

from src import config as C
from src.detection import alert_system as A
from src.detection.events import (DriverCalibrator, EyeClosureTracker, Perclos,
                                  SustainedCondition)
from src.feature_extraction.geometry import frame_signals
from src.feature_extraction.window_features import window_features

SIGNALS = ("ear", "mar", "pitch", "yaw", "roll")
MODEL_EVERY_SEC = 5.0


class DrowsinessPipeline:
    """
    baseline: baseline đã lưu từ lần trước của cùng tài xế (bỏ qua bước calibrate).
    """

    def __init__(self, model=None, calibration_sec: float = C.CALIBRATION_SEC, baseline=None):
        self.model = model
        self.calibrator = DriverCalibrator(calibration_sec, baseline)
        self.eyes = EyeClosureTracker()                              # nhắm thật
        self.lids = EyeClosureTracker(C.BLINK_CLOSE, C.BLINK_OPEN)   # chớp mắt
        self.blinks = self.microsleeps = 0
        self.perclos = Perclos()
        self.yawn = SustainedCondition(C.YAWN_MIN_SEC)
        self.head = SustainedCondition(C.HEAD_DOWN_SEC)
        self.alerts = A.AlertSystem()
        self.recent = deque()                    # (thời điểm mở mắt, thời lượng nhắm) trong 60s
        self.drowsy_prob = None
        self._buf = deque()                      # tín hiệu 5 Hz của 60 giây gần nhất
        self._next_sample = -np.inf
        self._next_model = -np.inf
        self._last_face = None
        self._closed_at_loss = False

    def step(self, t: float, landmarks) -> dict:
        """landmarks: mảng (478, 3) pixel hoặc None nếu không thấy mặt."""
        return self.step_signals(t, None if landmarks is None else frame_signals(landmarks))

    def step_signals(self, t: float, sig) -> dict:
        """Như step() nhưng nhận tín hiệu đã tính sẵn, để chấm lại nhanh trên data đã lưu."""
        if sig is not None and not np.isfinite(sig["ear"]):
            sig = None
        self.calibrator.update(t, sig)
        base = self.calibrator.baseline
        ratio = None if sig is None else sig["ear"] / base["ear"]

        eye = self.eyes.update(t, ratio)
        lid = self.lids.update(t, ratio)
        if lid["event"] and lid["event"][1] < C.LONG_BLINK_SEC:
            self.blinks += 1
        if eye["event"] and eye["event"][1] >= C.LONG_BLINK_SEC:
            self.recent.append((t, eye["event"][1]))
            self.microsleeps += eye["event"][1] >= C.MICROSLEEP_SEC
        while self.recent and self.recent[0][0] < t - 60.0:
            self.recent.popleft()
        n_micro = sum(d >= C.MICROSLEEP_SEC for _, d in self.recent)

        closed = None if ratio is None else ratio < C.CLOSED_CLOSE
        perclos = self.perclos.update(t, closed)
        yawning = self.yawn.update(t, sig is not None and sig["mar"] > C.YAWN_MAR)
        head_down = self.head.update(
            t, sig is not None and self.calibrator.done
            and sig["pitch"] - base["pitch"] > C.HEAD_DOWN_DEG)

        if sig is not None:
            self._last_face = t
            self._closed_at_loss = eye["closed_sec"] >= 0.3
        elif self._last_face is None:
            self._last_face = t
        no_face = 0.0 if sig is not None else t - self._last_face

        self._update_model(t, sig)
        threshold = getattr(self.model, "threshold", 0.5)
        level, reason = A.raw_level(eye["closed_sec"], perclos, n_micro,
                                    len(self.recent) - n_micro, self.drowsy_prob, threshold, yawning, head_down,
                                    no_face, self._closed_at_loss)
        level, reason = self.alerts.update(t, level, reason)

        return {
            "t": t, "face": sig is not None, **(sig or dict.fromkeys(
                ("ear_left", "ear_right", "ear", "mar", "pitch", "yaw", "roll"))),
            "ear_ratio": ratio, "closed_sec": eye["closed_sec"],
            "blinks": self.blinks, "microsleeps": self.microsleeps,
            "perclos": perclos, "yawning": yawning, "yawns": self.yawn.count,
            "head_down": head_down, "drowsy_prob": self.drowsy_prob,
            "calibration": self.calibrator.progress(t), "level": level, "reason": reason,
        }

    def _update_model(self, t: float, sig) -> None:
        """Lấy mẫu 5 Hz như lúc train; chỉ chấm khi đã calibrate xong VÀ đủ 60 giây."""
        if t >= self._next_sample:
            self._next_sample = max(self._next_sample + 1.0 / C.MODEL_FPS, t)
            row = [np.nan] * len(SIGNALS) if sig is None else [sig[k] for k in SIGNALS]
            self._buf.append((t, *row))
            while self._buf[0][0] < t - C.WINDOW_SEC:
                self._buf.popleft()
        if self.model is None or not self.calibrator.done or t < self._next_model:
            return
        if self._buf[-1][0] - self._buf[0][0] < C.WINDOW_SEC - 1.0:
            return
        # Cửa sổ đầu tiên không được chồng lên đoạn calibration (giống protocol lúc train)
        if self._buf[0][0] < self.calibrator.ready_at - 0.5:
            return
        self._next_model = t + MODEL_EVERY_SEC
        arr = np.array(self._buf)
        window = {"t": arr[:, 0], **{k: arr[:, i + 1] for i, k in enumerate(SIGNALS)}}
        feats = window_features(window, self.calibrator.baseline)
        self.drowsy_prob = None if feats is None else self.model.predict(feats)
