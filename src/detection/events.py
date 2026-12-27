"""
events.py
---------
Các bộ phát hiện sự kiện chạy theo từng frame, dùng THỜI GIAN THẬT.

Microsleep là một SỰ KIỆN đo được trực tiếp (mắt nhắm liên tục bao lâu), không phải
một lớp để mạng nơ-ron đoán. Phát hiện bằng luật thì phản ứng tức thì, giải thích
được, và kiểm chứng được với nhãn người gán (xem scripts/eval_eyeblink8.py).
"""

from collections import deque

import numpy as np

from src import config as C
from src.feature_extraction.window_features import compute_baseline


class DriverCalibrator:
    """Thu tín hiệu trong CALIBRATION_SEC đầu rồi chốt baseline của tài xế."""

    def __init__(self, duration: float = C.CALIBRATION_SEC, baseline: dict = None):
        self.duration = duration
        self.t0 = None
        self.done = baseline is not None
        self.ready_at = -np.inf if self.done else np.inf       # thời điểm calibrate xong
        self.baseline = dict(baseline or C.DEFAULT_BASELINE)
        self._buf = {k: [] for k in ("ear", "mar", "pitch", "yaw", "roll")}

    def update(self, t: float, sig: dict) -> None:
        """sig=None khi không thấy mặt: thời gian vẫn trôi nhưng không lấy mẫu."""
        if self.done:
            return
        if self.t0 is None:
            self.t0 = t
        if sig is not None:
            for k in self._buf:
                self._buf[k].append(sig[k])
        n = len(self._buf["ear"])
        if n >= 15:                                   # tạm dùng ngay, chính xác dần
            self.baseline = compute_baseline(self._buf)
        if t - self.t0 >= self.duration and n >= C.CALIBRATION_MIN_SAMPLES:
            self.done, self.ready_at = True, t

    def progress(self, t: float) -> float:
        if self.done:
            return 1.0
        return 0.0 if self.t0 is None else min((t - self.t0) / self.duration, 0.99)


class EyeClosureTracker:
    """
    Máy trạng thái nhắm/mở mắt trên EAR đã chia cho baseline.

    update() trả về:
      closed_sec : đang nhắm liên tục bao lâu (0 nếu đang mở)
      event      : (thời điểm bắt đầu, thời lượng) khi một lần nhắm vừa kết thúc
    """

    def __init__(self, close: float = C.CLOSED_CLOSE, open_: float = C.CLOSED_OPEN):
        self.close, self.open = close, open_
        self.start = None
        self.last_closed = None

    def _finish(self, end: float):
        event = (self.start, end - self.start)
        self.start = self.last_closed = None
        return event

    def update(self, t: float, ratio) -> dict:
        event = None
        if ratio is None or not np.isfinite(ratio):
            # Mất mặt: chờ tối đa MAX_GAP_SEC. Đang nhắm mà mất mặt (gục đầu) thì
            # vẫn giữ trạng thái nhắm trong khoảng chờ này.
            if self.start is not None and t - self.last_closed > C.MAX_GAP_SEC:
                event = self._finish(self.last_closed)
        elif self.start is None:
            if ratio < self.close:
                self.start = self.last_closed = t
        else:
            if t - self.last_closed > C.MAX_GAP_SEC:
                event = self._finish(self.last_closed)
                if ratio < self.close:
                    self.start = self.last_closed = t
            elif ratio > self.open:
                event = self._finish(t)
            else:
                self.last_closed = t
        closed = 0.0 if self.start is None else t - self.start
        return {"closed_sec": closed, "event": event}


class Perclos:
    """% thời gian nhắm mắt trong cửa sổ trượt, tính theo thời gian chứ không theo frame."""

    def __init__(self, window: float = C.PERCLOS_WINDOW_SEC, min_fill: float = C.PERCLOS_MIN_FILL_SEC):
        self.window, self.min_fill = window, min_fill
        self._buf = deque()                 # (t, dt, closed)
        self._closed = self._total = 0.0
        self._prev = None

    def update(self, t: float, closed) -> float:
        """closed=None khi mất mặt. Trả None cho tới khi có đủ min_fill giây dữ liệu."""
        dt = 0.0 if self._prev is None else min(t - self._prev, C.MAX_GAP_SEC)
        self._prev = t
        if closed is not None:
            self._buf.append((t, dt, bool(closed)))
            self._total += dt
            self._closed += dt * bool(closed)
        while self._buf and self._buf[0][0] < t - self.window:
            _, d, c = self._buf.popleft()
            self._total -= d
            self._closed -= d * c
        if self._total < self.min_fill:
            return None
        return 100.0 * max(self._closed, 0.0) / self._total


class SustainedCondition:
    """Đúng khi một điều kiện giữ liên tục đủ lâu. Dùng cho ngáp và cúi đầu."""

    def __init__(self, min_sec: float):
        self.min_sec = min_sec
        self.start = None
        self.count = 0
        self._counted = False

    def update(self, t: float, condition: bool) -> bool:
        if not condition:
            self.start, self._counted = None, False
            return False
        if self.start is None:
            self.start = t
        active = t - self.start >= self.min_sec
        if active and not self._counted:
            self.count += 1
            self._counted = True
        return active
