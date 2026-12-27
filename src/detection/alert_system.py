"""
alert_system.py
---------------
Gộp mọi tín hiệu thành MỘT mức cảnh báo kèm LÝ DO, và phát âm thanh.

Nguyên tắc:
  - Mức CRITICAL chỉ đến từ sự kiện đo trực tiếp (mắt đang nhắm >= 1s), không đến
    từ model. Model buồn ngủ chưa đủ chính xác để hú còi vào mặt người lái.
  - Mức hạ xuống phải chờ HOLD_SEC, để cảnh báo không nhấp nháy.
"""

import io
import wave

import numpy as np

from src import config as C

OK, WARNING, DANGER, CRITICAL = 0, 1, 2, 3
LEVEL_NAMES = {OK: "OK", WARNING: "WARNING", DANGER: "DANGER", CRITICAL: "CRITICAL"}
HOLD_SEC = 2.0
LONG_BLINKS_WARNING = 3             # số lần nhắm 0.5-1s trong 60 giây


def raw_level(closed_sec: float, perclos, microsleeps: int, long_blinks: int, drowsy_prob,
              threshold: float, yawning: bool, head_down: bool, no_face_sec: float,
              closed_before_lost: bool = False) -> tuple:
    """(mức, lý do) từ trạng thái hiện tại, chưa xét giữ mức."""
    if closed_sec >= C.MICROSLEEP_SEC:
        return CRITICAL, f"Eyes closed {closed_sec:.1f}s"
    if no_face_sec >= C.NO_FACE_WARNING_SEC and closed_before_lost:
        return CRITICAL, "Face lost while eyes closed"
    if perclos is not None and perclos >= C.PERCLOS_DANGER:
        return DANGER, f"PERCLOS {perclos:.0f}%"
    if microsleeps >= 1:
        return DANGER, "Recent microsleep, take a break"
    if head_down:
        return DANGER, "Head down"
    if no_face_sec >= C.NO_FACE_WARNING_SEC:
        return WARNING, "Driver not visible"
    if long_blinks >= LONG_BLINKS_WARNING:
        return WARNING, f"{long_blinks} long blinks in 60s"
    if drowsy_prob is not None and drowsy_prob >= threshold:
        return WARNING, f"Drowsy pattern (p={drowsy_prob:.2f})"
    if perclos is not None and perclos >= C.PERCLOS_WARNING:
        return WARNING, f"PERCLOS {perclos:.0f}%"
    if yawning:
        return WARNING, "Yawning"
    return OK, ""


class AlertSystem:
    def __init__(self, hold: float = HOLD_SEC):
        self.hold = hold
        self.level, self.reason, self._since = OK, "", -np.inf

    def update(self, t: float, level: int, reason: str) -> tuple:
        if level >= self.level or t - self._since >= self.hold:
            self.level, self.reason, self._since = level, reason, t
        return self.level, self.reason


def beep(freq: float, sec: float, rate: int = 22050) -> bytes:
    """Sinh âm báo dạng WAV trong bộ nhớ, không cần file âm thanh kèm theo."""
    t = np.arange(int(sec * rate)) / rate
    env = np.minimum(1.0, np.minimum(t, sec - t) / 0.01)       # tránh tiếng "tách"
    pcm = (np.sin(2 * np.pi * freq * t) * env * 0.6 * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class SoundPlayer:
    """Phát âm theo mức. Không có loa/pygame thì im lặng chứ không làm sập chương trình."""
    PERIOD = {WARNING: 10.0, DANGER: 3.0, CRITICAL: 0.6}
    TONES = {WARNING: (660, 0.15), DANGER: (880, 0.3), CRITICAL: (1200, 0.5)}

    def __init__(self, enabled: bool = True):
        self._sounds, self._last, self._level = {}, -np.inf, OK
        if not enabled:
            return
        try:
            import pygame
            pygame.mixer.init(frequency=22050, size=-16, channels=1)
            self._sounds = {k: pygame.mixer.Sound(file=io.BytesIO(beep(*v)))
                            for k, v in self.TONES.items()}
        except Exception as e:                                  # noqa: BLE001
            print(f"[Sound] Không phát được âm thanh: {e}")

    def update(self, t: float, level: int) -> bool:
        """Trả True nếu vừa phát. Mức tăng thì phát ngay, giữ nguyên thì theo chu kỳ."""
        play = level > OK and (level > self._level or t - self._last >= self.PERIOD[level])
        self._level = level
        if play:
            self._last = t
            if level in self._sounds:
                self._sounds[level].play()
        return play
