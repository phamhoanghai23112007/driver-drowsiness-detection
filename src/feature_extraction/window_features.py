"""
window_features.py
------------------
Biến 60 giây tín hiệu (5 Hz) thành một vector feature cho model buồn ngủ.

Tại sao không đưa thẳng 30 frame (1 giây) vào LSTM như bản cũ?
  Buồn ngủ là trạng thái kéo dài hàng PHÚT. Trong một giây bất kỳ, người buồn ngủ
  đa phần vẫn mở mắt y như người tỉnh, nên nhãn "drowsy" gắn cho giây đó gần như
  là nhiễu. Thông tin nằm ở THỐNG KÊ: mắt nhắm bao lâu, bao nhiêu lần, đầu đảo ra sao.

QUAN TRỌNG: train và chạy live gọi đúng hàm này, nên không thể lệch định nghĩa.
"""

import numpy as np

from src import config as C

FEATURE_NAMES = [
    "ear_mean", "ear_std", "ear_p10",
    "perclos", "droop_frac", "closure_rate", "closure_mean_sec", "closure_max_sec", "long_closure_rate",
    "mar_mean", "mar_max", "yawn_frac",
    "pitch_shift", "pitch_std", "yaw_std", "roll_std", "head_motion",
]


def compute_baseline(sig: dict) -> dict:
    """Mức bình thường của tài xế: trung vị, nên vài lần chớp mắt không ảnh hưởng."""
    out = {}
    for key in ("ear", "mar", "pitch", "yaw", "roll"):
        v = np.asarray(sig[key], dtype=float)
        v = v[np.isfinite(v)]
        out[key] = float(np.median(v)) if v.size else C.DEFAULT_BASELINE[key]
    return out


def closure_episodes(t: np.ndarray, ratio: np.ndarray,
                     close: float = C.BLINK_CLOSE, open_: float = C.BLINK_OPEN,
                     max_gap: float = C.MAX_GAP_SEC) -> list:
    """
    Danh sách (bắt đầu, thời lượng giây) của các lần nhắm mắt, có hysteresis.
    NaN (mất mặt) dài hơn max_gap sẽ kết thúc sự kiện đang mở.
    """
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    episodes, start, last = [], None, None
    for ti, r in zip(t, ratio):
        if start is not None and ti - last > max_gap:
            episodes.append((start, last - start + dt))
            start = None
        if not np.isfinite(r):
            continue
        if start is None:
            if r < close:
                start, last = ti, ti
        elif r > open_:
            episodes.append((start, last - start + dt))
            start = None
        else:
            last = ti
    if start is not None:
        episodes.append((start, last - start + dt))
    return episodes


def window_features(sig: dict, baseline: dict, min_valid: float = 0.5):
    """
    Args:
        sig: dict các mảng cùng độ dài: t, ear, mar, pitch, yaw, roll (NaN = mất mặt).
        baseline: kết quả compute_baseline trên đoạn tỉnh táo của tài xế.
        min_valid: tỷ lệ frame có mặt tối thiểu; thấp hơn thì trả None.

    Returns:
        np.ndarray theo thứ tự FEATURE_NAMES, hoặc None nếu không đủ dữ liệu.
    """
    t = np.asarray(sig["t"], dtype=float)
    ear = np.asarray(sig["ear"], dtype=float) / max(baseline["ear"], 1e-6)
    ok = np.isfinite(ear)
    if len(t) < 10 or ok.mean() < min_valid:
        return None

    mar = np.asarray(sig["mar"], dtype=float)[ok]
    pitch = np.asarray(sig["pitch"], dtype=float)[ok] - baseline["pitch"]
    yaw = np.asarray(sig["yaw"], dtype=float)[ok] - baseline["yaw"]
    roll = np.asarray(sig["roll"], dtype=float)[ok] - baseline["roll"]
    e = ear[ok]

    dur = np.array([d for _, d in closure_episodes(t, ear)])
    minutes = max((t[-1] - t[0]) / 60.0, 1e-6)
    motion = np.sqrt(np.diff(pitch) ** 2 + np.diff(yaw) ** 2 + np.diff(roll) ** 2)

    feats = [
        e.mean(), e.std(), np.percentile(e, 10),
        100.0 * (e < C.CLOSED_CLOSE).mean(),
        100.0 * (e < C.DROOP_RATIO).mean(),
        dur.size / minutes,
        dur.mean() if dur.size else 0.0,
        dur.max() if dur.size else 0.0,
        (dur >= C.LONG_BLINK_SEC).sum() / minutes,
        mar.mean(), mar.max(), 100.0 * (mar > C.YAWN_MAR).mean(),
        pitch.mean(), pitch.std(), yaw.std(), roll.std(),
        float(np.median(motion)) if motion.size else 0.0,
    ]
    return np.asarray(feats, dtype=np.float32)
