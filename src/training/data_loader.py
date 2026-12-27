"""
data_loader.py
--------------
Đọc tín hiệu theo frame của UTA-RLDD (60 người, 3 trạng thái, 5 fold chính thức)
và cắt thành cửa sổ 60 giây.

Nguyên tắc chống rò rỉ dữ liệu:
  1. Chia theo NGƯỜI (fold chính thức của dataset: 12 người mỗi fold), không theo
     video, càng không theo cửa sổ.
  2. Baseline chỉ lấy từ đoạn đầu của MỘT video tham chiếu, và đoạn đó bị loại khỏi
     tập đánh giá. Không dùng thống kê của toàn bộ video vì khi lái xe thật ta
     không biết trước tương lai.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.feature_extraction.window_features import (FEATURE_NAMES, compute_baseline,
                                                    window_features)

SIGNALS = ["ear", "mar", "pitch", "yaw", "roll"]
LABELS = {0: "alert", 5: "low_vigilant", 10: "drowsy"}


def load_videos(frames_dir) -> list:
    """Mỗi video -> dict(pid, fold, label, t, ear, mar, pitch, yaw, roll)."""
    videos = []
    for f in sorted(Path(frames_dir).glob("P*_L*.csv")):
        d = pd.read_csv(f)
        v = {"pid": int(d.participant.iloc[0]), "fold": int(d.fold.iloc[0]),
             "label": int(d.label.iloc[0]), "t": d.t_sec.to_numpy(float)}
        for s in SIGNALS:
            v[s] = d[s].to_numpy(float)
        videos.append(v)
    if not videos:
        raise FileNotFoundError(f"Không có file P*_L*.csv trong {frames_dir}. "
                                "Chạy: python scripts/download_data.py")
    return videos


def _slice(v: dict, t0: float, t1: float) -> dict:
    m = (v["t"] >= t0) & (v["t"] < t1)
    return {k: v[k][m] for k in ["t"] + SIGNALS}


def get_baseline(videos_of_driver: dict, v: dict, scheme: str, population: dict) -> dict:
    """
    Các cách calibrate được so sánh trong nghiên cứu:
      none      : dùng một baseline chung cho mọi người (không cá nhân hóa)
      alert_ref : 60s đầu của video TỈNH TÁO (đúng kịch bản "vừa lên xe")
      lv_ref    : 60s đầu của video low-vigilant. Đây là ĐỐI CHỨNG: cả alert lẫn
                  drowsy đều bị so với một video quay lần khác, nên không thể ăn gian
                  bằng cách nhận ra "cùng video với baseline".
      drowsy_ref: 60s đầu của video BUỒN NGỦ. Đối chứng thứ hai: nếu calibrate sai
                  trạng thái mà điểm vẫn cao thì điểm đó không đến từ sinh lý.
      self      : 60s đầu của chính video đó (không cần biết trạng thái)
    """
    ref = {"none": None, "alert_ref": videos_of_driver.get(0),
           "lv_ref": videos_of_driver.get(5), "drowsy_ref": videos_of_driver.get(10),
           "self": v}[scheme]
    if ref is None:
        return population
    return compute_baseline(_slice(ref, 0, C.CALIBRATION_SEC))


def population_baseline(videos: list) -> dict:
    """Baseline chung: trung vị của các video tỉnh táo trong chính bộ data này."""
    alert = [v for v in videos if v["label"] == 0]
    return {s: float(np.median([np.nanmedian(v[s]) for v in alert])) for s in SIGNALS}


def make_windows(videos: list, scheme: str = "alert_ref", win: float = C.WINDOW_SEC,
                 stride: float = C.WINDOW_STRIDE_SEC) -> pd.DataFrame:
    """Bảng cửa sổ: pid, fold, label, t0 + FEATURE_NAMES."""
    by_pid = {}
    for v in videos:
        by_pid.setdefault(v["pid"], {})[v["label"]] = v
    rows, population = [], population_baseline(videos)
    for v in videos:
        base = get_baseline(by_pid[v["pid"]], v, scheme, population)
        # Luôn bỏ 60s đầu của MỌI video, để mọi cách calibrate được so trên cùng tập
        t0 = C.CALIBRATION_SEC
        while t0 + win <= v["t"][-1] + 1e-6:
            f = window_features(_slice(v, t0, t0 + win), base)
            if f is not None:
                rows.append([v["pid"], v["fold"], v["label"], t0, *f])
            t0 += stride
    return pd.DataFrame(rows, columns=["pid", "fold", "label", "t0"] + FEATURE_NAMES)


def make_sequences(videos: list, scheme: str = "alert_ref", win: float = C.WINDOW_SEC,
                   stride: float = C.WINDOW_STRIDE_SEC) -> tuple:
    """
    Chuỗi tín hiệu thô đã chuẩn hóa theo tài xế cho LSTM: (N, win*5, 5) + metadata.
    Nội suy về lưới đều 5 Hz vì FPS mỗi video hơi khác nhau.
    """
    by_pid = {}
    for v in videos:
        by_pid.setdefault(v["pid"], {})[v["label"]] = v
    n = int(win * C.MODEL_FPS)
    X, meta, population = [], [], population_baseline(videos)
    for v in videos:
        b = get_baseline(by_pid[v["pid"]], v, scheme, population)
        t0 = C.CALIBRATION_SEC
        while t0 + win <= v["t"][-1] + 1e-6:
            s = _slice(v, t0, t0 + win)
            ok = np.isfinite(s["ear"])
            if ok.mean() >= 0.5:
                grid = t0 + np.arange(n) / C.MODEL_FPS
                cols = [np.interp(grid, s["t"][ok], s[k][ok]) for k in SIGNALS]
                cols = [cols[0] / b["ear"], cols[1], (cols[2] - b["pitch"]) / 10.0,
                        (cols[3] - b["yaw"]) / 10.0, (cols[4] - b["roll"]) / 10.0]
                X.append(np.stack(cols, axis=1))
                meta.append([v["pid"], v["fold"], v["label"], t0])
            t0 += stride
    return np.asarray(X, np.float32), pd.DataFrame(meta, columns=["pid", "fold", "label", "t0"])
