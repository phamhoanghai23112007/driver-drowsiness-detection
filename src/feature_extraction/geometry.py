"""
geometry.py
-----------
Các phép đo hình học trên khuôn mặt: EAR, MAR, góc đầu.

Tất cả nhận mảng landmark (478, 2 hoặc 3) tính bằng PIXEL, kiểu FLOAT.
Không làm tròn về số nguyên: ở webcam 640x480 mắt chỉ cao khoảng 7 px, làm tròn
khiến EAR sai trung vị 3%, 5% số frame sai trên 8% (đo trên Eyeblink8).
"""

import numpy as np

from src import config as C


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def eye_aspect_ratio(lm: np.ndarray, idx: list) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|), Soukupova & Cech (2016)."""
    p1, p2, p3, p4, p5, p6 = (lm[i] for i in idx)
    width = _dist(p1, p4)
    if width < 1e-6:
        return float("nan")
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * width)


def mouth_aspect_ratio(lm: np.ndarray) -> float:
    """Độ mở miệng: trung bình 3 khoảng dọc của môi trong chia bề rộng miệng, nhân 2."""
    width = _dist(lm[C.MOUTH_CORNERS[0]], lm[C.MOUTH_CORNERS[1]])
    if width < 1e-6:
        return float("nan")
    opening = np.mean([_dist(lm[a], lm[b]) for a, b in C.MOUTH_VERTICAL])
    return 2.0 * float(opening) / width


def head_angles(lm: np.ndarray) -> tuple:
    """
    (pitch, yaw, roll) dạng độ, suy ra từ tỷ lệ khuôn mặt, không cần camera matrix.

    Đây là chỉ số tương đối, KHÔNG phải góc Euler thật: mỗi người có giá trị nền
    riêng nên luôn phải so với baseline đã calibrate. pitch TĂNG khi cúi đầu.

    Lý do bỏ solvePnP: code cũ đưa góc về [-90, 90] rồi lấy abs(), nên ngẩng đầu
    cũng bị tính là gật; và focal length giả định làm góc phụ thuộc độ phân giải.
    """
    left, right = lm[C.LEFT_EYE_OUTER][:2], lm[C.RIGHT_EYE_OUTER][:2]
    axis = left - right
    iod = float(np.hypot(*axis))            # khoảng cách hai khóe mắt ngoài
    if iod < 1e-6:
        return float("nan"), float("nan"), float("nan")
    x_axis = axis / iod
    y_axis = np.array([-x_axis[1], x_axis[0]])   # vuông góc với đường mắt, hướng xuống
    mid = (left + right) / 2.0
    nose = lm[C.NOSE_TIP][:2] - mid
    chin = lm[C.CHIN][:2] - mid

    nose_x, nose_y = nose @ x_axis / iod, nose @ y_axis / iod
    chin_y = chin @ y_axis / iod

    roll = np.degrees(np.arctan2(axis[1], axis[0]))
    yaw = np.degrees(np.arctan2(nose_x, 1.0))
    pitch = np.degrees(np.arctan2(nose_y, chin_y - nose_y + 1e-6))
    return float(pitch), float(yaw), float(roll)


def frame_signals(lm: np.ndarray) -> dict:
    """Toàn bộ tín hiệu của một frame. Dùng chung cho train và chạy live."""
    ear_l = eye_aspect_ratio(lm, C.LEFT_EYE)
    ear_r = eye_aspect_ratio(lm, C.RIGHT_EYE)
    pitch, yaw, roll = head_angles(lm)
    return {"ear_left": ear_l, "ear_right": ear_r, "ear": (ear_l + ear_r) / 2.0,
            "mar": mouth_aspect_ratio(lm), "pitch": pitch, "yaw": yaw, "roll": roll}
