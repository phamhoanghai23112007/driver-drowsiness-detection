"""
config.py
---------
Mọi ngưỡng và hằng số của hệ thống nằm ở MỘT chỗ.

Trước đây EAR dùng 0.20 ở ear_calculator, 0.20 ở perclos, 0.22 ở alert level
và 0.22 trong tài liệu, nên cùng một frame có thể vừa "mở" vừa "nhắm".

Hai loại ngưỡng:
  - *_RATIO: tỷ lệ so với mắt mở bình thường CỦA CHÍNH tài xế (sau calibration).
  - *_SEC  : thời lượng tính bằng giây, không bao giờ đếm bằng số frame
             (webcam thật dao động 15-30 FPS nên đếm frame sẽ sai thời gian).
"""

# ── Landmark của MediaPipe Face Mesh ─────────────────────────────────────────
LEFT_EYE = [362, 385, 387, 263, 373, 380]    # p1..p6
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_CORNERS = (61, 291)
MOUTH_VERTICAL = [(81, 178), (13, 14), (311, 402)]
NOSE_TIP, CHIN = 1, 152
LEFT_EYE_OUTER, RIGHT_EYE_OUTER = 263, 33

# ── Calibration theo tài xế ──────────────────────────────────────────────────
CALIBRATION_SEC = 60.0          # tài xế nhìn đường bình thường trong 60s đầu
CALIBRATION_MIN_SAMPLES = 100   # ít hơn thì chưa đủ tin cậy, dùng DEFAULT_BASELINE
# Trung vị trên video tỉnh táo của 23 người trong UTA-RLDD (trích bằng chính detector này), chỉ dùng khi chưa calibrate xong
DEFAULT_BASELINE = {"ear": 0.276, "mar": 0.011, "pitch": 20.2, "yaw": -1.1, "roll": -1.6}

# ── Mắt ──────────────────────────────────────────────────────────────────────
# Tỷ lệ = EAR hiện tại / EAR mở mắt bình thường của tài xế. Hai mức khác nhau:
#   BLINK  : mí mắt hạ nhanh rồi lên, dùng để đếm chớp mắt.
#   CLOSED : mắt nhắm THẬT (khép khoảng 80% trở lên), dùng cho microsleep và PERCLOS.
# Khoảng 0.4-0.7 là nhìn xuống hoặc lim dim: mắt vẫn mở, không được báo động.
# Mỗi cặp là (ngưỡng nhắm, ngưỡng mở lại); khoảng hở giữa hai số chống nhiễu.
# Chọn trên nhãn người gán của Eyeblink8 (scripts/eval_eyeblink8.py).
BLINK_CLOSE, BLINK_OPEN = 0.55, 0.63
CLOSED_CLOSE, CLOSED_OPEN = 0.40, 0.50
DROOP_RATIO = 0.70              # mí mắt sụp một phần: chỉ là feature, không báo động

LONG_BLINK_SEC = 0.5            # nhắm 0.5-1s: người tỉnh thỉnh thoảng cũng có
MICROSLEEP_SEC = 1.0            # nhắm liên tục >= 1s: báo động ngay
MAX_GAP_SEC = 0.5               # mất tín hiệu lâu hơn thế này thì không nối sự kiện

# ── PERCLOS ──────────────────────────────────────────────────────────────────
PERCLOS_WINDOW_SEC = 60.0
PERCLOS_MIN_FILL_SEC = 30.0     # chưa đủ 30s dữ liệu thì trả về None, không trả số ảo
PERCLOS_WARNING = 15.0          # %
PERCLOS_DANGER = 30.0           # %

# ── Ngáp ─────────────────────────────────────────────────────────────────────
YAWN_MAR = 0.60
YAWN_MIN_SEC = 1.5

# ── Đầu ──────────────────────────────────────────────────────────────────────
HEAD_DOWN_DEG = 15.0            # lệch XUỐNG so với tư thế lái đã calibrate
HEAD_DOWN_SEC = 2.0
NO_FACE_WARNING_SEC = 2.0       # không thấy mặt là một CẢNH BÁO, không phải "OK"

# ── Model trạng thái buồn ngủ ────────────────────────────────────────────────
MODEL_FPS = 5.0                 # model chạy trên tín hiệu 5 Hz như lúc train
WINDOW_SEC = 60.0
WINDOW_STRIDE_SEC = 15.0
