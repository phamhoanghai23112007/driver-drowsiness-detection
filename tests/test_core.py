"""
Test phần lõi bằng dữ liệu giả lập, không cần camera hay MediaPipe.

    python -m pytest tests -q

Mỗi test ở nhóm "hồi quy" ứng với một lỗi có thật trong bản cũ.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config as C                                                   # noqa: E402
from src.detection import alert_system as A                                   # noqa: E402
from src.detection.events import (DriverCalibrator, EyeClosureTracker, Perclos,  # noqa: E402
                                  SustainedCondition)
from src.feature_extraction.geometry import eye_aspect_ratio, head_angles     # noqa: E402
from src.feature_extraction.window_features import (FEATURE_NAMES,            # noqa: E402
                                                    closure_episodes, window_features)
from src.inference.pipeline import DrowsinessPipeline                          # noqa: E402


def make_face(ear=0.28, pitch_shift=0.0, mouth=0.02, cx=320.0, cy=240.0, iod=100.0):
    """Khuôn mặt tối thiểu có đúng các landmark mà hệ thống dùng."""
    lm = np.zeros((478, 3), np.float32)
    for idx, x0 in ((C.RIGHT_EYE, cx - iod / 2), (C.LEFT_EYE, cx + iod / 2)):
        w = 30.0
        inner = 1 if idx is C.RIGHT_EYE else -1        # khóe trong hướng vào giữa mặt
        half = ear * w / 2
        lm[idx[0], :2] = (x0, cy) if inner == 1 else (x0 - w, cy)
        lm[idx[3], :2] = (x0 + w, cy) if inner == 1 else (x0, cy)
        a = lm[idx[0], 0]
        for up, down, f in ((idx[1], idx[5], 0.33), (idx[2], idx[4], 0.67)):
            lm[up, :2], lm[down, :2] = (a + f * w, cy - half), (a + f * w, cy + half)
    lm[C.NOSE_TIP, :2] = (cx, cy + 45 + pitch_shift)
    lm[C.CHIN, :2] = (cx, cy + 130)
    lm[C.MOUTH_CORNERS[0], :2], lm[C.MOUTH_CORNERS[1], :2] = (cx - 25, cy + 80), (cx + 25, cy + 80)
    gap = mouth * 50 / 2
    for a_, b_ in C.MOUTH_VERTICAL:
        lm[a_, :2], lm[b_, :2] = (cx, cy + 80 - gap / 2), (cx, cy + 80 + gap / 2)
    return lm


def run(pipe, segments, fps=30.0, t0=0.0):
    """segments: [(giây, hàm trả landmark hoặc None)]. Trả về list trạng thái."""
    out, i = [], 0
    for sec, fn in segments:
        for _ in range(int(round(sec * fps))):
            out.append(pipe.step(t0 + i / fps, fn()))
            i += 1
    return out


OPEN, SHUT = lambda: make_face(0.28), lambda: make_face(0.03)
BASE = {"ear": 0.28, "mar": 0.02, "pitch": head_angles(make_face())[0], "yaw": 0.0, "roll": 0.0}


# ── Hình học ─────────────────────────────────────────────────────────────────

def test_ear_matches_definition_and_ignores_scale():
    lm = make_face(0.28)
    assert eye_aspect_ratio(lm, C.LEFT_EYE) == pytest.approx(0.28, abs=1e-3)
    assert eye_aspect_ratio(lm * 0.3, C.LEFT_EYE) == pytest.approx(0.28, abs=1e-3)


def test_pitch_grows_when_head_goes_down_and_not_when_up():
    neutral = head_angles(make_face())[0]
    assert head_angles(make_face(pitch_shift=15))[0] > neutral + 5
    assert head_angles(make_face(pitch_shift=-15))[0] < neutral - 5


def test_angles_invariant_to_rolling_the_image():
    lm = make_face()
    a = np.radians(20)
    rot = lm.copy()
    rot[:, :2] = lm[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    p0, y0, r0 = head_angles(lm)
    p1, y1, r1 = head_angles(rot)
    assert p1 == pytest.approx(p0, abs=0.1) and y1 == pytest.approx(y0, abs=0.1)
    assert r1 - r0 == pytest.approx(20, abs=0.1)


# ── Hồi quy: các lỗi của bản cũ ──────────────────────────────────────────────

def test_perclos_does_not_report_before_enough_data():
    """Bản cũ: frame đầu tiên nhắm mắt -> PERCLOS = 100%."""
    p = Perclos()
    assert p.update(0.0, True) is None
    vals = [p.update(i / 30, i % 10 == 0) for i in range(1, 60 * 30)]
    assert vals[28 * 30] is None
    assert vals[-1] == pytest.approx(10.0, abs=0.5)


@pytest.mark.parametrize("fps", [12, 30, 60])
def test_closure_duration_is_seconds_not_frames(fps):
    """Bản cũ đếm frame với FPS giả định, webcam chạy chậm là sai thời lượng."""
    tr, ev = EyeClosureTracker(), None
    for i in range(4 * fps):
        t = i / fps
        ev = tr.update(t, 0.1 if 1.0 <= t < 2.2 else 1.0)["event"] or ev
    assert ev[1] == pytest.approx(1.2, abs=1.5 / fps)


def test_losing_the_face_is_not_ok():
    """Bản cũ trả mức OK khi không thấy mặt, đúng lúc tài xế gục xuống."""
    s = run(DrowsinessPipeline(baseline=BASE), [(3, OPEN), (3, lambda: None)])
    assert s[-1]["level"] >= A.WARNING


def test_eyes_close_then_face_lost_is_critical():
    s = run(DrowsinessPipeline(baseline=BASE), [(3, OPEN), (0.5, SHUT), (3, lambda: None)])
    assert s[-1]["level"] == A.CRITICAL


def test_looking_down_is_not_a_microsleep():
    """Bản cũ (EAR < 0.20) coi mắt híp/nhìn xuống là nhắm."""
    s = run(DrowsinessPipeline(baseline=BASE), [(3, OPEN), (5, lambda: make_face(0.16)), (1, OPEN)])
    assert max(x["level"] for x in s) == A.OK and s[-1]["microsleeps"] == 0


def test_head_up_does_not_count_as_nodding():
    """Bản cũ dùng abs(pitch)."""
    up = run(DrowsinessPipeline(baseline=BASE), [(4, lambda: make_face(pitch_shift=-25))])
    down = run(DrowsinessPipeline(baseline=BASE), [(4, lambda: make_face(pitch_shift=40))])
    assert not any(x["head_down"] for x in up) and down[-1]["head_down"]


# ── Microsleep và cảnh báo ───────────────────────────────────────────────────

def test_microsleep_alarm_fires_within_about_one_second():
    s = run(DrowsinessPipeline(baseline=BASE), [(5, OPEN), (2, SHUT), (1, OPEN)])
    first = next(x["t"] for x in s if x["level"] == A.CRITICAL)
    assert 5.95 <= first <= 6.1
    assert s[-1]["microsleeps"] == 1


def test_normal_blinks_never_alarm():
    seg = [(3.0, OPEN), (0.15, SHUT)] * 25
    s = run(DrowsinessPipeline(baseline=BASE), seg + [(1, OPEN)])
    assert max(x["level"] for x in s) == A.OK
    assert s[-1]["blinks"] == 25


def test_noise_at_threshold_does_not_split_one_closure():
    t = np.arange(0, 3, 1 / 30)
    ratio = np.where((t > 1) & (t < 2.5), 0.38 + 0.05 * (np.arange(len(t)) % 2), 1.0)
    assert len(closure_episodes(t, ratio, C.CLOSED_CLOSE, C.CLOSED_OPEN)) == 1


def test_alert_level_holds_then_drops():
    a = A.AlertSystem(hold=2.0)
    assert a.update(0.0, A.CRITICAL, "x")[0] == A.CRITICAL
    assert a.update(1.0, A.OK, "")[0] == A.CRITICAL
    assert a.update(2.5, A.OK, "")[0] == A.OK


def test_sustained_condition_counts_once():
    s = SustainedCondition(1.5)
    states = [s.update(i / 30, 30 <= i < 120) for i in range(200)]
    assert s.count == 1 and states[110] and not states[60]


# ── Calibration và feature ───────────────────────────────────────────────────

def test_calibration_learns_small_eyes():
    """Người có EAR nền 0.21: bản cũ coi họ gần như luôn sắp nhắm mắt."""
    c = DriverCalibrator(10)
    for i in range(330):
        c.update(i / 30, {"ear": 0.21 if i % 60 else 0.02, "mar": 0, "pitch": 20, "yaw": 0, "roll": 0})
    assert c.done and c.baseline["ear"] == pytest.approx(0.21, abs=0.005)


def test_calibration_waits_when_no_face():
    c = DriverCalibrator(5)
    for i in range(300):
        c.update(i / 30, None)
    assert not c.done


def test_window_features_shape_and_missing_data():
    t = np.arange(0, 60, 0.2)
    sig = {"t": t, "ear": np.full(300, 0.28), "mar": np.full(300, 0.02),
           "pitch": np.full(300, 20.0), "yaw": np.zeros(300), "roll": np.zeros(300)}
    base = {"ear": 0.28, "mar": 0.02, "pitch": 20.0, "yaw": 0.0, "roll": 0.0}
    sig["ear"][100:110] = 0.05                                    # một lần nhắm 2 giây
    f = dict(zip(FEATURE_NAMES, window_features(sig, base)))
    assert f["perclos"] == pytest.approx(100 * 10 / 300, abs=0.01)
    assert f["closure_max_sec"] == pytest.approx(2.0, abs=0.21)
    sig["ear"][:200] = np.nan
    assert window_features(sig, base) is None


def test_pipeline_calls_model_only_after_calibration_and_full_window():
    class Fake:
        threshold, calls = 0.5, []

        def predict(self, f):
            assert np.isfinite(f).all() and len(f) == len(FEATURE_NAMES)
            self.calls.append(1)
            return 0.9
    m = Fake()
    s = run(DrowsinessPipeline(m, calibration_sec=10), [(80, OPEN)], fps=10)
    first = next(x["t"] for x in s if x["drowsy_prob"] is not None)
    assert 68 <= first <= 72
    assert s[-1]["level"] == A.WARNING                            # model chỉ được phép nhắc nhẹ


def test_beep_is_valid_wav():
    import io
    import wave
    with wave.open(io.BytesIO(A.beep(880, 0.2))) as w:
        assert w.getframerate() == 22050 and w.getnframes() == 4410
