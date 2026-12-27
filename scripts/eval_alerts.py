"""
eval_alerts.py
--------------
Chạy TOÀN BỘ hệ thống cảnh báo (đúng class dùng trong demo) và đếm cảnh báo.

  1. Eyeblink8: 40 phút người TỈNH ngồi máy tính. Mọi báo động CRITICAL đều là nhầm.
  2. UTA-RLDD: người lạ, mỗi người một phiên tỉnh và một phiên buồn ngủ thật (~10 phút).
     Ngưỡng của hệ thống KHÔNG được chỉnh trên data này.
  3. Video tự quay của bạn: 3 video tỉnh, 3 giả buồn ngủ, 3 giả microsleep.

    python scripts/eval_eyeblink8.py --extract     # tạo tín hiệu Eyeblink8 trước
    python scripts/eval_alerts.py --own data/raw
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detection.alert_system import CRITICAL, DANGER, WARNING          # noqa: E402
from src.feature_extraction.window_features import compute_baseline       # noqa: E402
from src.inference.pipeline import DrowsinessPipeline                      # noqa: E402
from src.models.drowsiness_model import load_model                         # noqa: E402

EXT = ROOT / "data/external"
KEYS = ("ear_left", "ear_right", "ear", "mar", "pitch", "yaw", "roll")


def replay(t, sig, model, baseline=None) -> pd.DataFrame:
    pipe = DrowsinessPipeline(model, baseline=baseline)
    out = []
    for i, ti in enumerate(t):
        s = {k: float(sig[k][i]) for k in KEYS}
        out.append(pipe.step_signals(float(ti), s if np.isfinite(s["ear"]) else None))
    return pd.DataFrame(out)


def old_rule(t, ear) -> int:
    """Luật CRITICAL của bản cũ: EAR < 0.20 liên tục 0.5 giây, chung cho mọi người."""
    from src.detection.events import EyeClosureTracker
    tr, was, n = EyeClosureTracker(0.20, 0.20), False, 0
    for ti, e in zip(t, ear):
        on = tr.update(float(ti), e)["closed_sec"] >= 0.5
        n += on and not was
        was = on
    return n


def rldd_sessions(frames: Path, model) -> dict:
    from src.training.data_loader import load_videos
    rows = []
    for v in load_videos(frames):
        sig = {**{k: v[k] for k in ("ear", "mar", "pitch", "yaw", "roll")},
               "ear_left": v["ear"], "ear_right": v["ear"]}
        d = replay(v["t"], sig, model)
        rows.append({"pid": v["pid"], "label": v["label"], "hours": v["t"][-1] / 3600,
                     "critical": count(d, CRITICAL), "danger": count(d, DANGER),
                     "old": old_rule(v["t"], v["ear"])})
    r = pd.DataFrame(rows)
    out = {"note": "tín hiệu 5 Hz; những người có file video nhỏ nhất được tải trước"}
    for lab, name in ((0, "alert"), (10, "drowsy")):
        g = r[r.label == lab]
        out[name] = {"sessions": len(g), "hours": round(float(g.hours.sum()), 2),
                     "sessions_with_critical": int((g.critical > 0).sum()),
                     "critical_per_hour": round(float(g.critical.sum() / g.hours.sum()), 1),
                     "old_rule_sessions_with_critical": int((g.old > 0).sum()),
                     "old_rule_critical_per_hour": round(float(g.old.sum() / g.hours.sum()), 1),
                     "critical_by_person": {int(p): int(c) for p, c in zip(g.pid, g.critical)}}
    return out


def count(d: pd.DataFrame, level: int) -> int:
    """Số đợt bắt đầu mức cảnh báo này."""
    on = (d.level == level).astype(int).to_numpy()
    return int((np.diff(np.r_[0, on]) == 1).sum())


def video_signals(path: Path, cache: Path) -> tuple:
    import cv2
    from src.feature_extraction.face_detector import FaceDetector
    from src.feature_extraction.geometry import frame_signals
    f = cache / f"{path.stem}.npz"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        cap, rows = cv2.VideoCapture(str(path)), []
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        with FaceDetector() as det:
            while (r := cap.read())[0]:
                face = det.process(r[1], len(rows) / fps)
                rows.append(dict.fromkeys(KEYS, np.nan) if face is None else frame_signals(face.landmarks))
        np.savez_compressed(f, fps=fps, **{k: np.array([x[k] for x in rows], np.float32) for k in KEYS})
    z = np.load(f)
    return np.arange(len(z["ear"])) / float(z["fps"]), {k: z[k] for k in KEYS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eyeblink8", default=str(EXT / "eyeblink8"))
    ap.add_argument("--signals", default=str(EXT / "eyeblink8_signals"))
    ap.add_argument("--rldd", default=str(EXT / "rldd_frames"))
    ap.add_argument("--own", default=str(ROOT / "data/raw"))
    ap.add_argument("--cache", default=str(EXT / "own_signals"))
    ap.add_argument("--out", default=str(ROOT / "reports/alerts.json"))
    a = ap.parse_args()
    model, res = load_model(), {}

    tot, sec, first, old = {WARNING: 0, DANGER: 0, CRITICAL: 0}, 0.0, [], 0
    for tag in sorted(Path(a.eyeblink8).rglob("*.tag")):
        f = Path(a.signals) / f"{tag.parent.name}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ts = np.loadtxt(tag.with_suffix(".txt"))[:len(z["ear"]), 1]
        d = replay(ts - ts[0], z, model)
        sec += d.t.iloc[-1]
        old += old_rule(ts, z["ear"])
        for lv in tot:
            tot[lv] += count(d, lv)
        first += [f"video {tag.parent.name} @ {r.t:.0f}s: {r.reason}" for _, r in
                  d[(d.level >= WARNING) & (d.level != d.level.shift())].iterrows()]
    if sec:
        res["awake_eyeblink8"] = {"minutes": round(sec / 60, 1), "warning": tot[WARNING],
                                  "danger": tot[DANGER], "critical": tot[CRITICAL],
                                  "critical_per_hour": round(tot[CRITICAL] / sec * 3600, 1),
                                  "old_rule_critical": old,
                                  "old_rule_critical_per_hour": round(old / sec * 3600, 1),
                                  "episodes": first}

    if any(Path(a.rldd).glob("P*_L*.csv")):
        res["strangers_rldd"] = rldd_sessions(Path(a.rldd), model)

    vids = {p.stem: video_signals(p, Path(a.cache)) for p in sorted(Path(a.own).glob("*_0*.mp4"))}
    alert = [s for n, (_, s) in vids.items() if n.startswith("alert")]
    if alert:
        base = compute_baseline({k: np.concatenate([s[k] for s in alert]) for k in KEYS})
        res["own_videos"] = {"note": "baseline lấy từ 3 video alert; nhãn là tên file (diễn)"}
        for n, (t, s) in vids.items():
            d = replay(t, s, model, base)
            res["own_videos"][n] = {
                "seconds": round(float(t[-1])), "microsleeps": int(d.microsleeps.iloc[-1]),
                "blinks": int(d.blinks.iloc[-1]), "yawns": int(d.yawns.iloc[-1]),
                "critical": count(d, CRITICAL), "danger": count(d, DANGER), "warning": count(d, WARNING),
                "eyes_closed_pct": round(100 * float((d.ear_ratio < 0.4).mean()), 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
