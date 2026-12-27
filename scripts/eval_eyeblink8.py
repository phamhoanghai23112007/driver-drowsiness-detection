"""
eval_eyeblink8.py
-----------------
Kiểm chứng bộ phát hiện nhắm mắt với NHÃN NGƯỜI GÁN từng frame (Eyeblink8, Fogelton).

    python scripts/eval_eyeblink8.py --extract        # lần đầu: chạy detector trên 8 video
    python scripts/eval_eyeblink8.py

Quy ước chấm giống tác giả dataset: một lần chớp được tính là phát hiện đúng khi
khoảng thời gian dự đoán và khoảng gán nhãn có IOU > 0.2.
Ngưỡng được chọn kiểu leave-one-video-out: video đang chấm không tham gia chọn ngưỡng.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C                                                # noqa: E402
from src.detection.events import EyeClosureTracker                         # noqa: E402

EXT = ROOT / "data/external"
KEYS = ("ear_left", "ear_right", "ear", "mar", "pitch", "yaw", "roll")


def read_annotation(tag: Path) -> tuple:
    """(blink_id -> [frame đầu, frame cuối], tập frame mắt nhắm hoàn toàn, tập frame có nhãn)."""
    blinks, closed, labelled, on = {}, set(), set(), False
    for line in tag.read_text(errors="ignore").splitlines():
        line = line.strip()
        if line == "#start":
            on = True
        elif line == "#end":
            break
        elif on and line:
            a = line.split(":")
            fid, bid = int(a[0]), int(a[1])
            labelled.add(fid)
            if a[3] == "C" or a[5] == "C":
                closed.add(fid)
            if bid >= 0:
                b = blinks.setdefault(bid, [fid, fid])
                b[0], b[1] = min(b[0], fid), max(b[1], fid)
    return blinks, closed, labelled


def extract(eb_dir: Path, out: Path) -> None:
    import cv2
    from src.feature_extraction.face_detector import FaceDetector
    from src.feature_extraction.geometry import frame_signals
    out.mkdir(parents=True, exist_ok=True)
    for avi in sorted(eb_dir.rglob("*.avi")):
        dst = out / f"{avi.parent.name}.npz"
        if dst.exists():
            continue
        cap, rows, i = cv2.VideoCapture(str(avi)), [], 0
        with FaceDetector() as det:
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                r = det.process(fr, i / 30.0)
                rows.append(dict.fromkeys(KEYS, np.nan) if r is None else frame_signals(r.landmarks))
                i += 1
        np.savez_compressed(dst, **{k: np.array([x[k] for x in rows], np.float32) for k in KEYS})
        print(f"{dst.name}: {i} frame", flush=True)


def detect(t, ratio, close, open_):
    """Chạy đúng class dùng trong sản phẩm, trả về danh sách (t bắt đầu, t kết thúc)."""
    tr, out = EyeClosureTracker(close, open_), []
    for ti, r in zip(t, ratio):
        e = tr.update(ti, r)["event"]
        if e:
            out.append((e[0], e[0] + e[1]))
    return out


def match(pred, gt, iou_min=0.2):
    used, tp = set(), 0
    for g in gt:
        best, bj = 0.0, None
        for j, p in enumerate(pred):
            if j in used:
                continue
            inter = min(g[1], p[1]) - max(g[0], p[0])
            if inter > 0:
                iou = inter / (max(g[1], p[1]) - min(g[0], p[0]))
                if iou > best:
                    best, bj = iou, j
        if best > iou_min:
            used.add(bj)
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def prf(c):
    tp, fp, fn = c
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / max(p + r, 1e-9), 3), "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(EXT / "eyeblink8"))
    ap.add_argument("--signals", default=str(EXT / "eyeblink8_signals"))
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "reports/eyeblink8.json"))
    a = ap.parse_args()
    if a.extract:
        extract(Path(a.data), Path(a.signals))

    vids = {}
    for tag in sorted(Path(a.data).rglob("*.tag")):
        s = tag.parent.name
        npz = Path(a.signals) / f"{s}.npz"
        if not npz.exists():
            continue
        ear = np.load(npz)["ear"].astype(float)
        # Mốc thời gian thật của từng frame do tác giả ghi lại: FPS không đều,
        # đúng tình huống webcam mà đếm frame sẽ sai.
        ts = np.loadtxt(tag.with_suffix(".txt"))[:len(ear), 1]
        n = min(len(ear), len(ts))
        ear, ts = ear[:n], ts[:n]
        blinks, closed, labelled = read_annotation(tag)
        gt = sorted((ts[b[0]], ts[min(b[1], n - 1)]) for b in blinks.values() if b[0] < n)
        lab = np.array(sorted(f for f in labelled if f < n))
        base = np.nanmedian(ear[ts - ts[0] < C.CALIBRATION_SEC])
        vids[s] = {"t": ts, "ear": ear, "ratio": ear / base, "base": float(base), "gt": gt,
                   "lab": lab, "closed": np.isin(lab, list(closed))}
    minutes = sum(v["t"][-1] - v["t"][0] for v in vids.values()) / 60
    total = lambda cs: np.sum(list(cs), axis=0)                            # noqa: E731

    # ── 1. Đếm chớp mắt ──────────────────────────────────────────────────────
    old = {s: match(detect(v["t"], v["ear"], 0.20, 0.20), v["gt"]) for s, v in vids.items()}
    grid = [(round(c, 2), round(c + d, 2)) for c, d in
            itertools.product(np.arange(0.40, 0.81, 0.05), (0.04, 0.08, 0.12))]
    table = {g: {s: match(detect(v["t"], v["ratio"], *g), v["gt"]) for s, v in vids.items()}
             for g in grid}
    new, picks = {}, {}
    for s in vids:
        g = max(grid, key=lambda g: prf(total(table[g][k] for k in vids if k != s))["f1"])
        picks[s], new[s] = g, table[g][s]

    # ── 2. Frame "nhắm hoàn toàn" (khép 90-100% theo người gán) ──────────────
    def frame_counts(v, x, thr):
        p, y = x[v["lab"]] < thr, v["closed"]
        return (int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()))
    thr_grid = [round(x, 2) for x in np.arange(0.20, 0.81, 0.05)]
    ft = {g: {s: frame_counts(v, v["ratio"], g) for s, v in vids.items()} for g in thr_grid}
    f_new, f_picks = {}, {}
    for s in vids:
        g = max(thr_grid, key=lambda g: prf(total(ft[g][k] for k in vids if k != s))["f1"])
        f_picks[s], f_new[s] = g, ft[g][s]

    # ── 3. Báo động nhầm: mọi người đều tỉnh, nên mỗi lần "nhắm >= 1s" đáng ngờ ─
    def long_events(key, close, open_):
        ev = [(s, st, en) for s, v in vids.items() for st, en in detect(v["t"], v[key], close, open_)
              if en - st >= C.MICROSLEEP_SEC]
        true = sum(any(min(en, g[1]) > max(st, g[0]) and g[1] - g[0] >= C.MICROSLEEP_SEC
                       for g in vids[s]["gt"]) for s, st, en in ev)
        return {"detected": len(ev), "match_annotated_ge1s": true}

    res = {
        "minutes": round(minutes, 1), "n_videos": len(vids),
        "n_blinks": sum(len(v["gt"]) for v in vids.values()),
        "blink_events": {
            "old_fixed_0.20": prf(total(old.values())),
            "calibrated_leave_one_video_out": prf(total(new.values())),
            "config_thresholds": [C.BLINK_CLOSE, C.BLINK_OPEN], "picks": picks},
        "fully_closed_frames": {
            "n_closed": int(sum(v["closed"].sum() for v in vids.values())),
            "old_fixed_0.20": prf(total(frame_counts(v, v["ear"], 0.20) for v in vids.values())),
            "calibrated_leave_one_video_out": prf(total(f_new.values())),
            "config_threshold": C.CLOSED_CLOSE, "picks": f_picks},
        "closures_ge_1s_while_awake": {
            "annotated": int(sum(g[1] - g[0] >= C.MICROSLEEP_SEC for v in vids.values() for g in v["gt"])),
            "old_fixed_0.20": long_events("ear", 0.20, 0.20),
            "new_config": long_events("ratio", C.CLOSED_CLOSE, C.CLOSED_OPEN)},
        "per_video": {s: {"baseline_ear": round(vids[s]["base"], 3), "old_f1": prf(old[s])["f1"],
                          "new_f1": prf(new[s])["f1"]} for s in vids},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
