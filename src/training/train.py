"""
train.py
--------
Train model trạng thái buồn ngủ cuối cùng và xuất ONNX.

    python scripts/run_experiments.py --only deploy
    python -m src.training.train

CỔNG KIỂM ĐỊNH: chỉ xuất model nếu nó thắng PERCLOS đơn thuần trên người lạ, tức cận
dưới CI 95% của mức chênh AUC lớn hơn 0 (reports/rldd_deploy.json). Không thắng thì
demo chạy bằng luật: thêm một model không giúp gì chỉ thêm chỗ để sai.

Model được chọn bằng CV lồng nhau (scripts/run_experiments.py). Ngưỡng cảnh báo lấy từ dự đoán out-of-fold: ngưỡng thấp
nhất sao cho không quá --max-false-alarm phần cửa sổ của người TỈNH bị cảnh báo.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src import config as C
from src.feature_extraction.window_features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[2]


def to_onnx(model, path: Path) -> None:
    from skl2onnx import to_onnx as convert
    onx = convert(model, np.zeros((1, len(FEATURE_NAMES)), np.float32),
                  options={id(model): {"zipmap": False}}, target_opset=17)
    path.write_bytes(onx.SerializeToString())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", default=str(ROOT / "data/external/rldd_frames"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    ap.add_argument("--max-false-alarm", type=float, default=0.10)
    ap.add_argument("--force", action="store_true", help="xuất dù chưa qua cổng kiểm định")
    a = ap.parse_args()

    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_experiments import binary, leave_one_person_out, model_zoo, out_of_fold
    from src.training.data_loader import load_videos, make_windows

    deploy = json.loads((ROOT / "reports/rldd_deploy.json").read_text())
    gain, lo, hi = deploy["nested_minus_perclos_window_auc"]
    print(f"Model so với PERCLOS đơn thuần: AUC {gain:+.3f} (CI 95% {lo:+.3f} đến {hi:+.3f}), "
          f"{deploy['n_people']} người")
    if lo <= 0 and not a.force:
        print("KHÔNG qua cổng kiểm định: chưa có bằng chứng model tốt hơn PERCLOS. Không xuất model.")
        return
    nested = deploy["nested"]
    scheme = nested["scheme"]
    name = Counter(nested["chosen_per_fold"].values()).most_common(1)[0][0]
    d = leave_one_person_out(binary(make_windows(load_videos(a.frames), scheme)))
    print(f"Model: {name} | {len(d)} cửa sổ, {d.pid.nunique()} người")

    oof = out_of_fold(d, model_zoo()[name])
    awake, drowsy = oof[oof.y == 0].p, oof[oof.y == 1].p
    threshold = float(np.quantile(awake, 1 - a.max_false_alarm))
    print(f"Ngưỡng {threshold:.3f}: cảnh báo {np.mean(awake >= threshold):.1%} cửa sổ tỉnh, "
          f"{np.mean(drowsy >= threshold):.1%} cửa sổ buồn ngủ (người lạ)")

    model = model_zoo()[name]().fit(d[FEATURE_NAMES].to_numpy(np.float32), d.y)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    to_onnx(model, out / "drowsiness_model.onnx")
    (out / "drowsiness_model.json").write_text(json.dumps({
        "model": name, "features": FEATURE_NAMES, "threshold": round(threshold, 4),
        "window_sec": C.WINDOW_SEC, "sample_hz": C.MODEL_FPS, "calibration": scheme,
        "trained_on": f"UTA-RLDD, {d.pid.nunique()} người, {len(d)} cửa sổ",
        "oof_false_alarm_windows": round(float(np.mean(awake >= threshold)), 3),
        "oof_detected_drowsy_windows": round(float(np.mean(drowsy >= threshold)), 3),
        "nested_cv": nested["scores"],
    }, indent=2, ensure_ascii=False))

    # Kiểm tra ONNX cho kết quả giống hệt scikit-learn
    from src.models.drowsiness_model import DrowsinessModel
    m, x = DrowsinessModel(out), d[FEATURE_NAMES].to_numpy(np.float32)[::40]
    diff = np.abs([m.predict(r) for r in x] - model.predict_proba(x)[:, 1]).max()
    print(f"Lệch lớn nhất ONNX so với scikit-learn: {diff:.1e}")
    assert diff < 1e-4, "ONNX không khớp"


if __name__ == "__main__":
    main()
