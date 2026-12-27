"""
run_demo.py
-----------
    python run_demo.py                                   # webcam, có âm báo
    python run_demo.py --save-profile me.json            # lưu calibration của bạn
    python run_demo.py --profile me.json                 # lần sau khỏi calibrate lại
    python run_demo.py --source data/raw/test1.mov       # chạy trên file
    python run_demo.py --source x.mp4 --no-display --save-csv out.csv --save-video out.mp4

Trong lúc calibrate, hãy ngồi tư thế lái và nhìn thẳng như đang nhìn đường.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config as C                                        # noqa: E402
from src.detection.alert_system import LEVEL_NAMES                 # noqa: E402
from src.inference.video_processor import VideoProcessor           # noqa: E402
from src.models.drowsiness_model import load_model                 # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", "-s", default="0", help="số webcam hoặc đường dẫn video")
    ap.add_argument("--calibrate", type=float, default=C.CALIBRATION_SEC, help="số giây calibrate")
    ap.add_argument("--profile", help="file baseline đã lưu, bỏ qua calibrate")
    ap.add_argument("--save-profile", help="lưu baseline sau khi calibrate")
    ap.add_argument("--save-csv")
    ap.add_argument("--save-video")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--mute", action="store_true", help="tắt âm báo")
    ap.add_argument("--no-model", action="store_true", help="chỉ dùng luật, không dùng model")
    a = ap.parse_args()

    source = int(a.source) if a.source.isdigit() else Path(a.source)
    if isinstance(source, Path) and not source.exists():
        sys.exit(f"Không tìm thấy file: {source}")
    baseline = json.loads(Path(a.profile).read_text()) if a.profile else None
    model = None if a.no_model else load_model()

    try:
        vp = VideoProcessor(source, model, a.calibrate, baseline,
                            sound=isinstance(source, int) and not a.mute)
    except RuntimeError as e:
        sys.exit(f"{e}\nNếu dùng webcam trên Mac: System Settings > Privacy & Security > Camera, "
                 "bật quyền cho Terminal.")
    df = vp.run(a.save_csv, a.save_video, display=not a.no_display)

    cal = vp.pipeline.calibrator
    if a.save_profile:
        if cal.done:
            Path(a.save_profile).write_text(json.dumps(cal.baseline, indent=2))
            print(f"Đã lưu calibration: {a.save_profile}")
        else:
            print("Chưa calibrate xong nên không lưu profile.")
    if df.empty:
        return
    last, sec = df.iloc[-1], df.t.iloc[-1]
    print(f"\nThời lượng {sec:.0f}s | thấy mặt {df.face.mean():.0%} | "
          f"xử lý trung vị {df.latency_ms.median():.0f} ms/frame")
    print(f"Chớp mắt {last.blinks} | microsleep {last.microsleeps} | ngáp {last.yawns}")
    for level, share in df.level.value_counts(normalize=True).sort_index().items():
        print(f"  {LEVEL_NAMES[level]:9s}{share:6.1%}")
    # Gộp các frame liên tiếp có cùng loại cảnh báo thành một đợt
    kind = df.level.astype(str) + df.reason.str.replace(r"[\d.]+", "", regex=True)
    for _, g in df.groupby((kind != kind.shift()).cumsum()):
        if g.level.iloc[0] > 0:
            print(f"  {g.t.iloc[0]:6.1f}s -> {g.t.iloc[-1]:6.1f}s  "
                  f"{LEVEL_NAMES[g.level.iloc[0]]:9s}{g.reason.iloc[-1]}")


if __name__ == "__main__":
    main()
