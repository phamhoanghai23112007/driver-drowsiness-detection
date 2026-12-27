"""
extract_rldd.py
---------------
Trích tín hiệu từ video GỐC của UTA-RLDD bằng chính FaceDetector của project này.

    python scripts/extract_rldd.py --out data/external/rldd_frames
    python scripts/extract_rldd.py --labels 0 10 --workers 4

Tại sao không dùng bộ feature trích sẵn của người khác?
  Vì phiên bản MediaPipe khác nhau cho EAR khác nhau. Đã đối chiếu: trên cùng một video
  buồn ngủ, bộ công khai thấy mắt nhắm 0% thời gian, detector này thấy 2.5%. Train
  trên bộ đó rồi chạy bằng code này thì model lệch mà không báo lỗi gì.

Video được tải lẻ từng file từ Google Drive chính thức của tác giả (đọc thẳng trong
file zip 12 GB, không tải cả zip), trích xong thì xóa. Dừng giữa chừng chạy lại được.
Cần: ffmpeg, pip install remotezip.
"""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from multiprocessing import Process, Queue
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# File zip trong folder công khai của tác giả: https://sites.google.com/view/utarldd/home
ZIPS = {
    "Fold1_part1": "16x8afSOwfbdGAjUbfRFvwGj1ie8Lf5Do", "Fold1_part2": "1qPoJ06jeznytP_BGJ25hxdQy7eYTTjyk",
    "Fold2_part1": "12uVMVLv_kRXzQb4QDdru9RK3G9hzfpPQ", "Fold2_part2": "1nYGUpqE3x5ZeRLgDeMlUN4K_ccPjM2pe",
    "Fold3_part1": "1-JhE5TfkNyr4UbQk6PSkkpI7z-SChkWS", "Fold3_part2": "1LZU5KfJkFMj2pIkGwb3RjHDazoUfxSYQ",
    "Fold4_part1": "1IYKdrjvawf90bG_cfeoWA4rZSymllFbD", "Fold4_part2": "1zJlASBwABBgVSULQLiia0R_Eqar8_B3D",
    "Fold5_part1": "16w30wEgcAbaUr4gx9o4sl_2TbIunD5yA", "Fold5_part2": "1loOQE1-hoNM5dIOjXHI2Ss5NjjoPZcX6",
}
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
FPS = 5.0


def zip_url(name: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={ZIPS[name]}&export=download&confirm=t"


def list_videos(cache: Path) -> list:
    """(zip, đường dẫn trong zip, pid, fold, nhãn, phần, số byte)."""
    if cache.exists():
        return json.loads(cache.read_text())
    from remotezip import RemoteZip
    out = []
    for name in ZIPS:
        with RemoteZip(zip_url(name)) as z:
            for i in z.infolist():
                if i.filename.lower().endswith(VIDEO_EXT):
                    pid, stem = i.filename.split("/")[-2], Path(i.filename).stem
                    label, _, part = stem.partition("_")
                    out.append([name, i.filename, int(pid), int(name[4]), int(label),
                                int(part or 0), i.compress_size])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


class QuotaExceeded(RuntimeError):
    """Google Drive hết hạn mức tải trong ngày cho file này."""


def download(name: str, member: str, dst: Path, tries: int = 4) -> None:
    from remotezip import RangeNotSupported, RemoteZip
    for k in range(tries):
        try:
            with RemoteZip(zip_url(name)) as z, z.open(member) as s, open(dst, "wb") as d:
                shutil.copyfileobj(s, d, 1 << 20)
            return
        except RangeNotSupported as e:
            # Drive trả trang HTML "Quota exceeded" thay vì dữ liệu. Thử dồn dập không ích gì.
            raise QuotaExceeded(name) from e
        except Exception as e:                                   # noqa: BLE001
            print(f"  tải lại {member} ({type(e).__name__})", flush=True)
            time.sleep(min(20 * 2 ** k, 300))                    # Drive hay giới hạn tạm thời
    raise RuntimeError(f"Không tải được {member}")


def video_size(path: Path, max_width: int) -> tuple:
    """Kích thước sau khi xoay theo metadata và thu nhỏ."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Không đọc được {path}")
    h, w = fr.shape[:2]
    if w > max_width:
        h, w = int(h * max_width / w), max_width
    return w // 2 * 2, h // 2 * 2


def signals_of(path: Path, fps: float = FPS, max_width: int = 960) -> list:
    """[(t, ear_left, ear_right, ear, mar, pitch, yaw, roll) hoặc (t, NaN...)]."""
    from src.feature_extraction.face_detector import FaceDetector
    from src.feature_extraction.geometry import frame_signals
    w, h = video_size(path, max_width)
    # skip_frame noref: bỏ giải mã các frame B không ai tham chiếu, nhanh hơn ~35%.
    # Ta chỉ cần 5 trong 30 frame mỗi giây nên frame được chọn lệch tối đa vài chục ms.
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-skip_frame", "noref", "-i", str(path), "-an", "-vf",
           f"fps={fps},scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    rows, i = [], 0
    with FaceDetector() as det, subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3) as p:
        while len(buf := p.stdout.read(w * h * 3)) == w * h * 3:
            t = i / fps
            face = det.process(np.frombuffer(buf, np.uint8).reshape(h, w, 3), t)
            s = None if face is None else frame_signals(face.landmarks)
            rows.append([round(t, 3)] + ([np.nan] * 7 if s is None else [round(v, 5) for v in s.values()]))
            i += 1
    return rows


def worker(tasks: Queue, done: Queue) -> None:
    import pandas as pd
    os.environ.setdefault("GLOG_minloglevel", "2")
    while (job := tasks.get()) is not None:
        parts, (pid, fold, label), out = job
        try:
            rows, offset = [], 0.0
            for p in parts:                                      # vài video bị tách 10_1, 10_2
                r = signals_of(Path(p))
                rows += [[a[0] + offset] + a[1:] for a in r]
                offset = rows[-1][0] + 1.0 / FPS
            d = pd.DataFrame(rows, columns=["t_sec", "ear_l", "ear_r", "ear", "mar", "pitch", "yaw", "roll"])
            d.insert(0, "label", label)
            d.insert(0, "fold", fold)
            d.insert(0, "participant", pid)
            d.to_csv(str(out) + ".part", index=False)
            os.replace(str(out) + ".part", out)
            done.put(f"P{pid:02d}_L{label}: {len(d)} mẫu, có mặt {d.ear.notna().mean():.1%}")
        except Exception as e:                                   # noqa: BLE001
            done.put(f"LỖI P{pid:02d}_L{label}: {e!r}")
        finally:
            for p in parts:
                Path(p).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data/external/rldd_frames"))
    ap.add_argument("--tmp", default=str(ROOT / "data/external/_rldd_tmp"))
    ap.add_argument("--labels", nargs="*", type=int, default=[0, 10, 5])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--downloads", type=int, default=2, help="số video tải song song")
    a = ap.parse_args()
    out, tmp = Path(a.out), Path(a.tmp)
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    jobs = {}
    for name, member, pid, fold, label, part, size in list_videos(out.parent / "rldd_index.json"):
        jobs.setdefault((pid, fold, label), []).append((part, name, member, size))
    size_of = lambda pid: sum(x[3] for (p, _, lb), v in jobs.items() if p == pid and lb in (0, 10) for x in v)  # noqa: E731
    order = sorted((k for k in jobs if k[2] in a.labels),
                   key=lambda k: (a.labels.index(k[2]) // 2, size_of(k[0]), k))
    todo = [k for k in order if not (out / f"P{k[0]:02d}_L{k[2]}.csv").exists()]
    print(f"{len(todo)} video cần trích ({len(order) - len(todo)} đã xong)", flush=True)

    tasks, done = Queue(maxsize=a.workers + 1), Queue()
    procs = [Process(target=worker, args=(tasks, done), daemon=True) for _ in range(a.workers)]
    for p in procs:
        p.start()
    pending = queue.Queue()
    for k in todo:
        pending.put(k)
    blocked = set()                                              # zip đã hết hạn mức hôm nay

    def fetch():
        while True:
            try:
                k = pending.get_nowait()
            except queue.Empty:
                return
            pid, _, label = k
            parts = []
            if any(x[1] in blocked for x in jobs[k]):
                done.put(f"HOÃN P{pid:02d}_L{label}: Drive hết hạn mức")
                continue
            try:
                for part, name, member, _ in sorted(jobs[k]):
                    dst = tmp / f"P{pid:02d}_L{label}_{part}{Path(member).suffix}"
                    download(name, member, dst)
                    parts.append(str(dst))
                tasks.put((parts, k, out / f"P{pid:02d}_L{label}.csv"))
            except QuotaExceeded as e:
                blocked.add(str(e))
                done.put(f"HOÃN P{pid:02d}_L{label}: Drive hết hạn mức cho {e}")
            except Exception as e:                               # noqa: BLE001
                done.put(f"LỖI P{pid:02d}_L{label}: {e}")

    threads = [threading.Thread(target=fetch, daemon=True) for _ in range(a.downloads)]
    for th in threads:
        th.start()
    t0 = time.time()
    for i in range(1, len(todo) + 1):
        print(f"[{i}/{len(todo)} {(time.time() - t0) / 60:.0f} phút] {done.get()}", flush=True)
    for _ in procs:
        tasks.put(None)
    if blocked:
        print("\nGoogle Drive đã hết hạn mức tải (có thể tới 24 giờ). "
              "Chạy lại đúng lệnh này sau, các video đã xong sẽ được bỏ qua.")


if __name__ == "__main__":
    main()
