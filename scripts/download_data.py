"""
download_data.py
----------------
Tải data công khai về data/external/ (tổng cộng khoảng 330 MB):

  Eyeblink8         : 8 video có nhãn chớp mắt từng frame. GPL-3.0, Fogelton & Benesova 2016.
  rldd_public_frames: EAR/MAR/góc đầu 5 Hz của 60 người UTA-RLDD do Abdullah Karash trích.
                      Repo gốc không ghi license, nên script tải từ nguồn chứ không phát lại.

    python scripts/download_data.py

Feature trích bằng chính detector của project: xem scripts/extract_rldd.py.
"""

import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

EXT = Path(__file__).resolve().parent.parent / "data/external"
EYEBLINK8 = "https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip"
PUBLIC = ("https://raw.githubusercontent.com/abdullahkarash/fl-drowsiness-rldd/"
          "f24c14cf43cfa2624fff224846d0bdfb891859a4/data/frames.tar.gz")


def fetch(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {url}")
    with urllib.request.urlopen(url) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    return dst


def main():
    pub = EXT / "rldd_public_frames"
    if not any(pub.glob("P*_L*.csv")):
        tmp = fetch(PUBLIC, EXT / "frames.tar.gz.part")
        pub.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.endswith(".csv"):
                    (pub / Path(m.name).name).write_bytes(t.extractfile(m).read())
        tmp.unlink()
    print(f"rldd_public_frames: {len(list(pub.glob('P*_L*.csv')))} video")

    eb = EXT / "eyeblink8"
    if not any(eb.rglob("*.tag")):
        tmp = fetch(EYEBLINK8, EXT / "eyeblink8.zip.part")
        with zipfile.ZipFile(tmp) as z:
            z.extractall(eb)
        tmp.unlink()
    print(f"eyeblink8: {len(list(eb.rglob('*.tag')))} video có nhãn")


if __name__ == "__main__":
    main()
