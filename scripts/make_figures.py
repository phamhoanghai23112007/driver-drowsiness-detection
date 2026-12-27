"""
make_figures.py
---------------
Vẽ 2 hình trong README từ reports/*.json và tín hiệu video tự quay.

    python scripts/make_figures.py
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                            # noqa: E402
import numpy as np                                                         # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import config as C                                                # noqa: E402
from src.feature_extraction.window_features import compute_baseline       # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID, RED = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#c62828"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 13, "axes.titleweight": "bold",
                     "figure.dpi": 160, "savefig.facecolor": "white"})


def save(fig, name):
    out = ROOT / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(out / name)


def fig_timeline(cache: Path, video="microsleep_01"):
    """Độ mở mắt theo thời gian: ngưỡng cũ và mới khác nhau thế nào."""
    from eval_alerts import KEYS, replay
    alerts = [np.load(f) for f in sorted(cache.glob("alert_0*.npz"))]
    base = compute_baseline({k: np.concatenate([a[k] for a in alerts]) for k in KEYS})
    z = np.load(cache / f"{video}.npz")
    t = np.arange(len(z["ear"])) / float(z["fps"])
    d = replay(t, z, None, base)
    old = 0.20 / base["ear"]

    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    r = d.ear_ratio.to_numpy(float) * 100
    ax.plot(t, r, color=BLUE, lw=1.4)
    crit = (d.closed_sec >= C.MICROSLEEP_SEC).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, crit.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=RED, alpha=0.16, lw=0)
        ax.text((t[a] + t[min(b, len(t) - 1)]) / 2, 146, "alarm", ha="center", color=RED, fontsize=10)
    for y, label, c in ((old * 100, "v1 threshold: EAR 0.20", ORANGE),
                        (C.CLOSED_CLOSE * 100, "v2 threshold: 40% open", INK)):
        ax.axhline(y, color=c, lw=1.2, ls=(0, (5, 3)))
        ax.text(t[-1] + 0.6, y, label, va="center", color=INK, fontsize=10)
    ax.set(xlim=(0, t[-1]), ylim=(0, 155), xlabel="Time (s)", ylabel="Eye openness (% of own normal)")
    ax.set_yticks([0, 50, 100, 150])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Drooping lids cross the old threshold; only real closures cross the new one", pad=12)
    save(fig, "timeline.png")


def fig_window_length():
    r = {int(k): v["window_auc"] for k, v in json.loads((ROOT / "reports/rldd_window_length.json").read_text()).items()}
    x = sorted(r)
    m, lo, hi = (np.array([r[k][j] for k in x]) for j in range(3))
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    pos = np.arange(len(x))
    ax.fill_between(pos, lo, hi, color=BLUE, alpha=0.14, lw=0)
    ax.plot(pos, m, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5)
    for i in (0, len(x) - 1):
        ax.annotate(f"{m[i]:.2f}", (pos[i], m[i]), xytext=(0, 10), textcoords="offset points", ha="center", color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(pos[-1], 0.505, "chance", color=MUTED, ha="right", fontsize=10)
    ax.set_xticks(pos, [f"{k} s" for k in x])
    ax.set(ylim=(0.45, 0.95), xlabel="Seconds of video the model sees", ylabel="AUC on unseen people")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Drowsiness needs minutes of context, not a second", pad=12)
    save(fig, "window_length.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--own-cache", default=str(ROOT / "data/external/own_signals"))
    a = ap.parse_args()
    fig_timeline(Path(a.own_cache))
    fig_window_length()
