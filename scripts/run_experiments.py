"""
run_experiments.py
------------------
Toàn bộ thí nghiệm trạng thái buồn ngủ trên UTA-RLDD. Kết quả -> reports/rldd_*.json

    python scripts/run_experiments.py                    # nghiên cứu trên 60 người
    python scripts/run_experiments.py --only deploy      # model sẽ chạy thật (22 người)

Hai bộ data, cùng nguồn video, khác bộ trích feature:
  public : 60 người, feature công khai của Karash (github.com/abdullahkarash/fl-drowsiness-rldd)
  own    : những người đã trích bằng chính detector của project (scripts/extract_rldd.py)

Mọi con số đều là out-of-fold theo NGƯỜI: model chưa từng thấy người được chấm.
Khoảng tin cậy 95% bootstrap theo người (đơn vị độc lập là người, không phải cửa sổ).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from src import config as C                                              # noqa: E402
from src.feature_extraction.window_features import FEATURE_NAMES         # noqa: E402
from src.training.data_loader import load_videos, make_sequences, make_windows  # noqa: E402

FOLDS = [1, 2, 3, 4, 5]                 # fold chính thức của UTA-RLDD, 12 người mỗi fold


def model_zoo(seed: int = 0) -> dict:
    """Siêu tham số cố định từ đầu, không dò theo điểm test."""
    return {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1, class_weight="balanced", max_iter=2000)),
        "random_forest": lambda: RandomForestClassifier(
            300, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=seed),
        "grad_boosting": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=40,
            l2_regularization=1.0, class_weight="balanced", random_state=seed),
    }


# ── Metric ───────────────────────────────────────────────────────────────────

def _scores(d: pd.DataFrame) -> dict:
    v = d.groupby(["pid", "label"], as_index=False).agg(p=("p", "mean"), y=("y", "first"))
    return {
        "window_auc": roc_auc_score(d.y, d.p),
        "window_f1": f1_score(d.y, d.p > 0.5, average="macro"),
        "video_auc": roc_auc_score(v.y, v.p),
        "video_acc": float(((v.p > 0.5) == v.y).mean()),
    }


def summarize(d: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Điểm + CI 95% bootstrap theo người."""
    rng = np.random.default_rng(seed)
    groups = {p: g for p, g in d.groupby("pid")}
    pids = np.array(list(groups))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(pids, len(pids))
        b = pd.concat([groups[p].assign(pid=i) for i, p in enumerate(pick)])
        boots.append(_scores(b))
    boots = pd.DataFrame(boots)
    out = {}
    for k, val in _scores(d).items():
        lo, hi = boots[k].quantile([0.025, 0.975])
        out[k] = [round(float(val), 3), round(float(lo), 3), round(float(hi), 3)]
    return out


def auc_only(s: dict) -> dict:
    """PERCLOS thô không phải xác suất nên F1/accuracy ở mốc 0.5 vô nghĩa."""
    return {k: v for k, v in s.items() if k.endswith("auc")}


def auc_gain(d: pd.DataFrame, p_new, p_ref, n_boot: int = 1000) -> list:
    """AUC(new) - AUC(ref) trên từng cửa sổ, CI 95% bootstrap CẶP ĐÔI theo người."""
    rng, pid = np.random.default_rng(0), d.pid.to_numpy()
    y, a, b = d.y.to_numpy(), np.asarray(p_new), np.asarray(p_ref)
    idx = {p: np.flatnonzero(pid == p) for p in np.unique(pid)}
    diffs = []
    for _ in range(n_boot):
        i = np.concatenate([idx[p] for p in rng.choice(list(idx), len(idx))])
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return [round(float(x), 3) for x in (roc_auc_score(y, a) - roc_auc_score(y, b), lo, hi)]


def out_of_fold(d: pd.DataFrame, make_model, cols=FEATURE_NAMES) -> pd.DataFrame:
    p = np.zeros(len(d))
    for f in sorted(d.fold.unique()):
        tr, te = (d.fold != f).to_numpy(), (d.fold == f).to_numpy()
        p[te] = make_model().fit(d.loc[tr, cols], d.y[tr]).predict_proba(d.loc[te, cols])[:, 1]
    return d.assign(p=p)


def binary(W: pd.DataFrame) -> pd.DataFrame:
    d = W[W.label.isin([0, 10])].reset_index(drop=True)
    return d.assign(y=(d.label == 10).astype(int))


# ── Thí nghiệm ───────────────────────────────────────────────────────────────

def exp_calibration(videos) -> dict:
    """Cách calibrate x model."""
    out = {}
    for scheme in ["none", "self", "alert_ref"]:
        d = binary(make_windows(videos, scheme))
        # Luật PERCLOS đơn thuần làm mốc: ngưỡng chọn trên fold train
        p = np.zeros(len(d))
        for f in FOLDS:
            tr, te = d.fold != f, d.fold == f
            grid = np.quantile(d.perclos[tr], np.linspace(0.05, 0.95, 60))
            best = max(grid, key=lambda g: f1_score(d.y[tr], d.perclos[tr] > g, average="macro"))
            # Đưa về thang [0,1] với ngưỡng nằm ở 0.5 để dùng chung hàm chấm điểm
            x = d.perclos[te].to_numpy()
            p[te] = x / (x + max(best, 1e-6))
        out[scheme] = {"perclos_rule": summarize(d.assign(p=p))}
        for name, mk in model_zoo().items():
            out[scheme][name] = summarize(out_of_fold(d, mk))
        print(scheme, {k: v["video_auc"] for k, v in out[scheme].items()}, flush=True)
    return out


def exp_same_recording(videos) -> dict:
    """
    Đối chứng: calibrate bằng video tỉnh táo có đang "ăn gian" không?
    Với alert_ref, cửa sổ alert và baseline lấy từ CÙNG một lần quay (cùng ánh sáng, cùng
    góc máy), còn drowsy thì khác lần quay. Đo lợi thế đó trên cả 3 cặp trạng thái: so AUC
    khi một lớp cùng lần quay với baseline và khi không lớp nào cùng.
    """
    own = {"alert_ref": 0, "lv_ref": 5, "drowsy_ref": 10}
    W = {s: make_windows(videos, s) for s in ["none", "self", *own]}
    labels = W["none"].groupby("pid").label.nunique()
    full = labels.index[labels == 3]
    out = {"n_people": int(len(full))}
    for a, b in [(0, 5), (5, 10), (0, 10)]:
        row = {}
        for s, w in W.items():
            d = w[w.label.isin([a, b]) & w.pid.isin(full)].reset_index(drop=True)
            d = d.assign(y=(d.label == b).astype(int))
            sc = _scores(out_of_fold(d, model_zoo()["random_forest"]))
            row[s] = {"video_auc": round(sc["video_auc"], 3), "window_auc": round(sc["window_auc"], 3),
                      "one_class_shares_recording": own.get(s) in (a, b)}
        out[f"{a}_vs_{b}"] = row
        print(f"{a} vs {b}", {k: v["video_auc"] for k, v in row.items()}, flush=True)
    return out


def leave_one_person_out(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(fold=d.pid)


def exp_deploy(videos, public, scheme="self") -> dict:
    """
    Model sẽ chạy thật: chấm trên feature do CHÍNH detector của project trích,
    leave-one-person-out. So với cách tiện hơn: train trên feature công khai 60 người
    rồi đem chạy trên detector của mình (người được chấm luôn bị loại khỏi tập train).
    """
    own = leave_one_person_out(binary(make_windows(videos, scheme)))
    keep = own.groupby("pid").label.transform("nunique") == 2
    own = own[keep].reset_index(drop=True)
    pub = binary(make_windows(public, scheme))
    out = {"n_people": int(own.pid.nunique()), "n_windows": len(own),
           # Mốc phải thắng: chỉ dùng % thời gian nhắm mắt, không train gì cả
           "perclos_alone": auc_only(summarize(own.assign(p=own.perclos / 100.0))),
           "train_own": {}, "train_public": {}}
    for name, mk in model_zoo().items():
        out["train_own"][name] = summarize(out_of_fold(own, mk))
        p = np.zeros(len(own))
        for pid in own.pid.unique():
            tr, te = pub[pub.pid != pid], (own.pid == pid).to_numpy()
            p[te] = mk().fit(tr[FEATURE_NAMES], tr.y).predict_proba(own.loc[te, FEATURE_NAMES])[:, 1]
        out["train_public"][name] = summarize(own.assign(p=p))
        print(name, "own", out["train_own"][name]["video_auc"],
              "| public", out["train_public"][name]["video_auc"], flush=True)
    # Cùng người, cùng video: hai bộ feature lệch nhau bao nhiêu?
    same = pub[pub.pid.isin(own.pid)]
    out["feature_shift"] = {c: {"own_alert": round(float(own[own.y == 0][c].mean()), 2),
                                "own_drowsy": round(float(own[own.y == 1][c].mean()), 2),
                                "public_alert": round(float(same[same.y == 0][c].mean()), 2),
                                "public_drowsy": round(float(same[same.y == 1][c].mean()), 2)}
                            for c in ["perclos", "droop_frac", "closure_rate", "closure_max_sec",
                                      "yawn_frac", "mar_max"]}
    out["nested"], p = nested_cv(own, scheme)
    out["nested_minus_perclos_window_auc"] = auc_gain(own, p, own.perclos)
    # Cùng người, cùng video, cùng công thức PERCLOS, chỉ khác bộ trích landmark
    out["perclos_alone_public_features"] = auc_only(
        summarize(same.assign(p=same.perclos / 100.0)))
    print("model - PERCLOS:", out["nested_minus_perclos_window_auc"], flush=True)
    return out


def exp_nested(videos, scheme="self") -> dict:
    return nested_cv(binary(make_windows(videos, scheme)), scheme)[0]


def nested_cv(d: pd.DataFrame, scheme: str) -> tuple:
    """
    Con số chính thức: việc CHỌN model cũng nằm trong vòng train.
    Mỗi fold ngoài tự chọn model bằng CV trong (theo người) rồi mới chấm người mới.
    """
    p, chosen = np.zeros(len(d)), {}
    for f in sorted(d.fold.unique()):
        tr = d[d.fold != f].reset_index(drop=True)
        te = (d.fold == f).to_numpy()
        inner = {}
        for name, mk in model_zoo().items():
            q = np.zeros(len(tr))
            for a, b in GroupKFold(4).split(tr, groups=tr.pid):
                q[b] = mk().fit(tr.loc[a, FEATURE_NAMES], tr.y[a]).predict_proba(
                    tr.loc[b, FEATURE_NAMES])[:, 1]
            inner[name] = roc_auc_score(tr.y, q)
        best = max(inner, key=inner.get)
        chosen[int(f)] = best
        p[te] = model_zoo()[best]().fit(tr[FEATURE_NAMES], tr.y).predict_proba(
            d.loc[te, FEATURE_NAMES])[:, 1]
    res = {"scheme": scheme, "chosen_per_fold": chosen, "scores": summarize(d.assign(p=p))}
    print("nested", res, flush=True)
    return res, p


def exp_window_length(videos, scheme="self") -> dict:
    """Cần nhìn bao lâu mới biết buồn ngủ? Cùng một model, chỉ đổi độ dài cửa sổ."""
    out = {}
    for win in [5, 15, 30, 60, 120, 240]:
        d = binary(make_windows(videos, scheme, win=win, stride=max(15, win / 4)))
        out[win] = summarize(out_of_fold(d, model_zoo()["random_forest"]))
        print("win", win, out[win]["window_auc"], flush=True)
    return out


def exp_three_class(videos, scheme="self") -> dict:
    """3 lớp như paper gốc: video accuracy, để so với 65.2% (HM-LSTM) và 57.8% (người)."""
    W = make_windows(videos, scheme)
    out = {}
    for name, mk in model_zoo().items():
        P = np.zeros((len(W), 3))
        for f in FOLDS:
            tr, te = (W.fold != f).to_numpy(), (W.fold == f).to_numpy()
            P[te] = mk().fit(W.loc[tr, FEATURE_NAMES], W.label[tr]).predict_proba(
                W.loc[te, FEATURE_NAMES])
        v = W[["pid", "label"]].assign(a=P[:, 0], b=P[:, 1], c=P[:, 2]).groupby(
            ["pid", "label"], as_index=False).mean()
        pred = np.array([0, 5, 10])[v[["a", "b", "c"]].to_numpy().argmax(1)]
        cm = pd.crosstab(v.label, pred).to_numpy().tolist()
        out[name] = {"video_acc": round(float((pred == v.label).mean()), 3), "confusion": cm}
    print("3-class", {k: v["video_acc"] for k, v in out.items()}, flush=True)
    return out


def exp_long_closures(videos) -> dict:
    """Số lần nhắm mắt dài mỗi giờ, theo trạng thái (không train gì cả)."""
    from src.feature_extraction.window_features import closure_episodes, compute_baseline
    rows = []
    for v in videos:
        m = v["t"] < C.CALIBRATION_SEC
        base = compute_baseline({k: v[k][m] for k in ["ear", "mar", "pitch", "yaw", "roll"]})
        rest = ~m
        dur = np.array([x for _, x in closure_episodes(
            v["t"][rest], v["ear"][rest] / base["ear"], C.CLOSED_CLOSE, C.CLOSED_OPEN)])
        hours = (v["t"][rest][-1] - v["t"][rest][0]) / 3600
        rows.append({"pid": v["pid"], "label": v["label"], "hours": hours,
                     "n1": int((dur >= 1.0).sum()), "n2": int((dur >= 2.0).sum())})
    r = pd.DataFrame(rows)
    out = {}
    for lab, g in r.groupby("label"):
        out[int(lab)] = {"people": len(g), "hours": round(float(g.hours.sum()), 2),
                         "ge1s_per_hour": round(float(g.n1.sum() / g.hours.sum()), 1),
                         "ge2s_per_hour": round(float(g.n2.sum() / g.hours.sum()), 1),
                         "median_driver_ge1s_per_hour": round(float((g.n1 / g.hours).median()), 1),
                         "pct_drivers_any_ge2s": round(100 * float((g.n2 > 0).mean()), 1)}
    print("long closures", out, flush=True)
    return out


def exp_lstm(videos, scheme="self", seeds=(0, 1, 2), epochs=25, wins=(1, 60)) -> dict:
    """LSTM với ngữ cảnh 1 giây (như bản cũ) và 60 giây, cùng kiến trúc, cùng người test."""
    import torch
    from src.models.lstm_model import DrowsinessLSTM
    torch.set_num_threads(2)
    out = {}
    for win in wins:
        X, m = make_sequences(videos, scheme, win=win, stride=15)
        keep = m.label.isin([0, 10]).to_numpy()
        X, m = np.clip(X[keep], -10, 10), m[keep].reset_index(drop=True)
        m = m.assign(y=(m.label == 10).astype(int))
        y = torch.tensor(m.y.to_numpy(), dtype=torch.float32)
        p = np.zeros(len(m))
        for seed in seeds:
            for f in FOLDS:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                te = (m.fold == f).to_numpy()
                val_fold = FOLDS[f % 5]                      # một fold train làm validation
                va, tr = (m.fold == val_fold).to_numpy(), None
                tr = ~(te | va)
                mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
                Z = torch.tensor(((X - mu) / sd).astype(np.float32))
                net = DrowsinessLSTM()
                opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
                loss_fn = torch.nn.BCEWithLogitsLoss()
                idx, best, state, bad = np.flatnonzero(tr), -1, None, 0
                for _ in range(epochs):
                    net.train()
                    rng.shuffle(idx)
                    for i in range(0, len(idx), 64):
                        b = idx[i:i + 64]
                        opt.zero_grad()
                        loss = loss_fn(net(Z[b]), y[b])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                    auc = roc_auc_score(m.y[va], net.predict_proba(Z[va]).numpy())
                    if auc > best:
                        best, bad = auc, 0
                        state = {k: v.clone() for k, v in net.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= 5:
                            break
                net.load_state_dict(state)
                p[te] += net.predict_proba(Z[te]).numpy() / len(seeds)
            print(f"lstm win={win}s seed {seed} xong", flush=True)
        out[win] = summarize(m.assign(p=p))
        print("lstm", win, out[win], flush=True)
    return out


EXPERIMENTS = {"calibration": exp_calibration, "same_recording": exp_same_recording,
               "nested": exp_nested,
               "window_length": exp_window_length, "three_class": exp_three_class,
               "long_closures": exp_long_closures, "lstm": exp_lstm, "deploy": exp_deploy}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", default=str(ROOT / "data/external/rldd_public_frames"))
    ap.add_argument("--own", default=str(ROOT / "data/external/rldd_frames"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=None)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    public = load_videos(a.public)
    for name in a.only or EXPERIMENTS:
        print(f"== {name}", flush=True)
        if name == "deploy":
            res = exp_deploy(load_videos(a.own), public)
        elif name == "long_closures":              # cần EAR trung thực: dùng detector của mình
            res = exp_long_closures(load_videos(a.own))
        else:
            res = EXPERIMENTS[name](public)
        with open(Path(a.out) / f"rldd_{name}.json", "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
