from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
HERE = Path(__file__).resolve().parent / "runs_events"
REF, NB = "xgb", 500
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)

def rank(p):
    return pd.Series(p).rank().to_numpy() / len(p)

for db in ("mimic", "eicu"):
    Y = np.load(HERE / db / "yval.npy"); P = {f.stem[5:]: np.load(f).astype("float64") for f in sorted((HERE / db).glob("pred_*.npy"))}
    P = {k: v for k, v in P.items() if len(v) == len(Y)}
    for a, b in (("xgb", "lgb"), ("xgb", "wm_dense_ens"), ("xgb", "gru_dense_ens"), ("xgb_wmfeat", "wm_dense_ens")):
        if a in P and b in P:
            P[f"{a}+{b}"] = np.stack([(rank(P[a][:, j]) + rank(P[b][:, j])) / 2 for j in range(len(EVENTS))], 1)
    ok = [j for j in range(len(EVENTS)) if (Y[:, j] == 1).sum() >= 10]
    au = pd.DataFrame({m: [roc_auc_score(Y[Y[:, j] >= 0, j], p[Y[:, j] >= 0, j]) for j in ok] for m, p in P.items()}, index=[EVENTS[j] for j in ok])
    pr = pd.DataFrame({m: [average_precision_score(Y[Y[:, j] >= 0, j], p[Y[:, j] >= 0, j]) for j in ok] for m, p in P.items()}, index=au.index)
    au.round(4).to_csv(HERE / db / "summary_auroc.csv"); pr.round(4).to_csv(HERE / db / "summary_auprc.csv")
    rng = np.random.default_rng(0); n = len(Y); diffs = {m: {e: [] for e in ["mean", "death_28d", "aki_creat"]} for m in P if m != REF}
    for _ in range(NB):
        i = rng.integers(0, n, n); yy = Y[i]; a = {}
        for m, p in P.items():
            pp = p[i]; a[m] = np.array([roc_auc_score(yy[yy[:, j] >= 0, j], pp[yy[:, j] >= 0, j]) if 0 < (yy[:, j] == 1).sum() < (yy[:, j] >= 0).sum() else np.nan for j in ok])
        for m in diffs:
            dd = a[m] - a[REF]; diffs[m]["mean"].append(np.nanmean(dd)); diffs[m]["death_28d"].append(dd[0]); diffs[m]["aki_creat"].append(dd[1])
    rows = []
    for m in P:
        r = {"model": m, "平均AUROC": au[m].mean(), "平均AUPRC": pr[m].mean(), "28天死亡": au.loc["death_28d", m], "AKI": au.loc["aki_creat", m],
             "第一名个数": int((au.idxmax(axis=1) == m).sum())}
        if m != REF:
            for e, lab in (("mean", "平均"), ("death_28d", "死亡"), ("aki_creat", "AKI")):
                lo, hi = np.percentile(diffs[m][e], [2.5, 97.5]); r[f"{lab}差"] = float(np.mean(diffs[m][e])); r[f"{lab}差95%区间"] = f"{lo:+.4f} ~ {hi:+.4f}"
        rows.append(r)
    s = pd.DataFrame(rows).sort_values("平均AUROC", ascending=False)
    s.to_csv(HERE / db / "summary_vs_xgb.csv", index=False, encoding="utf-8-sig")
    print(f"===== {db}（验证集 {n:,} 例）"); print(s.round(4).to_string(index=False))
