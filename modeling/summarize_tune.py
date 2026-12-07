import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
HERE = Path(__file__).resolve().parent / "runs_tune"; NB = 500
TEST = os.environ.get("SPLIT") == "test"; SUB, YF, SUF, NAME = ("test", "test/ytest.npy", "_test", "测试集") if TEST else ("final", "yval.npy", "", "验证集")
FAMS = ["wm", "tcn", "mlp", "gru", "tf", "lstm", "xgb", "lgb", "lr", "rf"]
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)

def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 > 0 and n0 > 0 else np.nan
def rk(p): return rankdata(p) / len(p)
def comb(*ps): return np.stack([np.mean([rk(p[:, j]) for p in ps], 0) for j in range(len(EVENTS))], 1)

for db in (sys.argv[1:] or ["mimic", "eicu"]):
    F = HERE / db / SUB; Y = np.load(HERE / db / YF)
    P = {f: np.load(F / f"pred_{f}.npy").astype("float64") for f in FAMS if (F / f"pred_{f}.npy").exists()}
    if "wm" not in P or "xgb" not in P: print(db, "还没跑完，跳过"); continue
    if (F / "pred_wm_nodyn.npy").exists():
        P["wm（3 个种子）"] = np.mean([np.load(F / f"pred_wm_s{s}.npy") for s in (0, 1, 2)], 0).astype("float64")
        P["wm_nodyn（3 个种子）"] = np.load(F / "pred_wm_nodyn.npy").astype("float64")
    for a, b in (("xgb", "wm"), ("xgb", "gru"), ("xgb", "tcn"), ("xgb", "mlp"), ("xgb", "lgb"), ("wm", "tcn")):
        if a in P and b in P: P[f"{a}+{b}"] = comb(P[a], P[b])
    M = [Y[:, j] >= 0 for j in range(len(EVENTS))]
    au = pd.DataFrame({m: [auc(Y[M[j], j] == 1, p[M[j], j]) for j in range(len(EVENTS))] for m, p in P.items()}, index=EVENTS)
    au.round(4).to_csv(HERE / db / f"summary_auroc{SUF}.csv")
    rng = np.random.default_rng(0); n = len(Y); B = {m: [] for m in P}
    for _ in range(NB):
        i = rng.integers(0, n, n); yy = Y[i]
        for m, p in P.items():
            pp = p[i]; B[m].append([auc(yy[yy[:, j] >= 0, j] == 1, pp[yy[:, j] >= 0, j]) for j in range(len(EVENTS))])
    B = {m: np.array(v) for m, v in B.items()}
    def diff(m, ref, col=None):
        dd = B[m] - B[ref]; x = np.nanmean(dd, 1) if col is None else dd[:, col]; lo, hi = np.nanpercentile(x, [2.5, 97.5])
        return f"{np.nanmean(x):+.4f}（{lo:+.4f} ~ {hi:+.4f}）"
    rows = []
    for m in P:
        rows.append({"模型": m, "平均AUROC": au[m].mean(), "28天死亡": au.loc["death_28d", m], "AKI": au.loc["aki_creat", m], "第一名个数": int((au[FAMS_IN].idxmax(axis=1) == m).sum()) if (FAMS_IN := [f for f in FAMS if f in P]) and m in FAMS_IN else "",
                     "减XGBoost：平均": "" if m == "xgb" else diff(m, "xgb"), "减XGBoost：死亡": "" if m == "xgb" else diff(m, "xgb", 0), "减XGBoost：AKI": "" if m == "xgb" else diff(m, "xgb", 1),
                     "减世界模型：平均": "" if m == "wm" else diff(m, "wm")})
    s = pd.DataFrame(rows).sort_values("平均AUROC", ascending=False); s.to_csv(HERE / db / f"summary_paired{SUF}.csv", index=False, encoding="utf-8-sig")
    print(f"===== {db}（{NAME} {n:,} 例；括号里是 95% 区间）"); print(s.round(4).to_string(index=False))
    if "wm_nodyn（3 个种子）" in P: print("学推演 减 不学推演（各 3 个种子）：", diff("wm（3 个种子）", "wm_nodyn（3 个种子）"))
