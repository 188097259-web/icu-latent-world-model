import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from post_common import (EVENTS, E, CN, SC, DBN, HERE, TAB, FIGD, auc, ci, fmt, cal, logit, logistic_fit, ece, sup,
                         plt, SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA, style)

rng = np.random.default_rng(20261118); NB = 1000
MN = {"xgb": "XGBoost", "wm": "世界模型", "xgb+wm": "XGBoost + 世界模型"}
METHODS = ["未再校准", "逻辑再校准", "只校正截距", "保序回归"]
MAIN = ["death_28d", "aki_creat"]


def probs(P):
    return {"xgb": P["xgb"], "wm": P["wm"], "xgb+wm": (P["xgb"] + P["wm"]) / 2}


def fit_method(m, pv, yv):
    if m == "未再校准": return lambda p: p
    if m in ("逻辑再校准", "只校正截距"):
        a, b = logistic_fit(pv, yv, slope=(m == "逻辑再校准")); return lambda p, a=a, b=b: expit(a + b * logit(p))
    iso = IsotonicRegression(y_min=0.0005, y_max=0.9995, out_of_bounds="clip").fit(pv, yv); return iso.predict


def metrics(p, y):
    a, b = cal(p, y); br = float(((p - y) ** 2).mean()); prev = y.mean(); e_, *_ = ece(p, y)
    return {"校准截距": a, "校准斜率": b, "Brier": br, "标度 Brier": 1 - br / (prev * (1 - prev)), "ECE": e_, "AUROC": auc(y, p),
            "平均预测概率": float(p.mean()), "实际发生率": float(prev)}


def boot_main(p0, p1, y):
    n = len(y); dB, sl = np.empty(NB), np.empty(NB)
    for b in range(NB):
        s = rng.integers(0, n, n); yb = y[s]
        dB[b] = ((p1[s] - yb) ** 2).mean() - ((p0[s] - yb) ** 2).mean(); sl[b] = cal(p1[s], yb)[1] if 0 < yb.sum() < n else np.nan
    return dB, sl


def run_setting(label, Pv, Yv, Pt, Yt, curves, local=False):
    rows = []
    for j, e in enumerate(EVENTS):
        okv, okt = Yv[:, j] >= 0, Yt[:, j] >= 0; yv, yt = (Yv[okv, j] == 1).astype(float), (Yt[okt, j] == 1).astype(float)
        if min(yv.sum(), (1 - yv).sum(), yt.sum(), (1 - yt).sum()) < 10: continue
        for m in MN:
            pv, pt = Pv[m][okv, j], Pt[m][okt, j]; res = {}
            for meth in METHODS:
                res[meth] = fit_method(meth, pv, yv)(pt)
            if local:
                fold = np.random.default_rng(20261118).permutation(len(yt)) % 2; out = np.empty(len(yt))
                for k in (0, 1):
                    a, b = logistic_fit(pt[fold != k], yt[fold != k]); out[fold == k] = expit(a + b * logit(pt[fold == k]))
                res["本地再校准（外部人群 2 折交叉拟合）"] = out
            base = metrics(pt, yt)
            for meth, p in res.items():
                r = {"场景": label, "终点": CN[e], "模型": MN[m], "方法": meth, "可评估": int(okt.sum()), "发生": sup(int(yt.sum())), **metrics(p, yt)}
                r["AUROC 变化"] = r["AUROC"] - base["AUROC"]
                if e in MAIN and m == "wm" and meth in ("逻辑再校准", "本地再校准（外部人群 2 折交叉拟合）"):
                    dB, sl = boot_main(pt, p, yt)
                    r["Brier 差（再校准后 − 前，95% 区间）"] = fmt(r["Brier"] - base["Brier"], *ci(dB), d=5); r["再校准后斜率 95% 区间"] = "{:.3f} ~ {:.3f}".format(*ci(sl))
                rows.append(r)
            if e in MAIN:
                for meth, p in res.items():
                    _, pm, om, nk = ece(p, yt); curves.setdefault((label, e), {})[(m, meth)] = (pm, om)
    return rows


curves = {}
rows = []
for db in ("mimic", "eicu"):
    R = HERE / "runs_tune" / db
    Pv = probs({f: np.load(R / "final" / f"pred_{f}.npy").astype("float64") for f in ("xgb", "wm")})
    Pt = probs({f: np.load(R / "test" / f"pred_{f}.npy").astype("float64") for f in ("xgb", "wm")})
    rows += run_setting(f"库内：{DBN[db]}", Pv, np.load(R / "yval.npy").astype(int), Pt, np.load(R / "test" / "ytest.npy").astype(int), curves)
    print(f"库内 {db} 完成", flush=True)
tin = pd.DataFrame(rows); tin.round(4).to_csv(TAB / "再校准_库内.csv", index=False, encoding="utf-8-sig")

rows = []
for sc, (title, src, tgt) in SC.items():
    R = HERE / "runs_ext" / sc; db = np.load(R / "test" / "test_db.npy"); m_ = db == tgt
    Pv = probs({f: np.load(R / "final" / f"pred_{f}.npy").astype("float64") for f in ("xgb", "wm")})
    Pt = probs({f: np.load(R / "test" / f"pred_{f}.npy").astype("float64")[m_] for f in ("xgb", "wm")})
    rows += run_setting(title, Pv, np.load(R / "yval.npy").astype(int), Pt, np.load(R / "test" / "ytest.npy").astype(int)[m_], curves, local=sc in ("x2e", "e2x"))
    print(f"{title} 完成", flush=True)
tex = pd.DataFrame(rows); tex.round(4).to_csv(TAB / "再校准_外部.csv", index=False, encoding="utf-8-sig")

allr = pd.concat([tin, tex])
for lab in allr["场景"].unique():
    for e in MAIN:
        g = allr[(allr["场景"] == lab) & (allr["终点"] == CN[e])]
        s = "  ".join(f"{r['模型']}/{r['方法']}: 斜率 {r['校准斜率']:.2f} 截距 {r['校准截距']:+.2f}" for _, r in g.iterrows() if r["模型"] != "XGBoost + 世界模型" and r["方法"] in ("未再校准", "逻辑再校准", "本地再校准（外部人群 2 折交叉拟合）"))
        print(f"{lab} {CN[e]}：{s}")

labs = ["库内：MIMIC-IV", "库内：eICU-CRD", "MIMIC → eICU", "eICU → MIMIC"]
f_, axes = plt.subplots(2, 4, figsize=(16, 8.4), facecolor=SURF)
for c_, lab in enumerate(labs):
    for r_, e in enumerate(MAIN):
        ax = axes[r_, c_]; style(ax); cv = curves.get((lab, e), {})
        mx = max([max(pm.max(), om.max()) for pm, om in cv.values()] + [0.05]) * 1.08
        ax.plot([0, mx], [0, mx], color=INK2, lw=1, ls=(0, (4, 3)))
        for (m, meth), c, ls, lb in ((("xgb", "未再校准"), BLUE, "-", "XGBoost（未再校准）"), (("wm", "未再校准"), ORANGE, (0, (5, 3)), "世界模型（未再校准）"),
                                     (("wm", "逻辑再校准"), ORANGE, "-", "世界模型（源库验证集逻辑再校准）"),
                                     (("wm", "本地再校准（外部人群 2 折交叉拟合）"), AQUA, "-", "世界模型（目标库本地再校准）")):
            if (m, meth) in cv:
                pm, om = cv[(m, meth)]; ax.plot(pm, om, color=c, ls=ls, lw=1.8, marker="o", ms=3.5, label=lb)
        ax.set_xlim(0, mx); ax.set_ylim(0, mx)
        ax.set_title(f"{lab}｜{CN[e]}", loc="left", fontsize=10.5, color=INK)
        if r_ == 1: ax.set_xlabel("预测概率（10 个分位箱的平均）", fontsize=9, color=INK2)
        if c_ == 0: ax.set_ylabel("实际发生率", fontsize=9, color=INK2)
axes[0, 3].legend(frameon=False, fontsize=8.5, loc="upper left")
f_.suptitle("世界模型再校准前后的校准曲线（主要终点）",fontsize=13, color=INK, x=0.01, ha="left", fontweight="bold")
f_.text(0.01, 0.01, "再校准只在验证集（外部场景为源库验证集）上拟合，原样用到测试集 / 外部人群。目标库本地再校准：外部人群按病人随机分两半交叉拟合，只作描述。虚线对角线 = 完美校准。",
        fontsize=8, color=INK2)
f_.tight_layout(rect=(0, 0.03, 1, 0.95)); f_.savefig(FIGD / "15_再校准_校准曲线.png", dpi=170, facecolor=SURF); plt.close(f_)
print("已保存")
