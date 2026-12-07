import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(ROOT / "modeling"))

import numpy as np
import pandas as pd
from scipy.special import expit
from post_common import EVENTS, CN, SC, DBN, auc, cal, logit, logistic_fit, ece
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import fig_style as S

S.setup(); mpl.rcParams["axes.unicode_minus"] = True

RUNS_T, RUNS_E = ROOT / "modeling" / "runs_tune", ROOT / "modeling" / "runs_ext"
TAB = ROOT / "10_事后分析" / "表格"
MAIN = ["death_28d", "aki_creat"]
MN = {"xgb": "XGBoost", "wm": "世界模型"}
RAW, LOGI, LOCAL = "未再校准", "逻辑再校准", "本地再校准（外部人群 2 折交叉拟合）"
MIN_CELL = 10


def run_setting(label, Pv, Yv, Pt, Yt, local=False):
    curves, rows = {}, []
    for e in MAIN:
        j = EVENTS.index(e)
        okv, okt = Yv[:, j] >= 0, Yt[:, j] >= 0; yv, yt = (Yv[okv, j] == 1).astype(float), (Yt[okt, j] == 1).astype(float)
        assert min(yv.sum(), (1 - yv).sum(), yt.sum(), (1 - yt).sum()) >= 10
        for m in MN:
            pv, pt = Pv[m][okv, j], Pt[m][okt, j]
            a, b = logistic_fit(pv, yv)
            res = {RAW: pt, LOGI: expit(a + b * logit(pt))}
            if local:
                fold = np.random.default_rng(20261118).permutation(len(yt)) % 2; out = np.empty(len(yt))
                for k in (0, 1):
                    a2, b2 = logistic_fit(pt[fold != k], yt[fold != k]); out[fold == k] = expit(a2 + b2 * logit(pt[fold == k]))
                res[LOCAL] = out
            for meth, p in res.items():
                ci_, sl = cal(p, yt); e_, pm, om, nk = ece(p, yt)
                ev_k = np.rint(om * nk).astype(int)
                rows.append({"场景": label, "终点": CN[e], "模型": MN[m], "方法": meth, "可评估": int(okt.sum()), "发生": int(yt.sum()), "校准截距": ci_, "校准斜率": sl,
                             "Brier": float(((p - yt) ** 2).mean()), "ECE": e_, "AUROC": auc(yt, p), "平均预测概率": float(p.mean()), "实际发生率": float(yt.mean())})
                curves[(e, m, meth)] = (pm, om, nk, ev_k)
    return curves, rows


SETTINGS = [("库内：MIMIC-IV", "MIMIC-IV", "internal test set"), ("库内：eICU-CRD", "eICU-CRD", "internal test set"),
            ("MIMIC → eICU", "MIMIC-IV → eICU-CRD", ""), ("eICU → MIMIC", "eICU-CRD → MIMIC-IV", "")]
CURVES, ROWS = {}, []
for db in ("mimic", "eicu"):
    R = RUNS_T / db
    Pv = {f: np.load(R / "final" / f"pred_{f}.npy").astype("float64") for f in MN}
    Pt = {f: np.load(R / "test" / f"pred_{f}.npy").astype("float64") for f in MN}
    c, r = run_setting(f"库内：{DBN[db]}", Pv, np.load(R / "yval.npy").astype(int), Pt, np.load(R / "test" / "ytest.npy").astype(int))
    CURVES[f"库内：{DBN[db]}"] = c; ROWS += r
for sc in ("x2e", "e2x"):
    title, src, tgt = SC[sc]; R = RUNS_E / sc; m_ = np.load(R / "test" / "test_db.npy") == tgt
    Pv = {f: np.load(R / "final" / f"pred_{f}.npy").astype("float64") for f in MN}
    Pt = {f: np.load(R / "test" / f"pred_{f}.npy").astype("float64")[m_] for f in MN}
    c, r = run_setting(title, Pv, np.load(R / "yval.npy").astype(int), Pt, np.load(R / "test" / "ytest.npy").astype(int)[m_], local=True)
    CURVES[title] = c; ROWS += r
new = pd.DataFrame(ROWS)

old = pd.concat([pd.read_csv(TAB / "再校准_库内.csv"), pd.read_csv(TAB / "再校准_外部.csv")])
KEYS = ["场景", "终点", "模型", "方法"]; NUMS = ["校准截距", "校准斜率", "Brier", "ECE", "AUROC", "平均预测概率", "实际发生率"]
chk = new.merge(old[KEYS + ["可评估", "发生"] + NUMS], on=KEYS, how="left", suffixes=("（重算）", "（原表）"), validate="one_to_one")
assert chk["校准斜率（原表）"].notna().all(), "原表里找不到对应的行"
assert (chk["可评估（重算）"] == chk["可评估（原表）"]).all() and (chk["发生（重算）"] == chk["发生（原表）"].astype(int)).all(), "人数或事件数与原表不一致"
worst = {}
for c in NUMS:
    chk[c + " 差"] = (chk[c + "（重算）"].round(4) - chk[c + "（原表）"]).abs(); worst[c] = float(chk[c + " 差"].max())
out = chk[KEYS + ["可评估（原表）"] + [f"{c}{s}" for c in ("校准截距", "校准斜率") for s in ("（重算）", "（原表）", " 差")]].copy()
out[[c for c in out.columns if "（重算）" in c]] = out[[c for c in out.columns if "（重算）" in c]].round(4)
out.to_csv(HERE / "04_与原表核对.csv", index=False, encoding="utf-8-sig")
print("与原表核对（四舍五入到 4 位后的最大绝对差）：", {k: round(v, 6) for k, v in worst.items()}, f"；共 {len(chk)} 行")
assert max(worst.values()) < 1.5e-4, "重算结果与原表不一致，停止（不做近似）"
SLOPE = {tuple(r[k] for k in KEYS): r["校准斜率（原表）"] for _, r in chk.iterrows()}

pts = []
for lab, cv in CURVES.items():
    for (e, m, meth), (pm, om, nk, ev_k) in cv.items():
        for k in range(len(pm)):
            if nk[k] < MIN_CELL: continue
            small = ev_k[k] < MIN_CELL or nk[k] - ev_k[k] < MIN_CELL
            pts.append({"场景": lab, "终点": CN[e], "模型": MN[m], "方法": meth, "分位箱": k + 1, "箱内人数": int(nk[k]), "平均预测概率": round(float(pm[k]), 4),
                        "实际发生率": "事件或非事件不足 10 例，不列出" if small else round(float(om[k]), 4)})
pd.DataFrame(pts).to_csv(HERE / "03_校准曲线点_汇总.csv", index=False, encoding="utf-8-sig")
print("每个箱的人数范围：", int(min(p["箱内人数"] for p in pts)), "–", int(max(p["箱内人数"] for p in pts)))

WM_LOCAL = tuple(0.55 * a + 0.45 * b for a, b in zip(to_rgb(S.WM), to_rgb(S.INK)))
STY = {("xgb", RAW): dict(color=S.XGB, ls="-", lw=0.95, marker="o", ms=2.4, mfc=S.XGB, mec=S.XGB, mew=0.6, zorder=3),
       ("wm", RAW): dict(color=S.WM, ls=(0, (3.2, 1.8)), lw=0.95, marker="o", ms=2.6, mfc="white", mec=S.WM, mew=0.75, zorder=4),
       ("wm", LOGI): dict(color=S.WM, ls="-", lw=1.1, marker="o", ms=2.6, mfc=S.WM, mec=S.WM, mew=0.6, zorder=5),
       ("wm", LOCAL): dict(color=WM_LOCAL, ls="-", lw=0.95, marker="D", ms=2.3, mfc=WM_LOCAL, mec=WM_LOCAL, mew=0.6, zorder=6)}
LIM = {"death_28d": 0.72, "aki_creat": 0.72}
ROWNAME = {"death_28d": "28-day in-hospital death", "aki_creat": "AKI stage ≥1"}

W, H = 183.0, 105.5
PS = 35.2
X0, GX = 18.0, 6.9; Y0, GY = 18.5, 7.5
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")
rd = fig.canvas.get_renderer()

for c_, (lab, title, sub) in enumerate(SETTINGS):
    x = X0 + c_ * (PS + GX)
    bg.text(x - 0.3, Y0 - 3.3, "abcd"[c_], fontsize=9, fontweight="bold", va="baseline")
    t = bg.text(x + 3.6, Y0 - 3.3, title, fontsize=7.5, fontweight="bold", va="baseline")
    if sub:
        x_end = bg.transData.inverted().transform((t.get_window_extent(rd).x1, 0))[0]
        bg.text(x_end + 1.3, Y0 - 3.3, sub, fontsize=6.3, color=S.MUTED, va="baseline")
    for r_, e in enumerate(MAIN):
        y = Y0 + r_ * (PS + GY); mx = LIM[e]
        ax = fig.add_axes([x / W, 1 - (y + PS) / H, PS / W, PS / H])
        ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_aspect("equal")
        tk = np.arange(0, mx + 1e-9, 0.2); ax.set_xticks(tk); ax.set_yticks(tk)
        ax.grid(color=S.RULE, lw=0.4); ax.set_axisbelow(True)
        ax.plot([0, mx], [0, mx], color=S.GREY, lw=0.6, ls=(0, (2, 2)), zorder=2)
        cv = CURVES[lab]
        for (m, meth), st in STY.items():
            if (e, m, meth) not in cv: continue
            pm, om, nk, ev_k = cv[(e, m, meth)]
            keep = (nk >= MIN_CELL) & (ev_k >= MIN_CELL) & (nk - ev_k >= MIN_CELL)
            assert max(pm[keep].max(), om[keep].max()) < mx, "坐标范围不够"
            ax.plot(pm[keep], om[keep], clip_on=False, **st)
        if r_ == 1: ax.set_xlabel("Predicted probability")
        else: ax.tick_params(labelbottom=False)
        if c_ == 0:
            ax.set_ylabel("Observed proportion")
            bg.text(x - 13.2, y + PS / 2, ROWNAME[e], fontsize=7.5, fontweight="bold", rotation=90, ha="center", va="center")
        else: ax.tick_params(labelleft=False)
        k_ = lambda m, meth: (lab, CN[e], MN[m], meth)
        lines = [("Calibration slope", S.MUTED), (f"XGBoost {SLOPE[k_('xgb', RAW)]:.2f}", S.XGB),
                 (f"World model {SLOPE[k_('wm', RAW)]:.2f} → {SLOPE[k_('wm', LOGI)]:.2f}", S.WM)]
        if k_("wm", LOCAL) in SLOPE: lines.append((f"recalibrated locally {SLOPE[k_('wm', LOCAL)]:.2f}", WM_LOCAL))
        for i, (s_, col) in enumerate(reversed(lines)):
            ax.text(0.975, 0.035 + i * 0.067, s_, transform=ax.transAxes, fontsize=5.7, color=col, ha="right", va="bottom", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))

hd = [Line2D([0], [0], label="XGBoost", **{k: v for k, v in STY[("xgb", RAW)].items() if k != "zorder"}),
      Line2D([0], [0], label="World model, before recalibration", **{k: v for k, v in STY[("wm", RAW)].items() if k != "zorder"}),
      Line2D([0], [0], label="World model, recalibrated on the validation set of the training database", **{k: v for k, v in STY[("wm", LOGI)].items() if k != "zorder"}),
      Line2D([0], [0], label="World model, recalibrated in the target database (c, d)", **{k: v for k, v in STY[("wm", LOCAL)].items() if k != "zorder"}),
      Line2D([0], [0], color=S.GREY, lw=0.6, ls=(0, (2, 2)), label="Perfect calibration")]
kw = dict(handlelength=2.6, handletextpad=0.6, columnspacing=2.0, borderaxespad=0, fontsize=6.5)
bg.add_artist(bg.legend(handles=[hd[0], hd[1], hd[4]], loc="upper left", bbox_to_anchor=(X0 / W, 1 - 2.0 / H), ncol=3, **kw))
bg.legend(handles=[hd[2], hd[3]], loc="upper left", bbox_to_anchor=(X0 / W, 1 - 6.2 / H), ncol=2, **kw)

S.save(fig, str(HERE.parent / "Figure3_calibration"))
print("saved:", HERE.parent / "Figure3_calibration.png")
