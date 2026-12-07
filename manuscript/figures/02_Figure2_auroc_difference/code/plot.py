import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
TAB = ROOT / "10_事后分析" / "表格"
RUNS = ROOT / "modeling" / "runs_tune"

OUTCOMES = [("28 天内住院死亡", "28-day in-hospital death"), ("AKI 1 期及以上", "AKI stage ≥1"), ("7 天内住院死亡", "7-day in-hospital death"),
            ("14 天内住院死亡", "14-day in-hospital death"), ("ICU 内死亡", "ICU death"), ("AKI 2 期及以上", "AKI stage ≥2"), ("开始升压药", "New vasopressor"),
            ("开始有创通气", "New invasive ventilation"), ("开始高流量或无创通气", "New HFNC or NIV"), ("开始肾替代治疗", "New RRT"), ("输血", "Transfusion"),
            ("转为限制或舒适治疗", "Limited or comfort care"), ("血小板 < 100", "Platelets <100 ×$10^9$/L"), ("血钾 ≥ 6.0", "Potassium ≥6.0 mmol/L"),
            ("总胆红素 ≥ 2", "Bilirubin ≥2 mg/dL"), ("血糖 < 54", "Glucose <54 mg/dL"), ("pH < 7.20", "pH <7.20")]
N_PRIMARY = 2
DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
NUM = re.compile(r"[+\-−]?\d+\.\d+")


def parse(s):
    v = [float(x.replace("−", "-")) for x in NUM.findall(str(s))]
    assert len(v) == 3, s
    return tuple(v)


DATA = {}
for db, _ in DBS:
    a1 = pd.read_csv(TAB / f"{db}_A1_主比较与多重校正.csv")
    assert a1["终点"].tolist() == [c for c, _ in OUTCOMES], "终点顺序与预期不一致"
    rows = []
    for _, r in a1.iterrows():
        wm, cb = parse(r["世界模型−XGBoost"]), parse(r["组合−XGBoost"])
        assert abs(wm[0] - (r["世界模型 AUROC"] - r["XGBoost AUROC"])) < 6e-4 and abs(cb[0] - (r["组合 AUROC"] - r["XGBoost AUROC"])) < 6e-4, r["终点"]
        rows.append(dict(n=int(r["可评估"]), ev=int(r["发生"]), wm=wm, cb=cb, wm_sig=float(r["Holm P（世界模型）"]) < 0.05, cb_sig=float(r["Holm P（组合）"]) < 0.05))
    sp = pd.read_csv(RUNS / db / "summary_paired_test.csv").set_index("模型")["减XGBoost：平均"]
    DATA[db] = dict(rows=rows, mean_wm=parse(sp["wm"]), mean_cb=parse(sp["xgb+wm"]))

W, H = 183.0, 130.0
X_LAB = 2.5
PW = 52.5
XA = 54.5; XB = XA + PW + 22.0
Y_TOP, Y_BOT = 19.5, 121.0
XLIM = (-0.070, 0.070)

ypos, y = [], 1.0
for i in range(len(OUTCOMES)):
    if i == N_PRIMARY: y += 1.15
    ypos.append(y); y += 1.0
Y_HEAD = (0.05, ypos[N_PRIMARY] - 1.05)
Y_MEAN = ypos[-1] + 1.55
YLIM = (Y_MEAN + 0.85, -0.45)

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")


def mm_axes(x, y0, w, h):
    return fig.add_axes([x / W, 1 - (y0 + h) / H, w / W, h / H])


def y_mm(yd):
    return Y_TOP + (yd - YLIM[1]) / (YLIM[0] - YLIM[1]) * (Y_BOT - Y_TOP)


bg.add_patch(Rectangle((X_LAB - 1.0, y_mm(ypos[0] - 0.5)), XB + PW - X_LAB + 1.0, y_mm(ypos[N_PRIMARY - 1] + 0.5) - y_mm(ypos[0] - 0.5), fc=S.CARD, ec="none"))
bg.plot([X_LAB - 1.0, XB + PW], [y_mm(Y_MEAN - 0.85)] * 2, color=S.RULE, lw=0.6)

bg.text(X_LAB, y_mm(Y_HEAD[0]), "Primary outcomes", fontsize=6.2, color=S.MUTED, va="center")
bg.text(X_LAB, y_mm(Y_HEAD[1]), "Secondary outcomes", fontsize=6.2, color=S.MUTED, va="center")
for i, (_, en) in enumerate(OUTCOMES):
    bg.text(X_LAB, y_mm(ypos[i]), en, fontsize=6.8, va="center", fontweight="bold" if i < N_PRIMARY else "normal")
bg.text(X_LAB, y_mm(Y_MEAN), "Mean of 17 outcomes", fontsize=6.8, va="center", fontweight="bold")

OFF = 0.17
for k, ((db, title), x0) in enumerate(zip(DBS, (XA, XB))):
    D = DATA[db]
    ax = mm_axes(x0, Y_TOP, PW, Y_BOT - Y_TOP); ax.patch.set_alpha(0)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06])
    for xv in ax.get_xticks():
        ax.axvline(xv, color=S.RULE, lw=0.45, zorder=0)
    ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
    for i, r in enumerate(D["rows"]):
        for key, col, mk, ms, dy in (("cb", S.COMBO, "s", 3.3, -OFF), ("wm", S.WM, "o", 3.7, OFF)):
            v, lo, hi = r[key]; yy = ypos[i] + dy
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.95, solid_capstyle="butt", zorder=3)
            ax.plot(v, yy, mk, ms=ms, mfc=col if r[key + "_sig"] else "white", mec=col, mew=0.9, zorder=4)
    for key, col, tint, dy in (("mean_cb", S.COMBO, S.T_COMBO, -OFF), ("mean_wm", S.WM, S.T_WM, OFF)):
        v, lo, hi = D[key]; yy = Y_MEAN + dy
        ax.plot([lo, hi], [yy, yy], color=col, lw=0.95, solid_capstyle="butt", zorder=3)
        ax.plot(v, yy, "D", ms=3.0, mfc=tint, mec=col, mew=0.9, zorder=4)
    ax.set_xlabel("Difference in AUROC vs XGBoost (95% CI)", labelpad=2.5)
    wb = dict(boxstyle="square,pad=0.25", fc="white", ec="none")
    ax.text(-0.004, Y_HEAD[0], "← Worse than XGBoost", fontsize=5.8, color=S.MUTED, ha="right", va="center", bbox=wb, zorder=2)
    ax.text(0.004, Y_HEAD[0], "Better than XGBoost →", fontsize=5.8, color=S.MUTED, ha="left", va="center", bbox=wb, zorder=2)
    xe = x0 - 2.5
    bg.text(xe - 14.5, Y_TOP - 4.3, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    bg.text(xe - 10.8, Y_TOP - 4.3, f"{title}, internal test set", fontsize=7.5, fontweight="bold", va="baseline")
    bg.text(xe, y_mm(Y_HEAD[0]), "Events / n", fontsize=6.2, color=S.MUTED, ha="right", va="center")
    for i, r in enumerate(D["rows"]):
        bg.text(xe, y_mm(ypos[i]), f"{r['ev']:,} / {r['n']:,}", fontsize=6.2, color=S.MUTED, ha="right", va="center")

h1 = [Line2D([0], [0], color=S.WM, lw=0.95, marker="o", ms=3.7, mfc=S.WM, mec=S.WM, label="World model − XGBoost"),
      Line2D([0], [0], color=S.COMBO, lw=0.95, marker="s", ms=3.3, mfc=S.COMBO, mec=S.COMBO, label="(XGBoost + world model) − XGBoost")]
h2 = [Line2D([0], [0], ls="none", marker="o", ms=3.7, mfc=S.MUTED, mec=S.MUTED, label="Filled: Holm-adjusted p < 0.05"),
      Line2D([0], [0], ls="none", marker="o", ms=3.7, mfc="white", mec=S.MUTED, mew=0.9, label="Open: Holm-adjusted p ≥ 0.05"),
      Line2D([0], [0], ls="none", marker="D", ms=3.0, mfc=S.CARD, mec=S.MUTED, mew=0.9, label="Diamond: mean of 17 outcomes")]
kw = dict(ncol=3, handlelength=1.9, handletextpad=0.5, columnspacing=1.8, borderaxespad=0, fontsize=6.5)
bg.add_artist(bg.legend(handles=h1, loc="upper left", bbox_to_anchor=(X_LAB / W, 1 - 2.2 / H), **kw))
bg.legend(handles=h2, loc="upper left", bbox_to_anchor=(X_LAB / W, 1 - 6.4 / H), **kw)

S.save(fig, str(HERE.parent / "Figure2_auroc_difference"))
print("saved:", HERE.parent / "Figure2_auroc_difference.png")
