import json
import logging
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
FIG = json.loads((ROOT / "10_事后分析" / "图用数据.json").read_text(encoding="utf-8"))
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
    rows = FIG[db]["sofa"]
    assert [r["终点"] for r in rows] == [c for c, _ in OUTCOMES], "终点顺序与预期不一致"
    out = []
    for r in rows:
        dx, dw = parse(r["XGBoost−SOFA"]), parse(r["世界模型−SOFA"])
        assert abs(dx[0] - (r["XGBoost"] - r["SOFA"])) < 6e-4 and abs(dw[0] - (r["世界模型"] - r["SOFA"])) < 6e-4, r["终点"]
        out.append(dict(sofa=r["SOFA"], xgb=r["XGBoost"], wm=r["世界模型"], cb=r["组合"], dx=dx, dw=dw))
    DATA[db] = out

W, H = 183.0, 123.5
X_LAB = 2.5
AW, DW = 35.0, 25.5
XA = [41.0, 114.0]
XD = [x + AW + 6.0 for x in XA]
Y_TOP, Y_BOT = 17.0, 111.0
XLIM_A, XLIM_D = (0.48, 1.0), (0.0, 0.41)

ypos, y = [], 1.0
for i in range(len(OUTCOMES)):
    if i == N_PRIMARY: y += 1.15
    ypos.append(y); y += 1.0
Y_HEAD = (0.05, ypos[N_PRIMARY] - 1.05)
YLIM = (ypos[-1] + 0.75, -0.45)

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")


def mm_axes(x, w):
    a = fig.add_axes([x / W, 1 - Y_BOT / H, w / W, (Y_BOT - Y_TOP) / H]); a.patch.set_alpha(0)
    a.set_ylim(*YLIM); a.set_yticks([]); a.spines["left"].set_visible(False)
    return a


def y_mm(yd):
    return Y_TOP + (yd - YLIM[1]) / (YLIM[0] - YLIM[1]) * (Y_BOT - Y_TOP)


bg.add_patch(Rectangle((X_LAB - 1.0, y_mm(ypos[0] - 0.5)), XD[1] + DW - X_LAB + 1.0, y_mm(ypos[N_PRIMARY - 1] + 0.5) - y_mm(ypos[0] - 0.5), fc=S.CARD, ec="none"))
bg.text(X_LAB, y_mm(Y_HEAD[0]), "Primary outcomes", fontsize=6.2, color=S.MUTED, va="center")
bg.text(X_LAB, y_mm(Y_HEAD[1]), "Secondary outcomes", fontsize=6.2, color=S.MUTED, va="center")
for i, (_, en) in enumerate(OUTCOMES):
    bg.text(X_LAB, y_mm(ypos[i]), en, fontsize=6.8, va="center", fontweight="bold" if i < N_PRIMARY else "normal")

O3 = 0.25
O2 = 0.17
MK = {"sofa": dict(marker="D", ms=2.9, mfc=S.GREY, mec=S.GREY, mew=0.6), "xgb": dict(marker="o", ms=3.1, mfc=S.XGB, mec=S.XGB, mew=0.6),
      "wm": dict(marker="o", ms=3.1, mfc=S.WM, mec=S.WM, mew=0.6), "cb": dict(marker="s", ms=2.8, mfc=S.COMBO, mec=S.COMBO, mew=0.6)}
for k, (db, title) in enumerate(DBS):
    D = DATA[db]
    ax = mm_axes(XA[k], AW); ax.set_xlim(*XLIM_A)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    for xv in ax.get_xticks():
        ax.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
    for i, r in enumerate(D):
        yy = ypos[i]
        assert XLIM_A[0] < r["sofa"] and max(r["xgb"], r["wm"], r["cb"]) < XLIM_A[1]
        ax.plot([r["sofa"], max(r["xgb"], r["wm"], r["cb"])], [yy, yy], color=S.RULE, lw=0.9, solid_capstyle="butt", zorder=1)
        ax.plot(r["sofa"], yy, ls="none", zorder=3, **MK["sofa"])
        for key, dy in (("xgb", -O3), ("wm", 0.0), ("cb", O3)):
            ax.plot(r[key], yy + dy, ls="none", zorder=4, **MK[key])
    ax.set_xlabel("AUROC", labelpad=2.5)
    wb = dict(boxstyle="square,pad=0.25", fc="white", ec="none")
    ax.text(0.74, Y_HEAD[0], "AUROC", fontsize=5.8, color=S.MUTED, ha="center", va="center", bbox=wb, zorder=2)
    ad = mm_axes(XD[k], DW); ad.set_xlim(*XLIM_D)
    ad.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ad.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
    for xv in ad.get_xticks()[1:]:
        ad.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
    ad.axvline(0, color=S.INK, lw=0.7, zorder=1)
    for i, r in enumerate(D):
        for key, mk, dy in (("dx", "xgb", -O2), ("dw", "wm", O2)):
            v, lo, hi = r[key]; yy = ypos[i] + dy
            assert 0 <= lo and hi < XLIM_D[1], (db, i, key)
            ad.plot([lo, hi], [yy, yy], color=MK[mk]["mfc"], lw=0.95, solid_capstyle="butt", zorder=3)
            ad.plot(v, yy, ls="none", zorder=4, **MK[mk])
    ad.set_xlabel("Difference in AUROC\nvs SOFA (95% CI)", labelpad=2.5, linespacing=1.15)
    ad.text(0.205, Y_HEAD[0], "Model − SOFA", fontsize=5.8, color=S.MUTED, ha="center", va="center", bbox=wb, zorder=2)
    bg.text(XA[k] - 0.3, Y_TOP - 4.3, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    bg.text(XA[k] + 3.6, Y_TOP - 4.3, f"{title}, internal test set", fontsize=7.5, fontweight="bold", va="baseline")
    for i, ((_, en), r) in enumerate(zip(OUTCOMES, D)):
        print(f"{title:9s} {en:28s} SOFA {r['sofa']:.4f}  XGB {r['xgb']:.4f}  WM {r['wm']:.4f}  combo {r['cb']:.4f}   XGB−SOFA {r['dx']}  WM−SOFA {r['dw']}")

hd = [Line2D([0], [0], ls="none", label="Worst SOFA score in the first 24 h", **MK["sofa"]), Line2D([0], [0], ls="none", label="XGBoost", **MK["xgb"]),
      Line2D([0], [0], ls="none", label="World model", **MK["wm"]), Line2D([0], [0], ls="none", label="XGBoost + world model", **MK["cb"])]
bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(X_LAB / W, 1 - 2.2 / H), ncol=4, handlelength=1.2, handletextpad=0.4, columnspacing=1.8, borderaxespad=0, fontsize=6.5)

S.save(fig, str(HERE.parent / "FigureS9_sofa_comparison"))
print("saved:", HERE.parent / "FigureS9_sofa_comparison.png")
