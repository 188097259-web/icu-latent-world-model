import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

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
OUTCOMES = [("death_28d", "28-day in-hospital death"), ("aki_creat", "AKI stage ≥1"), ("death_7d", "7-day in-hospital death"), ("death_14d", "14-day in-hospital death"),
            ("icu_death", "ICU death"), ("aki_creat_s2", "AKI stage ≥2"), ("vaso", "New vasopressor"), ("vent", "New invasive ventilation"), ("hfnc_niv", "New HFNC or NIV"),
            ("rrt", "New RRT"), ("blood", "Transfusion"), ("care_limit", "Limited or comfort care"), ("plt_lt100", "Platelets <100 ×$10^9$/L"),
            ("k_ge6", "Potassium ≥6.0 mmol/L"), ("bili_ge2", "Bilirubin ≥2 mg/dL"), ("glucose_lt54", "Glucose <54 mg/dL"), ("ph_lt720", "pH <7.20")]
N_PRIMARY = 2
SCEN = [("MIMIC → eICU", "MIMIC-IV →\neICU-CRD"), ("eICU → MIMIC", "eICU-CRD →\nMIMIC-IV"), ("eICU 按医院", "eICU-CRD,\nheld-out hospitals"), ("MIMIC 按年份", "MIMIC-IV,\n2017 onward")]
MOD = {"xgb": "XGBoost", "wm": "世界模型", "cb": "XGBoost + 世界模型"}

ep = pd.read_csv(TAB / "外部验证_各终点.csv"); ep = ep[ep["评估人群"] == "外部"]
am = pd.read_csv(TAB / "外部验证_各模型.csv"); am = am[(am["评估人群"] == "外部") & (am["模型"] == "XGBoost")].set_index("场景")
DATA, NPAT = {}, {}
for sc, _ in SCEN:
    NPAT[sc] = int(am.loc[sc, "人数"]); rows = []
    for e, _ in OUTCOMES:
        g = ep[(ep["场景"] == sc) & (ep["终点"] == e)].set_index("模型")
        assert all(m in g.index for m in MOD.values()) and g.index.is_unique, (sc, e)
        r = {k: float(g.loc[m, "AUROC"]) for k, m in MOD.items()}
        for k in ("wm", "cb"):
            d, lo, hi = (float(g.loc[MOD[k], c]) for c in ("减 XGBoost", "下限", "上限"))
            assert abs(d - (r[k] - r["xgb"])) < 1.01e-4 and lo <= d <= hi, (sc, e, k)
            r["d" + k] = (d, lo, hi)
        rows.append(r)
    DATA[sc] = rows

W = 183.0
X_LAB = 2.5
AXW, GX = 32.5, 3.3
XS = [39.0 + i * (AXW + GX) for i in range(4)]
PITCH = 3.8
ypos, y = [], 1.0
for i in range(len(OUTCOMES)):
    if i == N_PRIMARY: y += 1.15
    ypos.append(y); y += 1.0
Y_HEAD = (0.05, ypos[N_PRIMARY] - 1.05)
YLIM = (ypos[-1] + 0.75, -0.45)
BH = (YLIM[0] - YLIM[1]) * PITCH
YA = 25.0
YB = YA + BH + 26.5
H = YB + BH + 10.5
assert H <= 220, H
XLIM_A, XLIM_D = (0.672, 0.968), (-0.072, 0.082)

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")
MK = {"xgb": dict(marker="o", ms=3.0, mfc=S.XGB, mec=S.XGB, mew=0.6), "wm": dict(marker="o", ms=3.0, mfc=S.WM, mec=S.WM, mew=0.6),
      "cb": dict(marker="s", ms=2.7, mfc=S.COMBO, mec=S.COMBO, mew=0.6)}
O3, O2 = 0.24, 0.17


def block(y_top, letter, title, kind):
    y_mm = lambda yd: y_top + (yd - YLIM[1]) * PITCH
    bg.add_patch(Rectangle((X_LAB - 1.0, y_mm(ypos[0] - 0.5)), XS[-1] + AXW - X_LAB + 1.0, y_mm(ypos[N_PRIMARY - 1] + 0.5) - y_mm(ypos[0] - 0.5), fc=S.CARD, ec="none"))
    bg.text(X_LAB, y_top - 14.2, letter, fontsize=9, fontweight="bold", va="baseline")
    bg.text(X_LAB + 3.9, y_top - 14.2, title, fontsize=7.5, fontweight="bold", va="baseline")
    bg.plot([XS[0], XS[-1] + AXW], [y_top - 12.4] * 2, color=S.RULE, lw=0.6)
    bg.text(X_LAB, y_mm(Y_HEAD[0]), "Primary outcomes", fontsize=6.2, color=S.MUTED, va="center")
    bg.text(X_LAB, y_mm(Y_HEAD[1]), "Secondary outcomes", fontsize=6.2, color=S.MUTED, va="center")
    for i, (_, en) in enumerate(OUTCOMES):
        bg.text(X_LAB, y_mm(ypos[i]), en, fontsize=6.6, va="center", fontweight="bold" if i < N_PRIMARY else "normal")
    for c, (sc, sen) in enumerate(SCEN):
        ax = fig.add_axes([XS[c] / W, 1 - (y_top + BH) / H, AXW / W, BH / H]); ax.patch.set_alpha(0)
        ax.set_ylim(*YLIM); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        bg.text(XS[c] + AXW / 2, y_top - 6.6, sen, fontsize=6.6, fontweight="bold", ha="center", va="center", linespacing=1.1)
        bg.text(XS[c] + AXW / 2, y_top - 1.6, f"n = {NPAT[sc]:,}", fontsize=5.8, color=S.MUTED, ha="center", va="center")
        if kind == "auroc":
            ax.set_xlim(*XLIM_A); ax.set_xticks([0.70, 0.80, 0.90]); ax.set_xticklabels(["0.70", "0.80", "0.90"])
            for xv in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
                ax.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
            for i, r in enumerate(DATA[sc]):
                v = [r["xgb"], r["wm"], r["cb"]]; assert XLIM_A[0] < min(v) and max(v) < XLIM_A[1], (sc, i)
                ax.plot([min(v), max(v)], [ypos[i]] * 2, color=S.RULE, lw=0.9, solid_capstyle="butt", zorder=1)
                for key, dy in (("xgb", -O3), ("wm", 0.0), ("cb", O3)):
                    ax.plot(r[key], ypos[i] + dy, ls="none", zorder=4, **MK[key])
        else:
            ax.set_xlim(*XLIM_D); ax.set_xticks([-0.05, 0, 0.05]); ax.set_xticklabels(["−0.05", "0", "0.05"])
            for xv in (-0.05, 0.05):
                ax.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
            ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
            for i, r in enumerate(DATA[sc]):
                for key, dy in (("cb", -O2), ("wm", O2)):
                    d, lo, hi = r["d" + key]; assert XLIM_D[0] < lo and hi < XLIM_D[1], (sc, i, key)
                    ax.plot([lo, hi], [ypos[i] + dy] * 2, color=MK[key]["mfc"], lw=0.9, solid_capstyle="butt", zorder=3)
                    ax.plot(d, ypos[i] + dy, ls="none", zorder=4, **MK[key])
    xl = "AUROC" if kind == "auroc" else "Difference in AUROC vs XGBoost (95% CI)"
    bg.text((XS[0] + XS[-1] + AXW) / 2, y_top + BH + 7.3, xl, fontsize=7, ha="center", va="center")


block(YA, "a", "AUROC in external patients", "auroc")
block(YB, "b", "Difference from XGBoost in the same patients", "diff")

hd = [Line2D([0], [0], ls="none", label="XGBoost", **MK["xgb"]), Line2D([0], [0], ls="none", label="World model", **MK["wm"]),
      Line2D([0], [0], ls="none", label="XGBoost + world model", **MK["cb"])]
bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(X_LAB / W, 1 - 2.2 / H), ncol=3, handlelength=1.2, handletextpad=0.4, columnspacing=1.8, borderaxespad=0, fontsize=6.5)

for sc, sen in SCEN:
    for (e, en), r in zip(OUTCOMES, DATA[sc]):
        print(f"{sen.replace(chr(10), ' '):30s} {en:28s} XGB {r['xgb']:.4f} WM {r['wm']:.4f} combo {r['cb']:.4f}  WM−XGB {r['dwm']}  combo−XGB {r['dcb']}")
S.save(fig, str(HERE.parent / "FigureS11_external_by_outcome"))
print(f"saved: {HERE.parent / 'FigureS11_external_by_outcome.png'}  ({W:.0f} × {H:.1f} mm)")
