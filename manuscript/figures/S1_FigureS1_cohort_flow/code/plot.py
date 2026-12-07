import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
TAB = ROOT / "10_事后分析" / "表格"
K_EXT, K_MAIN, K_24, K_TR, K_VA, K_TE = "提取的 ICU 住院", "主分析人群", "入 ICU 满 24 小时仍在 ICU（分析人群）", "其中训练集", "其中验证集", "其中测试集"


def counts(db):
    d = pd.read_csv(TAB / f"{db}_A13_人群流程.csv")
    n = {str(k).strip(): int(v) for k, v in zip(d["步骤"], d["人数"])}
    assert n[K_TR] + n[K_VA] + n[K_TE] == n[K_24], db
    assert n[K_EXT] > n[K_MAIN] > n[K_24] and min(n.values()) >= 10
    return n


def show(v):
    return f"{v:,}" if v >= 10 else "<10"


COLS = [
    dict(db="mimic", letter="a", name="MIMIC-IV", sub="1 academic centre · Boston, USA · 2008–2022",
         extract="First ICU stay of adults (≥18 years) in eight adult\nICU types, with valid times and with heart rate\nand blood pressure in the first 24 h",
         main="Core treatment records available (input and\nprocedure events recorded), ICU stay ≥6 h and\nmodelling sequence ≥2 h",
         ex1="No input or procedure events\nrecorded, ICU stay <6 h, or\nmodelling sequence <2 h"),
    dict(db="eicu", letter="b", name="eICU-CRD", sub="207 hospitals · USA · 2014–2015",
         extract="One hospitalisation per patient (first ICU stay),\nadults, with heart rate and blood pressure\nin the first 24 h",
         main="Hospital reports vasoactive infusions, ventilator\nsettings and sedative or opioid infusions (102 of\n207 hospitals), ICU stay ≥6 h and sequence ≥2 h",
         ex1="Hospital without these core\ntreatment records, ICU stay\n<6 h, or modelling sequence\n<2 h"),
]
EX2 = "Left the ICU or died\nbefore hour 24"

W, H = 183.0, 112.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def box(x, y, w, h, fc="white", ec=S.GREY, lw=0.6, r=1.4, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def txt(x, y, s, size=6.2, color=S.INK, weight="normal", ha="left", va="center", ls=1.28, z=5):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=ls, zorder=z)


def arrow(x0, y0, x1, y1, head=True):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>" if head else "-", mutation_scale=6, lw=0.8, color=S.MUTED, zorder=3, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt"))


MW, SW, GAP = 52.0, 31.5, 4.5
Y1, H1 = 14.0, 19.0
Y2, H2 = 44.0, 19.0
Y3, H3 = 74.0, 9.5
Y4, H4 = 93.5, 11.0
for x0, c in zip((2.5, 93.5), COLS):
    n = counts(c["db"])
    cx = x0 + MW / 2
    sx = x0 + MW + GAP
    txt(x0 - 1.5, 4.2, c["letter"], size=9, weight="bold")
    txt(x0 + 3.5, 4.2, c["name"], size=8, weight="bold")
    txt(x0 + 3.5, 8.6, c["sub"], size=6.2, color=S.MUTED)

    box(x0, Y1, MW, H1)
    txt(x0 + 2.5, Y1 + 4.0, "ICU stays extracted", size=7, weight="bold")
    txt(x0 + MW - 2.5, Y1 + 4.0, show(n[K_EXT]), size=8, weight="bold", ha="right")
    txt(x0 + 2.5, Y1 + 12.2, c["extract"], color=S.MUTED)
    box(x0, Y2, MW, H2)
    txt(x0 + 2.5, Y2 + 4.0, "Main analysis population", size=7, weight="bold")
    txt(x0 + MW - 2.5, Y2 + 4.0, show(n[K_MAIN]), size=8, weight="bold", ha="right")
    txt(x0 + 2.5, Y2 + 12.2, c["main"], color=S.MUTED)
    box(x0, Y3, MW, H3, fc=S.T_NAVY, ec=S.NAVY, lw=0.9)
    txt(x0 + 2.5, Y3 + H3 / 2 - 1.5, "Still in ICU at 24 h", size=7, weight="bold", color=S.NAVY)
    txt(x0 + 2.5, Y3 + H3 / 2 + 1.9, "analysis cohort", size=6.2, color=S.NAVY)
    txt(x0 + MW - 2.5, Y3 + H3 / 2, show(n[K_24]), size=8, weight="bold", ha="right", color=S.NAVY)

    for ya, yb, hgt, k_from, k_to, why in ((Y1 + H1, Y2, 18.0, K_EXT, K_MAIN, c["ex1"]), (Y2 + H2, Y3, 12.5, K_MAIN, K_24, EX2)):
        ym = (ya + yb) / 2
        arrow(cx, ya, cx, yb)
        arrow(cx, ym, sx, ym)
        box(sx, ym - hgt / 2, SW, hgt, fc=S.CARD, ec="none")
        top = ym - hgt / 2
        txt(sx + 2.2, top + 3.6, "Excluded", size=6.6, weight="bold")
        txt(sx + SW - 2.2, top + 3.6, show(n[k_from] - n[k_to]), size=7.2, weight="bold", ha="right")
        txt(sx + 2.2, top + 6.4, why, size=6.0, color=S.MUTED, va="top")

    bw = (MW - 2 * 2.0) / 3
    yb = (Y3 + H3 + Y4) / 2
    arrow(cx, Y3 + H3, cx, yb, head=False)
    xs = [x0 + i * (bw + 2.0) for i in range(3)]
    arrow(xs[0] + bw / 2, yb, xs[2] + bw / 2, yb, head=False)
    for x, lab, key in zip(xs, ("Training", "Validation", "Test"), (K_TR, K_VA, K_TE)):
        test = key == K_TE
        arrow(x + bw / 2, yb, x + bw / 2, Y4)
        box(x, Y4, bw, H4, fc=S.T_NAVY if test else "white", ec=S.NAVY if test else S.GREY, lw=0.9 if test else 0.6)
        txt(x + bw / 2, Y4 + 4.4, lab, size=6.6, ha="center", va="baseline", color=S.NAVY if test else S.INK, weight="bold" if test else "normal")
        txt(x + bw / 2, Y4 + 8.6, show(n[key]), size=7.6, weight="bold", ha="center", va="baseline", color=S.NAVY if test else S.INK)
    txt(x0, Y4 + H4 + 3.6, "Patient-level split (70/15/15), stratified by in-hospital death", size=6.0, color=S.MUTED)

S.save(fig, str(HERE.parent / "FigureS1_cohort_flow"))
print("saved", HERE.parent / "FigureS1_cohort_flow.png")
