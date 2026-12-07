import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
HOSP = json.loads((ROOT / "10_事后分析" / "图用数据.json").read_text(encoding="utf-8"))["eicu"]["hospital"]
OUTS = [("death_28d", "28-day in-hospital death"), ("aki_creat", "AKI stage ≥1")]
SER = [("cb", "d2", "s2", "组合−XGBoost", S.COMBO, S.T_COMBO, "s", 2.7), ("wm", "d1", "s1", "世界模型−XGBoost", S.WM, S.T_WM, "o", 3.0)]
MIN_CELL = 10
Z = 1.96


def sgn(v, d=4):
    return f"{v:+.{d}f}".replace("-", "−")


def load(e):
    hs = [h for h in HOSP[e]["hospitals"] if int(h["人数"]) >= MIN_CELL]
    hs = sorted(hs, key=lambda h: (-int(h["人数"]), -int(h["发生"])))
    rows = []
    for i, h in enumerate(hs):
        r = dict(label=f"Hospital {i + 1}", n=f"{int(h['人数']):,}", ev="<10" if int(h["发生"]) < MIN_CELL else f"{int(h['发生']):,}")
        for key, d_, s_, _, _, _, _, _ in SER:
            r[key] = (h[d_], h[d_] - Z * h[s_], h[d_] + Z * h[s_])
        rows.append(r)
    meta = {key: HOSP[e]["meta"][mk] for key, _, _, mk, _, _, _, _ in SER}
    for key in meta:
        assert int(meta[key]["医院数"]) == len(HOSP[e]["hospitals"]) == len(rows), "合并值用到的医院数与画出的行数不一致"
    return rows, meta


DATA = {e: load(e) for e, _ in OUTS}

W = 183.0
PITCH = 3.45
XLIMS = {"death_28d": (-0.125, 0.105), "aki_creat": (-0.215, 0.145)}
C_N, C_E, C_AX = 25.0, 34.5, 37.0
GAP = 6.5
SCALE = (W - 2.5 - 2.5 - 2 * C_AX - GAP) / sum(b - a for a, b in XLIMS.values())
AXW = {e: (XLIMS[e][1] - XLIMS[e][0]) * SCALE for e, _ in OUTS}
PX = {"death_28d": 2.5}; PX["aki_creat"] = PX["death_28d"] + C_AX + AXW["death_28d"] + GAP
Y_TOP = 15.5
NMAX = max(len(DATA[e][0]) for e, _ in OUTS)
Y_HEADROW, POOL_GAP = -0.75, 1.55
H = Y_TOP + (NMAX + POOL_GAP + 0.9 - (Y_HEADROW - 0.65)) * PITCH + 9.5 + 11.0
OFF = 0.19

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")

for k, (e, en) in enumerate(OUTS):
    rows, meta = DATA[e]; n = len(rows); x0 = PX[e]
    y_pool = n - 0.5 + POOL_GAP
    ylim = (y_pool + 0.9, Y_HEADROW - 0.65)
    y_bot = Y_TOP + (ylim[0] - ylim[1]) * PITCH
    y_mm = lambda yd: Y_TOP + (yd - ylim[1]) * PITCH
    ax = fig.add_axes([(x0 + C_AX) / W, 1 - y_bot / H, AXW[e] / W, (y_bot - Y_TOP) / H]); ax.patch.set_alpha(0)
    ax.set_xlim(*XLIMS[e]); ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    tk = np.round(np.arange(-0.20, 0.151, 0.05), 2); tk = tk[(tk > XLIMS[e][0]) & (tk < XLIMS[e][1])]
    ax.set_xticks(tk); ax.set_xticklabels(["0" if abs(t) < 1e-9 else f"{t:.2f}".replace("-", "−") for t in tk])
    for xv in tk:
        ax.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
    ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
    ax.set_xlabel("Difference in AUROC (95% CI)", labelpad=2.5)
    wb = dict(boxstyle="square,pad=0.2", fc="white", ec="none")
    ax.text(-0.004, Y_HEADROW, "← Worse", fontsize=5.6, color=S.MUTED, ha="right", va="center", bbox=wb, zorder=2)
    ax.text(0.004, Y_HEADROW, "Better →", fontsize=5.6, color=S.MUTED, ha="left", va="center", bbox=wb, zorder=2)
    bg.text(x0, Y_TOP - 4.4, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    t = bg.text(x0 + 3.9, Y_TOP - 4.4, en, fontsize=7.5, fontweight="bold", va="baseline")
    x_end = bg.transData.inverted().transform((t.get_window_extent(fig.canvas.get_renderer()).x1, 0))[0]
    bg.text(x_end + 1.5, Y_TOP - 4.4, f"{n} hospitals", fontsize=6.3, color=S.MUTED, va="baseline")
    bg.text(x0 + C_N, y_mm(Y_HEADROW), "Patients", fontsize=5.8, color=S.MUTED, ha="right", va="center")
    bg.text(x0 + C_E, y_mm(Y_HEADROW), "Events", fontsize=5.8, color=S.MUTED, ha="right", va="center")
    lo_all, hi_all = [], []
    for i, r in enumerate(rows):
        yy = i + 0.5
        bg.text(x0, y_mm(yy), r["label"], fontsize=6.3, va="center")
        bg.text(x0 + C_N, y_mm(yy), r["n"], fontsize=6.0, color=S.MUTED, ha="right", va="center")
        bg.text(x0 + C_E - 1.2, y_mm(yy), r["ev"], fontsize=6.0, color=S.MUTED, ha="right", va="center")
        for (key, _, _, _, col, _, mk, ms), dy in zip(SER, (-OFF, OFF)):
            v, lo, hi = r[key]; lo_all.append(lo); hi_all.append(hi)
            ax.plot([lo, hi], [yy + dy] * 2, color=col, lw=0.9, solid_capstyle="butt", zorder=3)
            ax.plot(v, yy + dy, mk, ms=ms, mfc=col, mec=col, mew=0.6, zorder=4)
    assert XLIMS[e][0] < min(lo_all) and max(hi_all) < XLIMS[e][1], (e, min(lo_all), max(hi_all))
    bg.plot([x0 - 0.5, x0 + C_AX + AXW[e]], [y_mm(n + POOL_GAP / 2 - 0.35)] * 2, color=S.RULE, lw=0.6)
    bg.text(x0, y_mm(y_pool), "Pooled, random effects", fontsize=6.3, fontweight="bold", va="center")
    hh = 0.30
    for (key, _, _, _, col, tint, mk, ms), dy in zip(SER, (-0.33, 0.33)):
        m = meta[key]; mu, lo, hi = m["合并差值"], m["下限"], m["上限"]
        ax.add_patch(Polygon([(lo, y_pool + dy), (mu, y_pool + dy - hh), (hi, y_pool + dy), (mu, y_pool + dy + hh)], closed=True, fc=col, ec=col, lw=0.6, zorder=4))
    yb = y_bot + 9.5
    bg.text(x0 + C_AX, yb + 1.2, "Pooled difference (95% CI); I²", fontsize=5.8, color=S.MUTED, va="center")
    for j, (key, _, _, _, col, _, mk, ms) in enumerate(SER):
        m = meta[key]; yl = yb + 4.3 + j * 3.1
        bg.plot([x0 + C_AX + 1.0], [yl], mk, ms=ms, mfc=col, mec=col, mew=0.6)
        bg.text(x0 + C_AX + 3.0, yl, f"{sgn(m['合并差值'])} ({sgn(m['下限'])} to {sgn(m['上限'])}); {m['I2'] * 100:.0f}%", fontsize=6.0, color=col, va="center")
        print(f"{en:25s} {key}: pooled {m['合并差值']:+.4f} ({m['下限']:+.4f}, {m['上限']:+.4f}), I2 {m['I2'] * 100:.1f}%, tau2 {m['tau2']:.2e}, P(Q) {m['Q 的 P']:.3f}, k={int(m['医院数'])}")
    for r in rows:
        print(f"   {r['label']:12s} n={r['n']:>4s} events={r['ev']:>3s}  combo−XGB {r['cb'][0]:+.4f} ({r['cb'][1]:+.4f}, {r['cb'][2]:+.4f})   WM−XGB {r['wm'][0]:+.4f} ({r['wm'][1]:+.4f}, {r['wm'][2]:+.4f})")

h1 = [Line2D([0], [0], color=S.COMBO, lw=0.9, marker="s", ms=2.7, mfc=S.COMBO, mec=S.COMBO, label="(XGBoost + world model) − XGBoost"),
      Line2D([0], [0], color=S.WM, lw=0.9, marker="o", ms=3.0, mfc=S.WM, mec=S.WM, label="World model − XGBoost"),
      Line2D([0], [0], ls="none", marker="D", ms=3.0, mfc=S.MUTED, mec=S.MUTED, label="Diamond: random-effects pooled estimate (width = 95% CI)")]
bg.legend(handles=h1, loc="upper left", bbox_to_anchor=(2.5 / W, 1 - 2.0 / H), ncol=3, handlelength=1.9, handletextpad=0.5, columnspacing=1.8, borderaxespad=0, fontsize=6.5)

S.save(fig, str(HERE.parent / "FigureS8_hospital_forest"))
print(f"saved: {HERE.parent / 'FigureS8_hospital_forest.png'}  ({W:.0f} × {H:.1f} mm)")
