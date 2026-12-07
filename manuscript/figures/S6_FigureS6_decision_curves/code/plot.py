import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
FIG = json.loads((ROOT / "10_事后分析" / "图用数据.json").read_text(encoding="utf-8"))

DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
OUTS = [("death_28d", "28-day in-hospital death"), ("aki_creat", "AKI stage ≥1")]
STY = {"treat_all": dict(color=S.GREY, ls="-", lw=0.8, zorder=2),
       "xgb": dict(color=S.XGB, ls="-", lw=0.95, marker="o", ms=2.5, mfc=S.XGB, mec=S.XGB, mew=0.6, markevery=(1, 6), zorder=3),
       "xgb+wm": dict(color=S.COMBO, ls="-", lw=0.95, marker="s", ms=2.3, mfc=S.COMBO, mec=S.COMBO, mew=0.6, markevery=(5, 6), zorder=4),
       "wm": dict(color=S.WM, ls=(0, (3.2, 1.8)), lw=0.95, marker="o", ms=2.7, mfc="white", mec=S.WM, mew=0.75, markevery=(3, 6), zorder=5)}
LAB = {"xgb": "XGBoost", "wm": "World model", "xgb+wm": "XGBoost + world model (combination: mean of the two probabilities)", "treat_all": "Treat all"}
YMAX = {"death_28d": 0.11, "aki_creat": 0.15}
YMIN = -0.012

W, H = 183.0, 125.5
PW, PH = 73.0, 43.0
XS = [22.0, 22.0 + PW + 12.0]
Y0, GY = 18.0, 9.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")
rd = fig.canvas.get_renderer()

for k, (db, dbn) in enumerate(DBS):
    x = XS[k]
    bg.text(x - 0.3, Y0 - 3.4, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    t = bg.text(x + 3.6, Y0 - 3.4, dbn, fontsize=7.5, fontweight="bold", va="baseline")
    x_end = bg.transData.inverted().transform((t.get_window_extent(rd).x1, 0))[0]
    bg.text(x_end + 1.3, Y0 - 3.4, "internal test set", fontsize=6.3, color=S.MUTED, va="baseline")
    for r_, (e, en) in enumerate(OUTS):
        y = Y0 + r_ * (PH + GY)
        d = FIG[db]["dca"][e]
        g = np.array(d["grid"]) * 100
        assert len(g) == 50 and abs(g[0] - 1) < 1e-9 and abs(g[-1] - 50) < 1e-9
        assert max(max(d[m]) for m in ("xgb", "wm", "xgb+wm", "treat_all")) < YMAX[e], "纵轴范围不够"
        assert min(min(d[m]) for m in ("xgb", "wm", "xgb+wm")) > YMIN, "模型净获益低于纵轴下限"
        ax = fig.add_axes([x / W, 1 - (y + PH) / H, PW / W, PH / H])
        ax.set_xlim(0, 51); ax.set_ylim(YMIN, YMAX[e])
        ax.set_xticks([1, 10, 20, 30, 40, 50])
        ax.set_yticks(np.arange(0, YMAX[e] + 1e-9, 0.02 if e == "death_28d" else 0.03))
        ax.grid(color=S.RULE, lw=0.6); ax.set_axisbelow(True)
        ax.axhline(0, color=S.GREY, lw=0.8, ls=(0, (2, 2)), zorder=2)
        for m in ("treat_all", "xgb", "xgb+wm", "wm"):
            ax.plot(g, d[m], **STY[m])
        if r_ == 1: ax.set_xlabel("Risk threshold (%)")
        else: ax.tick_params(labelbottom=False)
        if k == 0:
            ax.set_ylabel("Net benefit")
            bg.text(x - 17.0, y + PH / 2, en, fontsize=7.5, fontweight="bold", rotation=90, ha="center", va="center")
        else: ax.tick_params(labelleft=False)
        ta = np.array(d["treat_all"]); cross = g[np.argmax(ta < 0)]
        print(f"{dbn:9s} {en:25s} treat-all < 0 from {cross:.0f}%  " + "  ".join(
            f"t={int(t_)}%: XGB {d['xgb'][i]:.4f} WM {d['wm'][i]:.4f} combo {d['xgb+wm'][i]:.4f}" for t_, i in ((5, 4), (10, 9), (20, 19), (40, 39))))

drop = ("zorder", "markevery")
hd = [Line2D([0], [0], label=LAB["xgb"], **{k: v for k, v in STY["xgb"].items() if k not in drop}),
      Line2D([0], [0], label=LAB["wm"], **{k: v for k, v in STY["wm"].items() if k not in drop}),
      Line2D([0], [0], label=LAB["xgb+wm"], **{k: v for k, v in STY["xgb+wm"].items() if k not in drop}),
      Line2D([0], [0], label=LAB["treat_all"], **{k: v for k, v in STY["treat_all"].items() if k not in drop}),
      Line2D([0], [0], color=S.GREY, lw=0.8, ls=(0, (2, 2)), label="Treat none")]
kw = dict(handlelength=2.8, handletextpad=0.6, columnspacing=2.0, borderaxespad=0, fontsize=6.5)
bg.add_artist(bg.legend(handles=hd[:3], loc="upper left", bbox_to_anchor=(XS[0] / W, 1 - 2.0 / H), ncol=3, **kw))
bg.legend(handles=hd[3:], loc="upper left", bbox_to_anchor=(XS[0] / W, 1 - 6.2 / H), ncol=2, **kw)

S.save(fig, str(HERE.parent / "FigureS6_decision_curves"))
print("saved:", HERE.parent / "FigureS6_decision_curves.png")
