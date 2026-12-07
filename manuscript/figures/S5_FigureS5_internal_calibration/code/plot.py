import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
FIG = json.loads((ROOT / "10_事后分析" / "图用数据.json").read_text(encoding="utf-8"))
TAB = ROOT / "10_事后分析" / "表格"

DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
OUTS = [("death_28d", "28 天内住院死亡", "28-day in-hospital death"), ("aki_creat", "AKI 1 期及以上", "AKI stage ≥1")]
MODELS = [("xgb", "XGBoost", "XGBoost"), ("wm", "世界模型", "World model"), ("xgb+wm", "XGBoost + 世界模型", "Combination")]
STY = {"xgb": dict(color=S.XGB, ls="-", lw=0.95, marker="o", ms=2.5, mfc=S.XGB, mec=S.XGB, mew=0.6, zorder=3),
       "wm": dict(color=S.WM, ls=(0, (3.2, 1.8)), lw=0.95, marker="o", ms=2.7, mfc="white", mec=S.WM, mew=0.75, zorder=4),
       "xgb+wm": dict(color=S.COMBO, ls="-", lw=0.95, marker="s", ms=2.3, mfc=S.COMBO, mec=S.COMBO, mew=0.6, zorder=5)}
LIM, ZOOM = 0.72, 0.16
SHOW_LT10_IN_FULL = False

CAL = {db: pd.read_csv(TAB / f"{db}_A2_校准.csv") for db, _ in DBS}
for db, _ in DBS:
    for e, _, _ in OUTS:
        for m, _, _ in MODELS:
            c = FIG[db]["calibration"][e][m]
            assert len(c["pred"]) == len(c["obs"]) == len(c["n"]) == len(c["events_ge10"]) == 10 and min(c["n"]) >= 10, (db, e, m)
            assert max(c["pred"] + c["obs"]) < LIM, "坐标范围不够"


def stats(db, cn, mcn):
    r = CAL[db][(CAL[db]["终点"] == cn) & (CAL[db]["模型"] == mcn)]
    assert len(r) == 1, (db, cn, mcn)
    return float(r["校准斜率"].iloc[0]), float(r["校准截距"].iloc[0])


def sgn(v, d=2):
    return f"{v:+.{d}f}".replace("-", "−")


W, H = 183.0, 101.0
PS = 32.0
XS = [19.0, 60.5, 106.5, 148.0]
Y0, GY = 19.5, 8.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")
rd = fig.canvas.get_renderer()

for k, (db, dbn) in enumerate(DBS):
    xf, xz = XS[2 * k], XS[2 * k + 1]
    bg.text(xf - 0.3, Y0 - 6.6, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    t = bg.text(xf + 3.6, Y0 - 6.6, dbn, fontsize=7.5, fontweight="bold", va="baseline")
    x_end = bg.transData.inverted().transform((t.get_window_extent(rd).x1, 0))[0]
    bg.text(x_end + 1.3, Y0 - 6.6, "internal test set", fontsize=6.3, color=S.MUTED, va="baseline")
    bg.text(xf, Y0 - 2.0, "Tenths of predicted risk", fontsize=6.0, color=S.MUTED, va="baseline")
    bg.text(xz, Y0 - 2.0, "Shaded range, magnified", fontsize=6.0, color=S.MUTED, va="baseline")
    for r_, (e, cn, en) in enumerate(OUTS):
        y = Y0 + r_ * (PS + GY)
        cu = FIG[db]["calibration"][e]
        ax = fig.add_axes([xf / W, 1 - (y + PS) / H, PS / W, PS / H])
        ax.set_xlim(0, LIM); ax.set_ylim(0, LIM); ax.set_aspect("equal")
        tk = np.arange(0, LIM + 1e-9, 0.2); ax.set_xticks(tk); ax.set_yticks(tk)
        ax.grid(color=S.RULE, lw=0.6); ax.set_axisbelow(True)
        ax.add_patch(Rectangle((0, 0), ZOOM, ZOOM, fc=S.CARD, ec=S.GREY, lw=0.6, zorder=1))
        ax.plot([0, LIM], [0, LIM], color=S.GREY, lw=0.6, ls=(0, (2, 2)), zorder=2)
        for m, _, _ in MODELS:
            c = cu[m]; keep = np.ones(10, bool) if SHOW_LT10_IN_FULL else np.array(c["events_ge10"])
            ax.plot(np.array(c["pred"])[keep], np.array(c["obs"])[keep], clip_on=False, **STY[m])
        lines = [("Slope / intercept", S.MUTED)] + [(f"{men} {stats(db, cn, mcn)[0]:.2f} / {sgn(stats(db, cn, mcn)[1])}", STY[m]["color"]) for m, mcn, men in MODELS]
        for i, (s_, col) in enumerate(reversed(lines)):
            ax.text(0.975, 0.035 + i * 0.072, s_, transform=ax.transAxes, fontsize=5.6, color=col, ha="right", va="bottom", zorder=7,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
        if r_ == 1: ax.set_xlabel("Predicted probability")
        else: ax.tick_params(labelbottom=False)
        if k == 0:
            ax.set_ylabel("Observed proportion")
            bg.text(xf - 14.0, y + PS / 2, en, fontsize=7.5, fontweight="bold", rotation=90, ha="center", va="center")
        az = fig.add_axes([xz / W, 1 - (y + PS) / H, PS / W, PS / H])
        az.set_xlim(0, ZOOM); az.set_ylim(0, ZOOM); az.set_aspect("equal"); az.set_facecolor(S.CARD)
        tz = [0, 0.05, 0.10, 0.15]; az.set_xticks(tz); az.set_yticks(tz)
        az.set_xticklabels(["0.00", "0.05", "0.10", "0.15"]); az.set_yticklabels(["0.00", "0.05", "0.10", "0.15"])
        az.grid(color="white", lw=0.6); az.set_axisbelow(True)
        az.plot([0, ZOOM], [0, ZOOM], color=S.GREY, lw=0.6, ls=(0, (2, 2)), zorder=2)
        for m, _, _ in MODELS:
            c = cu[m]; keep = np.array(c["events_ge10"])
            az.plot(np.array(c["pred"])[keep], np.array(c["obs"])[keep], clip_on=True, **STY[m])
        if r_ == 1: az.set_xlabel("Predicted probability")
        else: az.tick_params(labelbottom=False)
        for m, mcn, men in MODELS:
            c = cu[m]; sl, ic = stats(db, cn, mcn)
            print(f"{dbn:9s} {en:25s} {men:12s} slope {sl:.4f} intercept {ic:+.4f}  bins with <10 events: {10 - sum(c['events_ge10'])}  "
                  f"top-decile pred {c['pred'][-1]:.3f} obs {c['obs'][-1]:.3f}")

hd = [Line2D([0], [0], label="XGBoost", **{k: v for k, v in STY["xgb"].items() if k != "zorder"}),
      Line2D([0], [0], label="World model", **{k: v for k, v in STY["wm"].items() if k != "zorder"}),
      Line2D([0], [0], label="XGBoost + world model (combination: mean of the two probabilities)", **{k: v for k, v in STY["xgb+wm"].items() if k != "zorder"}),
      Line2D([0], [0], color=S.GREY, lw=0.6, ls=(0, (2, 2)), label="Perfect calibration")]
bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(XS[0] / W, 1 - 2.0 / H), ncol=4, handlelength=2.6, handletextpad=0.6, columnspacing=2.0, borderaxespad=0, fontsize=6.5)

S.save(fig, str(HERE.parent / "FigureS5_internal_calibration"))
print("saved:", HERE.parent / "FigureS5_internal_calibration.png")
