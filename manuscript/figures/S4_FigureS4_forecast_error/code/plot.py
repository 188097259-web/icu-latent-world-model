import json, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
FC = ROOT / "modeling" / "runs_fc"
fig, axs = plt.subplots(1, 3, figsize=(183 * S.MM, 78 * S.MM), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.42, "left": 0.07, "right": 0.985, "top": 0.87, "bottom": 0.27})
x = np.arange(4); HZ = ["1", "6", "12", "24"]
for ax, db, name, letter in zip(axs[:2], ("mimic", "eicu"), ("MIMIC-IV", "eICU-CRD"), "ab"):
    r = json.load(open(FC / f"forecast_{db}.json")); m = r["models"]["wm"]
    ax.plot(x, r["nmse_mean"], color=S.RULE, lw=1.0, ls=":", marker="^", ms=3.5, mfc="white", mec=S.GREY, label="Training-set mean")
    ax.plot(x, r["nmse_cf"], color=S.MUTED, lw=1.1, ls="--", marker="s", ms=3.6, mfc="white", mec=S.MUTED, label="Last value carried forward")
    ax.fill_between(x, m["nmse_single_min"], m["nmse_single_max"], color=S.T_WM, lw=0, zorder=1)
    ax.plot(x, m["nmse"], color=S.WM, lw=1.4, marker="o", ms=4, label="World model (5 seeds averaged)", zorder=3)
    for j in range(4):
        ax.annotate(f"−{100 * m['skill'][j]:.0f}%", (x[j], m["nmse"][j]), textcoords="offset points", xytext=(0, -9.5), ha="center", fontsize=5.8, color=S.WM)
    ax.set_xticks(x); ax.set_xticklabels(HZ); ax.set_ylim(0, 1.1); ax.set_xlim(-0.35, 3.35)
    ax.set_xlabel("Hours ahead of hour 24"); ax.grid(axis="y", color=S.RULE, lw=0.4); ax.set_axisbelow(True)
    ax.set_title(name, loc="left", fontsize=7.5, x=0.09, color=S.INK); ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="center")
    ax.text(0.5, -0.36, f"patients with a measurement: {', '.join(f'{v:,}' for v in r['n_patients_by_h'])}", transform=ax.transAxes, fontsize=5.5, color=S.MUTED, ha="center")
axs[0].set_ylabel("Normalised mean squared error\n(35 variables)")
axs[0].legend(loc="lower right", fontsize=5.8, handlelength=2.2, borderaxespad=0.2, labelspacing=0.35)
ax = axs[2]; W = ["0.1", "0.3", "1", "3"]; xw = np.arange(4)
for db, lab, kw in (("mimic", "MIMIC-IV test set (source database)", dict(marker="o", mfc=S.WM)), ("eicu", "eICU-CRD test set (external)", dict(marker="s", mfc="white", ls="--"))):
    r = json.load(open(FC / f"forecast_x2e_{db}.json")); j = r["horizons"].index(24)
    sk = np.array([r["models"]["w" + w]["skill"][j] for w in W]) * 100; lo = np.array([r["models"]["w" + w]["skill_lo"][j] for w in W]) * 100; hi = np.array([r["models"]["w" + w]["skill_hi"][j] for w in W]) * 100
    off = -0.06 if db == "mimic" else 0.06
    ax.errorbar(xw + off, sk, yerr=[sk - lo, hi - sk], color=S.WM, lw=1.2, ms=4, mec=S.WM, capsize=0, label=lab, **kw)
ax.set_xticks(xw); ax.set_xticklabels(W); ax.set_xlim(-0.35, 3.35); ax.set_ylim(0, 45)
ax.set_xlabel("Rollout weight (0.1 = selected)"); ax.set_ylabel("Reduction in 24-hour error vs last value\ncarried forward (%, 95% CI)")
ax.grid(axis="y", color=S.RULE, lw=0.4); ax.set_axisbelow(True); ax.legend(loc="lower right", fontsize=5.8, handlelength=2.2, borderaxespad=0.2, labelspacing=0.35)
ax.set_title("MIMIC-IV → eICU-CRD models", loc="left", fontsize=7.5, x=0.09, color=S.INK); ax.text(-0.02, 1.07, "c", transform=ax.transAxes, fontsize=9, fontweight="bold", va="center")
out = HERE.parent / "FigureS4_forecast_error"; S.save(fig, str(out)); print("已写", out.with_suffix(".png"))
