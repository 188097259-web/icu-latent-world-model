import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
TAB = ROOT / "10_事后分析" / "表格"
res = pd.read_csv(TAB / "小样本迁移_各模型.csv", dtype=str)
tests = pd.read_csv(TAB / "小样本迁移_检验.csv", dtype=str)
C_AUC, C_LO, C_HI, C_N = "17 个终点平均 AUROC", "下限", "上限", "适配样本量"
CI_RE = re.compile(r"([+\-]?\d+\.\d+)\s*（\s*([+\-]?\d+\.\d+)\s*~\s*([+\-]?\d+\.\d+)\s*）")

SCEN = [("MIMIC → eICU", "MIMIC-IV → eICU-CRD", (0.789, 0.874), [0.79 + 0.01 * i for i in range(9)]),
        ("eICU → MIMIC", "eICU-CRD → MIMIC-IV", (0.819, 0.904), [0.82 + 0.01 * i for i in range(9)])]
MODELS = [
    ("世界模型", "World model", S.WM, "o", True, -0.18),
    ("世界模型（不学推演）", "World model, no rollout", S.NODYN, "o", False, -0.06),
    ("时间卷积网络", "TCN", S.SEQ, "D", True, 0.06),
    ("XGBoost", "XGBoost with added trees", S.XGB, "s", True, 0.18),
]
REF, SCRATCH = "XGBoost（目标库全量训练，上限参照）", "XGBoost（只用适配样本从头训练）"
NS = ["0", "100", "500", "2000"]
XLAB = ["0\n(zero-shot)", "100", "500", "2,000"]


def minus(s):
    return s.replace("-", "−")


W, H = 183.0, 103.0
PX = [16.0, 108.5]; PW = 72.0
M_TOP, M_H, S_TOP, S_H = 13.0, 50.0, 70.0, 21.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def axes_mm(x, y_top, w, h):
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


for j, (sc, title, ylim, yt) in enumerate(SCEN):
    d = res[res["场景"] == sc]
    ax = axes_mm(PX[j], M_TOP, PW, M_H)
    r = d[d["模型"] == REF].iloc[0]
    ref, rlo, rhi = float(r[C_AUC]), float(r[C_LO]), float(r[C_HI])
    ax.axhspan(rlo, rhi, color=S.T_XGB, lw=0, zorder=0)
    ax.axhline(ref, color=S.XGB, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(3.42, rhi + 0.0012, f"XGBoost trained on the full target database: {ref:.3f} ({rlo:.3f}–{rhi:.3f})", ha="right", va="bottom", fontsize=6.2, color=S.XGB)
    for y in yt:
        ax.axhline(y, color=S.RULE, lw=0.35, zorder=0.5)
    for name, lab, col, mk, filled, dx in MODELS:
        m = d[d["模型"] == name].set_index(C_N).loc[NS]
        x = [k + dx for k in range(4)]
        y = m[C_AUC].astype(float).values; lo = m[C_LO].astype(float).values; hi = m[C_HI].astype(float).values
        for xx, l, h in zip(x, lo, hi):
            ax.plot([xx, xx], [l, h], color=col, lw=0.9, solid_capstyle="butt", zorder=2)
        ax.plot(x, y, color=col, lw=1.2, zorder=3)
        ax.plot(x, y, marker=mk, ms=3.6 if mk == "D" else 4.2, mfc=col if filled else "white", mec=col if not filled else "white", mew=1.0 if not filled else 0.5, ls="none", zorder=4)
    sr = d[d["模型"] == SCRATCH].set_index(C_N)
    vals = [f"{float(sr.loc[n, C_AUC]):.3f}" for n in NS[1:]]
    ax.text(0.02, 0.03, "XGBoost trained on the adaptation patients alone (below the axis range):\n"
            f"{vals[0]} with 100, {vals[1]} with 500 and {vals[2]} with 2,000 patients",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.0, color=S.MUTED, linespacing=1.3)
    ax.set_xlim(-0.45, 3.45); ax.set_ylim(*ylim)
    ax.set_yticks(yt); ax.set_yticklabels([f"{t:.2f}" for t in yt])
    ax.set_xticks(range(4)); ax.set_xticklabels([])
    if j == 0:
        ax.set_ylabel("Mean AUROC over 17 outcomes,\ntarget test set (95% CI)", labelpad=3)
    ax.text(-0.01, 1.045, "ab"[j], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="baseline")
    ax.text(0.05, 1.045, title, transform=ax.transAxes, fontsize=7.2, fontweight="bold", ha="left", va="baseline")

    axs = axes_mm(PX[j], S_TOP, PW, S_H)
    t = tests[(tests["编号"] == "H5") & (tests["场景"] == sc)].copy()
    t["n"] = t[C_N].astype(float).astype(int).astype(str)
    t = t.set_index("n")
    axs.axhline(0, color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for y in (0.005, 0.010):
        axs.axhline(y, color=S.RULE, lw=0.35, zorder=0.5)
    for k, n in enumerate(NS[1:], start=1):
        e, lo, hi = (float(g) for g in CI_RE.fullmatch(t.loc[n, "差"].strip()).groups())
        sig = float(t.loc[n, "Holm 校正后 p（H5，6 个检验）"]) < 0.05
        axs.plot([k, k], [lo, hi], color=S.WM, lw=1.0, solid_capstyle="butt", zorder=2)
        axs.plot([k], [e], marker="o", ms=4.4, mfc=S.WM if sig else "white", mec=S.WM, mew=1.0, ls="none", zorder=3)
        axs.text(k, hi + 0.0007, minus(f"{e:+.4f}"), ha="center", va="bottom", fontsize=6.0, color=S.INK)
    axs.set_xlim(-0.45, 3.45); axs.set_ylim(-0.0035, 0.0172)
    axs.set_yticks([0, 0.005, 0.010]); axs.set_yticklabels(["0", "0.005", "0.010"])
    axs.set_xticks(range(4)); axs.set_xticklabels(XLAB)
    axs.set_xlabel("Target-database patients used for adaptation", labelpad=2)
    if j == 0:
        axs.set_ylabel("Difference in\nadaptation gain", labelpad=3)
    axs.text(-0.01, 1.07, "cd"[j], transform=axs.transAxes, fontsize=9, fontweight="bold", ha="left", va="baseline")
    axs.text(0.05, 1.07, "Adaptation gain, world model − XGBoost (95% CI)", transform=axs.transAxes, fontsize=6.8, fontweight="bold", ha="left", va="baseline")

hl = [Line2D([], [], color=c, lw=1.2, marker=mk, ms=3.6 if mk == "D" else 4.2, mfc=c if f else "white", mec="white" if f else c, mew=0.5 if f else 1.0, label=lab) for _, lab, c, mk, f, _ in MODELS]
fig.legend(handles=hl, loc="upper left", bbox_to_anchor=(PX[0] / W, 1 - 1.6 / H), ncol=4, fontsize=6.5, handlelength=2.6, columnspacing=1.8, handletextpad=0.5, borderpad=0, borderaxespad=0)
hl2 = [Line2D([], [], marker="o", ls="none", ms=4.4, mfc=S.WM, mec=S.WM, mew=1.0, label="Holm-adjusted p < 0.05"),
       Line2D([], [], marker="o", ls="none", ms=4.4, mfc="white", mec=S.WM, mew=1.0, label="Holm-adjusted p ≥ 0.05")]
fig.axes[1].legend(handles=hl2, loc="upper left", bbox_to_anchor=(0.015, 0.97), fontsize=6.0, handletextpad=0.1, labelspacing=0.35, borderpad=0, borderaxespad=0)

S.save(fig, str(HERE.parent / "Figure8_fewshot"))
print("saved", HERE.parent / "Figure8_fewshot.png")
