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
h2 = pd.read_csv(TAB / "外部验证_H2_学推演对不学推演.csv", dtype=str)
dose = pd.read_csv(TAB / "剂量反应_各档.csv", dtype=str)
trend = pd.read_csv(TAB / "剂量反应_趋势检验.csv", dtype=str)

DARK = "#4A5562"
CI_RE = re.compile(r"([+\-]?\d+\.\d+)\s*（\s*([+\-]?\d+\.\d+)\s*~\s*([+\-]?\d+\.\d+)\s*）")


def parse_ci(s):
    m = CI_RE.fullmatch(s.strip())
    return tuple(float(g) for g in m.groups()), m.groups()


def minus(s):
    return s.replace("-", "−")


def ci_text(groups):
    e, lo, hi = (minus(g) for g in groups)
    return f"{e} ({lo} to {hi})"


def p_text(s):
    if s is None or (isinstance(s, float)) or str(s) == "nan":
        return "–"
    s = str(s)
    return s if s.startswith("<") else f"{float(s):.3f}"


W, H = 183.0, 125.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def axes_mm(x, y_top, w, h):
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


ROWS = [
    ("MIMIC 库内", "主分析测试集（库内，参照）", "MIMIC-IV test set", False),
    ("eICU 库内", "主分析测试集（库内，参照）", "eICU-CRD test set", False),
    ("MIMIC → eICU", "外部", "MIMIC-IV → eICU-CRD", True),
    ("eICU → MIMIC", "外部", "eICU-CRD → MIMIC-IV", True),
    ("eICU 按医院", "外部", "eICU-CRD, held-out hospitals", True),
    ("MIMIC 按年份", "外部", "MIMIC-IV, 2017 onward", True),
]
YPOS = [1.0, 2.0, 4.4, 5.4, 6.4, 7.4]
Y_TOP, Y_BOT = -2.35, 8.1
A_TOP, A_H = 3.0, 39.5
FX, FW = 84.0, 41.0
axt = axes_mm(0, A_TOP, W, A_H); axt.set_xlim(0, W); axt.set_ylim(Y_BOT, Y_TOP); axt.axis("off")
axf = axes_mm(FX, A_TOP, FW, A_H); axf.set_ylim(Y_BOT, Y_TOP); axf.set_xlim(-0.002, 0.0075)
axf.patch.set_alpha(0)
axf.spines["left"].set_visible(False); axf.set_yticks([])
axf.set_xticks([-0.002, 0, 0.002, 0.004, 0.006])
axf.set_xticklabels([minus(f"{v:.3f}") if v else "0" for v in [-0.002, 0, 0.002, 0.004, 0.006]])
axf.set_xlabel("Difference in mean AUROC\n(rollout − no rollout)", labelpad=2, linespacing=1.2)
axf.plot([0, 0], [-0.45, Y_BOT], color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)

C_LAB, C_A1, C_A2, C_DIFF, C_P, C_HP = 6.0, 59.0, 74.0, 129.0, 165.8, 176.3
HY = -0.95
axt.text(1.5, -1.8, "a", fontsize=9, fontweight="bold", va="center")
axt.text(C_LAB, HY, "Evaluation population", fontweight="bold", va="center", fontsize=6.5)
axt.text((C_A1 + C_A2) / 2, -1.8, "Mean AUROC, 17 outcomes", ha="center", va="center", fontsize=6.5, fontweight="bold")
axt.plot([C_A1 - 6.5, C_A2 + 6.5], [-1.38, -1.38], color=S.RULE, lw=0.5)
axt.text(C_A1, HY, "Rollout", ha="center", va="center", fontsize=6.5, fontweight="bold")
axt.text(C_A2, HY, "No rollout", ha="center", va="center", fontsize=6.5, fontweight="bold")
axt.text(C_DIFF, HY, "Difference (95% CI)", ha="left", va="center", fontsize=6.5, fontweight="bold")
axt.text(C_P, HY, "p", ha="center", va="center", fontsize=6.5, fontweight="bold")
axt.text(C_HP, HY, "Holm p", ha="center", va="center", fontsize=6.5, fontweight="bold")
axt.plot([C_LAB - 1, W - 1.5], [-0.5, -0.5], color=S.RULE, lw=0.6)
axt.text(C_LAB, 0.05, "Internal test sets (reference)", color=S.MUTED, fontsize=6.5, va="center", fontstyle="italic")
axt.text(C_LAB, 3.45, "External settings (pre-specified comparison)", color=S.MUTED, fontsize=6.5, va="center", fontstyle="italic")

for (sc, pop, lab, ext), y in zip(ROWS, YPOS):
    r = h2[(h2["场景"] == sc) & (h2["评估人群"] == pop)]
    assert len(r) == 1, (sc, pop)
    r = r.iloc[0]
    (est, lo, hi), groups = parse_ci(r["差值"])
    holm = r["Holm 校正后 p（4 个外部场景）"]
    sig = ext and isinstance(holm, str) and float(holm) < 0.05
    col = S.WM if ext else DARK
    axf.plot([lo, hi], [y, y], color=col, lw=1.1, solid_capstyle="butt", zorder=2)
    axf.plot([est], [y], marker="o" if ext else "s", ms=4.6 if ext else 4.2, mfc=col if sig else "white", mec=col, mew=1.0, ls="none", zorder=3)
    axt.text(C_LAB + 2.5, y, lab, va="center", fontsize=6.8)
    axt.text(C_A1, y, f"{float(r['学推演（3 个种子）']):.4f}", ha="center", va="center", fontsize=6.5)
    axt.text(C_A2, y, f"{float(r['不学推演（3 个种子）']):.4f}", ha="center", va="center", fontsize=6.5)
    axt.text(C_DIFF, y, ci_text(groups), ha="left", va="center", fontsize=6.5)
    axt.text(C_P, y, p_text(r["p 值"]), ha="center", va="center", fontsize=6.5)
    axt.text(C_HP, y, ("≤" if str(r["p 值"]).startswith("<") and p_text(holm) != "–" else "") + p_text(holm), ha="center", va="center", fontsize=6.5, fontweight="bold" if sig else "normal")

hl = [Line2D([], [], marker="o", ls="none", ms=4.6, mfc=S.WM, mec=S.WM, mew=1.0, label="External, Holm-adjusted p < 0.05"),
      Line2D([], [], marker="o", ls="none", ms=4.6, mfc="white", mec=S.WM, mew=1.0, label="External, Holm-adjusted p ≥ 0.05"),
      Line2D([], [], marker="s", ls="none", ms=4.2, mfc="white", mec=DARK, mew=1.0, label="Internal reference (not in the Holm family)")]
axt.legend(handles=hl, loc="upper left", bbox_to_anchor=(C_DIFF - 0.5, 8.75), bbox_transform=axt.transData, fontsize=6.2, handletextpad=0.3, labelspacing=0.35, borderpad=0, borderaxespad=0)

PANELS = [("MIMIC → eICU", "MIMIC-IV → eICU-CRD", True), ("eICU → MIMIC", "eICU-CRD → MIMIC-IV", True),
          ("eICU 按医院", "eICU-CRD, held-out hospitals", False), ("MIMIC 按年份", "MIMIC-IV, 2017 onward", False)]
WEIGHTS = [0.0, 0.1, 0.3, 1.0, 3.0]
WLAB = ["0", "0.1", "0.3", "1", "3"]
B_TOP, B_H, B_X0, B_W, B_GAP = 65.5, 47.0, 17.0, 38.0, 3.6
YLIM = (-0.0099, 0.0083)
YT = [-0.006, -0.004, -0.002, 0, 0.002, 0.004, 0.006]


def series(sc, pop):
    d = dose[(dose["场景"] == sc) & (dose["评估人群"] == pop)].copy()
    d.index = d["推演权重"].astype(float)
    assert list(d.index) == WEIGHTS, (sc, pop)
    est, lo, hi = [0.0], [0.0], [0.0]
    for w in WEIGHTS[1:]:
        (e, l, h), _ = parse_ci(d.loc[w, "减 权重 0"])
        est.append(e); lo.append(l); hi.append(h)
    return est, lo, hi


for i, (sc, title, has_int) in enumerate(PANELS):
    ax = axes_mm(B_X0 + i * (B_W + B_GAP), B_TOP, B_W, B_H)
    ax.axvspan(0.62, 1.38, color=S.CARD, lw=0, zorder=0)
    ax.text(1, YLIM[1] - 0.0002, "selected", ha="center", va="top", fontsize=5.8, color=S.MUTED)
    ax.axhline(0, color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for y in YT:
        if y:
            ax.axhline(y, color=S.RULE, lw=0.35, zorder=0.5)
    if has_int:
        e, l, h = series(sc, "内部对照（源库测试集）")
        x = [k + 0.09 for k in range(5)]
        ax.plot(x, e, color=DARK, lw=1.0, ls=(0, (4, 2)), zorder=2)
        for xx, ee, ll, hh in zip(x[1:], e[1:], l[1:], h[1:]):
            ax.plot([xx, xx], [ll, hh], color=DARK, lw=0.9, solid_capstyle="butt", zorder=2)
        ax.plot(x, e, marker="s", ms=3.6, mfc="white", mec=DARK, mew=0.9, ls="none", zorder=3)
    e, l, h = series(sc, "外部")
    x = [k - (0.09 if has_int else 0) for k in range(5)]
    ax.plot(x, e, color=S.WM, lw=1.2, zorder=4)
    for xx, ee, ll, hh in zip(x[1:], e[1:], l[1:], h[1:]):
        ax.plot([xx, xx], [ll, hh], color=S.WM, lw=1.0, solid_capstyle="butt", zorder=4)
    ax.plot(x, e, marker="o", ms=4.0, mfc=S.WM, mec="white", mew=0.5, ls="none", zorder=5)

    t = trend[(trend["场景"] == sc) & (trend["评估人群"] == "外部")].iloc[0]
    _, g = parse_ci(t["斜率（每升一档，平均 AUROC）"])
    holm = t["Holm 校正后 p（4 个外部场景，H4）"]
    ax.text(0.035, 0.03, f"External slope per step {minus(g[0])}\n95% CI {minus(g[1])} to {minus(g[2])}\nHolm-adjusted p = {p_text(holm)}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.0, linespacing=1.3, color=S.INK, zorder=6)

    ax.set_xlim(-0.42, 4.42); ax.set_ylim(*YLIM)
    ax.set_xticks(range(5)); ax.set_xticklabels(WLAB)
    ax.set_yticks(YT)
    if i == 0:
        ax.set_yticklabels([minus(f"{v:.3f}") if v else "0" for v in YT])
        ax.set_ylabel("Change in mean AUROC vs weight 0\n(17 outcomes; 95% CI)", labelpad=3)
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.text(0.0, 1.045, "bcde"[i], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="baseline")
    ax.text(0.085, 1.045, title, transform=ax.transAxes, fontsize=7.0, fontweight="bold", ha="left", va="baseline")

fig.text((B_X0 + (4 * B_W + 3 * B_GAP) / 2) / W, 1 - (B_TOP + B_H + 8.6) / H, "Weight of the rollout loss during training (0 = no rollout objective; 0.1 = selected for the main analysis)", ha="center", va="center", fontsize=7)
hl2 = [Line2D([], [], color=S.WM, lw=1.2, marker="o", ms=4.0, mfc=S.WM, mec="white", mew=0.5, label="External population"),
       Line2D([], [], color=DARK, lw=1.0, ls=(0, (4, 2)), marker="s", ms=3.6, mfc="white", mec=DARK, mew=0.9, label="Source-database test set (internal control)")]
fig.legend(handles=hl2, loc="lower left", bbox_to_anchor=(B_X0 / W, 1 - (B_TOP - 6.8) / H), ncol=2, fontsize=6.5, handlelength=3.2, columnspacing=1.6, borderpad=0, borderaxespad=0)

S.save(fig, str(HERE.parent / "Figure6_dynamics_objective"))
print("saved", HERE.parent / "Figure6_dynamics_objective.png")
