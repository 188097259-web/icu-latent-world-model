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
NUM = re.compile(r"[+\-−]?\d+\.\d+")


def nums(s):
    return [float(x.replace("−", "-")) for x in NUM.findall(str(s))]


def sgn(v, d):
    return f"{v:+.{d}f}".replace("-", "−")


def neg(v, d=3):
    return f"{v:.{d}f}".replace("-", "−")


G_ = S.GREY
GROUPS = [("Tabular models", [("XGBoost", "XGBoost", S.XGB, "o", S.XGB), ("LightGBM", "LightGBM", G_, "o", G_), ("随机森林", "Random forest", G_, "o", G_),
                              ("逻辑回归", "Logistic regression", G_, "o", G_), ("多层感知机", "Multilayer perceptron", G_, "o", G_)]),
          ("Sequence models", [("世界模型", "World model", S.WM, "o", S.WM), ("世界模型（不学推演）", "World model, no rollout", S.NODYN, "o", S.NODYN),
                               ("时间卷积网络", "TCN", G_, "o", G_), ("GRU", "GRU", G_, "o", G_), ("LSTM", "LSTM", G_, "o", G_), ("Transformer", "Transformer", G_, "o", G_)]),
          ("Combined with XGBoost", [("XGBoost + 世界模型", "XGBoost + world model", S.COMBO, "s", S.COMBO), ("XGBoost + 时间卷积", "XGBoost + TCN", S.SEQ, "s", "white")])]
SCEN = [("MIMIC → eICU", "MIMIC-IV →\neICU-CRD"), ("eICU → MIMIC", "eICU-CRD →\nMIMIC-IV"), ("eICU 按医院", "eICU-CRD,\nheld-out hospitals"), ("MIMIC 按年份", "MIMIC-IV,\n2017 onward")]
N_B_GROUPS = 2

allm = pd.read_csv(TAB / "外部验证_各模型.csv"); allm = allm[allm["评估人群"] == "外部"]
h1 = pd.read_csv(TAB / "外部验证_H1_迁移损失.csv")

rows, heads, y = [], [], 0.0
for gi, (gname, ms) in enumerate(GROUPS):
    if gi: y += 0.30
    heads.append((y, gname, gi)); y += 1.0
    for m in ms:
        rows.append((y, gi, m)); y += 1.0
Y_END_A = y - 0.35
Y_END_B = [yy for yy, _, gi in heads if gi == N_B_GROUPS][0] - 0.30 - 0.35
Y_START = -0.55

W = 183.0
PITCH = 4.75
X_LAB = 2.0
WA, WB, GC = 20.6, 26.6, 2.4
XA = [29.8 + i * (WA + GC) for i in range(4)]
XB = [XA[-1] + WA + 6.5 + i * (WB + GC) for i in range(2)]
Y_TOP = 19.5
HA_, HB_ = (Y_END_A - Y_START) * PITCH, (Y_END_B - Y_START) * PITCH
H = Y_TOP + HA_ + 11.5
XLIM_A, XLIM_B = (0.797, 0.892), (-0.0535, 0.0045)
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")


def mm_axes(x, y0, w, h):
    return fig.add_axes([x / W, 1 - (y0 + h) / H, w / W, h / H])


def y_mm(yd):
    return Y_TOP + (yd - Y_START) * PITCH


def draw_point(ax, v, lo, hi, yy, col, mk, mfc, strong, xlim, label_fmt):
    if hi < xlim[0]:
        x0 = xlim[0] + 0.035 * (xlim[1] - xlim[0])
        ax.plot(x0, yy, marker="<", ms=3.0, mfc=col, mec=col, mew=0.5, ls="none", zorder=5, clip_on=False)
        ax.text(x0 + 0.045 * (xlim[1] - xlim[0]), yy, label_fmt(v, lo, hi), fontsize=5.5, color=S.MUTED, ha="left", va="center", zorder=30,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        return True
    assert xlim[0] < lo and hi < xlim[1], (v, lo, hi)
    ax.plot([lo, hi], [yy, yy], color=col, lw=1.0 if strong else 0.8, solid_capstyle="butt", zorder=3)
    ax.plot(v, yy, mk, ms=(3.9 if mk == "o" else 3.5) if strong else 3.0, mfc=mfc, mec=col, mew=0.9 if strong else 0.6, zorder=4)
    return False


def base_axes(x, w, y_end, xlim, major, minor):
    ax = mm_axes(x, Y_TOP, w, (y_end - Y_START) * PITCH); ax.patch.set_alpha(0)
    ax.set_xlim(*xlim); ax.set_ylim(y_end, Y_START); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks(major); ax.set_xticks(minor, minor=True); ax.tick_params(axis="x", which="minor", length=1.6, width=0.5)
    for xv in list(major) + list(minor): ax.axvline(xv, color=S.RULE, lw=0.4, zorder=0)
    for yy, _, _ in rows:
        if yy < y_end: ax.axhline(yy, color=S.RULE, lw=0.3, ls=(0, (1, 2)), zorder=0)
    return ax


for yy, gname, _ in heads:
    bg.text(X_LAB, y_mm(yy), gname, fontsize=6.2, color=S.MUTED, va="center")
for yy, _, (cn, en, col, mk, mfc) in rows:
    strong = col != G_
    bg.text(X_LAB, y_mm(yy), en, fontsize=6.7, va="center", color=S.INK if strong else S.MUTED, fontweight="bold" if en in ("XGBoost", "World model") else "normal")

off_a = False
for k, (sc, title) in enumerate(SCEN):
    D = allm[allm["场景"] == sc].set_index("模型"); n = int(D["人数"].iloc[0]); assert (D["人数"] == n).all() and (D["纳入终点数"] == 17).all()
    ax = base_axes(XA[k], WA, Y_END_A, XLIM_A, [0.80, 0.84, 0.88], [0.82, 0.86])
    ax.axvline(float(D.loc["XGBoost", "平均 AUROC"]), color=S.XGB, lw=0.7, ls=(0, (2.2, 1.6)), zorder=1)
    for yy, _, (cn, en, col, mk, mfc) in rows:
        r = D.loc[cn]
        off_a |= draw_point(ax, float(r["平均 AUROC"]), float(r["下限"]), float(r["上限"]), yy, col, mk, mfc, col != G_, XLIM_A, lambda v, lo, hi: f"{v:.3f} ({lo:.3f}–{hi:.3f})")
    bg.text(XA[k] + WA / 2, Y_TOP - 6.6, title, fontsize=6.6, fontweight="bold", ha="center", va="center", linespacing=1.15)
    bg.text(XA[k] + WA / 2, Y_TOP - 1.6, f"n = {n:,}", fontsize=6.0, color=S.MUTED, ha="center", va="center")
bg.text((XA[0] + XA[-1] + WA) / 2, y_mm(Y_END_A) + 8.6, "Mean AUROC over 17 outcomes (95% CI)", fontsize=7, ha="center", va="baseline")
bg.text(XA[0] - 0.3, Y_TOP - 14.0, "a", fontsize=9, fontweight="bold", va="baseline")
bg.text(XA[0] + 3.4, Y_TOP - 14.0, "Discrimination in external patients", fontsize=7.5, fontweight="bold", va="baseline")
bg.plot([XA[0], XA[-1] + WA], [Y_TOP - 12.2] * 2, color=S.RULE, lw=0.6)

for k, (sc, title) in enumerate(SCEN[:2]):
    D = h1[h1["场景"] == sc].set_index("模型"); E_ = allm[allm["场景"] == sc].set_index("模型")
    ax = base_axes(XB[k], WB, Y_END_B, XLIM_B, [-0.04, -0.02, 0.0], [-0.05, -0.03, -0.01])
    ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
    ax.axvline(nums(D.loc["XGBoost", "口径二 迁移损失"])[0], color=S.XGB, lw=0.7, ls=(0, (2.2, 1.6)), zorder=1)
    for yy, gi, (cn, en, col, mk, mfc) in rows:
        if gi >= N_B_GROUPS: continue
        r = D.loc[cn]; v, lo, hi = nums(r["口径二 迁移损失"])
        assert abs(v - (float(r["口径二 外部（源库训练）"]) - float(r["口径二 内部（目标库自己训练）"]))) < 1.5e-4 and abs(float(r["口径二 外部（源库训练）"]) - float(E_.loc[cn, "平均 AUROC"])) < 1e-9
        draw_point(ax, v, lo, hi, yy, col, mk, mfc, col != G_, XLIM_B, lambda v, lo, hi: f"{neg(v)} ({neg(lo)}, {neg(hi)})")
    ax.set_xticklabels(["−0.04", "−0.02", "0"])
    bg.text(XB[k] + WB / 2, Y_TOP - 6.6, title, fontsize=6.6, fontweight="bold", ha="center", va="center", linespacing=1.15)
    bg.text(XB[k] + WB / 2, Y_TOP - 1.6, f"n = {int(E_['人数'].iloc[0]):,}", fontsize=6.0, color=S.MUTED, ha="center", va="center")
xm = (XB[0] + XB[1] + WB) / 2; yb = y_mm(Y_END_B)
bg.text(xm, yb + 8.6, "Difference in mean AUROC (95% CI)", fontsize=7, ha="center", va="baseline")
bg.text(XB[0] - 0.3, Y_TOP - 14.0, "b", fontsize=9, fontweight="bold", va="baseline")
bg.text(XB[0] + 3.4, Y_TOP - 14.0, "Change vs model trained locally", fontsize=7.5, fontweight="bold", va="baseline")
bg.plot([XB[0], XB[-1] + WB], [Y_TOP - 12.2] * 2, color=S.RULE, lw=0.6)
bg.text(XB[0], yb + 13.6, "Change of world model − change of XGBoost (95% CI)", fontsize=5.9, color=S.MUTED, va="baseline")
for i, (sc, title) in enumerate(SCEN[:2]):
    d, lo, hi = nums(h1[(h1["场景"] == sc) & (h1["模型"] == "世界模型")]["口径二 减 XGBoost 的迁移损失（H1 主检验）"].iloc[0])
    bg.text(XB[0], yb + 16.6 + i * 2.8, title.replace("\n", " "), fontsize=5.9, color=S.MUTED, va="baseline")
    bg.text(XB[1] + WB, yb + 16.6 + i * 2.8, f"{sgn(d, 4)} ({sgn(lo, 4)} to {sgn(hi, 4)})", fontsize=5.9, color=S.INK, va="baseline", ha="right")

hd = [Line2D([0], [0], color=S.XGB, lw=0.7, ls=(0, (2.2, 1.6)), label="XGBoost, same setting"),
      Line2D([0], [0], ls="none", marker="<", ms=3.0, mfc=G_, mec=G_, label="Off scale, value given")]
bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(X_LAB / W, 1 - (Y_TOP - 8.8) / H), ncol=1, handlelength=1.8, handletextpad=0.6, labelspacing=0.45, borderaxespad=0, fontsize=6.0, labelcolor=S.MUTED)

S.save(fig, str(HERE.parent / "Figure5_external_validation"))
print("saved:", HERE.parent / "Figure5_external_validation.png", f"（{W:.0f} × {H:.0f} mm）")
