import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
TAB = ROOT / "10_事后分析" / "表格"
SHOW_DIFF_ROW = True
RULE = "灵敏度 80%"
NUM = re.compile(r"[+\-−]?\d+\.\d+")


def nums(s):
    return [float(x.replace("−", "-")) for x in NUM.findall(str(s))]


def fmt_signed(v, d=3):
    return f"{v:+.{d}f}".replace("-", "−")


MODELS = [("XGBoost", "XGBoost", dict(color=S.XGB, marker="o", mfc=S.XGB), "-"),
          ("世界模型", "World model", dict(color=S.WM, marker="o", mfc=S.WM), "-"),
          ("时间卷积网络", "TCN", dict(color=S.SEQ, marker="^", mfc=S.SEQ), "-"),
          ("XGBoost + 世界模型", "XGBoost + world model", dict(color=S.COMBO, marker="s", mfc=S.COMBO), "-"),
          ("XGBoost + 时间卷积网络", "XGBoost + TCN", dict(color=S.SEQ, marker="s", mfc="white"), (0, (3, 1.6)))]
PANELS = [("AKI 1 期及以上", "AKI stage ≥1", "mimic", "MIMIC-IV"), ("AKI 1 期及以上", "AKI stage ≥1", "eicu", "eICU-CRD"),
          ("ICU 内死亡", "ICU death", "mimic", "MIMIC-IV"), ("ICU 内死亡", "ICU death", "eicu", "eICU-CRD")]
YA = {"AKI 1 期及以上": (0.65, [0, 0.2, 0.4, 0.6]), "ICU 内死亡": (0.15, [0, 0.05, 0.10, 0.15])}
YB = {"AKI 1 期及以上": ((0.655, 0.865), [0.70, 0.75, 0.80, 0.85]), "ICU 内死亡": ((0.835, 0.95), [0.85, 0.90, 0.95])}
YC = {"AKI 1 期及以上": ((-0.105, 0.095), [-0.10, -0.05, 0, 0.05]), "ICU 内死亡": ((-0.024, 0.038), [-0.02, 0, 0.02])}
TAU = [24, 36, 48, 72, 96, 120, 144]

alert = {db: pd.read_csv(TAB / f"滚动预警_{db}.csv") for db in ("mimic", "eicu")}
land = {db: pd.read_csv(TAB / f"滚动预警_各时点AUROC_{db}.csv") for db in ("mimic", "eicu")}
r1 = pd.read_csv(TAB / "滚动预警_R1检验.csv")

W = 183.0
PW, GIN, GOUT, XL = 34.8, 4.5, 16.3, 16.5
XS = [XL, XL + PW + GIN, XL + 2 * PW + GIN + GOUT, XL + 3 * PW + 2 * GIN + GOUT]
YA0, HA = 26.0, 36.0
YB0, HB = YA0 + HA + 17.5, 33.0
YC0, HC = YB0 + HB + 7.5, 27.0
H = (YC0 + HC + 10.5) if SHOW_DIFF_ROW else (YB0 + HB + 10.5)
X_EXTRA = 108
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")


def mm_axes(x, y0, w, h):
    return fig.add_axes([x / W, 1 - (y0 + h) / H, w / W, h / H])


def tidy(ax, first, ylab):
    ax.grid(axis="y", color=S.RULE, lw=0.4); ax.set_axisbelow(True)
    if first: ax.set_ylabel(ylab)
    else: ax.tick_params(labelleft=False)


for g, (cn, en, _, _) in enumerate(PANELS[::2]):
    x0, x1 = XS[2 * g], XS[2 * g + 1] + PW
    bg.text((x0 + x1) / 2, YA0 - 9.2, en, fontsize=7.5, fontweight="bold", ha="center", va="baseline")
    bg.plot([x0, x1], [YA0 - 7.8, YA0 - 7.8], color=S.RULE, lw=0.6)
for k, (_, _, _, dbn) in enumerate(PANELS):
    bg.text(XS[k] + PW / 2, YA0 - 4.6, dbn, fontsize=6.8, color=S.MUTED, ha="center", va="baseline")
for letter, y0 in (("a", YA0), ("b", YB0), ("c", YC0)):
    if letter == "c" and not SHOW_DIFF_ROW: continue
    bg.text(1.2, y0 - (9.2 if letter == "a" else 1.8), letter, fontsize=9, fontweight="bold", va="baseline")
XLAB = "Landmark time (hours after ICU admission)"
for g in (0, 1):
    bg.text((XS[2 * g] + XS[2 * g + 1] + PW) / 2, ((YC0 + HC) if SHOW_DIFF_ROW else (YB0 + HB)) + 7.6, XLAB, fontsize=7, ha="center", va="baseline")

for k, (cn, en, db, dbn) in enumerate(PANELS):
    first = k % 2 == 0
    A = alert[db]; A = A[(A["终点"] == cn) & (A["阈值规则"] == RULE)].set_index("模型")
    ax = mm_axes(XS[k], YA0, PW, HA); tidy(ax, first, "False alarms per bed-day")
    ymax, yt = YA[cn]; ax.set_ylim(0, ymax); ax.set_yticks(yt); ax.set_xlim(-0.6, 4.6); ax.set_xticks([])
    tr = ax.get_xaxis_transform()
    for i, (cn_m, en_m, st, _) in enumerate(MODELS):
        r = A.loc[cn_m]; lo, hi = nums(r["每床每天误报 95% 区间"]); v = float(r["每床每天误报"])
        assert lo <= v <= hi < ymax
        ax.plot([i, i], [lo, hi], color=st["color"], lw=1.0, solid_capstyle="butt", zorder=3)
        ax.plot(i, v, ls="none", ms=4.2 if st["marker"] != "s" else 3.8, mec=st["color"], mew=0.9, zorder=4, **st)
        ax.text(i, -0.075, f"{100 * float(r['事件灵敏度']):.0f}", transform=tr, fontsize=6.0, ha="center", va="center")
        ax.text(i, -0.165, f"{float(r['首次报警提前量中位数（小时）']):.0f}", transform=tr, fontsize=6.0, ha="center", va="center")
    if first:
        ax.text(-0.75, -0.075, "Sensitivity, %", transform=tr, fontsize=5.8, color=S.MUTED, ha="right", va="center")
        ax.text(-0.75, -0.165, "Lead time, h", transform=tr, fontsize=5.8, color=S.MUTED, ha="right", va="center")
    t = r1[(r1["库"] == dbn) & (r1["终点"] == cn)].iloc[0]; d, dlo, dhi = nums(t["差（世界模型 − XGBoost）"])
    assert abs(float(t["世界模型 每床每天误报"]) - float(A.loc["世界模型", "每床每天误报"])) < 1e-9 and abs(float(t["XGBoost 每床每天误报"]) - float(A.loc["XGBoost", "每床每天误报"])) < 1e-9
    ax.text(0.5, 0.045, f"World model − XGBoost\n{fmt_signed(d)} ({fmt_signed(dlo)} to {fmt_signed(dhi)})\nHolm-adjusted p {'≤' if float(t['p 值']) <= 0.001 + 1e-9 else '='} {float(t['Holm 校正后 p（R1，4 个检验）']):.3f}",
            transform=ax.transAxes, fontsize=5.8, color=S.MUTED, ha="center", va="bottom", linespacing=1.25)

    L = land[db]; L = L[L["终点"] == cn].set_index("时点（小时）").loc[TAU]
    assert (L["发生"].astype(int) >= 10).all()
    ax = mm_axes(XS[k], YB0, PW, HB); tidy(ax, first, "AUROC")
    (y0_, y1_), yt = YB[cn]; ax.set_ylim(y0_, y1_); ax.set_yticks(yt); ax.set_xlim(17, 151); ax.set_xticks(TAU)
    ax.axvspan(X_EXTRA, 151, color=S.CARD, lw=0, zorder=0)
    for cn_m, en_m, st, ls in MODELS[::-1]:
        main = en_m in ("XGBoost", "World model"); v = L[cn_m].astype(float)
        assert y0_ < v.min() and v.max() < y1_
        ax.plot(TAU, v, ls=ls, lw=1.15 if main else 0.8, ms=2.9 if main else 2.4, mec=st["color"], mew=0.7, zorder=5 if main else 3, **st)
    ax.set_xticklabels(["24", "", "48", "72", "96", "120", "144"])
    if SHOW_DIFF_ROW: ax.tick_params(labelbottom=False)

    if SHOW_DIFF_ROW:
        ax = mm_axes(XS[k], YC0, PW, HC); tidy(ax, first, "AUROC difference\nvs XGBoost")
        (y0_, y1_), yt = YC[cn]; ax.set_ylim(y0_, y1_); ax.set_yticks(yt); ax.set_xlim(17, 151); ax.set_xticks(TAU)
        ax.axhline(0, color=S.INK, lw=0.6, zorder=2); ax.axvspan(X_EXTRA, 151, color=S.CARD, lw=0, zorder=0)
        for col_, (cn_m, en_m, st, _), dx in (("世界模型 减 XGBoost", MODELS[1], -1.7), ("XGBoost + 世界模型 减 XGBoost", MODELS[3], 1.7)):
            for tau in TAU:
                d, dlo, dhi = nums(L.loc[tau, col_])
                assert abs(d - (float(L.loc[tau, cn_m]) - float(L.loc[tau, "XGBoost"]))) < 6e-4 and y0_ < dlo and dhi < y1_
                ax.plot([tau + dx] * 2, [dlo, dhi], color=st["color"], lw=0.85, solid_capstyle="butt", zorder=3)
                ax.plot(tau + dx, d, ls="none", ms=2.7 if st["marker"] == "o" else 2.4, mec=st["color"], mew=0.7, zorder=4, **st)
        ax.set_xticklabels(["24", "", "48", "72", "96", "120", "144"])

hd = [Line2D([0], [0], ls=ls, lw=1.0, ms=4.0 if st["marker"] != "s" else 3.6, mec=st["color"], mew=0.9, label=en_m, **st) for _, en_m, st, ls in MODELS]
kw = dict(handletextpad=0.6, columnspacing=2.2, borderaxespad=0, fontsize=6.5)
bg.add_artist(bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(XL / W, 1 - 2.2 / H), ncol=5, handlelength=2.4, **kw))
bg.legend(handles=[Patch(fc=S.CARD, ec=S.RULE, lw=0.5, label="Shaded in b and c: landmarks later than those used to train XGBoost (hours 12–96)")],
          loc="upper left", bbox_to_anchor=(XL / W, 1 - 6.5 / H), ncol=1, handlelength=2.4, **kw)

S.save(fig, str(HERE.parent / "Figure4_rolling_alerts"))
print("saved:", HERE.parent / "Figure4_rolling_alerts.png", f"（{W:.0f} × {H:.0f} mm）")
