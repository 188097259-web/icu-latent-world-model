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
dbs = {"MIMIC-IV": pd.read_csv(TAB / "反事实推演_mimic.csv", dtype=str).set_index("检查项"),
       "eICU-CRD": pd.read_csv(TAB / "反事实推演_eicu.csv", dtype=str).set_index("检查项")}
verdict = pd.read_csv(TAB / "反事实推演_判定.csv", dtype=str).set_index("检查项")

C_SD, C_RAW, C_N = "第 24 小时 平均效应（标准差单位）", "第 24 小时 平均效应", "人数"
V_DIR = "方向正确（两库 × 5 个种子 × 第 6、24 小时全部同号）"
V_NEG = "阴性对照通过（|效应| < 0.05 个标准差且 < 同变量阳性检查的 1/4）"
RRT_KEY = "肾替代治疗（血钾、尿素氮、肌酐）"

POS = [
    ("去甲肾上腺素 → 平均动脉压", "Norepinephrine → MAP", None),
    ("抗高血压药 → 平均动脉压", "Antihypertensives → MAP", None),
    ("胰岛素 → 血糖", "Insulin → glucose", None),
    ("胰岛素 → 血钾", "Insulin → potassium", None),
    ("补钾 → 血钾", "Potassium replacement → potassium", None),
    ("利尿剂 → 血钾", "Diuretics → potassium", None),
    ("输血 → 血红蛋白", "Transfusion → haemoglobin", None),
    ("碳酸氢钠 → 碳酸氢根", "Sodium bicarbonate → bicarbonate", None),
    ("补镁 → 血镁", "Magnesium replacement → magnesium", None),
    ("肾替代治疗 → 血钾", "RRT → potassium", RRT_KEY),
    ("肾替代治疗 → 尿素氮", "RRT → urea nitrogen", RRT_KEY),
    ("肾替代治疗 → 肌酐", "RRT → creatinine", RRT_KEY),
    ("镇静药 → RASS", "Sedatives → RASS", None),
]
NEG = [
    ("阴性对照：补钾 → 血红蛋白", "Potassium replacement → haemoglobin"),
    ("阴性对照：补镁 → 血糖", "Magnesium replacement → glucose"),
    ("阴性对照：抗生素开始 → 血钾", "Antibiotic start → potassium"),
]
UNIT = {"mmHg": "mmHg", "mg/dL": "mg/dL", "mmol/L": "mmol/L", "g/dL": "g/dL", "分": "points"}
SIGN = {"升高": 1.0, "降低": -1.0}
ARROW = {"升高": "↑", "降低": "↓"}
NO_C = S.MUTED
YES_C = S.WM


def minus(s):
    return s.replace("-", "−")


def num(v):
    a = abs(v)
    return minus(f"{v:.1f}" if a >= 10 else f"{v:.2f}" if a >= 1 else f"{v:.3f}")


def rng(s):
    if not isinstance(s, str):
        return "–"
    lo, hi = [t.strip() for t in s.split("~")]
    return "< 0" if lo == "任意负值" else f"{minus(lo)} to {minus(hi)}"


W, H = 183.0, 119.0
ROW_H = 4.9
AX_X, AX_W, XLIM = 61.0, 43.0, (-0.22, 0.68)
SCALE = AX_W / (XLIM[1] - XLIM[0])
BR_LIM = (2.55, 2.75); BR_X = AX_X + AX_W + 2.4; BR_W = (BR_LIM[1] - BR_LIM[0]) * SCALE
C_NAME, C_EXP, C_M, C_E, C_RNG, C_V = 3.0, 52.8, 123.0, 136.5, 146.0, 175.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))


def axes_mm(x, y_top, w, h):
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def style_axis(ax, n, ticks):
    ax.set_ylim(n - 0.5, -0.5); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks(ticks); ax.set_xticklabels(["0" if abs(t) < 1e-9 else minus(f"{t:g}") for t in ticks])
    ax.patch.set_alpha(0)
    for k in range(n):
        ax.axhline(k, color=S.RULE, lw=0.4, zorder=0.5)


def dots(ax, k, db, x, col):
    if db == "MIMIC-IV":
        ax.plot([x], [k - 0.17], marker="o", ms=4.3, mfc=col, mec=col, mew=0.9, ls="none", zorder=4, clip_on=False)
    else:
        ax.plot([x], [k + 0.17], marker="s", ms=3.9, mfc="white", mec=col, mew=1.0, ls="none", zorder=4, clip_on=False)


P_TOP = 13.0
P_H = len(POS) * ROW_H
hd = axes_mm(0, 0, W, P_TOP); hd.set_xlim(0, W); hd.set_ylim(P_TOP, 0); hd.axis("off")
n_m, n_e = int(dbs["MIMIC-IV"][C_N].iloc[0]), int(dbs["eICU-CRD"][C_N].iloc[0])
assert dbs["MIMIC-IV"][C_N].nunique() == 1 and dbs["eICU-CRD"][C_N].nunique() == 1 and min(n_m, n_e) >= 10
HB = 9.6
hd.text(C_NAME, HB, "Treatment → variable", fontweight="bold", fontsize=6.5, va="center")
hd.text(C_EXP, HB, "Expected", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.text((C_M + C_E) / 2, HB - 5.6, "Effect at 24 h, original units", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.plot([C_M - 6.5, C_E + 6.5], [HB - 3.4, HB - 3.4], color=S.RULE, lw=0.5)
hd.text(C_M, HB, "MIMIC-IV", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.text(C_E, HB, "eICU-CRD", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.text(C_RNG, HB - 2.8, "Plausible range", fontweight="bold", fontsize=6.5, va="center", ha="left")
hd.text(C_RNG, HB, "(bold: effect within it)", fontsize=5.8, va="center", ha="left", color=S.MUTED)
hd.text(C_V, HB - 2.8, "Direction", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.text(C_V, HB, "consistent", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd.plot([C_NAME - 1, W - 1.5], [P_TOP - 1.2, P_TOP - 1.2], color=S.RULE, lw=0.6)
hd.text(1.0, 2.6, "a", fontsize=9, fontweight="bold", va="center")
x0_mm = AX_X + (0 - XLIM[0]) * SCALE
hd.text(x0_mm + 1.5, HB, "expected direction →", fontsize=6.0, color=S.MUTED, va="center", ha="left")
hd.text(x0_mm - 1.5, HB, "← opposite", fontsize=6.0, color=S.MUTED, va="center", ha="right")

axt = axes_mm(0, P_TOP, W, P_H); axt.set_xlim(0, W); axt.set_ylim(len(POS) - 0.5, -0.5); axt.axis("off")
ax = axes_mm(AX_X, P_TOP, AX_W, P_H); ax.set_xlim(*XLIM); style_axis(ax, len(POS), [-0.2, 0, 0.2, 0.4, 0.6])
axb = axes_mm(BR_X, P_TOP, BR_W, P_H); axb.set_xlim(*BR_LIM); style_axis(axb, len(POS), [2.6, 2.7])
ax.axvline(0, color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.set_xlabel("Effect at 24 h in the expected direction (SD units)", labelpad=2.5, x=(AX_W + 2.4 + BR_W) / 2 / AX_W)
for a, side in ((ax, 1), (axb, 0)):
    a.plot([side - 0.012 * (AX_W / a.get_position().width / W), side + 0.012 * (AX_W / a.get_position().width / W)], [-0.022, 0.022], transform=a.transAxes, color=S.INK, lw=0.6, clip_on=False)

n_yes = 0
for k, (key, lab, vkey) in enumerate(POS):
    v = verdict.loc[vkey or key]
    ok = v[V_DIR] == "是"
    col = YES_C if ok else NO_C
    exp = dbs["MIMIC-IV"].loc[key, "预期方向"]
    assert exp == dbs["eICU-CRD"].loc[key, "预期方向"]
    axt.text(C_NAME + 1.5, k, lab, va="center", fontsize=6.8)
    axt.text(C_EXP, k, ARROW[exp], va="center", ha="center", fontsize=7.5, color=S.MUTED)
    for db, cx, vcol in (("MIMIC-IV", C_M, "大小合理：MIMIC"), ("eICU-CRD", C_E, "大小合理：eICU")):
        r = dbs[db].loc[key]
        x = SIGN[exp] * float(r[C_SD])
        dots(axb if x > 1.5 else ax, k, db, x, col)
        assert XLIM[0] < x < XLIM[1] or BR_LIM[0] < x < BR_LIM[1], (key, db, x)
        in_range = vkey is None and v[vcol] == "是"
        axt.text(cx + 5.0, k, num(float(r[C_RAW])), va="center", ha="right", fontsize=6.5, fontweight="bold" if in_range else "normal")
    r = dbs["MIMIC-IV"].loc[key]
    axt.text(C_RNG, k, f"{rng(r['合理范围（24 小时）'])} {UNIT[r['单位']]}", va="center", ha="left", fontsize=6.5, color=S.MUTED)
    if vkey is None:
        axt.text(C_V, k, "Yes" if ok else "No", va="center", ha="center", fontsize=6.8, color=col, fontweight="bold" if ok else "normal")
        n_yes += ok
rk = [k for k, p in enumerate(POS) if p[2] == RRT_KEY]
ok = verdict.loc[RRT_KEY, V_DIR] == "是"; n_yes += ok
axt.plot([C_V - 5.5, C_V - 5.5], [rk[0] - 0.32, rk[-1] + 0.32], color=S.GREY, lw=0.6)
for kk in (rk[0] - 0.32, rk[-1] + 0.32):
    axt.plot([C_V - 6.3, C_V - 5.5], [kk, kk], color=S.GREY, lw=0.6)
axt.text(C_V, rk[1], "Yes" if ok else "No", va="center", ha="center", fontsize=6.8, color=YES_C if ok else NO_C, fontweight="bold" if ok else "normal")
lg = axes_mm(0, P_TOP + P_H, W, 12.0); lg.set_xlim(0, W); lg.set_ylim(12, 0); lg.axis("off")
hl = [Line2D([], [], marker="o", ls="none", ms=4.3, mfc=S.INK, mec=S.INK, mew=0.9, label=f"MIMIC-IV (n = {n_m:,})"),
      Line2D([], [], marker="s", ls="none", ms=3.9, mfc="white", mec=S.INK, mew=1.0, label=f"eICU-CRD (n = {n_e:,})"),
      Line2D([], [], marker="o", ls="none", ms=4.3, mfc=YES_C, mec=YES_C, mew=0.9, label="consistent, or control passed"),
      Line2D([], [], marker="o", ls="none", ms=4.3, mfc=NO_C, mec=NO_C, mew=0.9, label="not consistent, or not passed")]
lg.legend(handles=hl, loc="upper left", bbox_to_anchor=(C_M - 5.0, 3.0), bbox_transform=lg.transData, ncol=2, fontsize=6.3, handletextpad=0.1, columnspacing=1.2, labelspacing=0.45, borderpad=0, borderaxespad=0)
print("direction consistent:", n_yes, "of 11;  总判定行：", verdict.loc["总判定", V_DIR])

N_TOP = P_TOP + P_H + 17.0
N_H = len(NEG) * ROW_H
hd2 = axes_mm(0, N_TOP - 6.0, W, 6.0); hd2.set_xlim(0, W); hd2.set_ylim(6, 0); hd2.axis("off")
hd2.text(1.0, 2.6, "b", fontsize=9, fontweight="bold", va="center")
hd2.text(C_NAME + 3.5, 2.8, "Negative controls (expected ≈ 0)", fontweight="bold", fontsize=6.5, va="center")
hd2.text(C_V, 2.8, "Passed", fontweight="bold", fontsize=6.5, va="center", ha="center")
hd2.plot([C_NAME - 1, W - 1.5], [5.0, 5.0], color=S.RULE, lw=0.6)
axt2 = axes_mm(0, N_TOP, W, N_H); axt2.set_xlim(0, W); axt2.set_ylim(len(NEG) - 0.5, -0.5); axt2.axis("off")
ax2 = axes_mm(AX_X, N_TOP, AX_W, N_H); ax2.set_xlim(*XLIM); style_axis(ax2, len(NEG), [-0.2, 0, 0.2, 0.4, 0.6])
ax2.axvspan(-0.05, 0.05, color=S.T_NAVY, lw=0, zorder=0)
ax2.axvline(0, color=S.MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
ax2.set_xlabel("Effect at 24 h, sign as modelled (SD units)", labelpad=2.5)
ax2.text(0.26, 0, "shaded: |effect| < 0.05 SD", fontsize=5.8, color=S.MUTED, va="center", ha="left", zorder=2, bbox=dict(fc="white", ec="none", pad=1.0))
n_pass = 0
for k, (key, lab) in enumerate(NEG):
    v = verdict.loc[key]
    ok = v[V_NEG] == "是"; n_pass += ok
    col = YES_C if ok else NO_C
    axt2.text(C_NAME + 1.5, k, lab, va="center", fontsize=6.8)
    axt2.text(C_EXP, k, "none", va="center", ha="center", fontsize=6.2, color=S.MUTED)
    for db, cx, vc in (("MIMIC-IV", C_M, "MIMIC（标准差单位）"), ("eICU-CRD", C_E, "eICU（标准差单位）")):
        r = dbs[db].loc[key]
        assert r["预期方向"] == "无" and abs(float(r[C_SD]) - float(v[vc])) < 1e-9
        dots(ax2, k, db, float(r[C_SD]), col)
        axt2.text(cx + 5.0, k, num(float(r[C_RAW])), va="center", ha="right", fontsize=6.5)
    axt2.text(C_RNG, k, UNIT[dbs['MIMIC-IV'].loc[key, '单位']], va="center", ha="left", fontsize=6.5, color=S.MUTED)
    axt2.text(C_V, k, "Yes" if ok else "No", va="center", ha="center", fontsize=6.8, color=col, fontweight="bold" if ok else "normal")
print("negative controls passed:", n_pass, "of 3")

S.save(fig, str(HERE.parent / "Figure7_counterfactual"))
print("saved", HERE.parent / "Figure7_counterfactual.png")
