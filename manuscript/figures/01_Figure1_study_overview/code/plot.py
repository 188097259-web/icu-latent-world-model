import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()

COHORT = {
    "MIMIC-IV v3.1": dict(sub="1 academic centre · Boston, USA · 2008–2022", flow=("60,069", "54,213", "41,601"), split=(29169, 6155, 6277)),
    "eICU-CRD v2.0": dict(sub="207 hospitals, 102 with core treatment records · USA · 2014–2015", flow=("126,696", "75,756", "53,659"), split=(37510, 8033, 8116)),
}
QUESTIONS = [
    ("More accurate than XGBoost?", "Internal test sets · mean AUROC over 17\noutcomes · paired bootstrap, Holm correction",
     "Similar: 0.879 vs 0.878 (MIMIC-IV)\nand 0.856 vs 0.858 (eICU-CRD)"),
    ("More robust when moved?", "4 external settings: other database (both ways),\n14 held-out hospitals, admissions from 2017",
     "No: loss across databases 0.036 and 0.022,\nvs 0.031 and 0.024 for XGBoost"),
    ("Does learning dynamics help?", "Forecast error · ablation without the rollout\nobjective (w = 0) · dose–response, w = 0 to 3",
     "Forecasts 20–29% better than last value, yet\nexternal gain only 0.001–0.005, no dose–response"),
    ("Calibrated and useful as an alert?", "Calibration and recalibration · hourly alerts,\nhours 24–168 · subgroups · decision curves",
     "Over-confident until recalibrated;\nfalse alarms not consistently fewer"),
    ("Adapts with few local patients?", "Fine-tuning with 100, 500 or 2,000\npatients from the target database",
     "Little gain: 0.814 → 0.819 and 0.849 → 0.856\nwith 2,000 patients (single seed)"),
    ("Plausible “what-if” rollouts?", "One treatment switched on vs off for 24 h:\n11 known effects, 3 negative controls",
     "7 of 11 in the expected direction;\nnorepinephrine lowered blood pressure"),
]

W, H = 183.0, 246.0
L, R = 13.0, 179.0
CWID = R - L
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def box(x, y, w, h, fc=S.CARD, ec="none", lw=0.6, r=1.6, ls="-", z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, joinstyle="round")
    ax.add_patch(p); return p


def txt(x, y, s, size=6.4, color=S.INK, weight="normal", ha="left", va="center", ls=1.25, z=5):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=ls, zorder=z)


def arrow(x0, y0, x1, y1, color=S.MUTED, lw=0.8, ls="-", ms=6, z=3):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, ls=ls, zorder=z, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt")
    ax.add_patch(a); return a


RAIL_X = 6.0; PANEL_Y = []


def panel(letter, title, y):
    PANEL_Y.append(y)
    ax.add_patch(Circle((RAIL_X, y), 3.3, fc=S.NAVY, ec="white", lw=1.2, zorder=6))
    txt(RAIL_X, y - 0.15, letter, size=9, weight="bold", color="white", ha="center", z=7)
    txt(L, y, title, size=8.4, weight="bold")
    ax.plot([L, R], [y + 3.7, y + 3.7], color=S.RULE, lw=0.6, zorder=1)


def chip(x, y, s, fc="white", ec=S.RULE, color=S.INK, weight="normal", size=6.2, h=5.0, padx=2.0):
    w = len(s) * size * 0.196 + 2 * padx
    box(x, y, w, h, fc=fc, ec=ec, lw=0.6, r=h / 2)
    txt(x + w / 2, y + h / 2 + 0.05, s, size=size, color=color, weight=weight, ha="center")
    return x + w


YA = 6.0
panel("a", "Data sources and cohorts", YA)
GAP = 4.0; CW = (CWID - GAP) / 2
for i, (name, c) in enumerate(COHORT.items()):
    x0, y0 = L + i * (CW + GAP), YA + 6.8
    box(x0, y0, CW, 39.0, fc=S.CARD)
    txt(x0 + 4, y0 + 5.2, name, size=8.4, weight="bold")
    txt(x0 + 4, y0 + 9.7, c["sub"], size=5.9, color=S.MUTED)
    labels = ("adult first\nICU stays", "treatment records,\nstay ≥ 6 h", "still in ICU\nat 24 h")
    pw = 21.4; gap = (CW - 8 - 3 * pw) / 2
    for k in range(3):
        px = x0 + 4 + k * (pw + gap); last = k == 2
        box(px, y0 + 13.2, pw, 12.8, fc=S.T_NAVY if last else "white", ec=S.NAVY if last else S.RULE, lw=0.8 if last else 0.6, r=1.4)
        txt(px + pw / 2, y0 + 17.1, c["flow"][k], size=8.2, weight="bold", ha="center", color=S.NAVY if last else S.INK)
        txt(px + pw / 2, y0 + 22.2, labels[k], size=5.5, color=S.MUTED, ha="center", ls=1.1)
        if k < 2: arrow(px + pw + 0.8, y0 + 19.6, px + pw + gap - 0.8, y0 + 19.6, ms=5)
    tr, va, te = c["split"]; tot = tr + va + te; bx, bw, by = x0 + 4, CW - 8, y0 + 29.4
    wtr, wva = bw * tr / tot, bw * va / tot
    ax.add_patch(Rectangle((bx, by), wtr - 0.4, 2.8, fc="#C5CFDA", ec="none", zorder=2))
    ax.add_patch(Rectangle((bx + wtr, by), wva - 0.4, 2.8, fc="#93A4B5", ec="none", zorder=2))
    ax.add_patch(Rectangle((bx + wtr + wva, by), bw - wtr - wva, 2.8, fc=S.NAVY, ec="none", zorder=2))
    txt(bx, by + 5.9, f"Training {tr:,}", size=5.9, color=S.MUTED)
    txt(bx + wtr + wva - 1.2, by + 5.9, f"Validation {va:,}", size=5.9, color=S.MUTED, ha="right")
    txt(bx + bw, by + 5.9, f"Test {te:,}", size=5.9, weight="bold", color=S.NAVY, ha="right")

YB = 59.5
panel("b", "Prediction task", YB)
X0, X24, X168, X28 = L + 12.0, L + 50.0, R - 30.0, R - 5.0
TY, TH = YB + 11.0, 6.4
AMB, T_AMB, T_AMB2 = "#7A5A12", "#F3E9D2", "#FAF5E8"
ax.add_patch(Rectangle((X0, TY), X24 - X0, TH, fc=S.T_NAVY, ec="none", zorder=2))
ax.add_patch(Rectangle((X24, TY), X168 - X24, TH, fc=T_AMB, ec="none", zorder=2))
ax.add_patch(Rectangle((X168, TY), X28 - X168, TH, fc=T_AMB2, ec="#E3D3A6", lw=0.0, hatch="////", zorder=2))
txt((X0 + X24) / 2, TY + TH / 2, "Inputs: first 24 hours", size=6.6, weight="bold", ha="center", color=S.NAVY)
txt((X24 + X168) / 2, TY + TH / 2, "New events between hours 24 and 168", size=6.6, weight="bold", ha="center", color=AMB)
txt((X168 + X28) / 2, TY + TH / 2, "death to day 28", size=5.8, ha="center", color=AMB)
ax.plot([X0, X28], [TY + TH, TY + TH], color=S.MUTED, lw=0.6, zorder=3)
for xx, lab in ((X0, "ICU admission"), (X24, "24 h"), (X168, "7 days"), (X28, "28 days")):
    ax.plot([xx, xx], [TY + TH, TY + TH + 1.6], color=S.MUTED, lw=0.6, zorder=2)
    txt(xx, TY + TH + 3.7, lab, size=6.0, color=S.MUTED, ha="center")
ax.plot([X24, X24], [TY - 3.2, TY + TH], color=S.WM, lw=1.3, zorder=4)
ax.add_patch(Polygon([[X24 - 1.5, TY - 3.4], [X24 + 1.5, TY - 3.4], [X24, TY - 1.0]], closed=True, fc=S.WM, ec="none", zorder=4))
txt(X24 + 2.6, TY - 2.7, "Prediction time", size=6.6, weight="bold", color=S.WM)

IY = YB + 26.0
txt(L, IY, "Inputs on an hourly grid", size=6.8, weight="bold")
rows = [["7 vital signs", "GCS and RASS"], ["Urine output", "23 laboratory tests"], ["21 treatments, vasopressor doses"], ["Ventilator settings", "Static inputs"]]
for r_, row in enumerate(rows):
    cx = L
    for s_ in row: cx = chip(cx, IY + 3.6 + r_ * 6.1, s_) + 1.6
OX = L + 52.0
txt(OX, IY, "17 outcomes", size=6.8, weight="bold")
ax.add_patch(Circle((OX + 20.6, IY), 0.95, fc=S.WM, ec="none", zorder=5)); txt(OX + 22.4, IY, "primary outcome", size=5.8, color=S.MUTED)
groups = [("Death", ["28-day in-hospital death*", "7-day in-hospital death", "14-day in-hospital death", "ICU death"], 0.0, 29.0),
          ("Kidney", ["AKI stage ≥1*", "AKI stage ≥2"], 33.0, 18.5),
          ("New support or treatment", ["Vasopressor", "Invasive ventilation", "HFNC or NIV", "Renal replacement", "Transfusion", "Limited or comfort care"], 55.5, 27.5),
          ("Laboratory threshold", ["Platelets <100 × $10^9$/L", "Potassium ≥6.0 mmol/L", "Bilirubin ≥2 mg/dL", "Glucose <54 mg/dL", "pH <7.20"], 87.0, 27.0)]
for g, items, dx, gw in groups:
    gx = OX + dx
    txt(gx, IY + 5.3, g, size=6.2, weight="bold", color=S.MUTED)
    ax.plot([gx, gx + gw], [IY + 7.5, IY + 7.5], color=S.RULE, lw=0.6)
    for k, it in enumerate(items):
        prim = it.endswith("*"); yy = IY + 10.5 + k * 3.55
        if prim: ax.add_patch(Circle((gx + 0.95, yy), 0.95, fc=S.WM, ec="none", zorder=5))
        ax.text(gx + (2.9 if prim else 0), yy + 0.75, it.rstrip("*"), fontsize=6.0, color=S.INK, fontweight="bold" if prim else "normal", ha="left", va="baseline", zorder=5)

YC = 124.0
panel("c", "Ten model families with the same tuning budget", YC)
MY = YC + 7.6
txt(L, MY, "Tabular models", size=6.8, weight="bold"); txt(L + 21.5, MY, "24-hour summaries", size=6.0, color=S.MUTED)
for r_, row in enumerate([["Logistic regression", "Random forest"], ["LightGBM", "Multilayer perceptron"]]):
    cx = L
    for s_ in row: cx = chip(cx, MY + 3.3 + r_ * 6.1, s_) + 1.6
chip(L, MY + 15.5, "XGBoost · reference", fc=S.XGB, ec=S.XGB, color="white", weight="bold")
SY = MY + 26.0
txt(L, SY, "Sequence models", size=6.8, weight="bold"); txt(L + 23.5, SY, "hourly inputs", size=6.0, color=S.MUTED)
cx = L
for s_ in ("LSTM", "GRU", "Transformer", "TCN"): cx = chip(cx, SY + 3.3, s_) + 1.6
chip(L, SY + 9.4, "World model", fc=S.WM, ec=S.WM, color="white", weight="bold")
txt(L, SY + 20.4, "Every family: 20 random-search configurations,\nselected on the validation set; final models\nretrained with 5 seeds and then locked.", size=5.8, color=S.MUTED, ls=1.3)

KX, KY, KW, KH = L + 56.0, YC + 6.6, CWID - 56.0, 53.6
box(KX, KY, KW, KH, fc=S.T_WM, r=2.0)
txt(KX + 4, KY + 5.2, "World model", size=8.0, weight="bold", color=S.WM)
txt(KX + 25.0, KY + 5.4, "latent state updated every hour, then rolled forward without observations", size=5.7, color=S.MUTED)
CY = KY + 29.2
xo, xz = KX + 13.0, KX + 36.5
rx = [KX + 59.0, KX + 78.0, KX + 97.0]; rl = ["+1 h", "+6 h", "+24 h"]
txt((rx[0] + rx[2]) / 2, KY + 11.6, "forecasts of 35 physiological variables,\nscored against measured values = rollout loss", size=5.5, color=S.MUTED, ha="center", ls=1.2)
box(xo - 9, CY - 5.2, 18, 10.4, fc="white", ec=S.RULE, r=1.4)
txt(xo, CY, "Observations\nhours 1–24", size=5.8, ha="center", ls=1.15)
arrow(xo + 9.7, CY, xz - 5.1, CY, color=S.INK, ms=5.5)
txt((xo + 9.7 + xz - 5.1) / 2, CY - 2.1, "encoder", size=5.5, color=S.MUTED, ha="center")
ax.add_patch(Circle((xz, CY), 4.4, fc="white", ec=S.WM, lw=1.3, zorder=4))
txt(xz, CY - 0.1, "$z_{24}$", size=7.2, ha="center", color=S.WM, weight="bold")
txt(xz, CY - 7.0, "latent state", size=5.5, color=S.MUTED, ha="center")
prev = xz + 4.4
TBY = CY + 8.6
for k, (xx, lab) in enumerate(zip(rx, rl)):
    arrow(prev + 0.6, CY, xx - 4.1, CY, color=S.WM, ls=(0, (2.2, 1.6)) if k else "-", ms=5.5, lw=0.9)
    ax.add_patch(Circle((xx, CY), 3.6, fc="white", ec=S.WM, lw=1.0, ls=(0, (2.2, 1.4)), zorder=4))
    txt(xx, CY, lab, size=5.5, ha="center", color=S.WM, weight="bold")
    arrow(xx, CY - 4.0, xx, CY - 8.6, color=S.INK, ms=5, lw=0.7)
    box(xx - 6.0, CY - 13.5, 12, 4.7, fc="white", ec=S.RULE, r=1.0)
    txt(xx, CY - 11.15, "forecast", size=5.5, ha="center")
    arrow(xx - 9.5, TBY - 0.2, xx - 9.5, CY + 0.9, color=S.MUTED, ms=4.5, lw=0.6)
    prev = xx + 3.6
tx0, tx1 = rx[0] - 14.0, rx[2] + 4.0
box(tx0, TBY, tx1 - tx0, 4.7, fc="white", ec=S.RULE, r=1.0)
txt((tx0 + tx1) / 2, TBY + 2.4, "recorded treatments at each hour", size=5.5, ha="center")
ex0, ex1, ey = KX + 4.0, xz + 6.0, CY + 10.4
arrow(xz, CY + 4.9, xz, ey - 0.3, color=S.INK, ms=5, lw=0.7)
box(ex0, ey, ex1 - ex0, 9.0, fc="white", ec=S.NAVY, lw=0.8, r=1.2)
txt((ex0 + ex1) / 2, ey + 3.0, "Event head", size=6.1, weight="bold", ha="center", color=S.NAVY)
txt((ex0 + ex1) / 2, ey + 6.5, "risk of 17 outcomes = event loss", size=5.5, ha="center", color=S.MUTED)
txt(tx0, CY + 17.2, "Training loss = event loss + w × rollout loss", size=6.2, weight="bold")
txt(tx0, CY + 20.9, "w = 0.1 selected  ·  w = 0 ablation  ·  w = 0.3, 1, 3 dose–response", size=5.5, color=S.MUTED)

YD = 189.0
panel("d", "Six questions, each with its own analysis", YD)
sx = L
for k, s_ in enumerate(["Models locked", "Test sets read once for the main comparison", "Each later analysis planned before it was run"]):
    ex = chip(sx, YD + 6.6, s_, fc=S.T_NAVY, ec="none", color=S.NAVY, weight="bold", size=6.1, h=5.4, padx=2.6)
    if k < 2: arrow(ex + 1.2, YD + 9.3, ex + 5.6, YD + 9.3, color=S.NAVY, ms=5.5); sx = ex + 6.8
QG = 2.2; QW = (CWID - 2 * QG) / 3; QH = 19.6
for i, (q, m, f) in enumerate(QUESTIONS):
    cx_, cy_ = L + (i % 3) * (QW + QG), YD + 14.6 + (i // 3) * (QH + QG)
    box(cx_, cy_, QW, QH, fc=S.CARD, r=1.6)
    ax.add_patch(Circle((cx_ + 4.3, cy_ + 4.2), 2.2, fc=S.NAVY, ec="none", zorder=4))
    txt(cx_ + 4.3, cy_ + 4.25, str(i + 1), size=6.4, weight="bold", color="white", ha="center")
    txt(cx_ + 8.0, cy_ + 4.2, q, size=6.8, weight="bold")
    txt(cx_ + 3.0, cy_ + 9.6, m, size=5.5, color=S.MUTED, ls=1.22)
    box(cx_ + 1.5, cy_ + QH - 7.5, QW - 3.0, 6.1, fc="white", ec="none", r=1.0)
    ax.add_patch(Rectangle((cx_ + 1.5, cy_ + QH - 7.5), 0.9, 6.1, fc=S.WM, ec="none", zorder=3))
    txt(cx_ + 3.8, cy_ + QH - 4.45, f, size=5.5, ls=1.15)

ax.plot([RAIL_X, RAIL_X], [PANEL_Y[0], PANEL_Y[-1]], color=S.RULE, lw=1.4, zorder=2, solid_capstyle="round")
for ya, yb in zip(PANEL_Y[:-1], PANEL_Y[1:]):
    ym = yb - 7.2
    ax.add_patch(Polygon([[RAIL_X - 1.3, ym - 0.9], [RAIL_X + 1.3, ym - 0.9], [RAIL_X, ym + 1.1]], closed=True, fc=S.GREY, ec="white", lw=0.6, zorder=3))

out = HERE.parent / "Figure1_study_overview"
S.save(fig, str(out))
print("已写", out.with_suffix(".png"), out.with_suffix(".pdf"))
