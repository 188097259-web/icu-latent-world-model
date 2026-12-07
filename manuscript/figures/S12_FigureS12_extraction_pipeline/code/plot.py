import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
SPEC = (ROOT / "02_列清单与规格" / "data_spec.md").read_text(encoding="utf-8")
REP = (ROOT / "03_核对记录" / "extraction_report.md").read_text(encoding="utf-8")


def n(v):
    s = f"{v:,}"; assert s in SPEC, f"规格书里找不到 {s}"; return s


def rows(db):
    sec = REP.split("### MIMIC-IV 3.1" if db == "mimic" else "### eICU-CRD 2.0")[1].split("实际读取")[0]
    return {a: int(b) for a, b in re.findall(r"\|(\w+)\.parquet\|(\d+)\|", sec)}


RM, RE = rows("mimic"), rows("eicu")
assert "675" in REP and "179" in REP and "18 条" in REP
STEPS = {
    "mimic": [("All ICU stays in the database", 94458), ("Eight adult ICU types", 86965), ("Age ≥18 years", 86965), ("First ICU stay of each patient", 60207),
              ("Discharge time recorded and after admission", 60194), ("No recorded death before admission", 60178), ("Heart rate and blood pressure in first 24 h", 60069)],
    "eicu": [("All ICU unit stays in the database", 200859), ("First unit stay of each hospitalisation", 166355), ("One hospitalisation per patient", 139367), ("Unit stay type \"admit\"", 129098),
             ("Age known and ≥18 years", 128622), ("Positive ICU discharge offset", 128332), ("Heart rate and blood pressure in first 24 h", 126696)],
}
assert STEPS["mimic"][-1][1] == RM["static"] and STEPS["eicu"][-1][1] == RE["static"]

W, H = 183.0, 176.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")


def box(x, y, w, h, fc="white", ec=S.GREY, lw=0.6, r=1.4, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def txt(x, y, s, size=6.2, color=S.INK, weight="normal", ha="left", va="center", ls=1.28, z=5, style="normal"):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=ls, zorder=z, fontstyle=style)


def arrow(x0, y0, x1, y1, color=S.MUTED, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, zorder=3, shrinkA=0, shrinkB=0))


def head(y, letter, title):
    txt(1.0, y, letter, size=9, weight="bold"); txt(6.0, y, title, size=8, weight="bold")
    ax.plot([6.0, W - 1.5], [y + 3.4, y + 3.4], color=S.RULE, lw=0.6, zorder=1)


head(4.0, "a", "Selection of ICU stays from the source databases")
CW = 87.5; RH = 6.3; YA = 10.5
for x0, db, name, sub in ((2.0, "mimic", "MIMIC-IV v3.1", "14 source tables · local copy opened read-only"), (93.5, "eicu", "eICU-CRD v2.0", "15 source tables · local copy opened read-only")):
    box(x0, YA, CW, 12.5 + 7 * RH, fc=S.CARD, ec="none", r=1.8)
    txt(x0 + 3.0, YA + 4.6, name, size=7.6, weight="bold"); txt(x0 + CW - 3.0, YA + 4.6, sub, size=5.8, color=S.MUTED, ha="right")
    txt(x0 + CW - 3.0, YA + 9.3, "ICU stays remaining", size=5.6, color=S.MUTED, ha="right")
    prev = None
    for i, (rule, v) in enumerate(STEPS[db]):
        y = YA + 11.0 + i * RH; last = i == 6
        box(x0 + 2.0, y, CW - 4.0, RH - 1.0, fc=S.T_NAVY if last else "white", ec=S.NAVY if last else S.RULE, lw=0.9 if last else 0.5, r=1.0)
        ax.add_patch(Circle((x0 + 5.4, y + (RH - 1.0) / 2), 1.65, fc=S.NAVY, ec="none", zorder=4))
        txt(x0 + 5.4, y + (RH - 1.0) / 2 + 0.05, str(i + 1), size=5.4, color="white", weight="bold", ha="center")
        txt(x0 + 9.0, y + (RH - 1.0) / 2, rule, size=6.2, color=S.NAVY if last else S.INK, weight="bold" if last else "normal")
        txt(x0 + CW - 4.5, y + (RH - 1.0) / 2, n(v), size=6.8, weight="bold", ha="right", color=S.NAVY if last else S.INK)
        if prev is not None and prev != v: txt(x0 + CW - 19.5, y + (RH - 1.0) / 2, f"−{prev - v:,}", size=5.6, color=S.MUTED, ha="right")
        prev = v

YB = 74.0
head(YB, "b", "Hourly grid and general rules")
ty = YB + 14.5; x_pre, x_t0, x_end, x_max = 8.0, 46.0, 132.0, 150.0
ax.add_patch(Rectangle((x_pre, ty - 3.2), x_t0 - x_pre, 6.4, fc="white", ec=S.GREY, lw=0.5, hatch="////", zorder=2))
ax.add_patch(Rectangle((x_t0, ty - 3.2), x_end - x_t0, 6.4, fc=S.T_NAVY, ec=S.NAVY, lw=0.7, zorder=2))
ax.add_patch(Rectangle((x_end, ty - 3.2), x_max - x_end, 6.4, fc="white", ec=S.RULE, lw=0.5, ls=(0, (2, 2)), zorder=2))
for k in range(1, 14): ax.plot([x_t0 + k * (x_end - x_t0) / 14] * 2, [ty - 3.2, ty + 3.2], color="white", lw=0.6, zorder=3)
txt((x_pre + x_t0) / 2, ty, "7 days before admission", size=5.8, color=S.INK, ha="center").set_bbox(dict(fc="white", ec="none", pad=0.6))
txt((x_t0 + x_end) / 2, ty, "one row per hour: hour h = [t0 + h, t0 + h + 1)", size=6.2, color=S.NAVY, weight="bold", ha="center").set_bbox(dict(fc=S.T_NAVY, ec="none", pad=0.6))
ax.plot([x_t0, x_t0], [ty - 6.0, ty + 3.2], color=S.WM, lw=1.1, zorder=4); ax.plot([x_end, x_end], [ty - 6.0, ty + 3.2], color=S.NAVY, lw=1.1, zorder=4)
txt(x_t0, ty - 7.8, "t0 = ICU admission", size=6.2, color=S.WM, weight="bold", ha="center")
txt(x_end, ty - 7.8, "end of observation", size=6.2, color=S.NAVY, weight="bold", ha="center")
txt((x_pre + x_t0) / 2, ty + 6.0, "laboratory results only,\nkept in a separate table", size=5.6, color=S.MUTED, ha="center", va="top")
txt(x_max + 2.5, ty, "= earliest of ICU discharge,\ndeath in the ICU, 168 h", size=5.8, color=S.MUTED)
RULES = [("Only past information", "the value for an hour uses only\nrecords made before its end"), ("Units, then ranges", "units converted; single records outside\nplausible ranges set to missing"),
         ("Missing is not zero", "missing = unknown; 0 = confirmed\nabsent; nothing imputed"), ("Limited carry-forward", "respiratory support 14 h, renal\nreplacement 4 h; never backwards")]
rw = (W - 4.0 - 3 * 2.2) / 4
for i, (a, b) in enumerate(RULES):
    x = 2.0 + i * (rw + 2.2); y = YB + 27.5
    box(x, y, rw, 12.8, fc="white", ec=S.RULE, lw=0.5)
    ax.add_patch(Rectangle((x, y + 1.2), 0.9, 10.4, fc=S.NAVY, ec="none", zorder=3))
    txt(x + 3.0, y + 3.4, a, size=6.4, weight="bold"); txt(x + 3.0, y + 8.5, b, size=5.7, color=S.MUTED)

YC = 120.0
head(YC, "c", "Extracted files, with the same columns in both databases")
FILES = [("static", "one row per stay", "demographics, admission,\nrecord-quality flags"), ("state_hourly", "stay × hour", "vital signs, GCS, RASS,\nurine, 23 laboratory tests"),
         ("action_hourly", "stay × hour", "21 treatments, doses,\nventilator settings, fluids"), ("outcome", "one row per stay", "death, length of stay,\nend of observation"),
         ("lab_events", "one row per result", "sampling time and time\nthe result was available"), ("lab_hourly_avail", "stay × hour", "laboratory tests by time\nthe result was available"),
         ("hospital_items", "hospital × item", "eICU-CRD only: which\nrecords a hospital reports")]
fw = (W - 4.0 - 6 * 1.6) / 7
for i, (f, per, what) in enumerate(FILES):
    x = 2.0 + i * (fw + 1.6); y = YC + 6.5
    box(x, y, fw, 26.0, fc=S.CARD, ec="none", r=1.4)
    txt(x + fw / 2, y + 3.6, f, size=6.0, weight="bold", ha="center"); txt(x + fw / 2, y + 7.0, per, size=5.4, color=S.MUTED, ha="center", style="italic")
    txt(x + fw / 2, y + 12.6, what, size=5.2, color=S.INK, ha="center")
    ax.plot([x + 2.0, x + fw - 2.0], [y + 17.2, y + 17.2], color=S.RULE, lw=0.5, zorder=3)
    txt(x + 2.0, y + 19.8, "MIMIC-IV", size=5.0, color=S.MUTED); txt(x + fw - 2.0, y + 19.8, f"{RM[f]:,}" if f in RM else "—", size=5.5, weight="bold", ha="right")
    txt(x + 2.0, y + 23.2, "eICU-CRD", size=5.0, color=S.MUTED); txt(x + fw - 2.0, y + 23.2, f"{RE[f]:,}" if f in RE else "—", size=5.5, weight="bold", ha="right")
txt(W - 2.0, YC + 34.6, "numbers are rows", size=5.4, color=S.MUTED, ha="right")

YD = 158.5
head(YD, "d", "Checks and hand-over to modelling")
D = [("Automated acceptance", "675 checks; agreement with 197 reference numbers;\nidentical files on a repeated run"), ("Independent check", "every column recomputed from the source with\nseparate queries, compared cell by cell: no error"),
     ("Modelling index and data split", "eligibility, 70/15/15 split and analysis cohorts\n(Supplementary Fig. 1)")]
dw = (W - 4.0 - 2 * 6.0) / 3
for i, (a, b) in enumerate(D):
    x = 2.0 + i * (dw + 6.0); y = YD + 6.0; last = i == 2
    box(x, y, dw, 10.8, fc=S.T_NAVY if last else "white", ec=S.NAVY if last else S.GREY, lw=0.9 if last else 0.6)
    txt(x + 2.5, y + 2.9, a, size=6.4, weight="bold", color=S.NAVY if last else S.INK); txt(x + 2.5, y + 7.3, b, size=5.5, color=S.NAVY if last else S.MUTED)
    if i < 2: arrow(x + dw + 0.8, y + 5.4, x + dw + 5.2, y + 5.4)

S.save(fig, str(HERE.parent / "FigureS12_extraction_pipeline"))
print("saved", HERE.parent / "FigureS12_extraction_pipeline.png")
