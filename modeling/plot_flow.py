import pandas as pd
from matplotlib.patches import FancyBboxPatch

from post_common import TAB, FIGD, plt, SURF, INK, INK2, GRID

EXTRACT = {"mimic": [("ICU stays in MIMIC-IV 3.1", 94458), ("Adult ICU types", 86965), ("Age ≥18 y; first ICU stay per patient", 60207),
                     ("Valid times; vital signs in first 24 h", 60069)],
           "eicu": [("ICU unit stays in eICU-CRD 2.0", 200859), ("First unit stay; one hospitalisation per patient", 139367),
                    ("Admission stay, age ≥18 y, valid times", 128332), ("Vital signs in first 24 h", 126696)]}
f_, axes = plt.subplots(1, 2, figsize=(13, 9.2), facecolor=SURF)
for ax, db, title in ((axes[0], "mimic", "MIMIC-IV"), (axes[1], "eicu", "eICU-CRD")):
    ax.set_facecolor(SURF); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    fl = pd.read_csv(TAB / f"{db}_A13_人群流程.csv"); n = dict(zip(fl["步骤"].str.strip(), fl["人数"]))
    main, lm = n["主分析人群"], n["入 ICU 满 24 小时仍在 ICU（分析人群）"]; tr, va, te = n["其中训练集"], n["其中验证集"], n["其中测试集"]
    ex = EXTRACT[db]
    boxes = [(f"{ex[0][0]}\nn = {ex[0][1]:,}", 9.3), (f"Eligible stays after extraction criteria\nn = {ex[-1][1]:,}", 7.6),
             (f"Main analysis population\nn = {main:,}", 5.6), (f"In ICU at 24 h (analysis cohort)\nn = {lm:,}", 3.6)]
    side = [("\n".join(a for a, _ in ex[1:]), 8.45),
            (("Excluded n = {:,}\n" + ("core treatment records unavailable,\nICU stay <6 h or sequence <2 h" if db == "mimic" else
              "hospital without core treatment records\n(102 of 207 hospitals retained),\nICU stay <6 h or sequence <2 h")).format(ex[-1][1] - main), 6.6),
            (f"Excluded n = {main - lm:,}\nleft ICU or died before hour 24", 4.6)]
    for txt, y in boxes:
        ax.add_patch(FancyBboxPatch((1.0, y - 0.45), 4.6, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=INK2, lw=1))
        ax.text(3.3, y, txt, ha="center", va="center", fontsize=9.5, color=INK)
    for (a, y1), (b, y2) in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(3.3, y2 + 0.47), xytext=(3.3, y1 - 0.47), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    for txt, y in side:
        ax.add_patch(FancyBboxPatch((6.0, y - 0.5), 3.9, 1.0, boxstyle="round,pad=0.02,rounding_size=0.12", fc=GRID, ec="none"))
        ax.text(7.95, y, txt, ha="center", va="center", fontsize=7.8, color=INK2)
        ax.annotate("", xy=(6.0, y), xytext=(3.3, y), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    for i, (lab, v) in enumerate((("Training", tr), ("Validation", va), ("Test", te))):
        x = 0.6 + i * 1.75
        ax.add_patch(FancyBboxPatch((x, 1.1), 1.55, 0.9, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=INK2, lw=1))
        ax.text(x + 0.775, 1.55, f"{lab}\nn = {v:,}", ha="center", va="center", fontsize=9, color=INK)
        ax.annotate("", xy=(x + 0.775, 2.02), xytext=(3.3, 3.13), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    ax.text(3.3, 0.55, "Patient-level split (70/15/15), stratified by in-hospital death", ha="center", fontsize=8, color=INK2)
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold")
f_.suptitle("Figure 1. Study population", fontsize=13, color=INK, x=0.012, ha="left", fontweight="bold")
f_.text(0.012, 0.012, "External settings re-use these cohorts: MIMIC-IV and eICU-CRD test sets used in both directions; eICU-CRD hospital split (70 / 18 / 14 hospitals); MIMIC-IV admissions ≤2016 (train/validation) vs ≥2017 (test).",
        fontsize=8, color=INK2)
f_.tight_layout(rect=(0, 0.03, 1, 0.96)); f_.savefig(FIGD / "19_人群流程.png", dpi=170, facecolor=SURF); plt.close(f_)
print("已保存")
