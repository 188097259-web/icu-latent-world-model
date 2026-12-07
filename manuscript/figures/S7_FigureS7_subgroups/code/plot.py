import json
import logging
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
FIG = json.loads((ROOT / "10_事后分析" / "图用数据.json").read_text(encoding="utf-8"))
TAB = ROOT / "10_事后分析" / "表格"
DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
NY = [("否", "No"), ("是", "Yes")]
T3 = [("低", "Lowest third"), ("中", "Middle third"), ("高", "Highest third")]
COMMON = [("年龄", "Age, years", [("<50", "<50"), ("50–64", "50–64"), ("65–79", "65–79"), ("≥80", "≥80")]),
          ("性别", "Sex", [("女", "Female"), ("男", "Male")]),
          ("种族", "Race and ethnicity", [("白人", "White"), ("黑人", "Black"), ("西班牙裔", "Hispanic"), ("亚裔", "Asian"), ("其他或未知", "Other or unknown")]),
          ("ICU 类型", "ICU type", [("内科", "Medical"), ("外科", "Surgical"), ("心脏", "Cardiac"), ("神经", "Neurological"), ("综合", "Mixed")]),
          ("手术后入科", "Postoperative admission", NY), ("择期手术", "Elective surgery", NY),
          ("前 24 小时有创通气", "Invasive ventilation in first 24 h", NY), ("前 24 小时有治疗限制", "Care limitation in first 24 h", NY)]
SPECIFIC = {"mimic": [("入院年份", "Admission period", [("2008–2010", "2008–2010"), ("2011–2013", "2011–2013"), ("2014–2016", "2014–2016"), ("2017–2019", "2017–2019"), ("2020 及以后", "2020 onward")])],
            "eicu": [("地区", "Region", [("中西部", "Midwest"), ("东北部", "Northeast"), ("南部", "South"), ("西部", "West")]),
                     ("教学医院", "Teaching hospital", NY),
                     ("床位规模", "Hospital beds", [("<100", "<100"), ("100 - 249", "100–249"), ("250 - 499", "250–499"), (">= 500", "≥500")])]}
STRATA = [("生理波动（三分位）", "Physiological volatility", T3), ("治疗变化次数（三分位）", "Treatment changes", T3), ("化验测量次数（三分位）", "Laboratory measurements", T3)]
NUM = re.compile(r"[+\-−]?\d+\.\d+")


NTEST = {"mimic": 6277, "eicu": 8116}
ROUNDED = []


def load(db):
    sg = {(r["因素"], r["水平"]): r for r in FIG[db]["subgroup"]}
    assert len(sg) == len(FIG[db]["subgroup"])
    a6 = pd.read_csv(TAB / f"{db}_A6_亚组与分层.csv", dtype={"人数": str}).set_index(["因素", "水平"])
    used, blocks = set(), []
    for part in (COMMON, SPECIFIC[db], STRATA):
        blk = []
        for fac, fen, levels in part:
            rows = []
            for lcn, len_ in levels:
                r = sg[(fac, lcn)]; t = a6.loc[(fac, lcn)]; used.add((fac, lcn))
                assert str(r["人数"]) == str(t["人数"]), (db, fac, lcn)
                for key, col in (("_m1", "平均：世界模型−XGBoost"), ("_m2", "平均：组合−XGBoost")):
                    v = [float(x.replace("−", "-")) for x in NUM.findall(str(t[col]))]
                    assert all(abs(a - b) < 5.1e-4 for a, b in zip(v, (r[key], r[key + "lo"], r[key + "hi"]))), (db, fac, lcn, col)
                n = str(r["人数"])
                rows.append(dict(label=len_, n="<10" if n == "<10" or int(n) < 10 else f"{int(n):,}", k=int(t["平均：纳入终点数"]),
                                 wm=(r["_m1"], r["_m1lo"], r["_m1hi"]), cb=(r["_m2"], r["_m2lo"], r["_m2hi"])))
            exact = [int(str(sg[(fac, lcn)]["人数"])) for lcn, _ in levels if str(sg[(fac, lcn)]["人数"]) != "<10"]
            if len(exact) == len(levels) and 0 < NTEST[db] - sum(exact) < 10:
                for row, v in zip(rows, exact): row["n"] = f"≈{(v + 5) // 10 * 10:,}"
                ROUNDED.append((db, fen))
            blk.append((fen, rows))
        blocks.append(blk)
    assert used == set(sg), f"源文件里有没画出来的行：{set(sg) - used}"
    return blocks


DATA = {db: load(db) for db, _ in DBS}
print("人数改成约数的因素：", ROUNDED)

HEAD_H, HEAD_GAP = 0.95, 0.22


def place(blk, y):
    out = []
    for fen, rows in blk:
        y += HEAD_GAP; out.append(("head", fen, y + HEAD_H / 2)); y += HEAD_H
        for r in rows:
            out.append(("row", r, y + 0.5)); y += 1.0
    return out, y


ITEMS, y_spec_end = {}, {}
for db, _ in DBS:
    a, y1 = place(DATA[db][0], 0.0); b, y2 = place(DATA[db][1], y1); ITEMS[db] = a + b; y_spec_end[db] = y2
Y_RULE = max(y_spec_end.values()) + 0.55
Y_SEC = Y_RULE + 0.75
for db, _ in DBS:
    c, y_end = place(DATA[db][2], Y_SEC + 0.45); ITEMS[db] += c
Y_HEADROW = -0.75
YLIM = (y_end + 0.35, Y_HEADROW - 0.65)

PITCH = 3.05
W = 183.0
Y_TOP = 14.5
Y_BOT = Y_TOP + (YLIM[0] - YLIM[1]) * PITCH
H = Y_BOT + 10.5
assert H <= 220.0, H
PX = [2.5, 93.5]
C_N, C_K, C_AX, AXW = 29.5, 41.0, 43.0, 43.5
XLIM = (-0.052, 0.042)
OFF = 0.19

fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")


def y_mm(yd):
    return Y_TOP + (yd - YLIM[1]) * PITCH


bg.plot([PX[0] - 0.5, PX[1] + C_AX + AXW], [y_mm(Y_RULE)] * 2, color=S.RULE, lw=0.6)
lo_all, hi_all = [], []
for k, (db, dbn) in enumerate(DBS):
    x0 = PX[k]
    ax = fig.add_axes([(x0 + C_AX) / W, 1 - Y_BOT / H, AXW / W, (Y_BOT - Y_TOP) / H]); ax.patch.set_alpha(0)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04]); ax.set_xticklabels(["−0.04", "−0.02", "0", "0.02", "0.04"])
    for xv in ax.get_xticks():
        ax.axvline(xv, color=S.RULE, lw=0.6, zorder=0)
    ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
    ax.set_xlabel("Difference in mean AUROC (95% CI)", labelpad=2.5)
    wb = dict(boxstyle="square,pad=0.2", fc="white", ec="none")
    ax.text(-0.002, Y_HEADROW, "← Worse", fontsize=5.6, color=S.MUTED, ha="right", va="center", bbox=wb, zorder=2)
    ax.text(0.002, Y_HEADROW, "Better →", fontsize=5.6, color=S.MUTED, ha="left", va="center", bbox=wb, zorder=2)
    bg.text(x0, Y_TOP - 4.4, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    bg.text(x0 + 3.9, Y_TOP - 4.4, f"{dbn}, internal test set", fontsize=7.5, fontweight="bold", va="baseline")
    bg.text(x0 + C_N, y_mm(Y_HEADROW), "Patients", fontsize=5.8, color=S.MUTED, ha="right", va="center")
    bg.text(x0 + C_K, y_mm(Y_HEADROW), "Outcomes", fontsize=5.8, color=S.MUTED, ha="right", va="center")
    bg.text(x0, y_mm(Y_SEC), "Pre-specified strata of the first 24 h", fontsize=6.3, fontweight="bold", va="center")
    for kind, obj, yy in ITEMS[db]:
        if kind == "head":
            bg.text(x0, y_mm(yy), obj, fontsize=6.0, color=S.MUTED, va="center")
            continue
        bg.text(x0 + 2.2, y_mm(yy), obj["label"], fontsize=6.3, va="center")
        bg.text(x0 + C_N, y_mm(yy), obj["n"], fontsize=6.0, color=S.MUTED, ha="right", va="center")
        bg.text(x0 + C_K - 2.6, y_mm(yy), str(obj["k"]), fontsize=6.0, color=S.MUTED, ha="right", va="center")
        for key, col, mk, ms, dy in (("cb", S.COMBO, "s", 2.7, -OFF), ("wm", S.WM, "o", 3.0, OFF)):
            v, lo, hi = obj[key]; lo_all.append(lo); hi_all.append(hi)
            ax.plot([lo, hi], [yy + dy] * 2, color=col, lw=0.9, solid_capstyle="butt", zorder=3)
            ax.plot(v, yy + dy, mk, ms=ms, mfc=col, mec=col, mew=0.6, zorder=4)
        print(f"{dbn:9s} {obj['label']:18s} n={obj['n']:>6s} k={obj['k']:2d}  WM−XGB {obj['wm'][0]:+.4f} ({obj['wm'][1]:+.4f}, {obj['wm'][2]:+.4f})  "
              f"combo−XGB {obj['cb'][0]:+.4f} ({obj['cb'][1]:+.4f}, {obj['cb'][2]:+.4f})")
assert XLIM[0] < min(lo_all) and max(hi_all) < XLIM[1], (min(lo_all), max(hi_all))

h1 = [Line2D([0], [0], color=S.WM, lw=0.9, marker="o", ms=3.0, mfc=S.WM, mec=S.WM, label="World model − XGBoost"),
      Line2D([0], [0], color=S.COMBO, lw=0.9, marker="s", ms=2.7, mfc=S.COMBO, mec=S.COMBO, label="(XGBoost + world model) − XGBoost")]
bg.legend(handles=h1, loc="upper left", bbox_to_anchor=(PX[0] / W, 1 - 2.0 / H), ncol=2, handlelength=1.9, handletextpad=0.5, columnspacing=1.8, borderaxespad=0, fontsize=6.5)

S.save(fig, str(HERE.parent / "FigureS7_subgroups"))
print(f"saved: {HERE.parent / 'FigureS7_subgroups.png'}  ({W:.0f} × {H:.1f} mm)")
