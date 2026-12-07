import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
RUNS = ROOT / "modeling" / "runs_tune"
EN = {"人口学与入科信息": "Admission characteristics", "化验：肾功能与电解质": "Labs: renal and electrolytes", "化验：血液与凝血": "Labs: haematology and coagulation",
      "意识与镇静评分": "Neurological scores", "呼吸支持": "Respiratory support", "化验：肝功能": "Labs: liver", "生命体征": "Vital signs",
      "化验：血气与乳酸": "Labs: blood gas and lactate", "尿量": "Urine output", "治疗限制": "Care limitation", "血管活性药": "Vasoactive drugs",
      "肾替代、利尿与补液": "RRT, diuretics and fluids", "测量方式标记": "Documentation flags", "其他治疗": "Other treatments", "镇静、镇痛与肌松": "Sedation, analgesia and paralysis"}


def load(db):
    out = {}
    for m in ("xgb", "wm"):
        d = json.loads((RUNS / db / "posthoc" / f"{m}_explain.json").read_text())
        assert len(d["events"]) == 17 and set(d["perm_drop"]) == set(EN)
        assert all(len(v) == 17 for v in d["perm_drop"].values())
        out[m] = {g: float(np.mean(v)) for g, v in d["perm_drop"].items()}
        out[m + "_events"] = d["events"]
    assert out["xgb_events"] == out["wm_events"]
    return out


data = {"MIMIC-IV": load("mimic"), "eICU-CRD": load("eicu")}
order = sorted(EN, key=lambda g: -data["MIMIC-IV"]["xgb"][g])
xmax = max(v for d in data.values() for m in ("xgb", "wm") for v in d[m].values())

W, H = 183.0, 93.0
LAB, PW, GAP, TOP, PH = 45.5, 64.0, 7.0, 7.0, 72.0
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
BH = 0.36
for j, (db, d) in enumerate(data.items()):
    ax = fig.add_axes([(LAB + j * (PW + GAP)) / W, 1 - (TOP + PH) / H, PW / W, PH / H])
    y = np.arange(len(order))
    for t in np.arange(0.01, 0.05, 0.01):
        ax.axvline(t, color=S.RULE, lw=0.4, zorder=0)
    ax.barh(y - BH / 2 - 0.02, [d["xgb"][g] for g in order], height=BH, color=S.XGB, lw=0, zorder=2)
    ax.barh(y + BH / 2 + 0.02, [d["wm"][g] for g in order], height=BH, color=S.WM, lw=0, zorder=2)
    ax.set_ylim(len(order) - 0.4, -0.6); ax.set_xlim(0, 0.045)
    assert xmax < 0.045
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04]); ax.set_xticklabels(["0", "0.01", "0.02", "0.03", "0.04"])
    ax.set_yticks(y)
    if j == 0:
        ax.set_yticklabels([EN[g] for g in order], fontsize=6.8)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.text(0.0, 1.02, "ab"[j], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="baseline")
    ax.text(0.065, 1.02, db, transform=ax.transAxes, fontsize=7.5, fontweight="bold", ha="left", va="baseline")
    if j == 1:
        ax.legend(handles=[Patch(fc=S.XGB, ec="none", label="XGBoost"), Patch(fc=S.WM, ec="none", label="World model")], loc="lower right", bbox_to_anchor=(1.0, 0.03),
                  fontsize=6.8, handlelength=1.4, handleheight=0.8, labelspacing=0.4, borderpad=0, borderaxespad=0)
    for g in order:
        print(f"{db:9s} {EN[g]:34s} XGBoost {d['xgb'][g]:.4f}   world model {d['wm'][g]:.4f}")
fig.text((LAB + PW + GAP / 2) / W, 1 - (TOP + PH + 9.0) / H, "Drop in mean AUROC over 17 outcomes when the group is permuted", ha="center", va="center", fontsize=7)

S.save(fig, str(HERE.parent / "FigureS2_permutation_importance"))
print("saved", HERE.parent / "FigureS2_permutation_importance.png")
