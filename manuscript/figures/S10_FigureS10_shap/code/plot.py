import json
import logging
import sys
from pathlib import Path

sys.dont_write_bytecode = True
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1]))
import fig_style as S

S.setup()
RUNS = ROOT / "modeling" / "runs_tune"
DBS = [("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")]
OUTS = [("death_28d", "28-day in-hospital death"), ("aki_creat", "AKI stage ≥1")]
TOP = 15

VAR = {"hr": "Heart rate", "sbp": "Systolic blood pressure", "dbp": "Diastolic blood pressure", "map": "Mean arterial pressure", "rr": "Respiratory rate",
       "spo2": "SpO$_2$", "temp": "Temperature", "gcs_eye": "GCS eye", "gcs_verbal": "GCS verbal", "gcs_motor": "GCS motor", "gcs": "GCS total", "rass": "RASS",
       "urine_rate": "Urine output", "lactate": "Lactate", "creat": "Creatinine", "bun": "Urea nitrogen", "na": "Sodium", "k": "Potassium", "cl": "Chloride",
       "hco3": "Bicarbonate", "glucose": "Glucose", "hgb": "Haemoglobin", "wbc": "White cell count", "plt": "Platelets", "inr": "INR", "bili": "Bilirubin",
       "alb": "Albumin", "mg": "Magnesium", "phos": "Phosphate", "ast": "AST", "alt": "ALT", "ph": "pH", "pao2": "PaO$_2$", "paco2": "PaCO$_2$",
       "be": "Base excess", "ica": "Ionised calcium", "o2_flow": "Oxygen flow", "fio2": "FiO$_2$", "peep": "PEEP",
       "vent_on": "Invasive ventilation", "diuretic_on": "Diuretic given", "antihtn_on": "Antihypertensive infusion", "insulin_on": "Insulin infusion",
       "sedative_on": "Sedative infusion", "opioid_on": "Opioid infusion", "rrt_on": "Renal replacement therapy", "blood_on": "Transfusion"}
STAT = {"最近值": "last value", "平均": "mean", "最低": "minimum", "最高": "maximum", "测量次数": "number of measurements", "距上次测量": "time since last measurement",
        "变化量": "change", "最后一小时": "last hour", "在用比例": "proportion of hours", "最后一小时在用": "last hour"}
WHOLE = {"age|入科": "Age", "sex|入科": "Male sex", "weight|入科": "Body weight", "height|入科": "Height", "height_missing|入科": "Height not recorded",
         "pre_icu_hours|入科": "Hospital stay before ICU admission", "elective|入科": "Elective surgery", "surgical|入科": "Postoperative admission",
         "unit_cardiac|入科": "Cardiac ICU", "unit_surgical|入科": "Surgical ICU", "unit_medical|入科": "Medical ICU", "unit_neuro|入科": "Neurological ICU",
         "unit_mixed|入科": "Mixed ICU", "admit_cat:CSURG|入科": "Admitting service: cardiac surgery",
         "care_limit_0|最后一小时": "No treatment limitation, last hour", "care_limit_1|最后一小时": "Partial treatment limitation, last hour",
         "care_limit_2|最后一小时": "Comfort care only, last hour",
         "o2_support_0|最后一小时": "No supplemental oxygen, last hour", "o2_support_0|平均": "No supplemental oxygen, proportion of hours",
         "o2_support_3|最后一小时": "Respiratory support: invasive ventilation, last hour",
         "fio2_age|最后一小时": "FiO$_2$, time since last record",
         "gcs_verbal_untestable_known|平均": "GCS verbal testability recorded, proportion of hours"}


def english(feat):
    if feat in WHOLE:
        return WHOLE[feat]
    code, _, stat = feat.partition("|")
    assert code in VAR and stat in STAT, f"没有翻译的特征名：{feat}"
    return f"{VAR[code]}, {STAT[stat]}"


def direction(q):
    q = [v for v in q if v is not None]
    return float(np.sign(q[-1] - q[0])) if len(q) >= 2 else 0.0


DATA = {}
for db, _ in DBS:
    ex = json.loads((RUNS / db / "posthoc" / "xgb_explain.json").read_text(encoding="utf-8"))
    for e, _ in OUTS:
        rows = ex["shap_top"][e]
        assert len(rows) >= TOP and all(rows[i]["mean_abs"] >= rows[i + 1]["mean_abs"] for i in range(len(rows) - 1))
        DATA[(db, e)] = [dict(label=english(r["feature"]), src=r["feature"], v=r["mean_abs"], d=direction(r["by_quintile"])) for r in rows[:TOP]]
XMAX = 0.33
assert max(r["v"] for rows in DATA.values() for r in rows) < XMAX
assert all(r["d"] != 0 for rows in DATA.values() for r in rows), "有方向无法判断的特征，需要增加图例"

W, H = 183.0, 136.0
PITCH = 3.45
LABW, AXW = 46.0, 36.0
X0 = [8.5, 8.5 + LABW + AXW + 7.0]
Y0, GY = 15.5, 7.5
PH = TOP * PITCH
fig = plt.figure(figsize=(W * S.MM, H * S.MM))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")

for k, (db, dbn) in enumerate(DBS):
    xa = X0[k] + LABW
    bg.text(xa - 0.3, Y0 - 3.2, "ab"[k], fontsize=9, fontweight="bold", va="baseline")
    bg.text(xa + 3.6, Y0 - 3.2, dbn, fontsize=7.5, fontweight="bold", va="baseline")
    for r_, (e, en) in enumerate(OUTS):
        y = Y0 + r_ * (PH + GY); rows = DATA[(db, e)]
        ax = fig.add_axes([xa / W, 1 - (y + PH) / H, AXW / W, PH / H])
        yy = np.arange(TOP)
        for t in (0.1, 0.2, 0.3):
            ax.axvline(t, color=S.RULE, lw=0.6, zorder=0)
        for i, r in enumerate(rows):
            up = r["d"] > 0
            ax.barh(i, r["v"], height=0.62, color=S.XGB if up else "white", edgecolor=S.XGB, lw=0.7, zorder=2)
        ax.set_ylim(TOP - 0.45, -0.55); ax.set_xlim(0, XMAX)
        ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
        ax.set_yticks(yy); ax.set_yticklabels([r["label"] for r in rows], fontsize=6.3)
        ax.tick_params(axis="y", length=0, pad=3.5)
        ax.set_xlabel("Mean |SHAP value| (log-odds)" if r_ == 1 else "")
        if r_ == 0: ax.tick_params(labelbottom=False)
        if k == 0:
            bg.text(4.0, y + PH / 2, en, fontsize=7.5, fontweight="bold", rotation=90, ha="center", va="center")
        for i, r in enumerate(rows):
            print(f"{dbn:9s} {en:25s} {i + 1:2d}  {r['v']:.4f}  {'+' if r['d'] > 0 else '-'}  {r['label']:52s} <- {r['src']}")

hd = [Patch(fc=S.XGB, ec=S.XGB, lw=0.7, label="Higher feature value, higher predicted risk"),
      Patch(fc="white", ec=S.XGB, lw=0.7, label="Higher feature value, lower predicted risk")]
bg.legend(handles=hd, loc="upper left", bbox_to_anchor=(X0[0] / W, 1 - 2.0 / H), ncol=2, handlelength=1.6, handleheight=0.75, handletextpad=0.6, columnspacing=2.2, borderaxespad=0, fontsize=6.5)

S.save(fig, str(HERE.parent / "FigureS10_shap"))
print("saved:", HERE.parent / "FigureS10_shap.png")
