from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; T = ROOT / "10_事后分析" / "表格"; OUT = Path(__file__).resolve().parents[1] / "parts" / "05_tables.md"
EN = {"28 天内住院死亡": "28-day in-hospital death", "AKI 1 期及以上": "AKI stage ≥1", "7 天内住院死亡": "7-day in-hospital death", "14 天内住院死亡": "14-day in-hospital death",
      "ICU 内死亡": "ICU death", "AKI 2 期及以上": "AKI stage ≥2", "开始升压药": "New vasopressor", "开始有创通气": "New invasive ventilation", "开始高流量或无创通气": "New HFNC or NIV",
      "开始肾替代治疗": "New RRT", "输血": "Transfusion", "转为限制或舒适治疗": "Limited or comfort care", "血小板 < 100": "Platelets <100", "血钾 ≥ 6.0": "Potassium ≥6.0",
      "总胆红素 ≥ 2": "Bilirubin ≥2", "血糖 < 54": "Glucose <54", "pH < 7.20": "pH <7.20"}
BL = {"人数": "Stays, n", "年龄，岁": "Age, years", "女性": "Women", "种族：白人": "Race/ethnicity: White", "种族：黑人": "Race/ethnicity: Black", "种族：西班牙裔": "Race/ethnicity: Hispanic",
      "种族：亚裔": "Race/ethnicity: Asian", "种族：其他或未知": "Race/ethnicity: other or unknown", "ICU 类型：内科": "ICU type: medical", "ICU 类型：外科": "ICU type: surgical",
      "ICU 类型：心脏": "ICU type: cardiac", "ICU 类型：神经": "ICU type: neuro", "ICU 类型：综合": "ICU type: mixed", "手术后入科": "Postoperative admission", "择期手术": "Elective surgery",
      "入 ICU 前住院时长，小时": "Pre-ICU hospital time, hours", "前 24 小时 SOFA": "Worst SOFA, first 24 h", "前 24 小时有创通气": "Invasive ventilation, first 24 h",
      "前 24 小时使用升压药": "Vasopressors, first 24 h", "前 24 小时有治疗限制": "Care limitation, first 24 h", "ICU 停留，小时": "ICU stay, hours", "ICU 内死亡": "ICU death",
      "住院死亡": "In-hospital death", "28 天内住院死亡": "28-day in-hospital death"}
import re
def cvt(s): return str(s).replace("（", " (").replace("）", ")").replace(" ~ ", " to ")
def cnt(s):
    s = cvt(s); m_ = re.fullmatch(r"(\d+)( \(.*%\))?", s)
    return f"{int(m_.group(1)):,}{m_.group(2) or ''}" if m_ else s
def md(df):
    cols = list(df.columns); out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)

parts = ["## Tables\n"]
m = pd.read_csv(T / "mimic_A13_基线特征.csv"); e = pd.read_csv(T / "eicu_A13_基线特征.csv")
t1 = pd.DataFrame({"Characteristic": [BL.get(x, x) for x in m["特征"]], "MIMIC-IV, all": [cnt(x) for x in m["全部"]], "MIMIC-IV, test": [cnt(x) for x in m["测试集"]],
                   "eICU-CRD, all": [cnt(x) for x in e["全部"]], "eICU-CRD, test": [cnt(x) for x in e["测试集"]]})
parts += ["**Table 1. Characteristics of the analysis cohorts (ICU stays still in the ICU at 24 hours).** Values are median (IQR) or n (%). Source: `mimic_A13_基线特征.csv`, `eicu_A13_基线特征.csv`.\n", md(t1), ""]
rows = []
for db, nm in (("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD")):
    a = pd.read_csv(T / f"{db}_A1_主比较与多重校正.csv")
    for _, r in a.iterrows():
        rows.append({"Outcome": EN[r["终点"]], "Database": nm, "Evaluable": f"{int(r['可评估']):,}", "Events": r["发生"], "XGBoost": f"{r['XGBoost AUROC']:.3f}", "World model": f"{r['世界模型 AUROC']:.3f}",
                     "XGBoost + WM": f"{r['组合 AUROC']:.3f}", "WM − XGBoost (95% CI)": cvt(r["世界模型−XGBoost"]), "Holm p": f"{r['Holm P（世界模型）']:.3f}",
                     "Combination − XGBoost (95% CI)": cvt(r["组合−XGBoost"]), "Holm p ": f"{r['Holm P（组合）']:.3f}"})
t2 = pd.DataFrame(rows).sort_values(["Database", "Outcome"], key=lambda s: s.map({k: i for i, k in enumerate(list(EN.values()) + ["MIMIC-IV", "eICU-CRD"])})).reset_index(drop=True)
for db in ("mimic", "eicu"):
    s = pd.read_csv(ROOT / "modeling" / "runs_tune" / db / "summary_paired_test.csv")
    g = s.set_index("模型")
    rows_ = {"XGBoost": g.loc["xgb", "平均AUROC"], "World model": g.loc["wm", "平均AUROC"], "XGBoost + WM": g.loc["xgb+wm", "平均AUROC"]}
    t2 = pd.concat([t2, pd.DataFrame([{"Outcome": "**Mean of 17 outcomes**", "Database": {"mimic": "MIMIC-IV", "eicu": "eICU-CRD"}[db], "Evaluable": "", "Events": "",
                                        **{k: f"{v:.3f}" for k, v in rows_.items()}, "WM − XGBoost (95% CI)": cvt(g.loc["wm", "减XGBoost：平均"]), "Holm p": "",
                                        "Combination − XGBoost (95% CI)": cvt(g.loc["xgb+wm", "减XGBoost：平均"]), "Holm p ": ""}])])
parts += ["**Table 2. Discrimination (AUROC) in the internal test sets.** Paired patient-level bootstrap (2,000 resamples for each outcome); Holm correction over 17 outcomes. For the mean of the 17 outcomes, differences are means of the bootstrap distribution (500 resamples, from the single test-set read) and can differ by up to 0.0003 from the difference between the mean AUROCs shown. Combination = rank average of XGBoost and world model (WM). Source: `{db}_A1_主比较与多重校正.csv`; means from `runs_tune/{db}/summary_paired_test.csv`.\n", md(t2), ""]
x = pd.read_csv(T / "外部验证_各模型.csv"); x = x[x["评估人群"] == "外部"]
SCN = {"MIMIC → eICU": "MIMIC-IV → eICU-CRD", "eICU → MIMIC": "eICU-CRD → MIMIC-IV", "eICU 按医院": "eICU-CRD held-out hospitals", "MIMIC 按年份": "MIMIC-IV 2017 onward"}
MOD = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "世界模型": "World model", "世界模型（不学推演）": "World model, no rollout", "时间卷积网络": "TCN", "GRU": "GRU", "Transformer": "Transformer",
       "LSTM": "LSTM", "多层感知机": "Multilayer perceptron", "逻辑回归": "Logistic regression", "随机森林": "Random forest", "XGBoost + 世界模型": "XGBoost + WM", "XGBoost + 时间卷积": "XGBoost + TCN", "XGBoost + GRU": "XGBoost + GRU"}
t3 = x.assign(s=x["场景"].map(SCN), m=x["模型"].map(MOD)).pivot_table(index="m", columns="s", values="平均 AUROC", aggfunc="first")
t3 = t3.reindex([v for v in MOD.values() if v in t3.index])[list(SCN.values())].map(lambda v: f"{v:.3f}").reset_index().rename(columns={"m": "Model"})
nrow = {SCN[k]: f"{int(v):,}" for k, v in x.groupby("场景")["人数"].first().items()}
t3 = pd.concat([pd.DataFrame([{"Model": "*External patients, n*", **nrow}]), t3])[["Model"] + list(SCN.values())]
parts += ["**Table 3. Mean AUROC over 17 outcomes in the four external settings.** Configurations re-used from the source database without re-tuning. Predictions are averaged over five seeds (three for the no-rollout world model); the comparison of the world model with its no-rollout ablation in the text (H2) uses seeds 0–2 of both, so it differs from the difference between these two rows. Source: `外部验证_各模型.csv`.\n", md(t3), ""]
OUT.write_text("\n".join(parts), encoding="utf-8"); print(f"已写 {OUT}")
