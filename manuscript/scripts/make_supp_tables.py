import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "10_事后分析" / "表格"
OUT = Path(__file__).resolve().parents[1] / "supplement_en"
TDIR, DDIR = OUT / "tables", OUT / "data"

CSV_ENCODING = "utf-8"
DATA_ASCII_MINUS = True
README_ORIGINAL_NAMES = False
MINUS = "−"
DBS = (("mimic", "MIMIC-IV"), ("eicu", "eICU-CRD"))
HID = ["__src", "__row"]

HAN = re.compile("[⺀-⿟㐀-䶿一-鿿豈-﫿]")
CJK = re.compile("[⺀-⿟　-ヿ㄀-ㄯ㈀-㋿㐀-䶿一-鿿가-힯豈-﫿︰-﹏＀-￯\U00020000-\U0002fa1f]")
BARE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
NEG = re.compile(r"(?<![0-9A-Za-z−])-(?=\.?\d)")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

OUTC = {"28 天内住院死亡": "28-day in-hospital death", "AKI 1 期及以上": "AKI stage ≥1", "7 天内住院死亡": "7-day in-hospital death", "14 天内住院死亡": "14-day in-hospital death",
        "ICU 内死亡": "ICU death", "AKI 2 期及以上": "AKI stage ≥2", "开始升压药": "New vasopressor", "开始有创通气": "New invasive ventilation",
        "开始高流量或无创通气": "New HFNC or NIV", "开始肾替代治疗": "New RRT", "输血": "Transfusion", "转为限制或舒适治疗": "Limited or comfort care",
        "血小板 < 100": "Platelets <100", "血钾 ≥ 6.0": "Potassium ≥6.0", "总胆红素 ≥ 2": "Bilirubin ≥2", "血糖 < 54": "Glucose <54", "pH < 7.20": "pH <7.20"}
CODE = {"death_28d": "28 天内住院死亡", "aki_creat": "AKI 1 期及以上", "death_7d": "7 天内住院死亡", "death_14d": "14 天内住院死亡", "icu_death": "ICU 内死亡",
        "aki_creat_s2": "AKI 2 期及以上", "vaso": "开始升压药", "vent": "开始有创通气", "hfnc_niv": "开始高流量或无创通气", "rrt": "开始肾替代治疗", "blood": "输血",
        "care_limit": "转为限制或舒适治疗", "plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
PRIM = [OUTC["28 天内住院死亡"], OUTC["AKI 1 期及以上"]]
CHK = {"去甲肾上腺素 → 平均动脉压": "Norepinephrine → MAP", "抗高血压药 → 平均动脉压": "Antihypertensives → MAP", "胰岛素 → 血糖": "Insulin → glucose", "胰岛素 → 血钾": "Insulin → potassium",
       "补钾 → 血钾": "Potassium replacement → potassium", "利尿剂 → 血钾": "Diuretics → potassium", "输血 → 血红蛋白": "Transfusion → haemoglobin",
       "碳酸氢钠 → 碳酸氢根": "Sodium bicarbonate → bicarbonate", "补镁 → 血镁": "Magnesium replacement → magnesium", "肾替代治疗 → 血钾": "RRT → potassium",
       "肾替代治疗 → 尿素氮": "RRT → urea nitrogen", "肾替代治疗 → 肌酐": "RRT → creatinine", "肾替代治疗（血钾、尿素氮、肌酐）": "RRT (potassium, urea nitrogen, creatinine)",
       "镇静药 → RASS": "Sedatives → RASS", "补钾 → 血红蛋白": "Potassium replacement → haemoglobin", "补镁 → 血糖": "Magnesium replacement → glucose",
       "抗生素开始 → 血钾": "Antibiotic start → potassium"}
VARNAME = {"hr": "heart rate", "sbp": "systolic blood pressure", "dbp": "diastolic blood pressure", "map": "mean arterial pressure", "rr": "respiratory rate", "spo2": "oxygen saturation",
           "temp": "temperature", "gcs_eye": "GCS eye", "gcs_verbal": "GCS verbal", "gcs_motor": "GCS motor", "gcs": "GCS total", "rass": "RASS", "lactate": "lactate", "creat": "creatinine",
           "bun": "urea nitrogen", "na": "sodium", "k": "potassium", "cl": "chloride", "hco3": "bicarbonate", "glucose": "glucose", "hgb": "haemoglobin", "wbc": "white cell count",
           "plt": "platelets", "inr": "INR", "bili": "total bilirubin", "alb": "albumin", "mg": "magnesium", "phos": "phosphate", "ast": "AST", "alt": "ALT", "ph": "pH", "pao2": "PaO2",
           "paco2": "PaCO2", "be": "base excess", "ica": "ionised calcium"}

G_CELL = {**OUTC, **CHK,
          "世界模型": "World model", "世界模型（不学推演）": "World model, no rollout", "XGBoost + 世界模型": "XGBoost + world model", "XGBoost + 时间卷积": "XGBoost + TCN",
          "XGBoost + 时间卷积网络": "XGBoost + TCN", "时间卷积网络": "TCN", "多层感知机": "Multilayer perceptron", "逻辑回归": "Logistic regression", "随机森林": "Random forest",
          "外部": "External", "内部对照（源库测试集）": "Internal control (source-database test set)",
          "MIMIC → eICU": "MIMIC-IV → eICU-CRD", "eICU → MIMIC": "eICU-CRD → MIMIC-IV", "eICU 按医院": "eICU-CRD, held-out hospitals", "MIMIC 按年份": "MIMIC-IV, 2017 onward",
          "MIMIC 库内": "MIMIC-IV internal", "eICU 库内": "eICU-CRD internal", "库内：MIMIC-IV": "MIMIC-IV internal", "库内：eICU-CRD": "eICU-CRD internal",
          "未再校准": "Not recalibrated", "逻辑再校准": "Logistic recalibration", "只校正截距": "Intercept-only recalibration", "保序回归": "Isotonic regression",
          "本地再校准（外部人群 2 折交叉拟合）": "Local recalibration (two-fold cross-fitting)",
          "是": "Yes", "否": "No", "升高": "Increase", "降低": "Decrease", "无": "None", "总判定": "Overall verdict",
          "年龄": "Age", "性别": "Sex", "男": "Male", "女": "Female", "种族": "Race and ethnicity", "白人": "White", "黑人": "Black", "西班牙裔": "Hispanic", "亚裔": "Asian",
          "其他或未知": "Other or unknown", "ICU 类型": "ICU type", "内科": "Medical", "外科": "Surgical", "心脏": "Cardiac", "神经": "Neuro", "综合": "Mixed",
          "手术后入科": "Postoperative admission", "择期手术": "Elective surgery", "前 24 小时有创通气": "Invasive ventilation in first 24 h",
          "前 24 小时有治疗限制": "Care limitation in first 24 h", "入院年份": "Admission period", "2020 及以后": "2020 onward", "地区": "Region", "教学医院": "Teaching hospital",
          "床位规模": "Bed size", "生理波动（三分位）": "Physiological volatility (tertile)", "治疗变化次数（三分位）": "Treatment changes (tertile)",
          "化验测量次数（三分位）": "Laboratory measurements (tertile)", "低": "Low", "中": "Middle", "高": "High",
          "生命体征": "Vital signs", "意识与镇静评分": "Neurological scores", "化验": "Laboratory tests"}
X_CELL = {"中西部": "Midwest", "南部": "South", "西部": "West", "东北部": "Northeast", ">= 500": "≥500", "250 - 499": "250–499", "100 - 249": "100–249",
          "17 个终点平均": "Mean of 17 outcomes", "组合−XGBoost": "XGBoost + world model − XGBoost", "世界模型−XGBoost": "World model − XGBoost",
          "灵敏度 80%": "Sensitivity 80%", "报警比例 10%": "Alarm rate 10%", "报警负担 10%": "Alarm burden 10%",
          "外部（排除 2020 年及以后）": "External (excluding 2020 onward)", "外部斜率 减 库内斜率": "External slope minus internal slope",
          "主分析测试集（库内，参照）": "Main-analysis test set (internal, reference)",
          "逻辑回归（主分析）": "Logistic regression (main analysis)", "逻辑回归（截断 ±5）": "Logistic regression (standardised inputs clipped to ±5)",
          "多层感知机（主分析）": "Multilayer perceptron (main analysis)", "多层感知机（截断 ±5）": "Multilayer perceptron (standardised inputs clipped to ±5)",
          "XGBoost（只用适配样本从头训练）": "XGBoost (trained from scratch on the adaptation patients only)",
          "XGBoost（目标库全量训练，上限参照）": "XGBoost (trained on the full target database; upper reference)",
          "世界模型（目标库全量训练，上限参照）": "World model (trained on the full target database; upper reference)",
          "全部": "All", "H5 判定": "H5 verdict", "世界模型适配收益 减 XGBoost 适配收益": "World model adaptation gain minus XGBoost adaptation gain",
          "世界模型适配收益 减 不学推演的世界模型适配收益": "World model adaptation gain minus adaptation gain of world model, no rollout",
          "任意负值 ~ 0": "Any negative value", "分": "points"}
CELL = {**G_CELL, **X_CELL}
V_CF = {"部分符合": "partially consistent", "不符合": "not consistent", "推演对治疗的反应基本符合已知生理": "consistent with known physiology"}
V_H = {"支持": "supported", "部分支持": "partially supported", "不支持": "not supported"}
lc = lambda s: s[0].lower() + s[1:]
CELL_RE = [
    (re.compile(r"阴性对照：(.+)"), lambda m: "Negative control: " + lc(CHK[m.group(1)])),
    (re.compile(r"(\d+) / (\d+) 项方向正确；阴性对照 (\d+) / (\d+) 项通过 → (.+)"),
     lambda m: f"{m.group(1)} / {m.group(2)} checks with direction as expected; negative controls passed: {m.group(3)} / {m.group(4)} → {V_CF[m.group(5)]}"),
    (re.compile(r"(\d+) 个检验中 (\d+) 个显著为正（Holm 校正后）→ (.+)"),
     lambda m: f"{m.group(2)} of {m.group(1)} tests significantly positive (after Holm adjustment) → {V_H[m.group(3)]}")]

G_HEAD = {"终点": "Outcome", "模型": "Model", "场景": "Setting", "评估人群": "Evaluation population", "人数": "n", "可评估": "Evaluable", "发生": "Events", "差值": "Difference",
          "下限": "Lower bound", "上限": "Upper bound", "平均 AUROC": "Mean AUROC", "校准截距": "Calibration intercept", "校准斜率": "Calibration slope", "标度 Brier": "Scaled Brier",
          "平均预测概率": "Mean predicted risk", "平均预测": "Mean predicted risk", "实际发生率": "Observed rate", "阈值": "Threshold", "全部干预": "Treat all",
          "世界模型": "World model", "XGBoost + 世界模型": "XGBoost + world model", "组合": "XGBoost + world model", "时间卷积网络": "TCN", "XGBoost + 时间卷积网络": "XGBoost + TCN",
          "灵敏度": "Sensitivity", "特异度": "Specificity", "阳性预测值": "Positive predictive value", "每发现 1 例需评估人数": "Number needed to evaluate", "报警比例": "Alarm rate",
          "提前量中位数（小时）": "Lead time, median (hours)", "每床每天误报": "False alarms per bed-day", "报警负担": "Alarm burden", "事件灵敏度": "Event sensitivity",
          "监测病人": "Patients monitored", "监测床日": "Bed-days monitored", "首次报警提前量中位数（小时）": "Lead time of first alarm, median (hours)", "主要终点": "Primary outcome",
          "因素": "Factor", "水平": "Level", "推演权重": "Rollout weight", "斜率（每升一档，平均 AUROC）": "Slope per weight step (mean AUROC)",
          "减 权重 0": "Minus weight 0", "检查项": "Check", "预期方向": "Expected direction", "合理范围（24 小时）": "Plausible range (24 hours)",
          "适配样本量": "Adaptation patients", "适配收益（减 零样本）": "Adaptation gain (minus no adaptation)", "减 同样本量的 XGBoost": "Minus XGBoost at the same n",
          "学推演（3 个种子）": "World model with rollout objective (3 seeds)", "不学推演（3 个种子）": "World model, no rollout (3 seeds)",
          "Holm 校正后 p（4 个外部场景，H4）": "Holm-adjusted p (4 external settings, H4)", "Holm 校正后 p（4 个外部场景）": "Holm-adjusted p (4 external settings)",
          "Holm 校正后 p（H5，6 个检验）": "Holm-adjusted p (H5, 6 tests)", "Holm 校正后 p（R1，4 个检验）": "Holm-adjusted p (R1, 4 tests)",
          "口径二 迁移损失": "Definition 2: change on transfer (external minus internal)", "口径一 迁移损失": "Definition 1: change on transfer (target minus source test set)", "口径一 源库测试集": "Definition 1: source-database test set",
          "口径一 目标库测试集": "Definition 1: target-database test set", "沿用最近值 MSE": "Last value carried forward MSE", "改善": "Reduction vs last value carried forward"}
X_HEAD = {"阴性预测值": "Negative predictive value", "真阳性": "True positives", "提前量 P25": "Lead time, 25th percentile (hours)", "提前量 P75": "Lead time, 75th percentile (hours)",
          "阈值规则": "Threshold rule", "比较": "Comparison", "水平数": "Levels", "P": "p", "p 值": "p", "p 值（描述）": "p (descriptive)", "Unnamed: 0": "Comparison",
          "医院数": "Hospitals", "合并差值": "Pooled difference", "tau2": "τ²", "I2": "I²", "Q 的 P": "p for Q",
          "d2": "XGBoost + world model − XGBoost (d2)", "s2": "Bootstrap SE of d2 (s2)", "d1": "World model − XGBoost (d1)", "s1": "Bootstrap SE of d1 (s1)",
          "XGBoost−SOFA": "XGBoost − SOFA", "世界模型−SOFA": "World model − SOFA", "方法": "Method", "AUROC 变化": "Change in AUROC",
          "Brier 差（再校准后 − 前，95% 区间）": "Brier difference (after − before recalibration; 95% interval)",
          "再校准后斜率 95% 区间": "Calibration slope after recalibration, 95% interval", "纳入终点数": "Outcomes included", "平均 AUPRC": "Mean AUPRC",
          "28 天死亡 校准截距": "28-day in-hospital death: calibration intercept", "28 天死亡 校准斜率": "28-day in-hospital death: calibration slope",
          "AKI 校准截距": "AKI stage ≥1: calibration intercept", "AKI 校准斜率": "AKI stage ≥1: calibration slope",
          "28 天死亡 AUROC": "28-day in-hospital death: AUROC", "AKI AUROC": "AKI stage ≥1: AUROC",
          "源库验证集平均 AUROC（单个种子平均）": "Source-database validation set: mean AUROC (mean of single seeds)",
          "库": "Database", "单位": "Unit", "适应证亚组 人数": "Indication subgroup: n",
          "方向正确（两库 × 5 个种子 × 第 6、24 小时全部同号）": "Direction as expected (same sign in both databases × 5 seeds × hours 6 and 24)",
          "大小合理：MIMIC": "Magnitude plausible: MIMIC-IV", "大小合理：eICU": "Magnitude plausible: eICU-CRD",
          "阴性对照通过（|效应| < 0.05 个标准差且 < 同变量阳性检查的 1/4）": "Negative control passed (absolute effect <0.05 SD and <1/4 of the positive check on the same variable)",
          "MIMIC（标准差单位）": "Effect in MIMIC-IV (SD units)", "eICU（标准差单位）": "Effect in eICU-CRD (SD units)", "参照的阳性检查": "Reference positive check",
          "口径二 外部（源库训练）": "Definition 2: external (trained on source database)", "口径二 内部（目标库自己训练）": "Definition 2: internal (trained on target database)",
          "口径二 减 XGBoost 的迁移损失（H1 主检验）": "Definition 2: change on transfer minus that of XGBoost (H1 primary test)",
          "口径一 减 XGBoost 的迁移损失": "Definition 1: change on transfer minus that of XGBoost",
          "减 XGBoost": "Minus XGBoost", "发生例数": "Events", "发生率": "Observed rate", "95% 区间": "95% interval", "17 个终点平均 AUROC": "Mean AUROC of 17 outcomes",
          "编号": "Hypothesis", "差": "Difference", "指标": "Variable", "类别": "Category", "推演时长（小时）": "Forecast horizon (hours)", "测量值格子数": "Measured values (n)",
          "世界模型 MSE": "World model MSE", "世界模型 每床每天误报": "World model: false alarms per bed-day", "XGBoost 每床每天误报": "XGBoost: false alarms per bed-day",
          "差（世界模型 − XGBoost）": "Difference (world model − XGBoost)", "阈值（验证集定）": "Threshold (set on validation set)", "事件数（30–168 小时）": "Events (30–168 hours)",
          "每床每天误报（24–96 小时）": "False alarms per bed-day (24–96 hours)", "每床每天误报（96–168 小时）": "False alarms per bed-day (96–168 hours)",
          "事件灵敏度（事件在 96 小时及以前）": "Event sensitivity (events at or before 96 hours)", "事件灵敏度（事件在 96 小时以后）": "Event sensitivity (events after 96 hours)",
          "每床每天误报 95% 区间": "False alarms per bed-day, 95% interval", "事件灵敏度 95% 区间": "Event sensitivity, 95% interval",
          "每床每天误报 减 XGBoost": "False alarms per bed-day minus XGBoost", "误报差 p 值": "p for difference in false alarms", "灵敏度 减 XGBoost": "Sensitivity minus XGBoost",
          "时点（小时）": "Landmark (hours)", "仍在监测": "Still monitored", "世界模型 减 XGBoost": "World model minus XGBoost",
          "XGBoost + 世界模型 减 XGBoost": "XGBoost + world model minus XGBoost", "XGBoost + 时间卷积网络 减 XGBoost": "XGBoost + TCN minus XGBoost"}
HEAD = {**G_HEAD, **X_HEAD}
SUB = {"发生": "events", "XGBoost": "XGBoost", "世界模型": "world model", "组合": "XGBoost + world model", "世界模型−XGBoost": "world model − XGBoost",
       "组合−XGBoost": "XGBoost + world model − XGBoost", "纳入终点数": "outcomes included"}
DBFULL = {"MIMIC": "MIMIC-IV", "eICU": "eICU-CRD"}
OM = {**OUTC, "平均": "Mean of outcomes"}
HEAD_RE = [
    (re.compile(r"(28 天内住院死亡|AKI 1 期及以上|平均)：(.+)"), lambda m: f"{OM[m.group(1)]}: {SUB[m.group(2)]}"),
    (re.compile(r"第 (\d+) 小时 平均效应"), lambda m: f"Mean effect, hour {m.group(1)}"),
    (re.compile(r"第 (\d+) 小时 95% 区间"), lambda m: f"95% interval, hour {m.group(1)}"),
    (re.compile(r"第 (\d+) 小时 (\d+) 个种子的平均效应"), lambda m: f"Mean effect of each of {m.group(2)} seeds, hour {m.group(1)}"),
    (re.compile(r"第 (\d+) 小时 平均效应（标准差单位）"), lambda m: f"Mean effect, hour {m.group(1)} (SD units)"),
    (re.compile(r"适应证亚组 第 (\d+) 小时平均效应"), lambda m: f"Indication subgroup: mean effect, hour {m.group(1)}"),
    (re.compile(r"第 (\d+) 小时平均效应：(MIMIC|eICU)"), lambda m: f"Mean effect, hour {m.group(1)}: {DBFULL[m.group(2)]}"),
    (re.compile(r"推演权重 ([\d.]+)：第 (\d+) 小时平均效应"), lambda m: f"Rollout weight {m.group(1)}: mean effect, hour {m.group(2)}"),
    (re.compile(r"推演权重 ([\d.]+)：(\d+) 个种子"), lambda m: f"Rollout weight {m.group(1)}: {m.group(2)} seeds"),
    (re.compile(r"推演权重 ([\d.]+)：方向正确"), lambda m: f"Rollout weight {m.group(1)}: direction as expected")]
HEAD_FILE = {("外部验证_各终点.csv", "终点"): "Outcome code", ("外部验证_各终点.csv", "下限"): "Minus XGBoost: lower bound", ("外部验证_各终点.csv", "上限"): "Minus XGBoost: upper bound",
             **{(f"滚动预警_{db}.csv", f"提前量 P{q}"): f"Lead time of first alarm, {q}th percentile (hours)" for db, _ in DBS for q in (25, 75)}}
INT_HEADS = {"医院数", "适应证亚组 人数", "适配样本量"}
FN = {"校准": "calibration", "决策曲线": "decision curves", "临床可用性与提前量": "clinical utility and lead time", "亚组与分层": "subgroups and strata",
      "亚组异质性检验": "subgroup heterogeneity tests", "医院": "hospital", "医院荟萃": "hospital meta-analysis", "与SOFA对照": "comparison with SOFA", "再校准": "recalibration",
      "库内": "internal", "外部": "external", "滚动预警": "rolling alerts", "各时点AUROC": "AUROC by landmark", "R1检验": "R1 test", "外部验证": "external validation",
      "各模型": "by model", "各终点": "by outcome", "迁移损失": "transfer loss", "学推演对不学推演": "rollout vs no rollout", "敏感性": "sensitivity", "截断": "clipping",
      "反事实推演": "counterfactual rollouts", "判定": "verdict", "推演权重": "rollout weight", "小样本迁移": "few-shot transfer", "检验": "tests", "剂量反应": "dose-response",
      "趋势检验": "trend tests", "各档": "by weight", "推演误差": "forecast error", "各指标": "by variable"}

RAW, REV, LOG, MISSING, BAD, USED_X, NCHECK = {}, {}, defaultdict(lambda: defaultdict(int)), [], [], set(), defaultdict(int)


def conv(s):
    s = s.replace("（", " (").replace("）", ")").replace(" ~ ", " to ")
    return re.sub(r" {2,}", " ", NEG.sub(MINUS, s)).strip()


def ts(v):
    if BARE.fullmatch(v):
        if "e" in v.lower(): v = (v[0] if v[0] in "+-" else "") + format(abs(Decimal(v)), "f")
        if v.startswith("-"): v = MINUS + v[1:]
    return v


def tr_head(zh, name):
    if (name, zh) in HEAD_FILE: USED_X.add(("header", zh, HEAD_FILE[(name, zh)])); return HEAD_FILE[(name, zh)]
    if zh in HEAD:
        if zh in X_HEAD: USED_X.add(("header", zh, HEAD[zh]))
        return HEAD[zh]
    for rx, fn in HEAD_RE:
        m = rx.fullmatch(zh)
        if m: USED_X.add(("header", zh, fn(m))); return fn(m)
    if CJK.search(zh): MISSING.append(("header", name, zh, ""))
    return zh


def tr_cell(v, zh, name):
    if v == "": return ""
    if zh in INT_HEADS and re.fullmatch(r"\d+\.0", v): return v[:-2]
    if v in CELL:
        if v in X_CELL: USED_X.add(("cell", v, CELL[v]))
        return CELL[v]
    for rx, fn in CELL_RE:
        m = rx.fullmatch(v)
        if m: USED_X.add(("cell", v, fn(m))); return fn(m)
    if BARE.fullmatch(v): return v
    out = conv(v)
    if CJK.search(out): MISSING.append(("cell", name, zh, v))
    return out


def T(name, drop=(), **extra):
    raw = pd.read_csv(SRC / name, dtype=str, keep_default_na=False, encoding="utf-8-sig"); RAW[name] = raw; out = {}
    for zh in raw.columns:
        if zh in drop: continue
        en = tr_head(zh, name)
        if en in out: raise SystemExit(f"{name}：译后表头重复 {en}")
        out[en] = [tr_cell(v, zh, name) for v in raw[zh]]; REV[(name, en)] = zh
    df = pd.DataFrame(out)
    for i, (k, v) in enumerate(extra.items()): df.insert(i, k, v)
    df["__src"], df["__row"] = name, range(len(df))
    return df


cat = lambda frames: pd.concat(frames, ignore_index=True)
allc = lambda d: [c for c in d.columns if c not in HID]
toks = lambda s: NUM.findall(s.replace(MINUS, "-"))


def verify(df, dest):
    for src, g in df.groupby("__src", sort=False):
        raw = RAW[src]
        for en in df.columns:
            zh = REV.get((src, en))
            if zh is None: continue
            for i, b in zip(g["__row"], g[en]):
                a = raw.at[i, zh]; NCHECK[dest] += 1
                if (a == "") != (b == "") or a.count("<") != b.count("<"): BAD.append((dest, src, zh, i, a, b)); continue
                if HAN.search(a): continue
                ta, tb = toks(a), toks(b)
                if ta == tb: continue
                same = len(ta) == len(tb) and all(Decimal(x) == Decimal(y) for x, y in zip(ta, tb))
                if not (same and (zh in INT_HEADS or "e" in a.lower())): BAD.append((dest, src, zh, i, a, b))


def log(df, dest):
    for src, n in df["__src"].value_counts(sort=False).items(): LOG[src][dest] += int(n)


def md(df):
    esc = lambda s: str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(esc(c) for c in df.columns) + " |", "|" + "|".join(["---"] * df.shape[1]) + "|"]
    return "\n".join(lines + ["| " + " | ".join(esc(v) for v in r) + " |" for r in df.itertuples(index=False, name=None)])


def show(df, cols, dest, rename=None):
    assert len(cols) <= 12, f"{dest}：{len(cols)} 列，超过 12 列"
    sel = df[cols + HID].copy()
    for c in cols: sel[c] = [ts(v) for v in sel[c]]
    verify(sel, dest); log(sel, dest)
    if len(sel) > 62: print(f"  注意：{dest} 有 {len(sel)} 行")
    return md(sel[cols].rename(columns=rename or {}))


TABLES, DATA, PENDING, COMPUTED_ROWS, MDSTAT = {}, [], [], defaultdict(int), {}


def table(n, title, caption, blocks):
    parts = [f"**Supplementary Table {n}. {title}.** {caption}"]
    for label, tabs in blocks: parts += ([f"**{label}**"] if label else []) + tabs
    TABLES[n] = "\n\n".join(parts) + "\n"


def data(n, short, df, desc):
    PENDING.append((n, f"Supplementary_Data_{n}_{short}.csv", df.reset_index(drop=True), desc))


def write_data():
    for n, fname, df, desc in PENDING:
        cols = [c for c in df.columns if c not in HID]; out = df[cols].copy()
        if not DATA_ASCII_MINUS:
            for c in cols: out[c] = [ts(v) for v in out[c]]
        path = DDIR / fname; out.to_csv(path, index=False, encoding=CSV_ENCODING)
        back = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=CSV_ENCODING)
        assert list(back.columns) == cols and len(back) == len(df), f"{fname} 读回后行列不一致"
        assert (back.values == out.values).all(), f"{fname} 读回后内容不一致"
        back[HID] = df[HID].to_numpy(); verify(back, f"Data {n}"); log(df, f"Data {n}")
        DATA.append((n, fname, len(df), len(cols), desc, list(dict.fromkeys(df["__src"]))))


def gloss(name):
    stem = name[:-4]; segs = []
    for s in stem.split("_"):
        if HAN.search(s) and s not in FN: MISSING.append(("file name", name, s, ""))
        segs.append(f"[{FN[s]}]" if s in FN else s)
    return "_".join(segs) + ".csv"


def main():
    TDIR.mkdir(parents=True, exist_ok=True); DDIR.mkdir(parents=True, exist_ok=True)
    for old in list(TDIR.glob("Supplementary_Table_*.md")) + list(DDIR.glob("Supplementary_Data_*.csv")) + list(DDIR.glob("README.md")): old.unlink()
    EST = "Differences are given as estimate (interval); intervals and p values were obtained as described in Methods."

    a2 = cat([T(f"{db}_A2_校准.csv", Database=nm) for db, nm in DBS]); a3 = cat([T(f"{db}_A3_决策曲线.csv", Database=nm) for db, nm in DBS])
    thr = [Decimal(x) for x in ("0.05", "0.1", "0.2", "0.3")]; t_all = sorted(Decimal(v) for v in set(a3["Threshold"]))
    b = a3[a3["Outcome"].isin(PRIM) & a3["Threshold"].map(lambda v: Decimal(v) in thr)]; a = a2[a2["Outcome"].isin(PRIM)]
    assert len(a) == 12 and len(b) == 16
    table(3, "Calibration and decision-curve analysis in the internal test sets",
          "**a**, calibration measures for the two primary outcomes (28-day in-hospital death and AKI stage ≥1) and three models in the MIMIC-IV and eICU-CRD test sets; ECE, expected "
          "calibration error. **b**, net benefit at risk thresholds of 0.05, 0.10, 0.20 and 0.30 for the same outcomes, models and test sets, with treating all patients as the reference strategy. "
          f"Full results for all 17 outcomes: Supplementary Data 1 (calibration) and Supplementary Data 2 (net benefit at {len(t_all)} thresholds from {t_all[0]} to {t_all[-1]}).",
          [("a, Calibration measures, primary outcomes.", [show(a, ["Database", "Outcome", "Model", "Brier", "Scaled Brier", "Calibration intercept", "Calibration slope", "ECE",
                                                                    "Mean predicted risk", "Observed rate"], "Table 3a")]),
           ("b, Net benefit at selected risk thresholds, primary outcomes.", [show(b, ["Database", "Outcome", "Threshold", "Treat all", "XGBoost", "World model", "XGBoost + world model"], "Table 3b")])])
    data(1, "calibration_internal", a2, "Calibration measures in the internal test sets (MIMIC-IV and eICU-CRD): 17 outcomes × 3 models; Brier and scaled Brier score, calibration intercept "
                                        "and slope, expected calibration error (ECE), mean predicted risk and observed rate.")
    data(2, "decision_curves_internal", a3, f"Decision curves in the internal test sets: net benefit of treating all patients and of each model for 17 outcomes at {len(t_all)} risk thresholds "
                                            f"({t_all[0]} to {t_all[-1]}).")

    rin, rex = T("再校准_库内.csv"), T("再校准_外部.csv")
    sel = lambda d: d[d["Outcome"].isin(PRIM) & d["Model"].isin(["XGBoost", "World model"])]
    SCI, BD = HEAD["再校准后斜率 95% 区间"], HEAD["Brier 差（再校准后 − 前，95% 区间）"]
    c4 = ["Setting", "Outcome", "Model", "Method", "Evaluable", "Events", "Calibration intercept", "Calibration slope", SCI, "Brier", BD, "ECE"]
    cross = [CELL["MIMIC → eICU"], CELL["eICU → MIMIC"]]; ex = sel(rex)
    table(4, "Recalibration of XGBoost and the world model for the two primary outcomes",
          "Calibration without recalibration and after logistic recalibration, intercept-only recalibration and isotonic regression in the internal test sets (**a**), in the two "
          "cross-database settings (**b**) and in the held-out-hospital and later-period settings (**c**); for the cross-database settings, local recalibration by two-fold cross-fitting "
          "within the external population is also shown. The 95% intervals of the calibration slope after recalibration and of the difference in Brier score (after − before recalibration) "
          "are shown for the rows for which they were computed (world model; logistic and local recalibration). Evaluable, patients evaluable for the outcome; ECE, expected calibration "
          "error. Full results (17 outcomes, three models, and scaled Brier score, AUROC, mean predicted risk and observed rate): Supplementary Data 3 (internal) and Supplementary Data 4 (external).",
          [("a, Internal test sets.", [show(sel(rin), c4, "Table 4a")]),
           ("b, Cross-database settings.", [show(ex[ex["Setting"].isin(cross)], c4, "Table 4b")]),
           ("c, Held-out hospitals and later period.", [show(ex[~ex["Setting"].isin(cross)], c4, "Table 4c")])])
    data(3, "recalibration_internal", rin, "Recalibration in the internal test sets: 17 outcomes × 3 models × 4 methods (not recalibrated, logistic recalibration, intercept-only "
                                           "recalibration, isotonic regression), with calibration, Brier score, ECE and AUROC after each method.")
    data(4, "recalibration_external", rex, "Recalibration in the four external settings: 17 outcomes × 3 models × methods as in Supplementary Data 3, plus local recalibration (two-fold "
                                           "cross-fitting in the external population) for the two cross-database settings.")

    u = cat([T(f"{db}_A4A5_临床可用性与提前量.csv", Database=nm) for db, nm in DBS]); a = u[u["Outcome"].isin(PRIM)]; assert len(a) == 24
    table(5, "Sensitivity, specificity, positive predictive value, number needed to evaluate and lead time for predictions at 24 hours",
          "Primary outcomes in the MIMIC-IV and eICU-CRD internal test sets for XGBoost, the world model and XGBoost + world model, at thresholds set on the validation set to give 80% "
          "sensitivity or a 10% alarm rate. Lead time is in hours. Negative predictive value, numbers of true positives and results for all 17 outcomes: Supplementary Data 5.",
          [(None, [show(a, ["Database", "Outcome", "Model", "Threshold rule", "Sensitivity", "Specificity", "Positive predictive value", "Alarm rate",
                                                                    "Number needed to evaluate", "Lead time, median (hours)", "Lead time, 25th percentile (hours)",
                                                                    "Lead time, 75th percentile (hours)"], "Table 5")])])
    data(5, "clinical_utility_lead_time", u, "Sensitivity, specificity, predictive values, alarm rate, number needed to evaluate, true positives and lead time for predictions at 24 hours "
                                             "in the internal test sets: 17 outcomes × 3 models × 2 threshold rules.")

    r1 = T("滚动预警_R1检验.csv"); ro = cat([T(f"滚动预警_{db}.csv") for db, _ in DBS]); lm = cat([T(f"滚动预警_各时点AUROC_{db}.csv") for db, _ in DBS])
    pa = list(dict.fromkeys(ro.loc[ro["Primary outcome"] == "Yes", "Outcome"])); assert len(pa) == 2
    b = ro[(ro["Primary outcome"] == "Yes") & (ro["Threshold rule"] == CELL["灵敏度 80%"])]; c = lm[lm["Outcome"].isin(pa)]; assert len(b) == 20
    key = ["Database", "Outcome", "Landmark (hours)"]
    table(6, "Rolling alerts and landmark-specific discrimination",
          "**a**, pre-specified comparison (R1) of false alarms per bed-day between the world model and XGBoost for the two primary alert outcomes, with Holm adjustment over four tests. "
          f"**b**, alert performance for the primary alert outcomes ({pa[0]} and {pa[1]}) at the threshold rule of 80% event sensitivity, for five models in the MIMIC-IV and eICU-CRD "
          "test sets, with 95% intervals. **c**, AUROC at each landmark hour among patients still monitored, and **d**, differences in landmark AUROC from XGBoost, for the same outcomes. "
          f"{EST} Full results (five alert outcomes, both threshold rules, all columns): Supplementary Data 6 (alerts) and Supplementary Data 7 (landmark AUROC).",
          [("a, Pre-specified test R1: false alarms per bed-day, world model versus XGBoost.", [show(r1, allc(r1), "Table 6a")]),
           ("b, Alert performance at the threshold rule of 80% event sensitivity, primary alert outcomes.",
            [show(b, ["Database", "Outcome", "Model", "Patients monitored", "Events (30–168 hours)", "Event sensitivity", "Event sensitivity, 95% interval", "False alarms per bed-day",
                      "False alarms per bed-day, 95% interval", "Lead time of first alarm, median (hours)", "False alarms per bed-day minus XGBoost", "Sensitivity minus XGBoost"], "Table 6b")]),
           ("c, AUROC by landmark hour, primary alert outcomes.", [show(c, key + ["Still monitored", "Events", "XGBoost", "World model", "TCN", "XGBoost + world model", "XGBoost + TCN"], "Table 6c")]),
           ("d, Difference in landmark AUROC from XGBoost.", [show(c, key + ["World model minus XGBoost", "XGBoost + world model minus XGBoost", "XGBoost + TCN minus XGBoost"], "Table 6d")])])
    data(6, "rolling_alerts", ro, "Rolling alerts from hour 24 to hour 168 in the internal test sets: 5 alert outcomes × 2 threshold rules × 5 models; thresholds, events, bed-days, event "
                                  "sensitivity, false alarms per bed-day (overall and by time window), alarm burden, lead time of the first alarm and differences from XGBoost.")
    data(7, "landmark_auroc", lm, "AUROC at landmark hours 24 to 144 among patients still monitored, for 5 alert outcomes and 5 models, with differences from XGBoost.")

    het = cat([T(f"{db}_A6_亚组异质性检验.csv", Database=nm) for db, nm in DBS]); sig = het["p"].map(lambda v: Decimal(v) < Decimal("0.05")); rows = []
    for _, nm in DBS:
        g = het[het["Database"] == nm]
        for comp in list(dict.fromkeys(g["Comparison"])) + ["All comparisons"]:
            k = (g["Comparison"] == comp) if comp != "All comparisons" else pd.Series(True, index=g.index)
            rows.append({"Database": nm, "Comparison": comp, "Heterogeneity tests": str(int(k.sum())), "Tests with p < 0.05": str(int((k & sig[g.index]).sum()))})
    for src, n in het["__src"].value_counts(sort=False).items(): LOG[src]["counts in Table 7a computed from"] += int(n)
    COMPUTED_ROWS[7] = len(rows)
    meta = cat([T(f"eicu_A7_医院荟萃_{e}.csv", Outcome=OUTC[CODE[e]]) for e in ("death_28d", "aki_creat")]); sofa = cat([T(f"{db}_A9_与SOFA对照.csv", Database=nm) for db, nm in DBS])
    strat = cat([T(f"{db}_A6_亚组与分层.csv", Database=nm) for db, nm in DBS]); hosp = []
    for e in ("death_28d", "aki_creat"):
        h = T(f"eicu_A7_医院_{e}.csv", drop=["医院"])
        h.insert(0, "Hospital", [f"Hospital {i + 1}" for i in range(len(h))]); h.insert(0, "Outcome", OUTC[CODE[e]]); h.insert(0, "Database", "eICU-CRD"); hosp.append(h)
    hosp = cat(hosp)
    table(7, "Subgroup heterogeneity, hospital-level meta-analysis and comparison with the SOFA score",
          "**a**, number of tests of heterogeneity across subgroup levels (Q statistic) with p < 0.05 in each internal test set, and the individual tests with p < 0.05; p values are not "
          "adjusted for the number of tests. For differences in mean AUROC within a subgroup, patients were resampled separately for each outcome, which ignores the correlation between outcomes; "
          "the corresponding standard errors are probably too small, making these tests more likely to give p < 0.05. **b**, meta-analysis across eICU-CRD test-set hospitals of the difference in AUROC from XGBoost for the two primary outcomes. **c**, AUROC "
          f"of the SOFA score and of the models for the 17 outcomes in the internal test sets. {EST} Full subgroup results: Supplementary Data 8 (AUROC and differences by subgroup level) "
          "and Supplementary Data 9 (all heterogeneity tests). Results for each hospital, with hospital identifiers replaced by sequential numbers: Supplementary Data 10.",
          [("a, Heterogeneity tests with p < 0.05.", [md(pd.DataFrame(rows)), show(het[sig], ["Database", "Factor", "Outcome", "Comparison", "Levels", "Q", "p"], "Table 7a")]),
           ("b, Meta-analysis across eICU-CRD hospitals.", [show(meta, ["Outcome", "Comparison", "Hospitals", "Pooled difference", "Lower bound", "Upper bound", "τ²", "I²", "p for Q"], "Table 7b")]),
           ("c, Comparison with the SOFA score.", [show(sofa, ["Database", "Outcome", "SOFA", "XGBoost", "World model", "XGBoost + world model", "XGBoost − SOFA", "World model − SOFA"], "Table 7c")])])
    data(8, "subgroups", strat, "AUROC of each model and differences from XGBoost by subgroup level in the internal test sets, for the two primary outcomes and for the mean of the outcomes "
                                "that could be evaluated in the subgroup. Counts below 10 are shown as <10 and the corresponding estimates are empty; where a count below 10 could be derived by subtraction, "
                                "the other counts of that factor are rounded to the nearest 10 and marked with ≈.")
    data(9, "heterogeneity_tests", het, "Tests of heterogeneity across subgroup levels (Q statistic, number of levels and p value) for each factor, outcome and comparison in the internal "
                                        "test sets.")
    data(10, "hospital_level_results", hosp, "AUROC of each model in individual eICU-CRD test-set hospitals for the two primary outcomes, with differences from XGBoost (d1, d2) and their "
                                             "bootstrap standard errors (s1, s2) as used in the meta-analysis. Hospital identifiers are not included: hospitals are numbered in file order "
                                             "within each outcome, and the numbers do not link hospitals between the two outcomes.")

    xm, h1, h2, xc, cl, xo = (T(f"外部验证_{s}.csv") for s in ("各模型", "H1_迁移损失", "H2_学推演对不学推演", "校准", "敏感性_截断", "各终点"))
    xo.insert(list(xo.columns).index("Outcome code") + 1, "Outcome", [OUTC[CODE[c_]] for c_ in xo["Outcome code"]])
    c8 = ["Evaluation population", "n", "Outcomes included", "Model", "Mean AUROC", "Lower bound", "Upper bound", "Mean AUPRC", HEAD["28 天死亡 AUROC"], HEAD["AKI AUROC"], "Minus XGBoost"]
    pan = []
    for s in dict.fromkeys(xm["Setting"]): pan += [f"*{s}*", show(xm[xm["Setting"] == s], c8, "Table 8a")]
    table(8, "External validation",
          "**a**, mean AUROC over the outcomes included, with lower and upper interval bounds, mean AUPRC, AUROC for the two primary outcomes and the difference in mean AUROC from XGBoost, "
          "for every model in the four external settings and their internal controls. **b**, transfer loss in the two cross-database settings (H1), given as the change in mean AUROC under two definitions: "
          "definition 2, the external model minus the model trained in the target database, in the same target patients; definition 1, the same model in the target-database test set minus the source-database test set. "
          "Negative values are a loss; in the columns comparing with XGBoost, negative values mean a larger loss than XGBoost. "
          "**c**, world model with the rollout objective compared with the no-rollout ablation (H2), with Holm adjustment over the four external settings. **d**, calibration for the two "
          "primary outcomes in the external populations. **e**, sensitivity analysis with standardised inputs clipped to ±5 for logistic regression and the multilayer perceptron; its intervals come from a separate bootstrap run and "
          f"can differ from those in **a** in the fourth decimal place. {EST} Results for each outcome: Supplementary Data 11.",
          [("a, Mean AUROC and AUPRC by model and setting.", pan),
           ("b, Transfer loss (H1).", [show(h1, allc(h1), "Table 8b")]),
           ("c, Rollout objective versus no rollout (H2).", [show(h2, allc(h2), "Table 8c")]),
           ("d, Calibration in the external populations, primary outcomes.", [show(xc, allc(xc), "Table 8d")]),
           ("e, Sensitivity analysis: clipping of standardised inputs.", [show(cl, allc(cl), "Table 8e")])])
    data(11, "external_validation_by_outcome", xo, "External validation by outcome: events, AUROC, AUPRC and observed rate of every model for each of the 17 outcomes in each setting and "
                                                   "evaluation population, with the difference in AUROC from XGBoost and its interval bounds.")

    jd = T("反事实推演_判定.csv"); cf = {nm: T(f"反事实推演_{db}.csv") for db, nm in DBS}; dw = T("反事实推演_推演权重.csv"); hours = ("1", "6", "12", "24")
    c9 = ["Check", "Expected direction", "Plausible range (24 hours)", "Unit"] + [x for h in hours for x in (f"Mean effect, hour {h}", f"95% interval, hour {h}")]
    ncf = {nm: sorted(set(d["n"])) for nm, d in cf.items()}; assert all(len(v) == 1 for v in ncf.values())
    ws = list(dict.fromkeys(m.group(1) for m in (re.match(r"Rollout weight ([\d.]+):", c_) for c_ in dw.columns) if m)); cfa = cat(list(cf.values()))
    table(9, "Counterfactual rollouts",
          "**a**, pre-specified checks and verdict: whether the direction and the magnitude of the mean effect at hour 24 were as expected for each treatment–variable pair, and whether the "
          "negative controls passed. **b**, **c**, mean effect (treatment on minus off) at hours 1, 6, 12 and 24 with 95% intervals, expected direction and plausible range at 24 hours, in "
          "MIMIC-IV and eICU-CRD test-set patients still in the ICU at 48 hours. **d**, exploratory comparison by rollout weight (models of the dose–response experiment trained in MIMIC-IV, evaluated in the MIMIC-IV "
          "test set; three seeds per weight). **e**, further results for the checks in **b** and **c**: mean effect of each of the five seeds at hours 6 and 24, mean effect at hour 24 in SD "
          "units, and mean effect at hour 24 in the subgroup of patients with an indication for the treatment. Effects are in the units shown; an empty cell means not applicable.",
          [("a, Checks and verdict.", [show(jd, allc(jd), "Table 9a")]),
           (f"b, MIMIC-IV (n = {ncf['MIMIC-IV'][0]}).", [show(cf["MIMIC-IV"], c9, "Table 9b")]),
           (f"c, eICU-CRD (n = {ncf['eICU-CRD'][0]}).", [show(cf["eICU-CRD"], c9, "Table 9c")]),
           ("d, Mean effect at hour 24 by rollout weight (exploratory).",
            [show(dw, ["Check", "Expected direction"] + [x for w in ws for x in (f"Rollout weight {w}: mean effect, hour 24", f"Rollout weight {w}: direction as expected")], "Table 9d (effects)"),
             show(dw, ["Check"] + [f"Rollout weight {w}: 3 seeds" for w in ws], "Table 9d (seeds)")]),
           ("e, Effects of single seeds, standardised effects and indication subgroups.",
            [show(cfa, ["Database", "Check", "n", "Mean effect of each of 5 seeds, hour 6", "Mean effect of each of 5 seeds, hour 24", "Mean effect, hour 24 (SD units)",
                        "Indication subgroup: n", "Indication subgroup: mean effect, hour 24"], "Table 9e")])])

    fm, ft = T("小样本迁移_各模型.csv"), T("小样本迁移_检验.csv"); k3 = ["Setting", "Model", "Adaptation patients"]
    table(10, "Few-shot transfer in the two cross-database settings",
          "**a**, mean AUROC of 17 outcomes in the target test set by number of target-database patients used for adaptation, with lower and upper interval bounds, the adaptation gain "
          "(minus no adaptation) and the difference from XGBoost adapted with the same number of patients; reference rows show XGBoost trained from scratch on the adaptation patients only "
          f"and models trained on the full target database. **b**, calibration for the two primary outcomes for the same rows. **c**, pre-specified tests H5 and H6 and the verdict for H5. {EST}",
          [("a, Mean AUROC by number of adaptation patients.", [show(fm, k3 + ["Outcomes included", "Mean AUROC of 17 outcomes", "Lower bound", "Upper bound",
                                                                               "Adaptation gain (minus no adaptation)", "Minus XGBoost at the same n"], "Table 10a")]),
           ("b, Calibration, primary outcomes.", [show(fm, k3 + [HEAD[f"{o} 校准{x}"] for o in ("28 天死亡", "AKI") for x in ("截距", "斜率")], "Table 10b")]),
           ("c, Pre-specified tests (H5, H6).", [show(ft, allc(ft), "Table 10c")])])

    dt, dg = T("剂量反应_趋势检验.csv"), T("剂量反应_各档.csv"); k3 = ["Setting", "Evaluation population"]
    table(11, "Dose–response of the rollout weight",
          "**a**, pre-specified trend tests (H4): slope of mean AUROC per weight step in the four external settings (Holm adjustment over the four settings), in the internal controls of "
          "the cross-database settings, and the difference between the external and the internal slope. **b**, mean AUROC over 17 outcomes with lower and upper interval bounds for each rollout weight, and the "
          "difference from weight 0 with descriptive p values. **c**, mean AUPRC, calibration for the two primary outcomes and mean AUROC in the source-database validation set for each "
          f"rollout weight. The contrast of weight 0.1 with weight 0 in **b** repeats the H2 comparison of Supplementary Table 8c with a different bootstrap seed, so its interval and p value differ slightly. {EST} An empty cell means not applicable or not computed.",
          [("a, Trend tests (H4).", [show(dt, allc(dt), "Table 11a")]),
           ("b, Mean AUROC by rollout weight.", [show(dg, k3 + ["n", "Outcomes included", "Rollout weight", "Mean AUROC", "Lower bound", "Upper bound", "Minus weight 0", "p (descriptive)"], "Table 11b")]),
           ("c, Mean AUPRC, calibration and source-validation AUROC by rollout weight.",
            [show(dg, k3 + ["Rollout weight", "Mean AUPRC"] + [HEAD[f"{o} 校准{x}"] for o in ("28 天死亡", "AKI") for x in ("截距", "斜率")] + [HEAD["源库验证集平均 AUROC（单个种子平均）"]], "Table 11c")])])

    fe = T("推演误差_各指标.csv"); fe.insert(list(fe.columns).index("Variable") + 1, "Variable name", [VARNAME[v] for v in fe["Variable"]])
    data(12, "forecast_error_by_variable", fe, "Forecast error of the locked world models for each of the 35 physiological variables at horizons of 1, 6, 12 and 24 hours in the MIMIC-IV "
                                               "and eICU-CRD test sets: number of measured values, mean squared error (standardised units) of the world model and of the last value carried "
                                               "forward, and the relative reduction.")

    for n, text in TABLES.items(): (TDIR / f"Supplementary_Table_{n}.md").write_text(text, encoding="utf-8")
    write_data()
    srcname = (lambda s: f"`{s}`") if README_ORIGINAL_NAMES else (lambda s: f"`{gloss(s)}`")
    conv_lines = [
        "- An estimate with its interval is written as `estimate (lower to upper)`; a range is written as `lower to upper`."
        + (" In such formatted text the minus sign is U+2212 (−); cells that hold a single number use the ASCII hyphen-minus so that they can be read as numbers." if DATA_ASCII_MINUS
           else " The minus sign is U+2212 (−) throughout."),
        "- An empty cell means not applicable or not computed. `<10` means a count below 10 that is not shown.",
        "- Model columns without a further label hold the AUROC of that model (Supplementary Data 8 and 10) or its net benefit (Supplementary Data 2).",
        "- Abbreviations: AKI, acute kidney injury; ECE, expected calibration error; HFNC, high-flow nasal cannula; MAP, mean arterial pressure; NIV, non-invasive ventilation; "
        "RRT, renal replacement therapy; SD, standard deviation; SE, standard error; TCN, temporal convolutional network."]
    if not README_ORIGINAL_NAMES:
        conv_lines.append("- Source table names are given with their Chinese parts translated in square brackets; the exact names are listed in the script and printed when it runs.")
    rd = ["# Supplementary Data 1–12", "",
          "Generated by `scripts/make_supp_tables.py` from the aggregate result tables of the post-hoc analyses. The files contain summary results only (no patient-level data). "
          "Numbers are carried over from the result tables as written there, without further rounding. Files are UTF-8, comma-separated, with one header row.", "",
          "Conventions:", ""] + conv_lines + ["", "| File | Rows | Columns | Description | Source table(s) |", "|---|---|---|---|---|"]
    for n, fname, nr, nc, desc, srcs in sorted(DATA): rd.append(f"| `{fname}` | {nr} | {nc} | Supplementary Data {n}. {desc} | {', '.join(srcname(s) for s in srcs)} |")
    (DDIR / "README.md").write_text("\n".join(rd) + "\n", encoding="utf-8")

    print("源文件：读入行数 → 写出行数（表 + 数据）")
    for src in sorted(RAW):
        n_in = len(RAW[src]); outs = LOG[src]; full = any(v == n_in for v in outs.values())
        print(f"  {src}：{n_in} → " + "；".join(f"{k} {v}" for k, v in outs.items()) + ("" if full else "    ← 注意：没有任何输出含全部行"))
    print(f"共 {len(RAW)} 个源文件；补充表 {len(TABLES)} 个（{sum(len(re.findall(r'^[*][*][a-z], ', t, flags=re.M)) for t in TABLES.values())} 个子表）；补充数据 {len(DATA)} 个")
    print("补充数据（文件 = 行 × 列 ← 源文件）：")
    for n, fname, nr, nc, _, srcs in sorted(DATA): print(f"  {fname} = {nr} × {nc} ← {'、'.join(srcs)}")
    for n in TABLES:
        lines = (TDIR / f"Supplementary_Table_{n}.md").read_text(encoding="utf-8").split("\n"); blocks, cur = [], []
        for l in lines + [""]:
            if l.startswith("|"): cur.append(l)
            elif cur: blocks.append(cur); cur = []
        cells = lambda l: len(re.split(r"(?<!\\)\|", l)) - 2
        pre = f"Table {n}"; body = sum(len(b_) - 2 for b_ in blocks)
        want = sum(v for src in LOG for k, v in LOG[src].items() if re.fullmatch(pre + r"([a-z]( \(.+\))?)?", k)) + COMPUTED_ROWS[n]
        if body != want: BAD.append((pre, "markdown", "数据行数", "", str(want), str(body)))
        for b_ in blocks:
            if not re.fullmatch(r"\|(---\|)+", b_[1]) or len({cells(l) for l in b_}) != 1 or cells(b_[0]) > 12: BAD.append((pre, "markdown", "表结构", "", b_[0][:60], ""))
        MDSTAT[n] = (len(blocks), body)
        print(f"  Supplementary_Table_{n}.md：{len(blocks)} 个 Markdown 表，{body} 个数据行，最宽 {max(cells(b_[0]) for b_ in blocks)} 列，最长 {max(len(b_) - 2 for b_ in blocks)} 行")
    try:
        import markdown
        for n in TABLES:
            html = markdown.markdown((TDIR / f"Supplementary_Table_{n}.md").read_text(encoding="utf-8"), extensions=["tables", "sane_lists"])
            nt, ntr = html.count("<table>"), html.count("<tr>"); want = MDSTAT[n]
            if (nt, ntr) != (want[0], want[1] + want[0]) or re.search(r"<p>[^<]*\|", html): BAD.append((f"Table {n}", "markdown", "渲染", "", f"{want}", f"{nt} 表 {ntr} 行"))
        print("  用 python-markdown（tables 扩展）渲染：表数和行数与预期一致" if not any(x[2] == "渲染" for x in BAD) else "  python-markdown 渲染结果与预期不符")
    except ImportError:
        print("  （没有安装 markdown 包，跳过渲染检查）")
    print(f"逐格核对：{sum(NCHECK.values())} 个格子（表 {sum(v for k, v in NCHECK.items() if k.startswith('Table'))}，数据 {sum(v for k, v in NCHECK.items() if k.startswith('Data'))}），"
          f"不一致 {len(BAD)} 个")
    for x in BAD[:40]: print("   不一致：", x)
    ev_a = {(s, o): e for s, o, e, p in zip(xo["Setting"], xo["Outcome"], xo["Events"], xo["Evaluation population"]) if p == "External"}
    ev_b = {(s, o): e for s, o, e in zip(rex["Setting"], rex["Outcome"], rex["Events"])}
    same = sum(ev_a.get(k) == v for k, v in ev_b.items())
    print(f"终点代码对照：{same} / {len(ev_b)} 个（场景，终点）在 外部验证_各终点 和 再校准_外部 里事件数相同")
    if "--extra" in sys.argv:
        print("词表之外、本脚本自行翻译的字符串（实际用到的）：")
        for kind, zh, en in sorted(USED_X): print(f"  [{kind}] {zh} → {en}")
    allowed = {f"`{s}`" for s in RAW} if README_ORIGINAL_NAMES else set(); off = []; files = sorted(p for d in (TDIR, DDIR) for p in d.rglob("*") if p.is_file())
    for p in files:
        try: text = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError: off.append((p.name, 0, "不是 UTF-8 文本", "")); continue
        for i, line in enumerate(text.split("\n"), 1):
            chk = line
            if p.name == "README.md":
                for tok in allowed: chk = chk.replace(tok, "")
            bad = sorted(set(CJK.findall(chk)))
            if bad: off.append((p.name, i, "CJK " + "".join(bad), line[:110]))
            if re.search(r"MIMIC(?!-IV)|eICU(?!-CRD)", chk): off.append((p.name, i, "库名没写全", line[:110]))
            if "~" in chk: off.append((p.name, i, "残留 ~", line[:110]))
    print(f"扫描输出：{len(files)} 个文件（tables {len(list(TDIR.rglob('*.*')))}，data {len(list(DDIR.rglob('*.*')))}），残留中日韩字符或未译片段 {len(off)} 处")
    for x in off[:60]: print("   残留：", x)
    for x in MISSING[:60]: print("   没有译文：", x)
    if off or MISSING or BAD: print("失败：见上面的清单"); sys.exit(1)
    print("通过：输出中没有中日韩字符；数字逐格与源表一致")


def protect_small_cells():
    path = DDIR / "Supplementary_Data_8_subgroups.csv"; df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=CSV_ENCODING)
    cols = ["n"] + [c for c in df.columns if c.endswith(": events")]; done = []
    for db, g_ in df.groupby("Database", sort=False):
        for c in cols:
            fac = {f_: list(h[c]) for f_, h in g_.groupby("Factor", sort=False)}
            full = {f_: sum(int(x) for x in v) for f_, v in fac.items() if all(x.isdigit() for x in v)}
            total = max(full.values())
            for f_, h in g_.groupby("Factor", sort=False):
                v = fac[f_]; small = any(x.startswith("<") for x in v); gap = total - full[f_] if f_ in full else None
                if small or (gap is not None and 0 < gap < 10):
                    for i, x in zip(h.index, v):
                        if x.isdigit(): df.at[i, c] = f"≈{(int(x) + 5) // 10 * 10}"
                    done.append(f"{db} / {f_} / {c}")
    df.to_csv(path, index=False, encoding=CSV_ENCODING)
    print(f"二次保护：Supplementary Data 8 中 {len(done)} 处（库 / 因素 / 列）的计数改成四舍五入到 10 的约数：" + "；".join(done))


def run():
    try: main(); protect_small_cells()
    except KeyError as e:
        if not MISSING: raise
        print(f"失败：源表里有词表没有的表头或文字，补充表没有生成（{e}）。没有译文的字符串：")
        for x in MISSING[:60]: print("   没有译文：", x)
        sys.exit(1)


if __name__ == "__main__":
    run()
