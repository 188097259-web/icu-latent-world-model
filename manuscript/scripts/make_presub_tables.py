import re
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[1]; TAB = D.parent / "10_事后分析" / "表格"
SET = {"MIMIC → eICU": "MIMIC-IV → eICU-CRD", "eICU → MIMIC": "eICU-CRD → MIMIC-IV", "eICU 按医院": "eICU-CRD, held-out hospitals", "MIMIC 按年份": "MIMIC-IV, admissions from 2017",
       "MIMIC 内部测试集": "MIMIC-IV, internal test set", "eICU 内部测试集": "eICU-CRD, internal test set"}
MOD = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "世界模型": "World model", "世界模型（不学推演）": "World model, no rollout", "时间卷积网络": "TCN", "GRU": "GRU",
       "Transformer": "Transformer", "LSTM": "LSTM", "多层感知机": "Multilayer perceptron", "逻辑回归": "Logistic regression", "随机森林": "Random forest"}
rd = lambda n: pd.read_csv(TAB / n, dtype=str, keep_default_na=False, encoding="utf-8-sig")
mn = lambda s: s.replace("-", "−")
def sgn(x): v = float(x); return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.4f}"
def est(s):
    m = re.fullmatch(r"([+-][\d.]+)（([+-][\d.]+) ~ ([+-][\d.]+)）", s.strip())
    return "" if not s.strip() else mn(f"{m.group(1)} ({m.group(2)} to {m.group(3)})")
def lst(s): return ", ".join(mn(x) for x in s.split("、"))
def row(cells): return "| " + " | ".join(str(c) for c in cells) + " |"
def table(head, rows): return "\n".join([row(head), row(["---"] * len(head))] + [row(r) for r in rows])

A, B, C = rd("投稿前补充_A_单种子波动.csv"), rd("投稿前补充_B_迁移损失协调参照.csv"), rd("投稿前补充_C_观察时长与肌酐次数.csv")
out = []

out.append("## Supplementary Table S19. Mean AUROC of single training runs of the world model and its no-rollout ablation\n\n"
           "Post hoc descriptive analysis (Supplementary Note 1). "
           "Mean AUROC over the outcomes included, calculated separately for each random seed of the world model (rollout weight 0.1; five seeds) and of the no-rollout ablation (three seeds), "
           "from the stored test-set predictions; no model was trained. \"Single-seed differences\" are the 15 differences between one seed of the world model and one seed of the ablation; "
           "the three pairs with the same seed number are listed separately. The last column repeats the comparison of H2 (seeds 0–2 of each model averaged before the AUROC is calculated) and agrees with Supplementary Table S8c. "
           "No test was applied. The intervals and p values given for H2 and H4 reflect the sampling of patients only and do not include the variation between seeds shown here.\n")
out.append(table(
    ["Setting", "n", "World model, seeds 0–4", "Range", "No-rollout ablation, seeds 0–2", "Range", "Single-seed differences: minimum", "Median", "Maximum", "Pairs above 0 (of 15)", "Same-seed pairs (0, 1, 2)", "Difference between 3-seed ensembles (H2)"],
    [[SET[r["场景"]], f"{int(r['人数']):,}", lst(r["学推演 各种子平均 AUROC（0–4 号）"]), f"{float(r['学推演 极差']):.4f}", lst(r["不学推演 各种子平均 AUROC（0–2 号）"]), f"{float(r['不学推演 极差']):.4f}",
      sgn(r["15 对单种子差值 最小"]), sgn(r["中位数"]), sgn(r["最大"]), r["大于 0 的对数"], lst(r["同号种子 3 对差值"]), sgn(r["3 个种子集成之差（复算 H2）"])] for _, r in A.iterrows()]))

out.append("\n## Supplementary Table S20. Transfer loss with reference models trained on harmonised inputs\n\n"
           "Post hoc sensitivity analysis (Supplementary Note 1). "
           "In the pre-specified comparison (H1; Supplementary Table S8b, definition 2) the reference model trained in the target database was the locked model of the main analysis, which used all inputs, "
           "whereas the external model had seven inputs set to zero. Here the reference is the model trained in the target database with the same harmonised inputs "
           "(the source-database model of the reverse setting), evaluated on the same target-database test patients. Paired patient-level bootstrap, 2,000 resamples shared by all models; estimate (95% interval). "
           "Transfer loss is given as the change in mean AUROC (external model minus reference), so negative values are a loss; in the column comparing with XGBoost, negative values mean a larger loss than XGBoost. "
           "The last column shows what harmonising the inputs cost the models trained in the target database. H1 is judged on the pre-specified definition.\n")
out.append(table(
    ["Setting", "Model", "External model (trained on source database)", "Reference: target database, harmonised inputs", "Change on transfer: external minus reference", "Change on transfer minus that of XGBoost",
     "Reference: target database, all inputs (main analysis)", "Harmonised inputs minus all inputs (target-database models)"],
    [[SET[r["场景"]], MOD[r["模型"]], f"{float(r['外部（源库训练）']):.4f}", f"{float(r['目标库模型 协调输入']):.4f}", est(r["迁移损失′（协调输入作参照）"]), est(r["H1′ 减 XGBoost 的迁移损失′"]),
      f"{float(r['目标库模型 完整输入（主分析）']):.4f}", est(r["协调输入 减 完整输入（目标库模型）"])] for _, r in B.iterrows()]))

f1 = lambda r, a, b, c: f"{float(r[a]):.0f} ({float(r[b]):.0f}–{float(r[c]):.0f})"
f2 = lambda r, a, b, c: f"{float(r[a]):.2f} ({float(r[b]):.2f}–{float(r[c]):.2f})"
pc = lambda x: f"{100 * float(x):.1f}"
out.append("\n## Supplementary Table S21. Observation time and creatinine measurements within the outcome window\n\n"
           "Post hoc descriptive analysis (Supplementary Note 1). Analysis cohorts (all splits). "
           "Outcomes other than death were new events between hour 24 and hour 168 of the ICU stay, observed until ICU discharge. Observed hours run from hour 24 to the last hour of the modelling sequence, capped at hour 167 (maximum 144). "
           "Creatinine measurements are counted by sampling time within the same period. Values are median (interquartile range) or percentages; no outcome labels or predictions were used.\n")
out.append(table(
    ["Database", "Stays", "Observed hours after hour 24", "Observed for less than 48 hours, %", "Observed for the whole window, %", "Creatinine measurements in the window", "No creatinine measurement, %", "Creatinine measurements per 24 observed hours"],
    [[r["数据库"], f"{int(r['人数']):,}", f1(r, "观察小时数 中位数", "P25", "P75"), pc(r["观察不到 48 小时的比例"]), pc(r["观察满整个窗口的比例"]), f1(r, "窗口内肌酐次数 中位数", "肌酐 P25", "肌酐 P75"),
      pc(r["窗口内一次肌酐也没有的比例"]), f2(r, "每 24 观察小时肌酐次数 中位数", "次数率 P25", "次数率 P75")] for _, r in C.iterrows()]))

Dt = rd("投稿前补充_D_APACHE对照.csv"); POP = {"有 APACHE IVa 预测值": "With an APACHE IVa prediction", "没有 APACHE IVa 预测值": "Without an APACHE IVa prediction"}
PRED = {"APACHE IVa": "APACHE IVa predicted hospital mortality", "XGBoost": "XGBoost", "世界模型": "World model"}
def e2(s, signed=False):
    m = re.fullmatch(r"([+-]?[\d.]+)（([+-]?[\d.]+) ~ ([+-]?[\d.]+)）", s.strip())
    return (mn(s.strip()) if s.strip() else "") if not m else mn(f"{m.group(1)} ({m.group(2)} to {m.group(3)})")
n_norow, n_notcomp = Dt["可评估者中没有 IVa 记录"].iloc[0], Dt["可评估者中预测值为 −1 或空"].iloc[0]
allrow = Dt[Dt["人群"].str.startswith("测试集中结局可评估的全体")].iloc[0]; ax, aw = allrow["AUROC"].split(" / ")
out.append("\n## Supplementary Table S22. Comparison with the APACHE IVa predicted hospital mortality in the eICU-CRD test set\n\n"
           "Post hoc descriptive comparison (Supplementary Note 1). "
           "The APACHE IVa predicted hospital mortality is distributed with eICU-CRD (table `apachePatientResult`, version IVa). It is produced retrospectively from data of the first ICU day and was not necessarily available at hour 24; "
           "its target is hospital mortality without a time limit, whereas the outcome here is in-hospital death within 28 days of ICU admission. "
           f"Of the {int(allrow['人数']):,} test-set patients evaluable for this outcome, {int(n_norow):,} had no APACHE IVa record and {int(n_notcomp):,} had a record without a computed prediction; these patients are not a random subset. "
           "AUROC with 95% interval from a paired patient-level bootstrap (2,000 resamples). XGBoost and world model: locked models of the main analysis. "
           f"In all {int(allrow['人数']):,} evaluable patients the AUROC was {float(ax):.4f} for XGBoost and {float(aw):.4f} for the world model. No test was applied.\n")
out.append(table(["Population", "n", "Deaths within 28 days in hospital", "Predictor", "AUROC (95% interval)", "Difference from APACHE IVa (95% interval)"],
                 [[POP[r["人群"]], f"{int(r['人数']):,}", r["28 天内住院死亡"], PRED[r["模型"]], e2(r["AUROC"]), e2(r["减 APACHE IVa"])] for _, r in Dt.iterrows() if r["人群"] in POP]))

md = "\n".join(out) + "\n"; (D / "parts_supp" / "S21_presubmission.md").write_text(md, encoding="utf-8")
assert not re.search(r"[一-鿿]", md), "英文表里还有中文"
print(f"已写 parts_supp/S21_presubmission.md：补充表 19（{len(A)} 行）、20（{len(B)} 行）、21（{len(C)} 行）、22（{int(Dt['人群'].isin(POP).sum())} 行）")
