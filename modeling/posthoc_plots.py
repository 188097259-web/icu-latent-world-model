import json, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "10_事后分析"; TAB = OUT / "表格"; FIGD = OUT / "图"; FIGD.mkdir(exist_ok=True)
RUNS = ROOT / "modeling" / "runs_tune"
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [f for f in ("PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti", "Arial Unicode MS") if f in have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
COL = {"xgb": BLUE, "wm": ORANGE, "xgb+wm": INK}; MN = {"xgb": "XGBoost", "wm": "世界模型", "xgb+wm": "XGBoost + 世界模型"}
DBN = {"mimic": "MIMIC-IV", "eicu": "eICU"}
FIG = json.load(open(OUT / "图用数据.json"))
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
CN = {"death_28d": "28 天内住院死亡", "aki_creat": "AKI 1 期及以上", "death_7d": "7 天内住院死亡", "death_14d": "14 天内住院死亡", "icu_death": "ICU 内死亡",
      "aki_creat_s2": "AKI 2 期及以上", "vaso": "开始升压药", "vent": "开始有创通气", "hfnc_niv": "开始高流量或无创通气", "rrt": "开始肾替代治疗", "blood": "输血",
      "care_limit": "转为限制或舒适治疗", "plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
VAR = {"hr": "心率", "sbp": "收缩压", "dbp": "舒张压", "map": "平均动脉压", "rr": "呼吸频率", "spo2": "血氧饱和度", "temp": "体温", "gcs_eye": "GCS 睁眼",
       "gcs_verbal": "GCS 语言", "gcs_motor": "GCS 运动", "gcs": "GCS 总分", "rass": "RASS", "urine_rate": "尿量", "lactate": "乳酸", "creat": "肌酐", "bun": "尿素氮",
       "na": "血钠", "k": "血钾", "cl": "血氯", "hco3": "碳酸氢根", "glucose": "血糖", "hgb": "血红蛋白", "wbc": "白细胞", "plt": "血小板", "inr": "INR", "bili": "总胆红素",
       "alb": "白蛋白", "mg": "血镁", "phos": "血磷", "ast": "AST", "alt": "ALT", "ph": "pH", "pao2": "氧分压", "paco2": "二氧化碳分压", "be": "碱剩余", "ica": "离子钙",
       "norepi_on": "去甲肾上腺素", "epi_on": "肾上腺素", "phenyl_on": "去氧肾上腺素", "dopa_on": "多巴胺", "vasopressin_on": "血管加压素", "dobutamine_on": "多巴酚丁胺",
       "milrinone_on": "米力农", "antihtn_on": "降压药", "sedative_on": "镇静药", "opioid_on": "阿片类", "nmb_on": "肌松药", "insulin_on": "胰岛素", "vent_on": "有创通气",
       "rrt_on": "肾替代治疗", "diuretic_on": "利尿剂", "blood_on": "输血", "steroid_on": "激素", "abx_start": "新开抗感染药", "k_repl_on": "补钾", "mg_repl_on": "补镁",
       "bicarb_on": "碳酸氢钠", "norepi_rate": "去甲肾上腺素剂量", "epi_rate": "肾上腺素剂量", "phenyl_rate": "去氧肾上腺素剂量", "dopa_rate": "多巴胺剂量",
       "vasopressin_rate": "血管加压素剂量", "fluid_ml": "入液量", "o2_flow": "吸氧流量", "fio2": "吸氧浓度", "peep": "PEEP", "vt_set": "设定潮气量", "rr_set": "设定呼吸频率",
       "age": "年龄", "sex": "性别", "weight": "体重", "height": "身高", "pre_icu_hours": "入 ICU 前住院时长", "surgical": "手术后入科", "elective": "择期手术",
       "bp_invasive": "有创血压", "gcs_verbal_untestable": "GCS 言语不可评", "gcs_unable": "GCS 无法评分", "urine_n": "尿量记录次数",
       "o2_support_0": "不吸氧", "o2_support_1": "普通氧疗", "o2_support_2": "高流量或无创", "o2_support_3": "有创通气（呼吸支持级别）", "o2_support_4": "呼吸支持未知"}

def fname(s):
    code, _, stat = s.partition("|"); base = code
    for suf in ("_known", "_ok", "_age", "_missing"):
        if code.endswith(suf) and code[: -len(suf)] in VAR: base = code[: -len(suf)]
    lab = VAR.get(base, VAR.get(code, code.replace("admit_cat:", "入科分类：").replace("care_limit_", "治疗限制级别 ").replace("unit_", "ICU 类型 ").replace("admit_", "入科来源 ")))
    if base != code: lab += {"_known": "（是否已知）", "_ok": "（是否有值）", "_age": "（距上次记录）", "_missing": "（缺失）"}[code[len(base):]]
    return lab + (f"：{stat}" if stat and stat not in ("入科",) else "")

def style(ax):
    ax.set_facecolor(SURF)
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK2, labelsize=9, length=0)

def save(fig, name, note=None):
    if note: fig.text(0.012, 0.012, note, fontsize=8.5, color=INK2)
    fig.savefig(FIGD / name, dpi=180, facecolor=SURF); plt.close(fig)

def parse(s):
    m = re.findall(r"[+-]?\d+\.\d+", str(s)); return [float(x) for x in m[:3]] if len(m) >= 3 else [np.nan] * 3

fig, axes = plt.subplots(1, 2, figsize=(13, 7.8), sharey=True, facecolor=SURF)
for ax, db in zip(axes, ("mimic", "eicu")):
    a = pd.read_csv(TAB / f"{db}_A1_主比较与多重校正.csv"); style(ax); n = len(a); y = np.arange(n)[::-1]
    for k, (col, pcol, c, off, lab) in enumerate((("组合−XGBoost", "Holm P（组合）", INK, 0.17, "XGBoost + 世界模型 减 XGBoost"), ("世界模型−XGBoost", "Holm P（世界模型）", ORANGE, -0.17, "世界模型 减 XGBoost"))):
        v = np.array([parse(s) for s in a[col]])
        for i in range(n):
            sig = a[pcol].iloc[i] < 0.05
            ax.plot(v[i, 1:], [y[i] + off] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(v[i, 0], y[i] + off, "o", ms=7, mfc=c if sig else SURF, mec=c, mew=1.6, label=lab if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3))); ax.set_yticks(y); ax.set_yticklabels(a["终点"], fontsize=10, color=INK)
    ax.set_xlabel("AUROC 差值（95% 区间）", fontsize=9.5, color=INK2); ax.set_title(f"{DBN[db]}　测试集", loc="left", fontsize=11.5, color=INK)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.995, 0.965))
fig.suptitle("与 XGBoost 相比的 AUROC 差值（实心点 = Holm 校正后 P < 0.05）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); save(fig, "01_各终点差值_多重校正.png", "17 个终点的配对自助法（2,000 次），在每个库、每种比较内做 Holm 校正。")

fig, axes = plt.subplots(2, 2, figsize=(11, 10), facecolor=SURF)
cal = {db: pd.read_csv(TAB / f"{db}_A2_校准.csv") for db in ("mimic", "eicu")}
for r, db in enumerate(("mimic", "eicu")):
    for c, e in enumerate(("death_28d", "aki_creat")):
        ax = axes[r, c]; style(ax); cu = FIG[db]["calibration"][e]; mx = max(max(cu[m]["pred"] + cu[m]["obs"]) for m in cu) * 1.05
        ax.plot([0, mx], [0, mx], color=INK2, lw=1, ls=(0, (4, 3)))
        for m in ("xgb", "wm", "xgb+wm"):
            row = cal[db][(cal[db]["终点"] == CN[e]) & (cal[db]["模型"] == MN[m])].iloc[0]
            ax.plot(cu[m]["pred"], cu[m]["obs"], "-o", color=COL[m], lw=2, ms=5, label=f"{MN[m]}（斜率 {row['校准斜率']:.2f}，截距 {row['校准截距']:+.2f}）")
        ax.set_xlim(0, mx); ax.set_ylim(0, mx); ax.set_xlabel("预测概率（十分位组平均）", fontsize=9, color=INK2); ax.set_ylabel("实际发生率", fontsize=9, color=INK2)
        ax.set_title(f"{DBN[db]}　{CN[e]}", loc="left", fontsize=11, color=INK); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("校准曲线（测试集）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.96)); save(fig, "02_校准曲线.png", "组合模型在这里用两个模型预测概率的平均（主分析的名次平均不是概率）。虚线为完美校准。")

fig, axes = plt.subplots(2, 2, figsize=(11, 9), facecolor=SURF)
for r, db in enumerate(("mimic", "eicu")):
    for c, e in enumerate(("death_28d", "aki_creat")):
        ax = axes[r, c]; style(ax); d = FIG[db]["dca"][e]; g = np.array(d["grid"]); top = max(max(d[m]) for m in ("xgb", "wm", "xgb+wm"))
        ax.plot(g, d["treat_all"], color=INK2, lw=1.2, label="全部干预"); ax.axhline(0, color=INK2, lw=1, ls=(0, (4, 3)), label="全不干预")
        for m in ("xgb", "wm", "xgb+wm"): ax.plot(g, d[m], color=COL[m], lw=2, label=MN[m])
        ax.set_ylim(-0.01, top * 1.15); ax.set_xlim(0, 0.5); ax.set_xlabel("阈值概率", fontsize=9, color=INK2); ax.set_ylabel("净获益", fontsize=9, color=INK2)
        ax.set_title(f"{DBN[db]}　{CN[e]}", loc="left", fontsize=11, color=INK)
        if r == 0 and c == 0: ax.legend(frameon=False, fontsize=8.5)
fig.suptitle("决策曲线（测试集）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.96)); save(fig, "03_决策曲线.png", "净获益越高越好；曲线高于“全部干预”和“全不干预”的阈值范围内，模型对决策有用。")

for db in ("mimic", "eicu"):
    sg = pd.DataFrame(FIG[db]["subgroup"]); sg = sg[sg["_m1"].notna()]
    mech = sg["因素"].str.contains("三分位"); parts = [("亚组", sg[~mech]), ("机制分层（事先假设）", sg[mech])]
    for tag, s in parts:
        n = len(s); fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.36 * n + 1.8), sharey=True, facecolor=SURF); y = np.arange(n)[::-1]
        labels = [f"{f}：{l}（{c}）" for f, l, c in zip(s["因素"], s["水平"], s["人数"])]
        for ax, (k, c, ttl) in zip(axes, (("_m2", INK, "XGBoost + 世界模型 减 XGBoost"), ("_m1", ORANGE, "世界模型 减 XGBoost"))):
            style(ax); ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
            ax.hlines(y, s[k + "lo"], s[k + "hi"], color=c, lw=2); ax.plot(s[k], y, "o", color=c, ms=6)
            ax.set_title(ttl, loc="left", fontsize=11, color=INK); ax.set_xlabel("17 个终点平均 AUROC 差值（95% 区间）", fontsize=9, color=INK2)
        prev = None
        for i, f in enumerate(s["因素"]):
            if prev is not None and f != prev:
                for ax in axes: ax.axhline(y[i] + 0.5, color=GRID, lw=1.2)
            prev = f
        axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=9, color=INK)
        fig.suptitle(f"{DBN[db]}　{tag}（测试集）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        save(fig, f"04_{'亚组' if tag == '亚组' else '机制分层'}_{db}.png", "括号内为人数。每个亚组只计入事件和非事件都不少于 10 例的终点。")

for e in ("death_28d", "aki_creat"):
    h = pd.DataFrame(FIG["eicu"]["hospital"][e]["hospitals"]).sort_values("d2"); meta = FIG["eicu"]["hospital"][e]["meta"]["组合−XGBoost"]
    n = len(h); fig, ax = plt.subplots(figsize=(8.5, 0.32 * n + 2.2), facecolor=SURF); style(ax); y = np.arange(n) + 2
    ax.hlines(y, h.d2 - 1.96 * h.s2, h.d2 + 1.96 * h.s2, color=INK2, lw=1.5); ax.plot(h.d2, y, "s", color=INK, ms=5)
    mu, lo, hi = meta["合并差值"], meta["下限"], meta["上限"]
    ax.fill([lo, mu, hi, mu], [0.6, 0.95, 0.6, 0.25], color=INK); ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_yticks([0.6] + list(y)); ax.set_yticklabels([f"合并（{meta['医院数']:.0f} 家）"] + [f"{a}（{int(p)} 例 / {int(k)} 事件）" for a, p, k in zip(h["医院"], h["人数"], h["发生"])], fontsize=8.5, color=INK)
    ax.set_xlabel("XGBoost + 世界模型 减 XGBoost 的 AUROC 差值（95% 区间）", fontsize=9, color=INK2)
    ax.set_title(f"eICU 各医院　{CN[e]}　I² = {meta['I2'] * 100:.0f}%", loc="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); save(fig, f"05_医院森林图_{e}.png", "只纳入测试集中该终点事件和非事件都不少于 10 例的医院；合并为随机效应估计。")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, facecolor=SURF)
for ax, db in zip(axes, ("mimic", "eicu")):
    s = pd.DataFrame(FIG[db]["sofa"]); s = s[s["终点"].isin([CN[e] for e in ("death_7d", "death_14d", "death_28d", "icu_death")])]; style(ax)
    x = np.arange(len(s)); w = 0.2
    for k, (col, c) in enumerate((("SOFA", "#b9b8b2"), ("XGBoost", BLUE), ("世界模型", ORANGE), ("组合", INK))):
        ax.bar(x + (k - 1.5) * w, s[col], w * 0.9, color=c, label=col if col != "组合" else "XGBoost + 世界模型")
    ax.set_xticks(x); ax.set_xticklabels(s["终点"], fontsize=9.5, color=INK); ax.set_ylim(0.6, 0.97); ax.set_title(DBN[db], loc="left", fontsize=11.5, color=INK)
axes[0].set_ylabel("AUROC", fontsize=9.5, color=INK2); axes[1].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("与前 24 小时 SOFA 评分对比（测试集，死亡终点）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); save(fig, "06_与SOFA对比.png", "纵轴从 0.6 开始。SOFA 的肾脏项只用肌酐（两库一致）。")

ok_explain = all((RUNS / db / "posthoc" / f).exists() for db in ("mimic", "eicu") for f in ("xgb_explain.json", "wm_explain.json"))
if ok_explain:
    EX = {db: {m: json.load(open(RUNS / db / "posthoc" / f"{m}_explain.json")) for m in ("xgb", "wm")} for db in ("mimic", "eicu")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, facecolor=SURF)
    groups = sorted(EX["mimic"]["wm"]["perm_drop"], key=lambda g: -np.nanmean(EX["mimic"]["xgb"]["perm_drop"][g]))
    for ax, db in zip(axes, ("mimic", "eicu")):
        style(ax); y = np.arange(len(groups))[::-1]
        for k, (m, c) in enumerate((("xgb", BLUE), ("wm", ORANGE))):
            v = [np.nanmean(EX[db][m]["perm_drop"][g]) for g in groups]; ax.barh(y + (0.2 if k == 0 else -0.2), v, 0.38, color=c, label=MN[m])
        ax.set_yticks(y); ax.set_yticklabels(groups, fontsize=9.5, color=INK); ax.axvline(0, color=INK2, lw=1)
        ax.set_xlabel("打乱该组变量后 17 个终点平均 AUROC 的下降", fontsize=9, color=INK2); ax.set_title(DBN[db], loc="left", fontsize=11.5, color=INK)
    axes[1].legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.suptitle("各组变量的重要性（测试集，置换法，两种模型可直接比较）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94)); save(fig, "07_变量组重要性.png", "把一组变量在病人之间随机打乱，看预测变差多少；重复 3 次取平均。")
    for e in ("death_28d", "aki_creat"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 7.4), facecolor=SURF)
        for ax, db in zip(axes, ("mimic", "eicu")):
            rows = EX[db]["xgb"]["shap_top"][e][:15][::-1]; style(ax); y = np.arange(len(rows))
            dirn = []
            for r in rows:
                q = [v for v in r["by_quintile"] if v is not None]; dirn.append(np.sign(q[-1] - q[0]) if len(q) >= 2 else 0)
            ax.barh(y, [r["mean_abs"] for r in rows], color=[ORANGE if d > 0 else BLUE if d < 0 else "#b9b8b2" for d in dirn], height=0.7)
            ax.set_yticks(y); ax.set_yticklabels([fname(r["feature"]) for r in rows], fontsize=9, color=INK)
            ax.set_xlabel("平均 |SHAP|（对数几率）", fontsize=9, color=INK2); ax.set_title(DBN[db], loc="left", fontsize=11.5, color=INK)
        axes[1].legend(handles=[Line2D([], [], color=ORANGE, lw=8, label="数值越高风险越高"), Line2D([], [], color=BLUE, lw=8, label="数值越高风险越低")], frameon=False, fontsize=9, loc="lower right")
        fig.suptitle(f"XGBoost 最重要的 15 个特征：{CN[e]}（测试集 TreeSHAP）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0, 0.03, 1, 0.94)); save(fig, f"08_SHAP_{e}.png", "方向按特征值最高五分之一与最低五分之一的平均 SHAP 之差判断。")
    for e in ("death_28d", "aki_creat"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), facecolor=SURF)
        for ax, db in zip(axes, ("mimic", "eicu")):
            t = EX[db]["wm"]["temporal"][e]; G = EX[db]["wm"]["groups"]; H = np.array(t["heat"]).T
            keep = [i for i, g in enumerate(G) if H[i].sum() > 0]; H = H[keep]; im = ax.imshow(H, aspect="auto", cmap="Oranges")
            ax.set_yticks(range(len(keep))); ax.set_yticklabels([G[i] for i in keep], fontsize=9, color=INK)
            ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xticklabels(["第 1 小时", "第 7", "第 13", "第 19", "第 24 小时"], fontsize=8.5, color=INK2)
            ax.set_title(f"{DBN[db]}（逐小时输入占 {100 * H.sum():.0f}%，累计统计 {100 * sum(t['cumulative_by_group']):.0f}%，入科信息 {100 * t['static_share']:.0f}%）", loc="left", fontsize=10, color=INK)
            for s_ in ax.spines.values(): s_.set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        fig.suptitle(f"世界模型在前 24 小时里看重什么：{CN[e]}（梯度 × 输入）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0, 0.03, 1, 0.94)); save(fig, f"09_时间归因_{e}.png", "每个病人的归因总量先归一为 1 再平均；颜色越深表示该小时、该组变量对预测的贡献越大。")
print("图已保存到", FIGD, "；可解释性图", "已画" if ok_explain else "等可解释性分析完成后再画")
