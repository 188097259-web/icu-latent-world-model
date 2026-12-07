import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent; RUNS = HERE / "runs_tune"
TEST = os.environ.get("SPLIT") == "test"; SUB, YF, NAME = ("test", "test/ytest.npy", "测试集") if TEST else ("final", "yval.npy", "验证集")
OUT = HERE.parent / "09_图表" / ("事件预测_测试集" if TEST else "事件预测_完整版"); OUT.mkdir(parents=True, exist_ok=True)
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [f for f in ("PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti", "Songti SC", "Arial Unicode MS") if f in have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
CN = {"death_28d": "28 天内住院死亡", "aki_creat": "急性肾损伤 1 期及以上（肌酐标准）", "death_7d": "7 天内住院死亡", "death_14d": "14 天内住院死亡",
      "icu_death": "ICU 内死亡", "aki_creat_s2": "急性肾损伤 2 期及以上（肌酐标准）", "vaso": "开始使用升压药", "vent": "开始有创机械通气",
      "hfnc_niv": "开始高流量或无创通气", "rrt": "开始肾替代治疗", "blood": "输血", "care_limit": "转为限制治疗或舒适治疗",
      "plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MODELS = [("xgb+wm", "XGBoost + 世界模型", "combo"), ("xgb+tcn", "XGBoost + 时间卷积", "combo"), ("xgb+gru", "XGBoost + GRU", "combo"),
          ("wm", "世界模型", "wm"), ("wm_nodyn", "世界模型（不学推演）", "wm"),
          ("tcn", "时间卷积网络", "nn"), ("gru", "GRU", "nn"), ("tf", "Transformer", "nn"), ("lstm", "LSTM", "nn"), ("mlp", "多层感知机", "nn"),
          ("xgb", "XGBoost", "ml"), ("lgb", "LightGBM", "ml"), ("rf", "随机森林", "ml"), ("lr", "逻辑回归", "ml")]
STYLE = {"combo": (INK, "D", "组合（两个模型合用）"), "wm": (ORANGE, "o", "世界模型"), "nn": (AQUA, "o", "其他神经网络"), "ml": (BLUE, "o", "传统机器学习")}
NB = 500

def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def rank01(p): return rankdata(p) / len(p)

def load(db):
    Y = np.load(RUNS / db / YF); P = {f.stem[5:]: np.load(f).astype("float64") for f in (RUNS / db / SUB).glob("pred_*.npy") if "_s" not in f.stem[5:]}
    for a, b in (("xgb", "wm"), ("xgb", "tcn"), ("xgb", "gru")):
        P[f"{a}+{b}"] = np.stack([(rank01(P[a][:, j]) + rank01(P[b][:, j])) / 2 for j in range(len(EVENTS))], 1)
    rng = np.random.default_rng(0); rows = []
    for j, e in enumerate(EVENTS):
        m = Y[:, j] >= 0; y = Y[m, j] == 1; n = int(m.sum()); idx = [rng.integers(0, n, n) for _ in range(NB)]
        for key, name, grp in MODELS:
            p = P[key][m, j]; bs = [auc(y[i], p[i]) for i in idx if 0 < y[i].sum() < n]
            lo, hi = np.percentile(bs, [2.5, 97.5]); rows.append(dict(db=db, event=e, key=key, model=name, group=grp, auroc=auc(y, p), lo=lo, hi=hi, n=n, pos=int(y.sum())))
    return pd.DataFrame(rows)

R = pd.concat([load("mimic"), load("eicu")]); R.to_csv(OUT / "各终点各模型AUROC及区间.csv", index=False, encoding="utf-8-sig")
DBN = {"mimic": "MIMIC-IV", "eicu": "eICU"}

for k, e in enumerate(EVENTS, 1):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), sharey=True, facecolor=SURF)
    for ax, db in zip(axes, ("mimic", "eicu")):
        r = R[(R.db == db) & (R.event == e)].set_index("key").loc[[m[0] for m in MODELS]]; ypos = np.arange(len(r))[::-1]
        ref = r.loc["xgb", "auroc"]; pad = (r.hi.max() - r.lo.min()) * 0.04
        ax.set_facecolor(SURF); ax.axvline(ref, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(ref, len(r) - 0.35, "XGBoost", color=INK2, fontsize=8.5, ha="center", va="bottom")
        for y_, (_, row) in zip(ypos, r.iterrows()):
            c, mk, _ = STYLE[row.group]
            ax.plot([row.lo, row.hi], [y_, y_], color=c, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(row.auroc, y_, mk, color=c, ms=8, mec=SURF, mew=1.5, zorder=3)
            ax.text(r.hi.max() + pad * 1.5, y_, f"{row.auroc:.3f}", color=INK, fontsize=9.5, va="center", ha="left")
        for b in (2.5, 4.5, 9.5):
            ax.axhline(len(r) - 1 - b, color=GRID, lw=1)
        ax.set_xlim(r.lo.min() - pad, r.hi.max() + pad * 6); ax.set_ylim(-0.7, len(r) - 0.1)
        ax.set_yticks(ypos); ax.set_yticklabels(r.model, fontsize=10.5, color=INK)
        ax.tick_params(axis="x", colors=INK2, labelsize=9); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_xlabel("AUROC（越大越好；线段是 95% 区间）", fontsize=9.5, color=INK2)
        ax.set_title(f"{DBN[db]}　可评估 {r.n.iloc[0]:,} 例，发生 {r.pos.iloc[0]:,} 例", fontsize=11, color=INK, loc="left", pad=10)
    fig.suptitle(CN[e], fontsize=15, color=INK, x=0.012, ha="left", y=0.985, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=STYLE[g][0], marker=STYLE[g][1], lw=2, ms=7, label=STYLE[g][2]) for g in ("combo", "wm", "nn", "ml")],
               loc="upper right", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.995, 0.995), labelcolor=INK2)
    fig.text(0.012, 0.012, NAME + "结果。每个模型都经过 20 组随机搜索，取最好的设置换 5 个随机种子合并（不学推演的对照为 3 个）。虚线是 XGBoost 的位置。", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(OUT / f"{k:02d}_{e}.png", dpi=180, facecolor=SURF); plt.close(fig)

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
cmap = LinearSegmentedColormap.from_list("div", [ORANGE, "#e9e8e4", BLUE])
show = [m for m in MODELS if m[0] != "xgb"]
fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), sharey=True, facecolor=SURF)
for ax, db in zip(axes, ("mimic", "eicu")):
    r = R[R.db == db].pivot(index="event", columns="key", values="auroc").loc[EVENTS]
    Dm = np.stack([r[m[0]] - r["xgb"] for m in show], 1)
    ax.imshow(Dm, cmap=cmap, norm=TwoSlopeNorm(0, -0.04, 0.04), aspect="auto")
    for i in range(Dm.shape[0]):
        for j in range(Dm.shape[1]):
            ax.text(j, i, f"{Dm[i, j]*100:+.1f}", ha="center", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(show))); ax.set_xticklabels([m[1] for m in show], rotation=40, ha="right", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(EVENTS))); ax.set_yticklabels([CN[e] for e in EVENTS], fontsize=10, color=INK)
    ax.set_xticks(np.arange(-.5, len(show)), minor=True); ax.set_yticks(np.arange(-.5, len(EVENTS)), minor=True)
    ax.grid(which="minor", color=SURF, lw=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(DBN[db], fontsize=12, color=INK, loc="left", pad=8)
fig.suptitle("各模型的 AUROC 减 XGBoost（单位：0.01）", fontsize=15, color=INK, x=0.012, ha="left", y=0.985, fontweight="bold")
fig.text(0.012, 0.012, "蓝色 = 比 XGBoost 高，橙色 = 比 XGBoost 低，灰色 = 相同。" + NAME + "结果，未做显著性标注；每格的区间见各终点的单图。", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(OUT / "00_总览_与XGBoost的差.png", dpi=180, facecolor=SURF); plt.close(fig)
print("已保存", len(list(OUT.glob("*.png"))), "张图到", OUT)
