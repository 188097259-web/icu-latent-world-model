from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent; HERE = ROOT / "modeling"
TAB = ROOT / "10_事后分析" / "表格"; FIGD = ROOT / "10_事后分析" / "图"
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
E = len(EVENTS)
CN = {"death_28d": "28 天内住院死亡", "aki_creat": "AKI 1 期及以上", "death_7d": "7 天内住院死亡", "death_14d": "14 天内住院死亡", "icu_death": "ICU 内死亡",
      "aki_creat_s2": "AKI 2 期及以上", "vaso": "开始升压药", "vent": "开始有创通气", "hfnc_niv": "开始高流量或无创通气", "rrt": "开始肾替代治疗", "blood": "输血",
      "care_limit": "转为限制或舒适治疗", "plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
SC = {"x2e": ("MIMIC → eICU", "mimic", "eicu"), "e2x": ("eICU → MIMIC", "eicu", "mimic"), "hosp": ("eICU 按医院", "eicu", "eicu"), "time": ("MIMIC 按年份", "mimic", "mimic")}
DBN = {"mimic": "MIMIC-IV", "eicu": "eICU-CRD"}


def sup(n):
    return "<10" if n < 10 else int(n)

def auc(y, p):
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)

def fmt(v, lo, hi, d=4):
    return f"{v:+.{d}f}（{lo:+.{d}f} ~ {hi:+.{d}f}）"

def pboot(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)) if len(d) else np.nan

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def cal(p, y):
    x = logit(p); a = 0.0
    for _ in range(60):
        mu = expit(a + x); a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
    for _ in range(60):
        mu = expit(X @ w); w += np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - mu))
    return a, w[1]

def logistic_fit(p, y, slope=True):
    x = logit(p)
    if not slope:
        a = 0.0
        for _ in range(60):
            mu = expit(a + x); a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
        return a, 1.0
    X = np.c_[np.ones_like(x), x]; w = np.array([0.0, 1.0])
    for _ in range(60):
        mu = expit(X @ w); w += np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - mu))
    return float(w[0]), float(w[1])

def ece(p, y, bins=10):
    q = np.minimum((rankdata(p, method="ordinal") - 1) * bins // len(p), bins - 1).astype(int)
    pm = np.array([p[q == k].mean() for k in range(bins)]); om = np.array([y[q == k].mean() for k in range(bins)]); nk = np.array([(q == k).sum() for k in range(bins)])
    return float((np.abs(pm - om) * nk).sum() / nk.sum()), pm, om, nk


have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [f for f in ("PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS") if f in have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#1baf7a"

def style(ax):
    ax.set_facecolor(SURF); ax.grid(color=GRID); ax.tick_params(length=0, colors=INK2)
    for s_ in ax.spines.values(): s_.set_visible(False)
