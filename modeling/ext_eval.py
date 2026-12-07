import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent; HERE = ROOT / "modeling"; EXT = HERE / "runs_ext"; INT = HERE / "runs_tune"
TAB = ROOT / "10_事后分析" / "表格"; FIGD = ROOT / "10_事后分析" / "图"
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
E = len(EVENTS)
FAMS = ["xgb", "lgb", "wm", "wm_nodyn", "tcn", "gru", "tf", "lstm", "mlp", "lr", "rf"]
NAME = {"xgb": "XGBoost", "lgb": "LightGBM", "wm": "世界模型", "wm_nodyn": "世界模型（不学推演）", "tcn": "时间卷积网络", "gru": "GRU", "tf": "Transformer",
        "lstm": "LSTM", "mlp": "多层感知机", "lr": "逻辑回归", "rf": "随机森林", "xgb+wm": "XGBoost + 世界模型", "xgb+tcn": "XGBoost + 时间卷积", "xgb+gru": "XGBoost + GRU"}
SC = {"x2e": ("MIMIC → eICU", "mimic", "eicu"), "e2x": ("eICU → MIMIC", "eicu", "mimic"), "hosp": ("eICU 按医院", "eicu", "eicu"), "time": ("MIMIC 按年份", "mimic", "mimic")}
rng = np.random.default_rng(20261117); NB = 2000

def auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def rk(p): return rankdata(p) / len(p)
def comb(a, b): return np.stack([(rk(a[:, j]) + rk(b[:, j])) / 2 for j in range(E)], 1)
def ci(x): x = x[np.isfinite(x)]; return np.percentile(x, 2.5), np.percentile(x, 97.5)
def fmt(v, lo, hi): return f"{v:+.4f}（{lo:+.4f} ~ {hi:+.4f}）"
def pboot(d):
    d = d[np.isfinite(d)]; return max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def cal(p, y):
    x = logit(p); a = 0.0
    for _ in range(60): mu = expit(a + x); a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
    for _ in range(60): mu = expit(X @ w); w += np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - mu))
    return a, w[1]

def ok_events(Y):
    return [j for j in range(E) if (Y[:, j] == 1).sum() >= 10 and (Y[:, j] == 0).sum() >= 10]

def _prep(v, y):
    o = np.argsort(v, kind="mergesort"); vs = v[o]
    return o, y[o], np.r_[0, np.where(vs[1:] != vs[:-1])[0] + 1]
def _wauc(W, o, ys, starts):
    w = W[:, o]; Np = np.add.reduceat(w * ys, starts, axis=1); Nn = np.add.reduceat(w * ~ys, starts, axis=1)
    num = (Np * (np.cumsum(Nn, 1) - 0.5 * Nn)).sum(1); den = Np.sum(1) * Nn.sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

def mean_auc_boot(Y, preds, chunk=250):
    J = ok_events(Y); n = len(Y); seed = int(rng.integers(1 << 31)); r = np.random.default_rng(seed)
    prep = {}
    for j in J:
        ok = np.where(Y[:, j] >= 0)[0]; yj = Y[ok, j] == 1
        for m, p in preds.items():
            o, ys, st = _prep(p[ok, j], yj); prep[(m, j)] = (ok[o], ys, st)
    pt = {m: float(np.mean([_wauc(np.ones((1, n)), *prep[(m, j)])[0] for j in J])) for m in preds}
    bs = {m: np.empty(NB) for m in preds}; BJ.clear(); BJ.update({m: np.empty((NB, len(J))) for m in preds})
    for c0 in range(0, NB, chunk):
        c = min(chunk, NB - c0); s = r.integers(0, n, (c, n))
        W = np.bincount((s + np.arange(c)[:, None] * n).ravel(), minlength=c * n).reshape(c, n).astype(np.float64)
        for m in preds:
            BJ[m][c0:c0 + c] = np.stack([_wauc(W, *prep[(m, j)]) for j in J], 1); bs[m][c0:c0 + c] = np.nanmean(BJ[m][c0:c0 + c], 1)
    return pt, bs, J
BJ = {}

have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [f for f in ("PingFang SC", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS") if f in have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#1baf7a"

rows_all, h1_rows, h2_rows, cal_rows, fig, SETBS, ep_rows = [], [], [], [], {}, {}, []
con = duckdb.connect()
for sc, (title, src, tgt) in SC.items():
    T = EXT / sc / "test"
    if not all((T / f"pred_{f}.npy").exists() for f in FAMS):
        print(f"{title}：还没跑完，跳过"); continue
    Y = np.load(T / "ytest.npy").astype(int); db = np.load(T / "test_db.npy"); sid = np.load(T / "test_stay_id.npy")
    P = {f: np.load(T / f"pred_{f}.npy").astype("float64") for f in FAMS}
    P["wm3"] = np.mean([np.load(T / f"pred_wm_s{s}.npy") for s in (0, 1, 2)], 0).astype("float64")
    sets = {"外部": db == tgt} if sc in ("x2e", "e2x") else {"外部": np.ones(len(Y), bool)}
    if sc in ("x2e", "e2x"): sets["内部对照（源库测试集）"] = db == src
    if sc == "time":
        yr = con.execute(f"select stay_id, stay_year_lo from read_parquet('{ROOT / '01_数据' / 'mimic' / 'static.parquet'}')").df().set_index("stay_id").loc[sid, "stay_year_lo"].to_numpy()
        sets["外部（排除 2020 年及以后）"] = yr < 2020
    for setname, m in sets.items():
        Ys = Y[m]; Ps = {k: v[m] for k, v in P.items()}
        for a, b in (("xgb", "wm"), ("xgb", "tcn"), ("xgb", "gru")): Ps[f"{a}+{b}"] = comb(Ps[a], Ps[b])
        show = [k for k in Ps if k != "wm3"]
        pt, bs, J = mean_auc_boot(Ys, {k: Ps[k] for k in show + ["wm3"]}); SETBS[(sc, setname)] = (pt, bs)
        ap = {k: [average_precision_score(Ys[Ys[:, j] >= 0, j] == 1, Ps[k][Ys[:, j] >= 0, j]) for j in J] for k in show}
        for jj, j in enumerate(J):
            okj = Ys[:, j] >= 0; ne = int((Ys[okj, j] == 1).sum())
            for k in show:
                rr = {"场景": title, "评估人群": setname, "终点": EVENTS[j], "发生例数": ne if ne >= 10 else "<10", "模型": NAME[k],
                      "AUROC": auc(Ys[okj, j] == 1, Ps[k][okj, j]), "AUPRC": ap[k][jj], "发生率": float((Ys[okj, j] == 1).mean())}
                if k != "xgb":
                    dd = BJ[k][:, jj] - BJ["xgb"][:, jj]; rr["减 XGBoost"] = rr["AUROC"] - auc(Ys[okj, j] == 1, Ps["xgb"][okj, j]); rr["下限"], rr["上限"] = ci(dd)
                ep_rows.append(rr)
        for k in show:
            r = {"场景": title, "评估人群": setname, "人数": int(m.sum()), "纳入终点数": len(J), "模型": NAME[k], "平均 AUROC": pt[k], "下限": ci(bs[k])[0], "上限": ci(bs[k])[1],
                 "平均 AUPRC": float(np.mean(ap[k])),
                 "28 天死亡 AUROC": auc(Ys[Ys[:, 0] >= 0, 0] == 1, Ps[k][Ys[:, 0] >= 0, 0]), "AKI AUROC": auc(Ys[Ys[:, 1] >= 0, 1] == 1, Ps[k][Ys[:, 1] >= 0, 1])}
            if k != "xgb": r["减 XGBoost"] = fmt(pt[k] - pt["xgb"], *ci(bs[k] - bs["xgb"])); r["_d"], r["_lo"], r["_hi"] = pt[k] - pt["xgb"], *ci(bs[k] - bs["xgb"])
            rows_all.append(r)
        d2_ = bs["wm3"] - bs["wm_nodyn"]
        h2_rows.append({"场景": title, "评估人群": setname, "学推演（3 个种子）": pt["wm3"], "不学推演（3 个种子）": pt["wm_nodyn"], "差值": fmt(pt["wm3"] - pt["wm_nodyn"], *ci(d2_)),
                        "p 值": pboot(d2_), "_d": pt["wm3"] - pt["wm_nodyn"], "_lo": ci(d2_)[0], "_hi": ci(d2_)[1]})
        if setname == "外部":
            for k in ("xgb", "wm", "xgb+wm"):
                pp = Ps[k] if k != "xgb+wm" else (Ps["xgb"] + Ps["wm"]) / 2
                for j in (0, 1):
                    okj = Ys[:, j] >= 0; a_, b_ = cal(pp[okj, j], (Ys[okj, j] == 1).astype(float))
                    cal_rows.append({"场景": title, "模型": NAME[k], "终点": ["28 天内住院死亡", "AKI 1 期及以上"][j], "校准截距": a_, "校准斜率": b_,
                                     "平均预测": float(pp[okj, j].mean()), "实际发生率": float((Ys[okj, j] == 1).mean())})
            fig[title] = {k: (pt[k], *ci(bs[k])) for k in show}
    if sc in ("x2e", "e2x"):
        m = db == tgt; Ys = Y[m]; Yi = np.load(INT / tgt / "test" / "ytest.npy").astype(int)
        ev = pd.read_parquet(ROOT / "08_事件标签" / f"{tgt}_events.parquet").sort_values("stay_id"); ev = ev[(ev.seq_end_hour >= 24) & (ev.split_main == "test")]
        assert (Yi == Ys).all() and (ev.stay_id.to_numpy() == sid[m]).all(), "外部病人和目标库测试集对不上"
        PI = {f: np.load(INT / tgt / "test" / f"pred_{f}.npy").astype("float64") for f in FAMS}
        pp_, bb_, _ = mean_auc_boot(Ys, {**{"e_" + f: P[f][m] for f in FAMS}, **{"i_" + f: PI[f] for f in FAMS}})
        pe = {f: pp_["e_" + f] for f in FAMS}; pi = {f: pp_["i_" + f] for f in FAMS}
        drop = {f: bb_["e_" + f] - bb_["i_" + f] for f in FAMS}
        b_int, b_ext = SETBS[(sc, "内部对照（源库测试集）")], SETBS[(sc, "外部")]
        for f in FAMS:
            d1 = b_ext[1][f] - b_int[1][f]; d1x = d1 - (b_ext[1]["xgb"] - b_int[1]["xgb"])
            h1_rows.append({"场景": title, "模型": NAME[f],
                            "口径二 外部（源库训练）": pe[f], "口径二 内部（目标库自己训练）": pi[f], "口径二 迁移损失": fmt(pe[f] - pi[f], *ci(drop[f])),
                            "口径二 减 XGBoost 的迁移损失（H1 主检验）": "" if f == "xgb" else fmt((pe[f] - pi[f]) - (pe["xgb"] - pi["xgb"]), *ci(drop[f] - drop["xgb"])),
                            "口径一 源库测试集": b_int[0][f], "口径一 目标库测试集": b_ext[0][f], "口径一 迁移损失": fmt(b_ext[0][f] - b_int[0][f], *ci(d1)),
                            "口径一 减 XGBoost 的迁移损失": "" if f == "xgb" else fmt((b_ext[0][f] - b_int[0][f]) - (b_ext[0]["xgb"] - b_int[0]["xgb"]), *ci(d1x)),
                            "_d": pe[f] - pi[f], "_lo": ci(drop[f])[0], "_hi": ci(drop[f])[1]})
    print(f"{title}：完成", flush=True)

for db_, nm_ in (("mimic", "MIMIC 库内"), ("eicu", "eICU 库内")):
    TT = INT / db_ / "test"
    if not all((TT / f).exists() for f in ("ytest.npy", "pred_wm_nodyn.npy", "pred_wm_s2.npy")): continue
    Yi = np.load(TT / "ytest.npy").astype(int)
    pi_, bi_, _ = mean_auc_boot(Yi, {"wm3": np.mean([np.load(TT / f"pred_wm_s{s}.npy") for s in (0, 1, 2)], 0).astype("float64"),
                                     "wm_nodyn": np.load(TT / "pred_wm_nodyn.npy").astype("float64")})
    d2_ = bi_["wm3"] - bi_["wm_nodyn"]
    h2_rows.append({"场景": nm_, "评估人群": "主分析测试集（库内，参照）", "学推演（3 个种子）": pi_["wm3"], "不学推演（3 个种子）": pi_["wm_nodyn"],
                    "差值": fmt(pi_["wm3"] - pi_["wm_nodyn"], *ci(d2_)), "p 值": pboot(d2_), "_d": pi_["wm3"] - pi_["wm_nodyn"], "_lo": ci(d2_)[0], "_hi": ci(d2_)[1]})

if rows_all:
    ra = pd.DataFrame(rows_all); ra.drop(columns=[c for c in ra.columns if c.startswith("_")]).round(4).to_csv(TAB / "外部验证_各模型.csv", index=False, encoding="utf-8-sig")
    h2 = pd.DataFrame(h2_rows); ext_ = (h2["评估人群"] == "外部").to_numpy()
    h2["Holm 校正后 p（4 个外部场景）"] = ""
    if ext_.sum() > 1: h2.loc[ext_, "Holm 校正后 p（4 个外部场景）"] = [f"{v:.4f}" for v in holm(h2.loc[ext_, "p 值"])]
    h2["p 值"] = [f"{v:.4f}" if v > 1 / NB else f"<{1 / NB * 2:.3f}" for v in h2["p 值"]]
    h2.drop(columns=[c for c in h2.columns if c.startswith("_")]).round(4).to_csv(TAB / "外部验证_H2_学推演对不学推演.csv", index=False, encoding="utf-8-sig")
    short = {"外部": "外部", "外部（排除 2020 年及以后）": "外部，排除 2020 年后入院", "内部对照（源库测试集）": "源库测试集", "主分析测试集（库内，参照）": "主分析测试集"}
    lab = [f"{r['场景']} · {short.get(r['评估人群'], r['评估人群'])}" for _, r in h2.iterrows()]
    isext = h2["评估人群"].str.startswith("外部").to_numpy()
    order_ = list(np.flatnonzero(isext)) + list(np.flatnonzero(~isext)); y = np.arange(len(order_))[::-1]
    f_, ax = plt.subplots(figsize=(9.6, 0.52 * len(order_) + 1.9), facecolor=SURF); ax.set_facecolor(SURF)
    for yy, i in zip(y, order_):
        c = ORANGE if isext[i] else INK2
        ax.plot([h2_rows[i]["_lo"], h2_rows[i]["_hi"]], [yy, yy], color=c, lw=2.2); ax.plot(h2_rows[i]["_d"], yy, "o", color=c, ms=7)
    ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3))); ax.set_yticks(y); ax.set_yticklabels([lab[i] for i in order_], fontsize=9.5, color=INK)
    ax.grid(axis="x", color=GRID); ax.tick_params(length=0, colors=INK2)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_xlabel("学推演 减 不学推演：17 个终点平均 AUROC 差（95% 区间，配对自助法；各 3 个种子）", fontsize=9, color=INK2)
    f_.suptitle("世界模型学推演的作用：库内几乎为零，换到训练时没见过的人群时为正", fontsize=12.5, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.text(0.012, 0.012, "橙色：外部人群（事先指定的 H2）；灰色：库内测试集（参照）。两组模型的结构、设置、种子完全相同，唯一差别是训练时有没有推演损失。", fontsize=8, color=INK2)
    f_.tight_layout(rect=(0, 0.04, 1, 0.94)); f_.savefig(FIGD / "13_外部验证_学推演的作用.png", dpi=180, facecolor=SURF); plt.close(f_)
    pd.DataFrame(cal_rows).round(4).to_csv(TAB / "外部验证_校准.csv", index=False, encoding="utf-8-sig")
    epd = pd.DataFrame(ep_rows); epd.round(4).to_csv(TAB / "外部验证_各终点.csv", index=False, encoding="utf-8-sig")
    cn = {"death_28d": "28 天死亡", "aki_creat": "AKI 1 期+", "death_7d": "7 天死亡", "death_14d": "14 天死亡", "icu_death": "ICU 死亡", "aki_creat_s2": "AKI 2 期+",
          "vaso": "升压药", "vent": "有创通气", "hfnc_niv": "高流量 / 无创", "rrt": "肾替代", "blood": "输血", "care_limit": "限制治疗", "plt_lt100": "血小板 <100",
          "k_ge6": "血钾 ≥6", "bili_ge2": "胆红素 ≥2", "glucose_lt54": "血糖 <54", "ph_lt720": "pH <7.20"}
    scs = list(dict.fromkeys(epd["场景"]))
    f_, axes = plt.subplots(len(scs), 2, figsize=(12.5, 6.6 * len(scs)), sharex=True, facecolor=SURF, squeeze=False)
    for i, s in enumerate(scs):
        for jx, k in enumerate(("wm", "xgb+wm")):
            ax = axes[i, jx]; ax.set_facecolor(SURF); g = epd[(epd["场景"] == s) & (epd["模型"] == NAME[k])]
            evs = [e for e in EVENTS if e in set(g["终点"])]; y = np.arange(len(evs))[::-1]
            for setname, c, dy in (("外部", ORANGE, 0.17), ("内部对照（源库测试集）", INK2, -0.17)):
                gg = g[g["评估人群"] == setname].set_index("终点")
                if not len(gg): continue
                for yy, e in zip(y, evs):
                    if e in gg.index:
                        ax.plot([gg.loc[e, "下限"], gg.loc[e, "上限"]], [yy + dy] * 2, color=c, lw=1.8); ax.plot(gg.loc[e, "减 XGBoost"], yy + dy, "o", color=c, ms=5,
                                                                                                  label=("外部" if setname == "外部" else "内部对照") if e == evs[0] else None)
            ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3))); ax.set_yticks(y); ax.set_yticklabels([cn[e] for e in evs], fontsize=9.5, color=INK)
            ax.set_title(f"{s}：{NAME[k]} 减 XGBoost", loc="left", fontsize=11, color=INK); ax.grid(axis="x", color=GRID); ax.tick_params(length=0, colors=INK2)
            for s_ in ax.spines.values(): s_.set_visible(False)
            if i == len(scs) - 1: ax.set_xlabel("AUROC 差值（95% 区间，配对自助法）", fontsize=9, color=INK2)
            if i == 0 and jx == 0: ax.legend(frameon=False, fontsize=9, loc="lower left")
    f_.suptitle("外部验证：各终点和 XGBoost 的差别", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.tight_layout(rect=(0, 0, 1, 0.97)); f_.savefig(FIGD / "12_外部验证_各终点.png", dpi=170, facecolor=SURF); plt.close(f_)
    if h1_rows:
        h1 = pd.DataFrame(h1_rows); h1.drop(columns=[c for c in h1.columns if c.startswith("_")]).round(4).to_csv(TAB / "外部验证_H1_迁移损失.csv", index=False, encoding="utf-8-sig")
    order = ["xgb+wm", "xgb+tcn", "xgb+gru", "wm", "wm_nodyn", "tcn", "gru", "tf", "lstm", "mlp", "xgb", "lgb", "rf", "lr"]
    col = lambda k: INK if "+" in k else ORANGE if k.startswith("wm") else BLUE if k in ("xgb", "lgb", "rf", "lr") else AQUA
    n = len(fig); f_, axes = plt.subplots(1, n, figsize=(4.6 * n, 6.8), sharey=True, facecolor=SURF); axes = np.atleast_1d(axes)
    for ax, (ttl, v) in zip(axes, fig.items()):
        ax.set_facecolor(SURF); y = np.arange(len(order))[::-1]
        for yy, k in zip(y, order):
            ax.plot([v[k][1], v[k][2]], [yy, yy], color=col(k), lw=2); ax.plot(v[k][0], yy, "o", color=col(k), ms=6)
        ax.axvline(v["xgb"][0], color=INK2, lw=1, ls=(0, (4, 3))); ax.set_title(ttl, loc="left", fontsize=11.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([NAME[k] for k in order], fontsize=9.5, color=INK); ax.grid(axis="x", color=GRID); ax.tick_params(length=0, colors=INK2, labelsize=8.5)
        for s_ in ax.spines.values(): s_.set_visible(False)
        ax.set_xlabel("17 个终点平均 AUROC（95% 区间）", fontsize=9, color=INK2)
    f_.suptitle("外部验证：训练时没见过的人群上的表现", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
    f_.text(0.012, 0.012, "虚线为 XGBoost。设置全部沿用源库主分析选定的那一组，没有在外部数据上调参。", fontsize=8.5, color=INK2)
    f_.tight_layout(rect=(0, 0.03, 1, 0.94)); f_.savefig(FIGD / "10_外部验证_各场景.png", dpi=180, facecolor=SURF); plt.close(f_)
    if h1_rows:
        h1 = pd.DataFrame(h1_rows); scs = list(dict.fromkeys(h1["场景"]))
        f_, axes = plt.subplots(1, len(scs), figsize=(6.2 * len(scs), 5.6), sharey=True, facecolor=SURF); axes = np.atleast_1d(axes)
        for ax, s in zip(axes, scs):
            g = h1[h1["场景"] == s].set_index("模型").loc[[NAME[k] for k in FAMS]]; y = np.arange(len(g))[::-1]; ax.set_facecolor(SURF)
            for yy, (nm, r) in zip(y, g.iterrows()):
                c = ORANGE if nm.startswith("世界模型") else BLUE if nm in ("XGBoost", "LightGBM", "随机森林", "逻辑回归") else AQUA
                ax.plot([r["_lo"], r["_hi"]], [yy, yy], color=c, lw=2); ax.plot(r["_d"], yy, "o", color=c, ms=6)
            ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3))); ax.set_yticks(y); ax.set_yticklabels(g.index, fontsize=9.5, color=INK)
            ax.set_title(f"{s}：外部模型 减 目标库自己训练的模型", loc="left", fontsize=11, color=INK); ax.grid(axis="x", color=GRID); ax.tick_params(length=0, colors=INK2)
            for s_ in ax.spines.values(): s_.set_visible(False)
            ax.set_xlabel("17 个终点平均 AUROC 的迁移损失（95% 区间）", fontsize=9, color=INK2)
        f_.suptitle("跨库迁移损失（同一批目标库测试病人）", fontsize=14, color=INK, x=0.012, ha="left", fontweight="bold")
        f_.text(0.012, 0.012, "越接近 0 说明换库后损失越小。\n目标库自己训练的模型用的是完整输入，所以损失里也包含跨库统一输入带来的信息损失。", fontsize=8.5, color=INK2)
        f_.tight_layout(rect=(0, 0.06, 1, 0.94)); f_.savefig(FIGD / "11_外部验证_迁移损失.png", dpi=180, facecolor=SURF); plt.close(f_)
    print("已保存表格和图")
