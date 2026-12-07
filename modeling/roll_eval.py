import numpy as np
import pandas as pd

from post_common import (EVENTS, CN, DBN, HERE, ROOT, TAB, FIGD, auc, ci, fmt, pboot, holm, sup, plt, SURF, INK, INK2, GRID, BLUE, ORANGE, AQUA, style)

NB = 1000; SEED = 20261118
MODELS = {"xgb": "XGBoost", "wm": "世界模型", "tcn": "时间卷积网络", "xgb+wm": "XGBoost + 世界模型", "xgb+tcn": "XGBoost + 时间卷积网络"}
COL = {"xgb": BLUE, "wm": ORANGE, "tcn": INK2, "xgb+wm": "#b5451b", "xgb+tcn": AQUA}
PRIMARY = ["aki_creat", "icu_death"]; TAU = [24, 36, 48, 72, 96, 120, 144]
ONSET = {"aki_creat": "aki1_hour", "icu_death": "death_hour", "vaso": "vaso_hour", "vent": "vent_hour", "rrt": "rrt_hour"}


def per_stay(p, thr, S):
    a = p >= thr; prev = np.r_[False, a[:-1]] & ~S["newst"]; onset = a & ~prev
    fa = onset & ~S["true_win"]
    n = S["nst"]; sid = S["sidx"]
    nfa = np.bincount(sid, fa, n); nal = np.bincount(sid, a, n)
    det = np.bincount(sid, a & S["sens_win"], n) > 0
    early = a & S["before6"]; hfirst = np.full(n, np.nan)
    ii = np.flatnonzero(early); o = np.unique(sid[ii], return_index=True); hfirst[o[0]] = S["h"][ii[o[1]]]
    lead = S["on_st"] - hfirst
    nfa_lo = np.bincount(sid, fa & (S["h"] <= 95), n); nfa_hi = np.bincount(sid, fa & (S["h"] >= 96), n)
    return dict(nfa=nfa, nal=nal, det=det, lead=lead, nfa_lo=nfa_lo, nfa_hi=nfa_hi)


def prepare(idx, split, c, ev_tab, EVENTS_ROLL):
    m0 = (idx["split"] == split); ev = idx["ev"][:, c]; sid_all = idx["stay_id"]
    first = np.r_[True, sid_all[1:] != sid_all[:-1]]
    elig_stay = set(sid_all[m0 & first & (ev >= 0)])
    m = m0 & (ev >= 0) & np.isin(sid_all, list(elig_stay))
    sid = sid_all[m]; h = idx["hour"][m].astype(float)
    us, sidx = np.unique(sid, return_inverse=True)
    lab0 = pd.Series(ev[m0 & first], index=sid_all[m0 & first]).loc[us].to_numpy()
    on = ev_tab.loc[us, ONSET[EVENTS_ROLL[c]]].to_numpy(dtype=float); on = np.where(lab0 == 1, on, np.inf)
    on_r = on[sidx]; dt = on_r - h
    sens_ev = (lab0 == 1) & (on >= 30) & (on < 168)
    S = dict(m=m, h=h, sidx=sidx, nst=len(us), newst=np.r_[True, sidx[1:] != sidx[:-1]], true_win=(dt > 0) & (dt <= 48),
             sens_win=(dt >= 6) & (dt <= 48) & sens_ev[sidx], before6=(dt >= 6) & sens_ev[sidx], on_st=on, sens_ev=sens_ev, nrows=np.bincount(sidx, minlength=len(us)),
             nrows_lo=np.bincount(sidx, h <= 95, len(us)), nrows_hi=np.bincount(sidx, h >= 96, len(us)), lab0=lab0, ev=ev[m])
    return S


def thresholds(p, S):
    mx = np.full(S["nst"], -np.inf); np.maximum.at(mx, S["sidx"][S["sens_win"]], p[S["sens_win"]])
    return {"灵敏度 80%": float(np.quantile(mx[S["sens_ev"]], 0.20)), "报警负担 10%": float(np.quantile(p, 0.90))}


def summary(ps, S):
    se = S["sens_ev"]; bd = S["nrows"].sum() / 24
    lead = ps["lead"][se & ps["det"] & np.isfinite(ps["lead"])]
    return {"事件数（30–168 小时）": sup(int(se.sum())), "监测床日": round(bd, 1), "事件灵敏度": ps["det"][se].mean(),
            "每床每天误报": ps["nfa"].sum() / bd, "报警负担": ps["nal"].sum() / S["nrows"].sum(),
            "首次报警提前量中位数（小时）": float(np.median(lead)) if len(lead) >= 10 else None,
            "提前量 P25": float(np.percentile(lead, 25)) if len(lead) >= 10 else None, "提前量 P75": float(np.percentile(lead, 75)) if len(lead) >= 10 else None,
            "每床每天误报（24–96 小时）": ps["nfa_lo"].sum() / (S["nrows_lo"].sum() / 24),
            "每床每天误报（96–168 小时）": ps["nfa_hi"].sum() / max(S["nrows_hi"].sum() / 24, 1e-9),
            "事件灵敏度（事件在 96 小时及以前）": ps["det"][se & (S["on_st"] <= 96)].mean(), "事件灵敏度（事件在 96 小时以后）": ps["det"][se & (S["on_st"] > 96)].mean() if (se & (S["on_st"] > 96)).sum() >= 10 else None}


def boot_rates(PS, S, W):
    rows = W @ S["nrows"] / 24; se = S["sens_ev"].astype(float); nse = W @ se
    return {k: (W @ v["nfa"] / rows, (W @ (v["det"] * se)) / np.maximum(nse, 1)) for k, v in PS.items()}


rows_all, r1, auc_rows, fig = [], [], {}, {}
for db in ("mimic", "eicu"):
    R = HERE / "runs_roll" / db
    idx = dict(np.load(R / "roll_index.npz", allow_pickle=True)); EVENTS_ROLL = list(idx["events"])
    P = {f: np.load(R / f"roll_{f}.npy").astype("float64") for f in ("xgb", "wm", "tcn")}
    P["xgb+wm"] = (P["xgb"] + P["wm"]) / 2; P["xgb+tcn"] = (P["xgb"] + P["tcn"]) / 2
    ev_tab = pd.read_parquet(ROOT / "08_事件标签" / f"{db}_events.parquet").set_index("stay_id")
    rng = np.random.default_rng(SEED); arows = []
    for c, e in enumerate(EVENTS_ROLL):
        Sv, St = prepare(idx, "val", c, ev_tab, EVENTS_ROLL), prepare(idx, "test", c, ev_tab, EVENTS_ROLL)
        W = None
        for rule in ("灵敏度 80%", "报警负担 10%"):
            PS, SM = {}, {}
            for k in MODELS:
                thr = thresholds(P[k][Sv["m"], c], Sv)[rule]; PS[k] = per_stay(P[k][St["m"], c], thr, St); SM[k] = {"阈值（验证集定）": thr, **summary(PS[k], St)}
            if W is None:
                s = rng.integers(0, St["nst"], (NB, St["nst"])); W = np.zeros((NB, St["nst"])); np.add.at(W, (np.repeat(np.arange(NB), St["nst"]), s.ravel()), 1)
            BR = boot_rates(PS, St, W)
            for k in MODELS:
                r = {"库": DBN[db], "终点": CN[e], "主要终点": "是" if e in PRIMARY else "否", "阈值规则": rule, "模型": MODELS[k], "监测病人": int(St["nst"]), **SM[k],
                     "每床每天误报 95% 区间": "{:.3f} ~ {:.3f}".format(*ci(BR[k][0])), "事件灵敏度 95% 区间": "{:.3f} ~ {:.3f}".format(*ci(BR[k][1]))}
                if k != "xgb":
                    d_fa, d_se = BR[k][0] - BR["xgb"][0], BR[k][1] - BR["xgb"][1]
                    r["每床每天误报 减 XGBoost"] = fmt(SM[k]["每床每天误报"] - SM["xgb"]["每床每天误报"], *ci(d_fa), d=3); r["误报差 p 值"] = pboot(d_fa)
                    r["灵敏度 减 XGBoost"] = fmt(SM[k]["事件灵敏度"] - SM["xgb"]["事件灵敏度"], *ci(d_se), d=3)
                    if rule == "灵敏度 80%" and k == "wm" and e in PRIMARY:
                        r1.append({"库": DBN[db], "终点": CN[e], "世界模型 每床每天误报": SM["wm"]["每床每天误报"], "XGBoost 每床每天误报": SM["xgb"]["每床每天误报"],
                                   "差（世界模型 − XGBoost）": r["每床每天误报 减 XGBoost"], "p 值": pboot(d_fa)})
                rows_all.append(r)
                if rule == "灵敏度 80%" and e in PRIMARY:
                    fig.setdefault((db, e), {})[k] = (SM[k]["每床每天误报"], *ci(BR[k][0]), SM[k]["事件灵敏度"], SM[k]["首次报警提前量中位数（小时）"])
        tm = idx["split"] == "test"
        for tau in TAU:
            m = tm & (idx["hour"] == tau - 1) & (idx["ev"][:, c] >= 0); y = idx["ev"][m, c] == 1
            if y.sum() < 10 or (~y).sum() < 10: continue
            pts = {k: auc(y, P[k][m, c]) for k in MODELS}; n = int(m.sum()); bs = {k: np.empty(300) for k in MODELS}
            for b in range(300):
                s = rng.integers(0, n, n)
                for k in MODELS: bs[k][b] = auc(y[s], P[k][m, c][s])
            r = {"库": DBN[db], "终点": CN[e], "时点（小时）": tau, "仍在监测": n, "发生": sup(int(y.sum())), **{MODELS[k]: pts[k] for k in MODELS}}
            for k in ("wm", "xgb+wm", "xgb+tcn"): r[f"{MODELS[k]} 减 XGBoost"] = fmt(pts[k] - pts["xgb"], *ci(bs[k] - bs["xgb"]), d=3)
            arows.append(r)
            if e in PRIMARY: fig.setdefault((db, e, "auc"), {}).setdefault(tau, pts)
        print(f"{db} {e} 完成", flush=True)
    pd.DataFrame(arows).round(4).to_csv(TAB / f"滚动预警_各时点AUROC_{db}.csv", index=False, encoding="utf-8-sig")

out = pd.DataFrame(rows_all)
for db in ("mimic", "eicu"):
    o = out[out["库"] == DBN[db]].copy(); o["误报差 p 值"] = o["误报差 p 值"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    o.round(4).to_csv(TAB / f"滚动预警_{db}.csv", index=False, encoding="utf-8-sig")
r1 = pd.DataFrame(r1); r1["Holm 校正后 p（R1，4 个检验）"] = holm(r1["p 值"]); r1.round(4).to_csv(TAB / "滚动预警_R1检验.csv", index=False, encoding="utf-8-sig")
print(r1.to_string(index=False))
pr = out[(out["阈值规则"] == "灵敏度 80%") & (out["主要终点"] == "是")][["库", "终点", "模型", "事件灵敏度", "每床每天误报", "报警负担", "首次报警提前量中位数（小时）"]]
print(pr.round(3).to_string(index=False))

cols = [(db, e) for db in ("mimic", "eicu") for e in PRIMARY]
f_, axes = plt.subplots(2, 4, figsize=(16.5, 8.6), facecolor=SURF)
for c_, (db, e) in enumerate(cols):
    ax = axes[0, c_]; style(ax); ax.grid(axis="x", visible=False); v = fig[(db, e)]; ks = list(MODELS)
    for i, k in enumerate(ks):
        fa, lo, hi, sens, lead = v[k]; ax.vlines(i, lo, hi, color=COL[k], lw=2); ax.plot(i, fa, "o", color=COL[k], ms=8)
        ax.text(i, hi, f"灵敏度 {sens:.2f}\n提前 {lead:.0f} 小时" if lead is not None else f"灵敏度 {sens:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([MODELS[k].replace(" + ", "\n+ ") for k in ks], fontsize=8, color=INK)
    ax.set_ylim(0, max(x[2] for x in v.values()) * 1.45); ax.set_xlim(-0.7, len(ks) - 0.3)
    ax.set_title(f"{DBN[db]}｜{CN[e]}", loc="left", fontsize=10.5, color=INK)
    if c_ == 0: ax.set_ylabel("每床每天误报次数\n（验证集定阈值使事件灵敏度 80%）", fontsize=9, color=INK2)
    ax = axes[1, c_]; style(ax); a_ = fig.get((db, e, "auc"), {})
    for k in MODELS:
        ts = sorted(a_); ax.plot(ts, [a_[t][k] for t in ts], color=COL[k], lw=1.8, marker="o", ms=4, label=MODELS[k])
    ax.set_xticks(TAU); ax.set_xlabel("预测时点（入 ICU 后小时）", fontsize=9, color=INK2)
    if c_ == 0: ax.set_ylabel("该时点 AUROC（之后到第 7 天是否新发）", fontsize=9, color=INK2)
axes[1, 0].legend(frameon=False, fontsize=8, loc="lower left")
f_.suptitle("滚动预警：每小时出一次风险时各模型的误报和区分度（测试集）", fontsize=13, color=INK, x=0.01, ha="left", fontweight="bold")
f_.text(0.01, 0.01, "上排：阈值在验证集上定（事件前 6–48 小时内报警的事件占 80%），原样用到测试集；竖线为 95% 区间（病人层面自助法 1,000 次）。下排：各时点仍在监测的病人。"
        "XGBoost 训练只见过 12–96 小时的时点，之后为外推。", fontsize=8, color=INK2)
f_.tight_layout(rect=(0, 0.03, 1, 0.95)); f_.savefig(FIGD / "16_滚动预警.png", dpi=170, facecolor=SURF); plt.close(f_)
print("已保存")
