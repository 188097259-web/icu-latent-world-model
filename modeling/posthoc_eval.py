import json, time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, rankdata

ROOT = Path(__file__).resolve().parent.parent; RUNS = ROOT / "modeling" / "runs_tune"
OUT = ROOT / "10_事后分析"; TAB = OUT / "表格"; TAB.mkdir(parents=True, exist_ok=True)
EVENTS = ["death_28d", "aki_creat", "death_7d", "death_14d", "icu_death", "aki_creat_s2", "vaso", "vent", "hfnc_niv", "rrt", "blood",
          "care_limit", "plt_lt100", "k_ge6", "bili_ge2", "glucose_lt54", "ph_lt720"]
CN = {"death_28d": "28 天内住院死亡", "aki_creat": "AKI 1 期及以上", "death_7d": "7 天内住院死亡", "death_14d": "14 天内住院死亡", "icu_death": "ICU 内死亡",
      "aki_creat_s2": "AKI 2 期及以上", "vaso": "开始升压药", "vent": "开始有创通气", "hfnc_niv": "开始高流量或无创通气", "rrt": "开始肾替代治疗", "blood": "输血",
      "care_limit": "转为限制或舒适治疗", "plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
E = len(EVENTS); MAIN = ["death_28d", "aki_creat"]; MORT = ["death_7d", "death_14d", "death_28d", "icu_death"]
FAMS = ["xgb", "lgb", "wm", "wm_nodyn", "tcn", "gru", "tf", "lstm", "mlp", "lr", "rf"]
LM = 24
rng = np.random.default_rng(20261116)

def sup(n):
    return "<10" if n < 10 else int(n)

def auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def rk(p): return rankdata(p) / len(p)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return adj

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def cal_fit(p, y):
    x = logit(p); a = 0.0
    for _ in range(60):
        mu = expit(a + x); a += (y - mu).sum() / max((mu * (1 - mu)).sum(), 1e-9)
    X = np.c_[np.ones_like(x), x]; w = np.zeros(2)
    for _ in range(60):
        mu = expit(X @ w); H = (X * (mu * (1 - mu))[:, None]).T @ X; w += np.linalg.solve(H + 1e-9 * np.eye(2), X.T @ (y - mu))
    return a, w[1]

def boot_paired(y_all, preds, idx, B, need=10):
    yy = y_all[idx]; ok = yy >= 0; ii = idx[ok]; y = yy[ok] == 1
    if y.sum() < need or (~y).sum() < need: return None, None
    pt = np.array([auc(y, p[ii]) for p in preds]); bs = np.full((B, len(preds)), np.nan)
    for b in range(B):
        s = rng.integers(0, len(ii), len(ii)); yb = y[s]
        if 0 < yb.sum() < len(yb):
            bs[b] = [auc(yb, p[ii[s]]) for p in preds]
    return pt, bs

def ci(x): x = x[np.isfinite(x)]; return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)
def fmt(v, lo, hi, d=3): return f"{v:+.{d}f}（{lo:+.{d}f} ~ {hi:+.{d}f}）"
def pboot(x): x = x[np.isfinite(x)]; return max(2 * min((x <= 0).mean(), (x >= 0).mean()), 1 / len(x))

con = duckdb.connect(); con.execute("set threads=8")
def pq(db, t): return f"read_parquet('{ROOT / '01_数据' / db / (t + '.parquet')}')"
FIG = {}
t0 = time.time()

for db in ("mimic", "eicu"):
    print(f"===== {db}", flush=True); FIG[db] = {}
    ev = pd.read_parquet(ROOT / "08_事件标签" / f"{db}_events.parquet").sort_values("stay_id").reset_index(drop=True)
    coh = ev[ev.seq_end_hour >= LM].reset_index(drop=True)
    te, va = coh[coh.split_main == "test"].reset_index(drop=True), coh[coh.split_main == "val"].reset_index(drop=True)
    Yt = np.load(RUNS / db / "test" / "ytest.npy").astype(int); Yv = np.load(RUNS / db / "yval.npy").astype(int)
    assert (te[[f"y_{e}" for e in EVENTS]].to_numpy() == Yt).all() and (va[[f"y_{e}" for e in EVENTS]].to_numpy() == Yv).all()
    Pt = {f: np.load(RUNS / db / "test" / f"pred_{f}.npy").astype("float64") for f in FAMS}
    Pv = {f: np.load(RUNS / db / "final" / f"pred_{f}.npy").astype("float64") for f in FAMS}
    comb = lambda P, a, b: np.stack([(rk(P[a][:, j]) + rk(P[b][:, j])) / 2 for j in range(E)], 1)
    Pt["xgb+wm"] = comb(Pt, "xgb", "wm"); Pt["xgb+tcn"] = comb(Pt, "xgb", "tcn")
    PR = {"xgb": Pt["xgb"], "wm": Pt["wm"], "xgb+wm": (Pt["xgb"] + Pt["wm"]) / 2}
    PRv = {"xgb": Pv["xgb"], "wm": Pv["wm"], "xgb+wm": (Pv["xgb"] + Pv["wm"]) / 2}
    MN = {"xgb": "XGBoost", "wm": "世界模型", "xgb+wm": "XGBoost + 世界模型"}
    n_te = len(te); all_i = np.arange(n_te)

    con.register("coh", coh[["stay_id", "seq_start_hour"]])
    sta = con.execute(f"select s.stay_id, age, sex, race, unit_type, surgical, elective_surgery, stay_year_lo, stay_year_hi, region, teaching, bed_size, hospital_id, pre_icu_hours, weight_kg from {pq(db, 'static')} s join coh using (stay_id)").df()
    sofa = con.execute(f"""
      with st as (select s.stay_id, min(map) mapmin, min(gcs) gcsmin from {pq(db, 'state_hourly')} s join coh using (stay_id) where hour < 24 group by 1),
      ac as (select a.stay_id, max(coalesce(norepi_rate, 0)) ne, max(coalesce(epi_rate, 0)) ep, max(coalesce(dopa_rate, 0)) dp,
                    max(coalesce(dobutamine_on, 0)) dob, max(coalesce(norepi_on, 0)) ne_on, max(coalesce(epi_on, 0)) ep_on, max(coalesce(dopa_on, 0)) dp_on
             from {pq(db, 'action_hourly')} a join coh using (stay_id) where hour < 24 group by 1),
      lb as (select l.stay_id, min(case when variable = 'plt' then value end) plt, max(case when variable = 'bili' then value end) bili,
                    max(case when variable = 'creat' then value end) creat
             from {pq(db, 'lab_events')} l join coh using (stay_id) where draw_min >= 0 and draw_min < 1440 and avail_min < 1440 group by 1),
      pao as (select l.stay_id, floor(draw_min / 60)::int h, value pao2 from {pq(db, 'lab_events')} l join coh using (stay_id)
              where variable = 'pao2' and draw_min >= 0 and draw_min < 1440 and avail_min < 1440 and coalesce(arterial, 1) = 1 and value > 0),
      fi as (select a.stay_id, hour, fio2 from {pq(db, 'action_hourly')} a join coh using (stay_id) where fio2 is not null and hour < 24),
      pf0 as (select p.stay_id, p.h, p.pao2, f.hour fh, f.fio2 from pao p asof left join fi f on p.stay_id = f.stay_id and p.h >= f.hour),
      pf as (select pf0.stay_id, pf0.pao2 * 100.0 / (case when pf0.fh is not null and pf0.h - pf0.fh <= 4 then pf0.fio2 when a.o2_support = 0 then 21 end) pf,
                    case when a.vent_on = 1 or a.o2_support >= 2 then 1 else 0 end sup
             from pf0 left join {pq(db, 'action_hourly')} a on a.stay_id = pf0.stay_id and a.hour = pf0.h),
      rs as (select stay_id, max(case when pf < 100 and sup = 1 then 4 when pf < 200 and sup = 1 then 3 when pf < 300 then 2 when pf < 400 then 1 else 0 end) s_resp
             from pf where pf is not null group by 1)
      select coh.stay_id, coalesce(s_resp, 0) s_resp,
        case when plt < 20 then 4 when plt < 50 then 3 when plt < 100 then 2 when plt < 150 then 1 else 0 end s_coag,
        case when bili >= 12 then 4 when bili >= 6 then 3 when bili >= 2 then 2 when bili >= 1.2 then 1 else 0 end s_liver,
        case when dp > 15 or ep > 0.1 or ne > 0.1 then 4 when dp > 5 or ep > 0 or ne > 0 or ne_on = 1 or ep_on = 1 then 3
             when dp > 0 or dp_on = 1 or dob = 1 then 2 when mapmin < 70 then 1 else 0 end s_cv,
        case when gcsmin < 6 then 4 when gcsmin < 10 then 3 when gcsmin < 13 then 2 when gcsmin < 15 then 1 else 0 end s_cns,
        case when creat >= 5 then 4 when creat >= 3.5 then 3 when creat >= 2 then 2 when creat >= 1.2 then 1 else 0 end s_renal
      from coh left join rs using (stay_id) left join lb using (stay_id) left join ac using (stay_id) left join st using (stay_id) order by coh.stay_id""").df()
    sofa["sofa"] = sofa[[c for c in sofa.columns if c.startswith("s_")]].sum(1)
    cov = coh[["stay_id", "split_main", "vent_pre", "vaso_pre", "care_limit_pre", "icu_los_h", "icu_death", "hosp_death", "y_death_28d"]].merge(sta, on="stay_id").merge(sofa[["stay_id", "sofa"]], on="stay_id")
    assert (cov.stay_id.to_numpy() == coh.stay_id.to_numpy()).all()
    for c_ in ("surgical", "elective_surgery", "teaching", "age", "stay_year_lo", "stay_year_hi", "pre_icu_hours", "weight_kg", "hospital_id"):
        cov[c_] = pd.to_numeric(cov[c_], errors="coerce").astype("float64")
    tcov = cov[cov.split_main == "test"].reset_index(drop=True)
    con.register("tid", te[["stay_id", "seq_start_hour"]])
    vol = con.execute(f"""with h as (select s.stay_id, hour, hr, map, rr, spo2 from {pq(db, 'state_hourly')} s join tid using (stay_id) where hour < 24 and hour >= tid.seq_start_hour),
        g as (select stddev_samp(hr) ghr, stddev_samp(map) gmap, stddev_samp(rr) grr, stddev_samp(spo2) gspo2 from h)
        select stay_id, (coalesce(stddev_samp(hr) / any_value(ghr), 0) + coalesce(stddev_samp(map) / any_value(gmap), 0) + coalesce(stddev_samp(rr) / any_value(grr), 0) + coalesce(stddev_samp(spo2) / any_value(gspo2), 0))
               / nullif((count(hr) > 2)::int + (count(map) > 2)::int + (count(rr) > 2)::int + (count(spo2) > 2)::int, 0) vol
        from h, g group by 1""").df()
    acts = ["norepi_on", "epi_on", "phenyl_on", "dopa_on", "vasopressin_on", "vent_on", "sedative_on", "opioid_on", "rrt_on", "insulin_on", "o2_support"]
    ah = con.execute(f"select a.stay_id, hour, {', '.join(acts)} from {pq(db, 'action_hourly')} a join tid using (stay_id) where hour < 24 and hour >= tid.seq_start_hour order by 1, 2").df()
    chg = ah.groupby("stay_id")[acts].apply(lambda g: int(sum(((g[c].diff().fillna(0) != 0) & g[c].notna() & g[c].shift().notna()).sum() for c in acts))).rename("chg").reset_index()
    dens = con.execute(f"select l.stay_id, count(distinct (variable, draw_min)) nlab from {pq(db, 'lab_events')} l join tid using (stay_id) where draw_min >= 0 and draw_min < 1440 group by 1").df()
    tcov = tcov.merge(vol, on="stay_id", how="left").merge(chg, on="stay_id", how="left").merge(dens, on="stay_id", how="left")
    tcov["chg"] = tcov.chg.fillna(0); tcov["nlab"] = tcov.nlab.fillna(0)
    assert (tcov.stay_id.to_numpy() == te.stay_id.to_numpy()).all()

    rows = []
    for j, e in enumerate(EVENTS):
        pt, bs = boot_paired(Yt[:, j], [Pt["xgb"][:, j], Pt["wm"][:, j], Pt["xgb+wm"][:, j]], all_i, 2000)
        if pt is None: continue
        y = Yt[:, j]; ok = y >= 0
        apr = {}
        for k, m in (("xgb", "xgb"), ("wm", "wm"), ("xgb+wm", "xgb+wm")):
            p = Pt[m][ok, j]; yy = y[ok] == 1; o = np.argsort(-p); tp = np.cumsum(yy[o]); apr[k] = float((tp / np.arange(1, len(o) + 1))[yy[o]].mean())
        d1, d2 = bs[:, 1] - bs[:, 0], bs[:, 2] - bs[:, 0]
        rows.append({"终点": CN[e], "可评估": int(ok.sum()), "发生": sup(int((y == 1).sum())), "XGBoost AUROC": pt[0], "世界模型 AUROC": pt[1], "组合 AUROC": pt[2],
                     "XGBoost AUPRC": apr["xgb"], "世界模型 AUPRC": apr["wm"], "组合 AUPRC": apr["xgb+wm"],
                     "世界模型−XGBoost": fmt(pt[1] - pt[0], *ci(d1)), "P（世界模型）": pboot(d1),
                     "组合−XGBoost": fmt(pt[2] - pt[0], *ci(d2)), "P（组合）": pboot(d2)})
    a1 = pd.DataFrame(rows); a1["Holm P（世界模型）"] = holm(a1["P（世界模型）"]); a1["Holm P（组合）"] = holm(a1["P（组合）"])
    a1.round(4).to_csv(TAB / f"{db}_A1_主比较与多重校正.csv", index=False, encoding="utf-8-sig")
    print(f"   A1：组合显著优于 XGBoost 的终点 {int((a1['Holm P（组合）'] < 0.05).sum())}/{len(a1)}（Holm 校正后）；"
          f"世界模型显著优于 / 劣于 XGBoost {int(((a1['Holm P（世界模型）'] < 0.05) & (a1['世界模型 AUROC'] > a1['XGBoost AUROC'])).sum())} / "
          f"{int(((a1['Holm P（世界模型）'] < 0.05) & (a1['世界模型 AUROC'] < a1['XGBoost AUROC'])).sum())}", flush=True)

    rows, curves = [], {}
    for j, e in enumerate(EVENTS):
        y = Yt[:, j]; ok = y >= 0; yy = (y[ok] == 1).astype(float)
        if yy.sum() < 10: continue
        prev = yy.mean(); bn = prev * (1 - prev)
        for m in PR:
            p = PR[m][ok, j]; a, b = cal_fit(p, yy); br = float(((p - yy) ** 2).mean())
            q = np.minimum((rankdata(p, method="ordinal") - 1) * 10 // len(p), 9).astype(int)
            pm = np.array([p[q == k].mean() for k in range(10)]); om = np.array([yy[q == k].mean() for k in range(10)]); nk = np.array([(q == k).sum() for k in range(10)])
            rows.append({"终点": CN[e], "模型": MN[m], "Brier": br, "标度 Brier": 1 - br / bn, "校准截距": a, "校准斜率": b,
                         "ECE": float((np.abs(pm - om) * nk).sum() / nk.sum()), "平均预测概率": float(p.mean()), "实际发生率": float(prev)})
            if e in MAIN:
                ev_k = np.array([(yy[q == k]).sum() for k in range(10)])
                curves.setdefault(e, {})[m] = {"pred": pm.tolist(), "obs": om.tolist(), "n": nk.tolist(), "events_ge10": (ev_k >= 10).tolist()}
    pd.DataFrame(rows).round(4).to_csv(TAB / f"{db}_A2_校准.csv", index=False, encoding="utf-8-sig"); FIG[db]["calibration"] = curves

    grid = np.round(np.arange(0.01, 0.51, 0.01), 2); dca = {}
    for e in EVENTS:
        j = EVENTS.index(e); y = Yt[:, j]; ok = y >= 0; yy = y[ok] == 1; n = ok.sum(); prev = yy.mean()
        if yy.sum() < 10: continue
        dca[e] = {"grid": grid.tolist(), "treat_all": [prev - (1 - prev) * t / (1 - t) for t in grid]}
        for m in PR:
            p = PR[m][ok, j]; dca[e][m] = [((p >= t) & yy).sum() / n - ((p >= t) & ~yy).sum() / n * t / (1 - t) for t in grid]
    FIG[db]["dca"] = dca
    pd.DataFrame([{"终点": CN[e], "阈值": t, "全部干预": dca[e]["treat_all"][i], **{MN[m]: dca[e][m][i] for m in PR}} for e in dca for i, t in enumerate(grid)]).round(5) \
        .to_csv(TAB / f"{db}_A3_决策曲线.csv", index=False, encoding="utf-8-sig")

    dh = np.where(te.hosp_death == 1, te.hosp_death_hour, np.nan); dh = np.where(np.isnan(dh) & (te.icu_death == 1), te.death_hour, dh)
    ONSET = {"death_28d": dh, "death_7d": dh, "death_14d": dh, "icu_death": te.death_hour.to_numpy(), "aki_creat": te.aki1_hour.to_numpy(), "aki_creat_s2": te.aki2_hour.to_numpy()}
    for e in EVENTS:
        ONSET.setdefault(e, te[f"{e}_hour"].to_numpy() if f"{e}_hour" in te else None)
    rows = []
    for j, e in enumerate(EVENTS):
        y = Yt[:, j]; ok = y >= 0; yy = y[ok] == 1; yv = Yv[:, j]; okv = yv >= 0; yyv = yv[okv] == 1
        if yy.sum() < 10: continue
        on = np.asarray(ONSET[e], float)[ok]
        for m in PR:
            p, pv = PR[m][ok, j], PRv[m][okv, j]
            for rule, thr in (("灵敏度 80%", np.quantile(pv[yyv], 0.20)), ("报警比例 10%", np.quantile(pv, 0.90))):
                al = p >= thr; tp = int((al & yy).sum()); fp = int((al & ~yy).sum()); fn = int((~al & yy).sum()); tn = int((~al & ~yy).sum())
                lead = on[al & yy] - LM; lead = lead[np.isfinite(lead)]
                rows.append({"终点": CN[e], "模型": MN[m], "阈值规则": rule, "灵敏度": tp / max(tp + fn, 1), "特异度": tn / max(tn + fp, 1),
                             "阳性预测值": tp / max(tp + fp, 1), "阴性预测值": tn / max(tn + fn, 1), "报警比例": al.mean(),
                             "每发现 1 例需评估人数": (tp + fp) / max(tp, 1), "真阳性": sup(tp),
                             "提前量中位数（小时）": float(np.median(lead)) if len(lead) >= 10 else None,
                             "提前量 P25": float(np.percentile(lead, 25)) if len(lead) >= 10 else None, "提前量 P75": float(np.percentile(lead, 75)) if len(lead) >= 10 else None})
    pd.DataFrame(rows).round(4).to_csv(TAB / f"{db}_A4A5_临床可用性与提前量.csv", index=False, encoding="utf-8-sig")

    def race_cat(s):
        s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s).upper()
        if "WHITE" in s or "CAUCASIAN" in s: return "白人"
        if "BLACK" in s or "AFRICAN" in s: return "黑人"
        if "HISPANIC" in s or "LATINO" in s: return "西班牙裔"
        if "ASIAN" in s: return "亚裔"
        return "其他或未知"
    F = {"年龄": pd.cut(tcov.age, [0, 50, 65, 80, 200], right=False, labels=["<50", "50–64", "65–79", "≥80"]).astype(str),
         "性别": tcov.sex.map({"M": "男", "F": "女"}).fillna("未知"),
         "种族": tcov.race.map(race_cat),
         "ICU 类型": tcov.unit_type.map({"medical": "内科", "surgical": "外科", "cardiac": "心脏", "neuro": "神经", "mixed": "综合"}),
         "手术后入科": tcov.surgical.map({1.0: "是", 0.0: "否"}).fillna("未知"),
         "择期手术": np.where(tcov.elective_surgery == 1, "是", "否"),
         "前 24 小时有创通气": np.where(tcov.vent_pre == 1, "是", "否"),
         "前 24 小时有治疗限制": np.where(tcov.care_limit_pre == 1, "是", "否")}
    if db == "mimic":
        yr = (tcov.stay_year_lo + tcov.stay_year_hi) / 2
        F["入院年份"] = pd.cut(yr, [0, 2011, 2014, 2017, 2020, 3000], right=False, labels=["2008–2010", "2011–2013", "2014–2016", "2017–2019", "2020 及以后"]).astype(str)
    else:
        F["地区"] = tcov.region.fillna("未知").replace({"Midwest": "中西部", "Northeast": "东北部", "South": "南部", "West": "西部"})
        F["教学医院"] = tcov.teaching.map({1: "是", 0: "否"}).fillna("未知")
        F["床位规模"] = tcov.bed_size.fillna("未知")
    MECH = {"生理波动（三分位）": tcov.vol, "治疗变化次数（三分位）": tcov.chg, "化验测量次数（三分位）": tcov.nlab}
    for k, v in MECH.items():
        F[k] = pd.qcut(v.rank(method="first"), 3, labels=["低", "中", "高"]).astype(str).where(v.notna(), "未知")
    preds3 = lambda j: [Pt["xgb"][:, j], Pt["wm"][:, j], Pt["xgb+wm"][:, j]]
    rows, het = [], []
    for fac, lev in F.items():
        lev = np.asarray(lev).astype(str); est = {}
        for L in [l for l in pd.unique(lev) if l != "未知"]:
            idx = np.flatnonzero(lev == L); r = {"因素": fac, "水平": L, "人数": sup(len(idx))}
            for e in MAIN:
                j = EVENTS.index(e); r[f"{CN[e]}：发生"] = sup(int((Yt[idx, j] == 1).sum()))
                pt, bs = boot_paired(Yt[:, j], preds3(j), idx, 500)
                if pt is None: continue
                r |= {f"{CN[e]}：XGBoost": pt[0], f"{CN[e]}：世界模型": pt[1], f"{CN[e]}：组合": pt[2],
                      f"{CN[e]}：世界模型−XGBoost": fmt(pt[1] - pt[0], *ci(bs[:, 1] - bs[:, 0])), f"{CN[e]}：组合−XGBoost": fmt(pt[2] - pt[0], *ci(bs[:, 2] - bs[:, 0]))}
                est.setdefault(e, []).append((L, pt[2] - pt[0], np.nanstd(bs[:, 2] - bs[:, 0]), pt[1] - pt[0], np.nanstd(bs[:, 1] - bs[:, 0])))
            D1, D2, BS1, BS2 = [], [], [], []
            for j in range(E):
                pt, bs = boot_paired(Yt[:, j], preds3(j), idx, 200)
                if pt is None: continue
                D1.append(pt[1] - pt[0]); D2.append(pt[2] - pt[0]); BS1.append(bs[:, 1] - bs[:, 0]); BS2.append(bs[:, 2] - bs[:, 0])
            if D1:
                m1, m2 = np.nanmean(np.array(BS1), 0), np.nanmean(np.array(BS2), 0)
                r |= {"平均：纳入终点数": len(D1), "平均：世界模型−XGBoost": fmt(np.mean(D1), *ci(m1)), "平均：组合−XGBoost": fmt(np.mean(D2), *ci(m2)),
                      "_m1": np.mean(D1), "_m1lo": ci(m1)[0], "_m1hi": ci(m1)[1], "_m2": np.mean(D2), "_m2lo": ci(m2)[0], "_m2hi": ci(m2)[1]}
                est.setdefault("mean", []).append((L, np.mean(D2), np.nanstd(m2), np.mean(D1), np.nanstd(m1)))
            rows.append(r)
        for key, lst in est.items():
            for col, (vi, si) in (("组合−XGBoost", (1, 2)), ("世界模型−XGBoost", (3, 4))):
                v = np.array([t[vi] for t in lst]); s = np.array([t[si] for t in lst]); ok = s > 0
                if ok.sum() < 2: continue
                w = 1 / s[ok] ** 2; mu = (w * v[ok]).sum() / w.sum(); Q = float((w * (v[ok] - mu) ** 2).sum())
                het.append({"因素": fac, "终点": "17 个终点平均" if key == "mean" else CN[key], "比较": col, "水平数": int(ok.sum()), "Q": Q, "P": float(chi2.sf(Q, ok.sum() - 1))})
    sg = pd.DataFrame(rows); FIG[db]["subgroup"] = sg[["因素", "水平", "人数", "_m1", "_m1lo", "_m1hi", "_m2", "_m2lo", "_m2hi"]].astype({"人数": str}).to_dict("records")
    sg.drop(columns=[c for c in sg.columns if c.startswith("_")]).round(4).to_csv(TAB / f"{db}_A6_亚组与分层.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(het).round(4).to_csv(TAB / f"{db}_A6_亚组异质性检验.csv", index=False, encoding="utf-8-sig")
    print(f"   A6/A10/A11：{len(sg)} 个亚组水平，异质性检验 {len(het)} 项", flush=True)

    if db == "eicu":
        hosp = tcov.hospital_id.to_numpy(); res = {}
        for e in MAIN:
            j = EVENTS.index(e); hs = []
            for h in np.unique(hosp):
                idx = np.flatnonzero(hosp == h); pt, bs = boot_paired(Yt[:, j], preds3(j), idx, 300)
                if pt is None: continue
                hs.append({"医院": f"医院 {len(hs) + 1:02d}", "人数": len(idx), "发生": int((Yt[idx, j] == 1).sum()), "XGBoost": pt[0], "世界模型": pt[1], "组合": pt[2],
                           "d2": pt[2] - pt[0], "s2": np.nanstd(bs[:, 2] - bs[:, 0]), "d1": pt[1] - pt[0], "s1": np.nanstd(bs[:, 1] - bs[:, 0])})
            hd = pd.DataFrame(hs); meta = {}
            for d_, s_, lab in (("d2", "s2", "组合−XGBoost"), ("d1", "s1", "世界模型−XGBoost")):
                v, s = hd[d_].to_numpy(), hd[s_].to_numpy(); w = 1 / s ** 2; mu = (w * v).sum() / w.sum(); Q = (w * (v - mu) ** 2).sum(); k = len(v)
                tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); ws = 1 / (s ** 2 + tau2); mr = (ws * v).sum() / ws.sum(); se = ws.sum() ** -0.5
                meta[lab] = {"医院数": k, "合并差值": mr, "下限": mr - 1.96 * se, "上限": mr + 1.96 * se, "tau2": tau2, "I2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0, "Q 的 P": float(chi2.sf(Q, k - 1))}
            hd.round(4).to_csv(TAB / f"eicu_A7_医院_{e}.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(meta).T.round(4).to_csv(TAB / f"eicu_A7_医院荟萃_{e}.csv", encoding="utf-8-sig")
            res[e] = {"hospitals": hd.to_dict("records"), "meta": meta}
            print(f"   A7 {CN[e]}：{len(hd)} 家医院（事件和非事件都 ≥ 10），组合−XGBoost 合并 {meta['组合−XGBoost']['合并差值']:+.4f}，I² {meta['组合−XGBoost']['I2']:.2f}", flush=True)
        FIG[db]["hospital"] = res

    rows = []; sf = tcov.sofa.to_numpy().astype(float)
    for j, e in enumerate(EVENTS):
        pt, bs = boot_paired(Yt[:, j], [sf[:, None].repeat(E, 1)[:, j], Pt["xgb"][:, j], Pt["wm"][:, j], Pt["xgb+wm"][:, j]], all_i, 1000)
        if pt is None: continue
        rows.append({"终点": CN[e], "SOFA": pt[0], "XGBoost": pt[1], "世界模型": pt[2], "组合": pt[3],
                     "XGBoost−SOFA": fmt(pt[1] - pt[0], *ci(bs[:, 1] - bs[:, 0])), "世界模型−SOFA": fmt(pt[2] - pt[0], *ci(bs[:, 2] - bs[:, 0]))})
    pd.DataFrame(rows).round(4).to_csv(TAB / f"{db}_A9_与SOFA对照.csv", index=False, encoding="utf-8-sig"); FIG[db]["sofa"] = rows

    tot = con.execute(f"select count(*) from {pq(db, 'static')}").fetchall()[0][0]
    ma = int(len(ev)); flow = [{"步骤": "提取的 ICU 住院", "人数": tot}, {"步骤": "主分析人群", "人数": ma}, {"步骤": "入 ICU 满 24 小时仍在 ICU（分析人群）", "人数": len(coh)}]
    flow += [{"步骤": f"  其中{n}", "人数": int((coh.split_main == s).sum())} for s, n in (("train", "训练集"), ("val", "验证集"), ("test", "测试集"))]
    pd.DataFrame(flow).to_csv(TAB / f"{db}_A13_人群流程.csv", index=False, encoding="utf-8-sig")
    cov["race_c"] = cov.race.map(race_cat); rows = []
    def add(name, f):
        r = {"特征": name}
        for s, n in (("all", "全部"), ("train", "训练集"), ("val", "验证集"), ("test", "测试集")):
            g = cov if s == "all" else cov[cov.split_main == s]; r[n] = f(g)
        rows.append(r)
    med = lambda c, d=1: (lambda g: f"{g[c].median():.{d}f}（{g[c].quantile(.25):.{d}f}–{g[c].quantile(.75):.{d}f}）")
    pct = lambda cond: (lambda g: (lambda k: f"{sup(k)}（{100 * k / len(g):.1f}%）" if k >= 10 else "<10")(int(cond(g).sum())))
    add("人数", lambda g: f"{len(g):,}"); add("年龄，岁", med("age")); add("女性", pct(lambda g: g.sex == "F"))
    for rc in ["白人", "黑人", "西班牙裔", "亚裔", "其他或未知"]: add(f"种族：{rc}", pct(lambda g, rc=rc: g.race_c == rc))
    for ut, un in (("medical", "内科"), ("surgical", "外科"), ("cardiac", "心脏"), ("neuro", "神经"), ("mixed", "综合")): add(f"ICU 类型：{un}", pct(lambda g, ut=ut: g.unit_type == ut))
    add("手术后入科", pct(lambda g: g.surgical == 1)); add("择期手术", pct(lambda g: g.elective_surgery == 1)); add("入 ICU 前住院时长，小时", med("pre_icu_hours"))
    add("前 24 小时 SOFA", med("sofa", 0)); add("前 24 小时有创通气", pct(lambda g: g.vent_pre == 1)); add("前 24 小时使用升压药", pct(lambda g: g.vaso_pre == 1))
    add("前 24 小时有治疗限制", pct(lambda g: g.care_limit_pre == 1)); add("ICU 停留，小时", med("icu_los_h")); add("ICU 内死亡", pct(lambda g: g.icu_death == 1))
    add("住院死亡", pct(lambda g: g.hosp_death == 1)); add("28 天内住院死亡", pct(lambda g: g.y_death_28d == 1))
    pd.DataFrame(rows).to_csv(TAB / f"{db}_A13_基线特征.csv", index=False, encoding="utf-8-sig")
    print(f"   完成 {db}（{(time.time() - t0) / 60:.1f} 分钟）", flush=True)

json.dump(FIG, open(OUT / "图用数据.json", "w"), ensure_ascii=False, default=float)
print("全部完成", flush=True)
