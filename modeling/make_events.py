import os, sys
import duckdb, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LM, END = 24, 168
VASO = ["norepi_on", "epi_on", "phenyl_on", "dopa_on", "vasopressin_on"]
LABEV = {"plt_lt100": ("plt", "<", 100), "k_ge6": ("k", ">=", 6.0), "lactate_ge4": ("lactate", ">=", 4.0),
         "bili_ge2": ("bili", ">=", 2.0), "glucose_lt54": ("glucose", "<", 54), "ph_lt720": ("ph", "<", 7.20)}


def hourly_events(con, db, ix):
    A = f"read_parquet('{ROOT}/01_数据/{db}/action_hourly.parquet')"
    on1 = " or ".join(f"{c}=1" for c in VASO); allk = " and ".join(f"{c} is not null" for c in VASO)
    flags = {"vaso": f"case when {on1} then 1 when {allk} then 0 end", "vent": "vent_on", "rrt": "rrt_on",
             "blood": "blood_on", "hfnc_niv": "case when o2_support=2 then 1 when o2_support is not null then 0 end",
             "resp_any": "case when o2_support>=2 or vent_on=1 then 1 when o2_support is not null and vent_on is not null then 0 end",
             "care_limit": "case when care_limit>=1 then 1 when care_limit=0 then 0 end"}
    sel = []
    for e, x in flags.items():
        sel += [f"min(case when ({x})=1 then hour end) {e}_hour",
                f"coalesce(max(case when hour<{LM} then ({x}) end),0) {e}_pre",
                f"count(case when hour<{LM} then ({x}) end) {e}_kpre",
                f"count(case when hour>={LM} then ({x}) end) {e}_kpost"]
    return con.execute(f"select a.stay_id, {', '.join(sel)} from {A} a join ix using(stay_id) group by 1").df(), list(flags)


def reintubation(con, db):
    A = f"read_parquet('{ROOT}/01_数据/{db}/action_hourly.parquet')"
    d = con.execute(f"select a.stay_id, hour, vent_on from {A} a join ix using(stay_id) order by 1,2").df()
    out = []
    for sid, g in d.groupby("stay_id", sort=False):
        v = g["vent_on"].to_numpy(dtype=float); h = g["hour"].to_numpy()
        ex = re = np.nan
        on = np.flatnonzero(v == 1)
        if len(on):
            for i in range(on[0] + 1, len(v) - 3):
                if v[i - 1] == 1 and (v[i:i + 4] == 0).all():
                    ex = h[i]
                    later = np.flatnonzero((v[i + 4:] == 1)) + i + 4
                    if len(later) and h[later[0]] - ex <= 72:
                        re = h[later[0]]
                    break
        out.append((sid, ex, re))
    return pd.DataFrame(out, columns=["stay_id", "extub_hour", "reintub_hour"])


def aki_creat(con, db):
    L = f"read_parquet('{ROOT}/01_数据/{db}/lab_events.parquet')"
    d = con.execute(f"select l.stay_id, draw_min, value from {L} l join ix using(stay_id) where variable='creat' and value is not null order by 1,2").df()
    out = []
    for sid, g in d.groupby("stay_id", sort=False):
        t = g["draw_min"].to_numpy(dtype=float); v = g["value"].to_numpy(dtype=float)
        pre = t < 0
        if pre.any():
            base, src = v[pre].min(), 1
        else:
            base, src = v[0], 0
        h1 = h2 = h3 = np.nan
        for i in np.flatnonzero(~pre):
            w = (t < t[i]) & (t >= t[i] - 2880)
            rise = w.any() and (v[i] - v[w].min() >= 0.3 - 1e-6)
            r = v[i] / base if base > 0 else np.nan
            s1 = rise or r >= 1.5
            hr = int(t[i] // 60)
            if s1 and np.isnan(h1): h1 = hr
            if r >= 2 and np.isnan(h2): h2 = hr
            if (r >= 3 or (v[i] >= 4.0 and s1)) and np.isnan(h3): h3 = hr
        h2 = np.nanmin([h2, h3]) if not (np.isnan(h2) and np.isnan(h3)) else np.nan
        out.append((sid, base, src, int((~pre & (t < LM * 60)).sum() + pre.sum()), int(((t >= LM * 60) & (t < END * 60)).sum()), h1, h2, h3))
    return pd.DataFrame(out, columns=["stay_id", "creat_base", "creat_base_preicu", "creat_n_pre", "creat_n_post", "aki1_hour", "aki2_hour", "aki3_hour"])


def aki_urine(con):
    S = f"read_parquet('{ROOT}/01_数据/mimic/state_hourly.parquet')"; T = f"read_parquet('{ROOT}/01_数据/mimic/static.parquet')"
    d = con.execute(f"""select s.stay_id, hour, urine, coalesce(urine_irrig,0) irrig, weight_kg, ix.seq_start_hour s0, ix.seq_end_hour s1, ix.last_row_minutes lrm
                        from {S} s join ix using(stay_id) join {T} t using(stay_id) order by 1,2""").df()
    out = []
    for sid, g in d.groupby("stay_id", sort=False):
        wt = g["weight_kg"].iloc[0]
        if not (wt > 0):
            out.append((sid, np.nan, 0)); continue
        h = g["hour"].to_numpy(); u = g["urine"].to_numpy(dtype=float); irr = g["irrig"].to_numpy() > 0
        s0, s1, lrm = int(g["s0"].iloc[0]), int(g["s1"].iloc[0]), g["lrm"].iloc[0]
        rate = np.full(END, np.nan); prev = s0 - 1
        for hh, uu, ii in zip(h, u, irr):
            if hh < s0 or hh > s1 or np.isnan(uu):
                continue
            if hh == s1 and lrm < 60:
                continue
            k = min(hh - prev, 12)
            if not ii:
                rate[hh - k + 1:hh + 1] = uu / k / wt
            prev = hh
        ok = ~np.isnan(rate); onset = np.nan
        c = np.cumsum(np.where(ok, rate, 0)); n = np.cumsum(ok)
        for e in range(5, END):
            nn = n[e] - (n[e - 6] if e >= 6 else 0)
            if nn == 6 and (c[e] - (c[e - 6] if e >= 6 else 0)) / 6 < 0.5:
                onset = e; break
        out.append((sid, onset, int(ok[:LM].sum())))
    return pd.DataFrame(out, columns=["stay_id", "akiu_hour", "urine_cov_pre"])


def lab_events(con, db):
    L = f"read_parquet('{ROOT}/01_数据/{db}/lab_events.parquet')"
    sel = []
    for e, (v, op, th) in LABEV.items():
        c = f"variable='{v}' and draw_min>=0 and draw_min<{END * 60}"
        sel += [f"min(case when {c} and value{op}{th} then floor(draw_min/60) end) {e}_hour",
                f"count(case when {c} and draw_min<{LM * 60} then 1 end) {e}_npre",
                f"count(case when {c} and draw_min>={LM * 60} then 1 end) {e}_npost"]
    return con.execute(f"select l.stay_id, {', '.join(sel)} from {L} l join ix using(stay_id) group by 1").df()


def run(db):
    con = duckdb.connect()
    con.execute(f"create temp table ix as select * from read_parquet('{ROOT}/06_建模用索引表/{db}_modeling_index.parquet') where main_analysis=1")
    base = con.execute(f"""select ix.stay_id, ix.split_main, ix.seq_start_hour, ix.seq_end_hour, o.icu_death, o.hosp_death, o.death_hour, o.hosp_death_hour,
                                  o.icu_los_h, t.chronic_dialysis
                           from ix join read_parquet('{ROOT}/01_数据/{db}/outcome.parquet') o using(stay_id)
                           join read_parquet('{ROOT}/01_数据/{db}/static.parquet') t using(stay_id)""").df()
    hv, flags = hourly_events(con, db, "ix")
    d = base.merge(hv, on="stay_id", how="left").merge(reintubation(con, db), on="stay_id", how="left") \
            .merge(aki_creat(con, db), on="stay_id", how="left").merge(lab_events(con, db), on="stay_id", how="left")
    if db == "mimic":
        d = d.merge(aki_urine(con), on="stay_id", how="left")
    for c in d.columns:
        if c not in ("stay_id", "split_main"):
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")

    at_lm = d["seq_end_hour"] >= LM
    def newonset(hour):
        hour = pd.to_numeric(hour, errors="coerce").astype("float64")
        return ((hour >= LM) & (hour < END)).astype("int8")
    rows = []; new = {}
    def add(name, elig, y, note=""):
        elig = np.asarray(pd.Series(elig).fillna(False), dtype=bool); y = np.asarray(pd.Series(y).fillna(0), dtype="int8")
        new[f"elig_{name}"] = elig.astype("int8"); new[f"y_{name}"] = np.where(elig, y, -1).astype("int8")
        rows.append((name, int(elig.sum()), int((y[elig] == 1).sum()), note))

    dh = d["hosp_death_hour"].where(d["hosp_death"] == 1, np.nan)
    dh = dh.fillna(d["death_hour"].where(d["icu_death"] == 1, np.nan))
    dead = (d["hosp_death"] == 1) | (d["icu_death"] == 1)
    okd = d["hosp_death"].notna() & ~(dead & dh.isna())
    for days in (7, 14, 28):
        add(f"death_{days}d", at_lm & okd, (dead & (dh <= days * 24)).astype("int8"), f"入 ICU 起 {days} 天内住院死亡")
    add("icu_death", at_lm & d["icu_death"].notna(), (d["icu_death"] == 1).astype("int8"), "本次 ICU 内死亡")

    names = {"vaso": "开始升压药", "vent": "开始有创通气", "hfnc_niv": "开始高流量或无创通气", "resp_any": "开始任一高级呼吸支持（高流量、无创或有创）",
             "rrt": "开始肾替代治疗", "blood": "输血", "care_limit": "转为限制治疗或舒适治疗"}
    for e in flags:
        el = at_lm & (d[f"{e}_kpre"] > 0) & (d[f"{e}_pre"] == 0) & (d[f"{e}_kpost"] > 0)
        if e == "rrt":
            el &= d["chronic_dialysis"].fillna(0) != 1
        add(e, el, newonset(d[f"{e}_hour"]), names[e])

    el = d["extub_hour"].notna() & (d["extub_hour"] >= LM)
    add("reintub_72h", el, d["reintub_hour"].notna().astype("int8"), "拔管后 72 小时内再插管（人群：入科 24 小时后拔管者，不属固定时点设计）")

    nodial = (d["chronic_dialysis"].fillna(0) != 1) & (d["rrt_pre"] == 0)
    el = at_lm & nodial & (d["creat_n_pre"] > 0) & ~(d["aki1_hour"] < LM)
    add("aki_creat", el, newonset(d["aki1_hour"]), "AKI 1 期及以上（肌酐标准）")
    add("aki_creat_s2", el & ~(d["aki2_hour"] < LM), newonset(d["aki2_hour"]), "AKI 2 期及以上（肌酐标准）")
    if db == "mimic":
        both = np.fmin(d["aki1_hour"], d["akiu_hour"])
        elu = at_lm & nodial & (d["creat_n_pre"] > 0) & (d["urine_cov_pre"] >= 6) & ~(both < LM)
        add("aki_any", elu, newonset(both), "AKI 1 期及以上（肌酐或尿量标准，只在 MIMIC）")

    cn = {"plt_lt100": "血小板 < 100", "k_ge6": "血钾 ≥ 6.0", "lactate_ge4": "乳酸 ≥ 4", "bili_ge2": "总胆红素 ≥ 2", "glucose_lt54": "血糖 < 54", "ph_lt720": "pH < 7.20"}
    for e in LABEV:
        el = at_lm & (d[f"{e}_npre"] > 0) & ~(d[f"{e}_hour"] < LM)
        add(e, el, newonset(d[f"{e}_hour"]), cn[e] + f"；人群中 {int((el & (d[f'{e}_npost'] > 0)).sum()):,} 例在观察窗内复查过")

    d = pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)
    os.makedirs(f"{ROOT}/08_事件标签", exist_ok=True)
    d.to_parquet(f"{ROOT}/08_事件标签/{db}_events.parquet", index=False)
    s = pd.DataFrame(rows, columns=["事件", "可评估例数", "发生例数", "说明"])
    s.insert(0, "库", db); s.insert(4, "发生率%", (100 * s["发生例数"] / s["可评估例数"].clip(lower=1)).round(1))
    s["发生例数"] = s["发生例数"].map(lambda x: "<10" if x < 10 else x)
    print(f"{db}：主分析 {len(d):,} 例，满 24 小时仍在 ICU {int(at_lm.sum()):,} 例", flush=True)
    return s


if __name__ == "__main__":
    out = pd.concat([run(db) for db in (sys.argv[1:] or ["mimic", "eicu"])])
    out.to_csv(f"{ROOT}/08_事件标签/事件发生例数.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 200)
    print(out.to_string(index=False))
