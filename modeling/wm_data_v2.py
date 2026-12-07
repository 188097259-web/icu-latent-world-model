import duckdb
import numpy as np
import pandas as pd

import wm_data as B
from wm_data import ROOT, IN_VARS, TARGETS, LABS, LOG_VARS, ACT_FLAGS, VENT_SET, sample_stays, _pq, _ffill_idx

CONT = len(IN_VARS) * 4
STATE_FLAGS = ["bp_invasive", "gcs_verbal_untestable", "gcs_unable", "bg_specimen_unknown"]
RATES = ["norepi_rate", "epi_rate", "phenyl_rate", "dopa_rate", "vasopressin_rate"]
N_OBS_X = len(STATE_FLAGS) * 2 + 2
N_ACT_X = len(RATES) * 2 + 2 + 5 + 3
DO = CONT + N_OBS_X
ACT_OLD = 12 + 3 * len(ACT_FLAGS) + 4 + 1
MAX_CATS = 60


def build(db, stays, stats=None, harmonize=False):
    d = B.build(db, stays, stats)
    st = d["stats"]; R = len(d["X"]); starts, ends = d["starts"], d["ends"]; lens = ends - starts
    con = duckdb.connect(); con.execute("set threads=8"); con.register("ids", stays)
    cols = con.execute(f"select * from {_pq(db, 'state_hourly')} limit 0").df().columns
    sf = [c if c in cols else f"null as {c}" for c in STATE_FLAGS + ["urine_irrig", "urine_n"]]
    df = con.execute(f"""
        select st.stay_id, st.hour, {', '.join('st.' + c if not c.startswith('null') else c for c in sf)},
               {', '.join('ac.' + c for c in RATES + ['fluid_ml', 'o2_support', 'o2_flow'])}
        from {_pq(db, 'state_hourly')} st join ids using (stay_id) join {_pq(db, 'action_hourly')} ac using (stay_id, hour)
        where st.hour between ids.seq_start_hour and ids.seq_end_hour order by st.stay_id, st.hour""").df()
    assert len(df) == R and (df.hour.to_numpy() == d["hour"]).all(), "补充列和原来的行对不上"
    row_stay = np.repeat(np.arange(len(starts)), lens); is_train = (d["split"] == "train")[row_stay]
    gstart = np.repeat(starts, lens); rows = np.arange(R)
    is_last = np.zeros(R, bool); is_last[ends - 1] = True
    lrm = stays.set_index("stay_id").loc[d["stay_id"], "last_row_minutes"].to_numpy()[row_stay]

    def zfit(name, v):
        if name not in st:
            x = v[is_train & ~np.isnan(v)]; st[name] = (float(x.mean()), float(x.std() + 1e-6)) if len(x) > 1 else (0.0, 1.0)
        m, s = st[name]; return np.clip((v - m) / s, -10, 10)

    parts = []
    for c in STATE_FLAGS:
        v = df[c].to_numpy(dtype="float64"); parts += [np.nan_to_num(v), (~np.isnan(v)).astype("float64")]
    parts += [np.nan_to_num(df.urine_irrig.to_numpy(dtype="float64")), np.log1p(np.nan_to_num(df.urine_n.to_numpy(dtype="float64"))) / 1.5]
    obs_x = np.stack(parts, 1).astype("float32"); parts = []
    for c in RATES + ["fluid_ml"]:
        v = df[c].to_numpy(dtype="float64").copy()
        if c == "fluid_ml":
            v[is_last & (lrm < 60)] = np.nan
        k = ~np.isnan(v); z = zfit(c, np.log1p(v))
        parts += [np.where(k, z, 0.0), k.astype("float64")]
    a = df.o2_support.to_numpy(dtype="float64"); a = np.where(np.isnan(a), 4, a).astype(int)
    parts += [(a == k).astype("float64") for k in range(5)]
    raw = df.o2_flow.to_numpy(dtype="float64"); last = _ffill_idx(~np.isnan(raw), gstart); age = rows - last
    ok = (last >= 0) & (age <= 12); z = zfit("o2_flow", np.where(ok, raw[np.maximum(last, 0)], np.nan))
    parts += [np.where(ok, z, 0.0), ok.astype("float64"), np.where(ok, age / 12.0, 1.0)]
    act_x = np.stack(parts, 1).astype("float32"); del parts
    X = d["X"]; d["X"] = np.concatenate([X[:, :CONT], obs_x, X[:, CONT:], act_x], 1); del X, obs_x, act_x
    assert d["X"].shape[1] == DO + ACT_OLD + N_ACT_X

    cat = "service_at_admit" if db == "mimic" else "admit_dx_raw"
    sta = con.execute(f"select s.stay_id, s.elective_surgery, s.admit_clock_hour, s.{cat} as cat from {_pq(db, 'static')} s join ids using (stay_id) order by s.stay_id").df()
    assert (sta.stay_id.to_numpy() == d["stay_id"]).all()
    if harmonize and "cat_vocab" not in st:
        st["cat_vocab"] = []
    if "cat_vocab" not in st:
        vc = sta.cat[d["split"] == "train"].value_counts(); st["cat_vocab"] = [k for k, n in vc.items() if n >= 50][:MAX_CATS]
    el = sta.elective_surgery.to_numpy(dtype="float64"); hr = sta.admit_clock_hour.to_numpy(dtype="float64")
    extra = [(el == 1).astype(float), np.isnan(el).astype(float), np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)]
    extra += [(sta.cat == k).to_numpy().astype(float) for k in st["cat_vocab"]]
    extra += [(~sta.cat.isin(st["cat_vocab"]) & sta.cat.notna()).to_numpy().astype(float), sta.cat.isna().to_numpy().astype(float)]
    base = d["STATIC"].shape[1]
    d["STATIC"] = np.concatenate([d["STATIC"], np.nan_to_num(np.stack(extra, 1)).astype("float32")], 1)
    if harmonize:
        d["X"][:, [CONT + 2, CONT + 3, CONT + 4, CONT + 5, CONT + 6, CONT + 7, CONT + 8]] = 0
        d["X"][:, [DO + ACT_OLD + 10, DO + ACT_OLD + 11]] = 0
        d["STATIC"][:, [base + 2, base + 3, d["STATIC"].shape[1] - 2, d["STATIC"].shape[1] - 1]] = 0
        st["harmonized"] = True
    return d
