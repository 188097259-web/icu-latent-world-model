from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "01_数据"
INDEX = ROOT / "06_建模用索引表"

VITALS = ["hr", "sbp", "dbp", "map", "rr", "spo2", "temp"]
NEURO = ["gcs_eye", "gcs_verbal", "gcs_motor", "gcs", "rass"]
LABS = ["lactate", "creat", "bun", "na", "k", "cl", "hco3", "glucose", "hgb", "wbc", "plt", "inr",
        "bili", "alb", "mg", "phos", "ast", "alt", "ph", "pao2", "paco2", "be", "ica"]
LOG_VARS = {"lactate", "creat", "bun", "glucose", "wbc", "plt", "inr", "bili", "ast", "alt", "urine_rate"}
ACT_FLAGS = ["norepi_on", "epi_on", "phenyl_on", "dopa_on", "vasopressin_on", "dobutamine_on", "milrinone_on",
             "antihtn_on", "sedative_on", "opioid_on", "nmb_on", "insulin_on", "vent_on", "rrt_on",
             "diuretic_on", "blood_on", "steroid_on", "abx_start", "k_repl_on", "mg_repl_on", "bicarb_on"]
VENT_SET = ["fio2", "peep", "vt_set", "rr_set"]
UNIT_TYPES = ["medical", "surgical", "cardiac", "neuro", "mixed"]
ADMIT_SRC = ["emergency", "operating_room", "ward_or_other_unit", "direct"]

IN_VARS = VITALS + NEURO + ["urine_rate"] + LABS
TARGETS = VITALS + NEURO + LABS
D_OBS = len(IN_VARS) * 4
MAX_AGE_H = 168.0
VENT_CARRY_H = 12


def _pq(db, table):
    return f"'{DATA / db / (table + '.parquet')}'"


def sample_stays(db, n_by_split, seed=0, split_col="split_main"):
    con = duckdb.connect()
    idx = con.execute(
        f"select stay_id, {split_col} as split, seq_start_hour, seq_end_hour, last_row_minutes "
        f"from '{INDEX / (db + '_modeling_index.parquet')}' where main_analysis = 1 order by stay_id").df()
    rng = np.random.default_rng(seed)
    parts = []
    for sp, n in n_by_split.items():
        d = idx[idx.split == sp]
        if n is not None and n < len(d):
            d = d.iloc[np.sort(rng.choice(len(d), n, replace=False))]
        parts.append(d)
    return pd.concat(parts).sort_values("stay_id").reset_index(drop=True)


def _ffill_idx(obs, gstart):
    idx = np.where(obs, np.arange(len(obs)), -1)
    idx = np.maximum.accumulate(idx)
    return np.where(idx >= gstart, idx, -1)


class _F32(list):
    def __iadd__(self, xs):
        self.extend(np.asarray(x, "float32") for x in xs); return self
    def append(self, x):
        list.append(self, np.asarray(x, "float32"))


def _tf(name, v):
    return np.log1p(v) if name in LOG_VARS else v


def build(db, stays, stats=None):
    con = duckdb.connect()
    con.execute("set threads=8")
    con.register("ids", stays)
    lab_av = ", ".join(f"la.{c} as {c}_av" for c in LABS)
    df = con.execute(f"""
        select st.stay_id, st.hour, ids.split, ids.seq_start_hour as s0, ids.seq_end_hour as s1, ids.last_row_minutes,
               {', '.join('st.' + c for c in VITALS + NEURO + LABS)}, st.urine,
               {lab_av},
               {', '.join('ac.' + c for c in ACT_FLAGS + ['care_limit'] + VENT_SET)}
        from {_pq(db, 'state_hourly')} st
        join ids using (stay_id)
        join {_pq(db, 'lab_hourly_avail')} la using (stay_id, hour)
        join {_pq(db, 'action_hourly')} ac using (stay_id, hour)
        where st.hour between ids.seq_start_hour and ids.seq_end_hour
        order by st.stay_id, st.hour""").df()
    R = len(df)
    sid = df.stay_id.to_numpy()
    new = np.r_[True, sid[1:] != sid[:-1]]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], R]
    gstart = np.repeat(starts, ends - starts)
    t = (df.hour - df.s0).to_numpy()
    is_last = np.zeros(R, bool); is_last[ends - 1] = True
    is_train = (df.split == "train").to_numpy()
    assert (np.diff(df.hour.to_numpy())[~new[1:]] == 1).all(), "小时不连续"
    assert len(starts) == len(stays), "有住院没有取到行"

    u = df.urine.to_numpy(dtype="float64").copy()
    u[is_last & (df.last_row_minutes.to_numpy() < 60)] = np.nan
    obs_u = ~np.isnan(u)
    last_u = _ffill_idx(obs_u, gstart)
    prev = np.where(new, -1, np.r_[-1, last_u[:-1]])
    gap = np.where(prev >= 0, np.arange(R) - prev, t + 1).clip(1, 12)
    df["urine_rate"] = np.where(obs_u, u / gap, np.nan)

    if stats is None:
        stats = {}
        for c in IN_VARS + VENT_SET:
            v = _tf(c, df.loc[is_train, c].to_numpy(dtype="float64"))
            v = v[~np.isnan(v)]
            stats[c] = (float(v.mean()), float(v.std() + 1e-6)) if len(v) > 1 else (0.0, 1.0)
        sta = con.execute(f"select weight_kg, height_cm, pre_icu_hours from {_pq(db, 'static')} join ids using (stay_id) where ids.split = 'train'").df()
        stats["weight_kg"] = (float(sta.weight_kg.mean()), float(sta.weight_kg.std()))
        stats["height_cm"] = (float(sta.height_cm.mean()), float(sta.height_cm.std()))
        lp = np.log1p(sta.pre_icu_hours)
        stats["pre_icu_hours"] = (float(lp.mean()), float(lp.std()))

    def z(name, v):
        m, s = stats[name]
        return np.clip((_tf(name, v) - m) / s, -10, 10)

    init = con.execute(f"""
        with d as (select distinct stay_id, variable, draw_min, avail_min, value from {_pq(db, 'lab_events')}
                   where stay_id in (select stay_id from ids)),
             j as (select d.*, ids.seq_start_hour as s0 from d join ids using (stay_id)
                   where avail_min is not null and avail_min < ids.seq_start_hour * 60 and draw_min >= -7 * 1440)
        select stay_id, variable, arg_max(value, (draw_min, avail_min, value)) as v, s0 - max(draw_min) / 60.0 as age_h   -- 抽血时间并列时取可得时间较晚、再取数值较大的一条（2026-11-20 补记：原来并列时取值不确定）
        from j group by stay_id, variable, s0""").df()
    stay_pos = pd.Series(np.arange(len(starts)), index=sid[starts])
    init_v = np.full((len(starts), len(LABS)), np.nan); init_a = np.full((len(starts), len(LABS)), np.nan)
    li = {c: i for i, c in enumerate(LABS)}
    r_ = stay_pos.loc[init.stay_id].to_numpy(); c_ = init.variable.map(li).to_numpy()
    init_v[r_, c_] = init.v.to_numpy(); init_a[r_, c_] = init.age_h.to_numpy()
    stay_of_row = np.repeat(np.arange(len(starts)), ends - starts)

    X_parts, P = _F32(), np.zeros((R, len(TARGETS)), "float32")
    tgt_pos = {c: i for i, c in enumerate(TARGETS)}
    rows = np.arange(R)
    for c in IN_VARS:
        src = c + "_av" if c in li else c
        raw = df[src].to_numpy(dtype="float64")
        obs = ~np.isnan(raw)
        last = _ffill_idx(obs, gstart)
        val = np.where(last >= 0, raw[np.maximum(last, 0)], np.nan)
        age = np.where(last >= 0, rows - last, np.nan).astype("float64")
        if c in li:
            iv, ia = init_v[stay_of_row, li[c]], init_a[stay_of_row, li[c]]
            use = (last < 0) & ~np.isnan(iv)
            val = np.where(use, iv, val); age = np.where(use, ia + t, age)
        has = ~np.isnan(val)
        zv = np.where(has, z(c, np.where(has, val, 0.0)), 0.0)
        za = np.where(has, np.log1p(np.clip(age, 0, MAX_AGE_H)) / np.log1p(MAX_AGE_H), 1.0)
        X_parts += [zv, obs.astype("float64"), za, has.astype("float64")]
        if c in tgt_pos:
            P[:, tgt_pos[c]] = zv

    vent = (df.vent_on.to_numpy(dtype="float64") == 1)
    for c in VENT_SET:
        raw = df[c].to_numpy(dtype="float64")
        last = _ffill_idx(~np.isnan(raw), gstart)
        age = rows - last
        ok = (last >= 0) & (age <= VENT_CARRY_H) & vent
        zv = np.where(ok, z(c, np.where(ok, raw[np.maximum(last, 0)], 0.0)), 0.0)
        X_parts += [zv, ok.astype("float64"), np.where(ok, age / VENT_CARRY_H, 1.0)]

    for c in ACT_FLAGS:
        a = df[c].to_numpy(dtype="float64"); a = np.where(np.isnan(a), 2, a).astype(int)
        X_parts += [(a == k).astype("float64") for k in range(3)]
    a = df.care_limit.to_numpy(dtype="float64"); a = np.where(np.isnan(a), 3, a).astype(int)
    X_parts += [(a == k).astype("float64") for k in range(4)]
    X_parts.append(np.clip(t, 0, 167) / 167.0)
    X = np.stack(X_parts, 1); del X_parts

    S = np.stack([z(c, df[c].to_numpy(dtype="float64")) for c in TARGETS], 1)
    Y = np.zeros((R, len(TARGETS)), "float32"); YM = np.zeros((R, len(TARGETS)), "float32")
    nxt = ~is_last
    Sn = S[1:][nxt[:-1]]
    YM[nxt] = ~np.isnan(Sn); Y[nxt] = np.nan_to_num(Sn)

    SV = np.nan_to_num(S).astype("float32"); SM = (~np.isnan(S)).astype("float32")
    oc = con.execute(f"select o.stay_id, o.end_reason from {_pq(db, 'outcome')} o join ids using (stay_id) order by o.stay_id").df()
    assert (oc.stay_id.to_numpy() == sid[starts]).all()
    code = oc.end_reason.map({"death": 1, "discharge": 2, "transfer_icu": 2, "truncated_168h": -1}).to_numpy()
    TERM = np.zeros(R, "int64"); TERM[ends - 1] = code
    left = np.repeat(ends, ends - starts) - 1 - rows
    cr = np.repeat(code, ends - starts)
    D24 = np.where((cr == 1) & (left <= 23), 1, np.where((left >= 24) | (cr == 2), 0, -1)).astype("int64")

    sta = con.execute(f"select s.* from {_pq(db, 'static')} s join ids using (stay_id) order by s.stay_id").df()
    assert (sta.stay_id.to_numpy() == sid[starts]).all()
    def zs(name, v):
        m, s = stats[name]; miss = np.isnan(v)
        return np.where(miss, 0.0, (np.where(miss, 0, v) - m) / s), miss.astype("float64")
    w, wm = zs("weight_kg", sta.weight_kg.to_numpy(dtype="float64"))
    h, hm = zs("height_cm", sta.height_cm.to_numpy(dtype="float64"))
    p, _ = zs("pre_icu_hours", np.log1p(sta.pre_icu_hours.to_numpy(dtype="float64")))
    sex = sta.sex.map({"M": 1.0, "F": 0.0}).fillna(0.5).to_numpy()
    surg = sta.surgical.to_numpy(dtype="float64")
    cols = [sta.age.to_numpy() / 90.0, sex, w, wm, h, hm, p,
            (surg == 1).astype(float), np.isnan(surg).astype(float)]
    cols += [(sta.unit_type == k).to_numpy().astype(float) for k in UNIT_TYPES]
    cols += [(sta.admit_source == k).to_numpy().astype(float) for k in ADMIT_SRC]
    STATIC = np.stack(cols, 1).astype("float32")

    return dict(X=X, Y=Y, YM=YM, P=P, SV=SV, SM=SM, TERM=TERM, D24=D24, STATIC=STATIC, starts=starts, ends=ends, stay_id=sid[starts],
                split=df.split.to_numpy()[starts], hour=df.hour.to_numpy(), stats=stats, targets=TARGETS)


def batch(d, which, device, max_len=168):
    import torch
    L = (d["ends"][which] - d["starts"][which]).clip(max=max_len)
    B, T = len(which), int(L.max())
    out = {k: np.zeros((B, T, d[k].shape[1]), "float32") for k in ("X", "Y", "YM", "P", "SV", "SM") if k in d}
    lab = {k: np.full((B, T), -1, "int64") for k in ("TERM", "D24") if k in d}
    for i, (s, n) in enumerate(zip(d["starts"][which], L)):
        for k in out:
            out[k][i, :n] = d[k][s:s + n]
        for k in lab:
            lab[k][i, :n] = d[k][s:s + n]
    out.update(lab)
    out["S"] = d["STATIC"][which]
    return {k: torch.from_numpy(v).to(device) for k, v in out.items()}, L
