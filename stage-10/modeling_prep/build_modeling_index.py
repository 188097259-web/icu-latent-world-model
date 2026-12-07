import duckdb
from pathlib import Path
DATA = Path.home() / '研究数据' / 'icu_world_model'
OUT = DATA / 'modeling_v1'; OUT.mkdir(exist_ok=True)
TMP = DATA / '_work' / 'independent_check_tmp'; TMP.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
P = lambda db, t: f"read_parquet('{DATA / db / (t + '.parquet')}')"
SEED = '20261109'
def n(x): return '—' if x is None else ('<10' if 0 < x < 10 else f'{x:,}')
def many(s): return con.execute(s).fetchall()

VITALS = "coalesce(hr, sbp, dbp, map, rr, spo2, temp) is not null"
for db in ('mimic', 'eicu'):
    con.execute(f"create or replace temp table bounds as select stay_id, min(hour) filter (where {VITALS}) s, max(hour) filter (where {VITALS}) e from {P(db, 'state_hourly')} group by 1")
    if db == 'mimic':
        core = "(s.input_reliable = 1 and s.proc_reliable = 1)"
        con.execute("create or replace temp table corehosp as select null::int hospital_id where false")
    else:
        con.execute(f"""create or replace temp table corehosp as select hospital_id from {P('eicu', 'hospital_items')}
            where item in ('inf_vasoactive', 'vent_settings', 'inf_sedative_opioid') and reported = 1 group by 1 having count(*) = 3""")
        core = "(s.hospital_id in (select hospital_id from corehosp))"
    con.execute(f"""create or replace temp table base as
        select s.stay_id, s.db, s.patient_id, s.hospital_id, s.split split_extract, {core}::tinyint core_actions_known,
               (o.icu_los_h >= 6)::tinyint los_ge_6h, o.hosp_death, o.obs_hours, o.obs_end_h,
               b.s::smallint seq_start_hour, b.e::smallint seq_end_hour, (b.e - b.s + 1)::smallint seq_hours,
               (case when b.e = o.obs_hours - 1 then (o.obs_end_h - (o.obs_hours - 1)) * 60 else 60 end)::float last_row_minutes
        from {P(db, 'static')} s join {P(db, 'outcome')} o using (stay_id) left join bounds b using (stay_id)""")
    if db == 'mimic':
        split_main, split_hosp = "split_extract", "null::varchar"
        con.execute("create or replace temp table sp as select stay_id, null::varchar sm, null::varchar sh from base")
    else:
        con.execute(f"""create or replace temp table sp1 as select stay_id,
              case when rn <= (70 * k) // 100 then 'train' when rn <= (70 * k) // 100 + (15 * k) // 100 then 'val' else 'test' end sm from (
              select stay_id, row_number() over (partition by core_actions_known, coalesce(hosp_death, -1) order by md5('{SEED}-' || patient_id)) rn,
                     count(*) over (partition by core_actions_known, coalesce(hosp_death, -1)) k from base)""")
        con.execute(f"""create or replace temp table sp2 as select hospital_id,
              case when cum0 < 0.70 * total then 'train' when cum0 < 0.85 * total then 'val' else 'test' end sh from (
              select hospital_id, c, sum(k) over (partition by c) total,
                     coalesce(sum(k) over (partition by c order by md5('{SEED}-hospital-' || hospital_id::varchar) rows between unbounded preceding and 1 preceding), 0) as cum0
              from (select hospital_id, core_actions_known c, count(*) k from base group by 1, 2))""")
        con.execute("create or replace temp table sp as select b.stay_id, sp1.sm, sp2.sh from base b join sp1 using (stay_id) join sp2 using (hospital_id)")
        split_main, split_hosp = "sp.sm", "sp.sh"
    out = OUT / f'{db}_modeling_index.parquet'
    con.execute(f"""copy (select b.stay_id, b.db, b.hospital_id, b.core_actions_known, b.los_ge_6h, b.seq_start_hour, b.seq_end_hour, b.seq_hours, b.last_row_minutes,
          (b.core_actions_known = 1 and b.los_ge_6h = 1 and coalesce(b.seq_hours, 0) >= 2)::tinyint main_analysis,
          {split_main} split_main, {split_hosp} split_hospital
        from base b join sp using (stay_id) order by b.stay_id) to '{out}' (format parquet, compression zstd)""")

    X = f"read_parquet('{out}')"
    r = con.execute(f"select count(*), count(distinct stay_id), count(*) filter (where core_actions_known = 1), count(*) filter (where los_ge_6h = 1), count(*) filter (where seq_start_hour is null), count(*) filter (where main_analysis = 1) from {X}").fetchone()
    print(f'== {db}：{r[0]:,} 行（住院编号不重复 {r[1]:,}）；核心治疗记录可知 {r[2]:,}；ICU 停留≥6 小时 {r[3]:,}；找不到生命体征的 {n(r[4])}；进入主分析 {r[5]:,}（{100 * r[5] / r[0]:.1f}%）')
    if db == 'eicu':
        r = con.execute(f"select count(distinct hospital_id), count(distinct hospital_id) filter (where core_actions_known = 1), count(distinct hospital_id) filter (where main_analysis = 1) from {X}").fetchone()
        print(f'   医院 {r[0]} 家，其中核心治疗记录可知的 {r[1]} 家；主分析涉及 {r[2]} 家')
    for a, b, c, d, e in many(f"""select x.split_main, count(*), count(*) filter (where x.main_analysis = 1), 100 * avg(o.hosp_death) filter (where x.main_analysis = 1), sum(x.seq_hours) filter (where x.main_analysis = 1)
            from {X} x join {P(db, 'outcome')} o using (stay_id) group by 1 order by 2 desc"""):
        print(f'   split_main = {a:5s} 全部 {b:>7,} 次；主分析 {c:>7,} 次，住院死亡 {d:.1f}%，建模小时 {e:,}')
    if db == 'eicu':
        for a, b, c, d, e in many(f"""select x.split_hospital, count(*) filter (where x.main_analysis = 1), count(distinct x.hospital_id) filter (where x.main_analysis = 1), 100 * avg(o.hosp_death) filter (where x.main_analysis = 1), count(distinct x.hospital_id)
                from {X} x join {P(db, 'outcome')} o using (stay_id) group by 1 order by 2 desc"""):
            print(f'   split_hospital = {a:5s} 主分析 {b:>7,} 次，来自 {c} 家医院，住院死亡 {d:.1f}%（该划分共 {e} 家医院）')
        r = con.execute(f"select count(*) from (select hospital_id from {X} group by 1 having count(distinct split_hospital) > 1)").fetchone(); print(f'   同一家医院落在不同 split_hospital 里的：{r[0]}')
    r = con.execute(f"""select quantile_cont(x.seq_start_hour, [0.5, 0.9, 0.99]), quantile_cont(o.obs_hours - 1 - x.seq_end_hour, [0.5, 0.9, 0.99]), quantile_cont(x.seq_hours, [0.25, 0.5, 0.75]),
          sum(o.obs_hours), sum(x.seq_hours), count(*) filter (where x.last_row_minutes < 60) from {X} x join {P(db, 'outcome')} o using (stay_id)""").fetchone()
    print(f'   序列起点（小时）P50/P90/P99：{r[0][0]:.0f}/{r[0][1]:.0f}/{r[0][2]:.0f}；末尾去掉的小时数 P50/P90/P99：{r[1][0]:.0f}/{r[1][1]:.0f}/{r[1][2]:.0f}；建模序列长度 P25/P50/P75：{r[2][0]:.0f}/{r[2][1]:.0f}/{r[2][2]:.0f}')
    print(f'   原每小时表 {r[3]:,} 行，建模序列共 {r[4]:,} 行（保留 {100 * r[4] / r[3]:.1f}%）；最后一行不满 60 分钟的住院 {r[5]:,}')
    if db == 'mimic':
        r = con.execute(f"select count(*) from {X} x join {P('mimic', 'static')} s using (stay_id) where x.split_main is distinct from s.split").fetchone(); print(f'   split_main 与提取时的 split 不同的：{r[0]}')
    r = con.execute(f"select count(*) from {X} where core_actions_known is null or los_ge_6h is null or main_analysis is null or split_main is null").fetchone(); print(f'   标记列或划分为空的行：{r[0]}')
    r = con.execute(f"select count(*) from {P(db, 'state_hourly')} s join {X} x using (stay_id) where (s.hour < x.seq_start_hour or s.hour > x.seq_end_hour) and ({VITALS})").fetchone(); print(f'   被去掉的首尾小时里仍有生命体征的行：{r[0]}（应为 0）')
