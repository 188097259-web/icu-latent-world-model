import csv, sys, time, duckdb
from pathlib import Path
ROOT = Path.home() / '数据库' / '重症数据库'
PROJ = Path.home() / 'Documents' / '研究项目' / 'icu_world_model'
OUT = Path.home() / '研究数据' / 'icu_world_model' / 'mimic'
TMP = (Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp'); TMP.mkdir(exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute(f"ATTACH '{ROOT / 'MIMIC-IV-3.1' / 'mimic.duckdb'}' AS src (READ_ONLY)")
con.execute("SET threads=8")
T0 = time.time()
def one(s): return con.execute(s).fetchone()
P = lambda t: f"read_parquet('{OUT / (t + '.parquet')}')"
only = set(sys.argv[1:])
def want(k): return not only or k in only

def cmp(name, mine, table, col, tol=True):
    c = f"(abs(a.{col}-m.v) > 1e-4*greatest(1, abs(m.v)))" if tol else f"(a.{col} <> m.v)"
    r = one(f"""select count(*), count(a.{col}), count(m.v),
            count(*) filter (where (a.{col} is null) <> (m.v is null)),
            count(*) filter (where a.{col} is not null and m.v is not null and {c})
        from {P(table)} a left join {mine} m using (stay_id, hour)""")
    extra = one(f"select count(*) from {mine} m anti join {P(table)} a using (stay_id, hour) where m.v is not null")[0]
    flag = 'OK ' if r[3] == 0 and r[4] == 0 and extra == 0 else 'DIFF'
    print(f"[{flag}] {name:28s} 格子 {r[0]:>9,} | 提取非空 {r[1]:>9,} | 我算非空 {r[2]:>9,} | 一空一非空 {r[3]:>7,} | 数值不同 {r[4]:>7,} | 网格外 {extra} | {time.time()-T0:4.0f}s", flush=True)

con.execute(f"""create temp table coh as
  select o.stay_id, i.subject_id, i.hadm_id, i.intime, i.outtime, o.obs_hours, o.icu_death, o.hosp_death, o.obs_end_h,
         date_diff('second', i.intime, i.outtime) out_s,
         coalesce(a.deathtime, case when a.hospital_expire_flag=1 then a.dischtime end) dt, a.hospital_expire_flag hef,
         p.anchor_year, p.anchor_year_group
  from {P('outcome')} o join src.mimiciv_icu.icustays i using (stay_id)
  join src.mimiciv_hosp.admissions a on a.hadm_id = i.hadm_id join src.mimiciv_hosp.patients p on p.subject_id = i.subject_id""")
con.execute("""create temp table c as select *, (dt is not null and dt >= intime and dt <= outtime + interval 1 hour) my_icu_death,
     least(out_s, case when (dt is not null and dt >= intime and dt <= outtime + interval 1 hour) then date_diff('second', intime, dt) else 999999999 end, 604800) e_s from coh""")
r = one("""select count(*), count(distinct subject_id), count(*) filter (where my_icu_death::int <> icu_death), count(*) filter (where hef <> hosp_death),
     count(*) filter (where (e_s + 3599) // 3600 <> obs_hours), count(*) filter (where abs(e_s/3600.0 - obs_end_h) > 1e-3) from c""")
print(f"人群 {r[0]:,} 住院 / {r[1]:,} 人；ICU 死亡不符 {r[2]}；住院死亡不符 {r[3]}；obs_hours 不符 {r[4]}；obs_end_h 不符 {r[5]}")
r = one("""with s as (select i.*, p.anchor_age + (year(i.intime) - p.anchor_year) age from src.mimiciv_icu.icustays i join src.mimiciv_hosp.patients p using (subject_id)
      where first_careunit in ('Medical Intensive Care Unit (MICU)','Medical/Surgical Intensive Care Unit (MICU/SICU)','Cardiac Vascular Intensive Care Unit (CVICU)','Surgical Intensive Care Unit (SICU)','Coronary Care Unit (CCU)','Trauma SICU (TSICU)','Neuro Surgical Intensive Care Unit (Neuro SICU)','Intensive Care Unit (ICU)')),
    f as (select * from (select *, row_number() over (partition by subject_id order by intime, outtime nulls last, stay_id) rn from s where age >= 18) where rn = 1),
    g as (select f.stay_id from f join src.mimiciv_hosp.admissions a using (hadm_id) where f.outtime > f.intime and (a.deathtime is null or a.deathtime >= f.intime))
    select (select count(*) from g), (select count(*) from c anti join g using (stay_id))""")
print(f"我按规则②–⑥独立筛出 {r[0]:,} 次（应为 60,178）；提取人群中不在其内的 {r[1]} 次")

if want('vitals'):
    con.execute("""create temp table ce as select x.stay_id, x.itemid, x.valuenum v, date_diff('second', c.intime, x.charttime) s, x.value
        from src.mimiciv_icu.chartevents x join c using (stay_id)
        where x.itemid in (220045,220052,225312,220181,223761,223762,220050,225309,220179,220277)
          and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    con.execute("create temp table m_hr as select stay_id, s//3600 as hour, median(v) v from ce where itemid=220045 and v between 20 and 250 group by 1,2")
    cmp('hr 心率', 'm_hr', 'state_hourly', 'hr')
    con.execute("create temp table m_spo2 as select stay_id, s//3600 as hour, median(v) v from ce where itemid=220277 and v between 50 and 100 group by 1,2")
    cmp('spo2', 'm_spo2', 'state_hourly', 'spo2')
    con.execute("""create temp table m_map0 as select stay_id, s//3600 as hour, median(v) filter (where itemid in (220052,225312)) inv, median(v) filter (where itemid=220181) non
        from ce where itemid in (220052,225312,220181) and v between 20 and 250 group by 1,2""")
    con.execute("create temp table m_map as select stay_id, hour, coalesce(inv, non) v from m_map0")
    con.execute("create temp table m_bpi as select stay_id, hour, (inv is not null)::int v from m_map0 where coalesce(inv, non) is not null")
    cmp('map 平均动脉压', 'm_map', 'state_hourly', 'map'); cmp('bp_invasive', 'm_bpi', 'state_hourly', 'bp_invasive', tol=False)
    con.execute("""create temp table m_sbp as select stay_id, hour, coalesce(inv, non) v from (select stay_id, s//3600 as hour, median(v) filter (where itemid in (220050,225309)) inv, median(v) filter (where itemid=220179) non
        from ce where itemid in (220050,225309,220179) and v between 40 and 300 group by 1,2)""")
    cmp('sbp 收缩压', 'm_sbp', 'state_hourly', 'sbp')
    con.execute("""create temp table m_temp as select stay_id, s//3600 as hour, median(t) v from (
        select stay_id, s, case when itemid=223761 then (case when v between 25 and 45 then v else (v-32)/1.8 end)
                                else (case when v between 80 and 115 then (v-32)/1.8 else v end) end t
        from ce where itemid in (223761,223762) and v is not null) where t between 30 and 43 group by 1,2""")
    cmp('temp 体温', 'm_temp', 'state_hourly', 'temp')

if want('urine'):
    con.execute("""create temp table oe as select x.stay_id, x.itemid, x.value v, date_diff('second', c.intime, x.charttime)//3600 as hour
        from src.mimiciv_icu.outputevents x join c using (stay_id)
        where x.itemid in (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489)
          and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    con.execute("""create temp table m_ur as select stay_id, hour,
          case when count(*) filter (where itemid in (227488,227489)) > 0 then null else sum(v) filter (where itemid not in (227488,227489) and v between 0 and 5000) end v
        from oe group by 1,2""")
    cmp('urine 尿量', 'm_ur', 'state_hourly', 'urine')

if want('labs'):
    for var, l1, l2, lo, hi in [('creat', (50912, 52546), (52024,), 0.1, 25), ('k', (50971, 52610), (50822,), 1.5, 10), ('lactate', (), (50813, 53154), 0.1, 30), ('plt', (51265,), (), 1, 2000)]:
        ids = l1 + l2
        lvl = f"case when itemid in ({','.join(map(str, l1)) or 'null'}) then 1 else 2 end"
        con.execute(f"""create or replace temp table lab0 as select c.stay_id, {lvl} lvl, date_diff('second', c.intime, x.charttime) s, x.valuenum v,
              case when x.storetime >= x.charttime then x.storetime end st
            from src.mimiciv_hosp.labevents x join c on c.subject_id = x.subject_id
            where x.itemid in ({','.join(map(str, ids))}) and x.valuenum is not null and x.charttime >= c.intime
              and date_diff('second', c.intime, x.charttime) < c.e_s and x.valuenum between {lo} and {hi}""")
        con.execute("""create or replace temp table lab1 as select stay_id, lvl, s, median(v) v from (
              select *, rank() over (partition by stay_id, lvl, s order by st nulls last) rk from lab0) where rk = 1 group by 1,2,3""")
        con.execute(f"""create or replace temp table m_{var} as select stay_id, "hour", v from (
              select stay_id, s//3600 as hour, v, row_number() over (partition by stay_id, s//3600 order by lvl, s desc) rn from lab1) where rn = 1""")
        cmp(f'{var} 化验', f'm_{var}', 'state_hourly', var)

con.execute("""create temp table rel as select c.stay_id, c.e_s, c.obs_hours,
      cast(split_part(c.anchor_year_group, ' - ', 1) as int) + (year(c.intime) - c.anchor_year) ylo,
      ie.n is not null has_in, ie.last_h, pe.n is not null has_pr
    from c left join (select stay_id, count(*) n, max(date_diff('second', c.intime, x.endtime))/3600.0 last_h from src.mimiciv_icu.inputevents x join c using (stay_id) group by 1) ie using (stay_id)
    left join (select stay_id, count(*) n from src.mimiciv_icu.procedureevents group by 1) pe using (stay_id)""")
con.execute("create temp table rel2 as select *, (has_in or ylo <= 2017)::int in_rel, (has_pr or ylo <= 2017)::int pr_rel from rel")
r = one(f"""select count(*) filter (where r.in_rel <> s.input_reliable), count(*) filter (where r.pr_rel <> s.proc_reliable),
      count(*) filter (where (r.last_h is null) <> (s.input_last_h is null) or abs(r.last_h - s.input_last_h) > 1e-3), count(*) filter (where r.ylo <> s.stay_year_lo)
    from rel2 r join {P('static')} s using (stay_id)""")
print(f"input_reliable 不符 {r[0]}；proc_reliable 不符 {r[1]}；input_last_h 不符 {r[2]}；stay_year_lo 不符 {r[3]}")
con.execute("create temp table grid as select stay_id, unnest(range(obs_hours)) as hour from c")
con.execute("""create temp table g as select g.stay_id, g.hour, g.hour*3600 hs, least((g.hour+1)*3600, r.e_s) he, r.in_rel, r.pr_rel,
      case when r.in_rel = 0 then 'U' when r.ylo >= 2018 and r.has_in and g.hour >= r.last_h + 24 then 'U' else 'F' end base
    from grid g join rel2 r using (stay_id)""")

if want('infusions'):
    con.execute("""create temp table ie as select x.stay_id, x.itemid, x.ordercategorydescription ocd, x.rate, x.rateuom, x.patientweight pw,
          date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.endtime) b
        from src.mimiciv_icu.inputevents x join c using (stay_id)
        where x.itemid in (221906,222315,222168,221668,221385,225150,229420,221712,221744,225942,225154,221833,223258,225168,220970,225170,225171)""")
    def onoff(name, ids, cont):
        flt = f"itemid in ({','.join(map(str, ids))})" + (" and ocd = 'Continuous Med'" if cont else '')
        con.execute(f"""create or replace temp table m_{name} as
            select g.stay_id, g.hour, case when max(case when (i.b > i.a and i.a < g.he and i.b > g.hs) or (i.b <= i.a and i.a >= g.hs and i.a < g.he) then 1 else 0 end) = 1 then 1
                                           when any_value(g.base) = 'U' then null else 0 end v
            from g left join (select * from ie where {flt}) i on i.stay_id = g.stay_id and i.a < g.he and greatest(i.b, i.a + 1) > g.hs group by 1,2""")
        cmp(name, f'm_{name}', 'action_hourly', name, tol=False)
    onoff('norepi_on', (221906,), True)
    onoff('vasopressin_on', (222315,), True)
    onoff('sedative_on', (222168, 221668, 221385, 225150, 229420, 221712), True)
    onoff('opioid_on', (221744, 225942, 225154, 221833), True)
    onoff('insulin_on', (223258,), True)
    onoff('blood_on', (225168, 220970, 225170, 225171), False)
    con.execute("""create or replace temp table m_ner as
        select g.stay_id, g.hour,
          case when count(i.a) = 0 then (case when any_value(g.base) = 'U' then null else 0 end)
               when any_value(g.base) = 'U' then null
               when bool_or(i.d is null or i.d > 5) then null
               else sum(i.d * (least(i.b, g.he) - greatest(i.a, g.hs))) / (any_value(g.he) - any_value(g.hs)) end v
        from g left join (select *, case when rate is null then null when rateuom = 'mcg/kg/min' then rate
                                         when rateuom = 'mg/kg/min' then (case when pw = 1 then rate else rate * 1000 end) end d
                          from ie where itemid = 221906 and ocd = 'Continuous Med' and b > a) i
          on i.stay_id = g.stay_id and i.a < g.he and i.b > g.hs group by 1,2""")
    cmp('norepi_rate 剂量', 'm_ner', 'action_hourly', 'norepi_rate')

if want('o2'):
    lv_dev = {r['value_trimmed']: r['o2_support_level'] for r in csv.DictReader(open(PROJ / 'spec/mappings/mimic_o2_device.csv')) if r['o2_support_level'] != ''}
    lv_mode = {(r['itemid'], r['value']): {'invasive': 3, 'noninvasive': 2}.get(r['class']) for r in csv.DictReader(open(PROJ / 'spec/mappings/mimic_vent_mode.csv'))}
    con.execute("create temp table mapdev(val varchar, lvl int)"); con.executemany("insert into mapdev values (?,?)", [(k, int(v)) for k, v in lv_dev.items()])
    con.execute("create temp table mapmode(itemid int, val varchar, lvl int)"); con.executemany("insert into mapmode values (?,?,?)", [(int(k[0]), k[1], v) for k, v in lv_mode.items() if v])
    con.execute("""create temp table o2e as select stay_id, s, max(lvl) lvl from (
          select x.stay_id, date_diff('second', c.intime, x.charttime) s, coalesce(d.lvl, m.lvl) lvl
          from src.mimiciv_icu.chartevents x join c using (stay_id)
          left join mapdev d on x.itemid = 226732 and d.val = trim(x.value)
          left join mapmode m on x.itemid in (223849, 229314) and m.itemid = x.itemid and m.val = x.value
          where x.itemid in (226732, 223849, 229314) and x.value is not null
            and date_diff('second', c.intime, x.charttime) >= -50400 and date_diff('second', c.intime, x.charttime) < c.e_s)
        where lvl is not null group by 1,2""")
    con.execute("""create temp table o2in as select g.stay_id, g.hour, max(e.lvl) lvl from g join o2e e on e.stay_id = g.stay_id and e.s >= g.hs and e.s < g.he group by 1,2""")
    con.execute("""create temp table o2prev as select g.stay_id, g.hour, e.lvl, e.s from g asof join o2e e on e.stay_id = g.stay_id and e.s < g.hs""")
    con.execute("""create temp table m_o2 as select g.stay_id, g.hour, coalesce(i.lvl, case when p.s + 50400 > g.hs then p.lvl end) v
        from g left join o2in i using (stay_id, hour) left join o2prev p using (stay_id, hour)""")
    cmp('o2_support 吸氧方式', 'm_o2', 'action_hourly', 'o2_support', tol=False)
    con.execute("""create temp table pv as select distinct g.stay_id, g.hour from g join (select x.stay_id, date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.endtime) b
          from src.mimiciv_icu.procedureevents x join c using (stay_id) where x.itemid = 225792) p
        on p.stay_id = g.stay_id and ((p.b > p.a and p.a < g.he and p.b > g.hs) or (p.b <= p.a and p.a >= g.hs and p.a < g.he)) where g.pr_rel = 1""")
    con.execute("""create temp table m_vent as select m.stay_id, m.hour, case when m.v = 3 or pv.stay_id is not null then 1 when m.v is not null then 0 end v
        from m_o2 m left join pv using (stay_id, hour)""")
    cmp('vent_on 有创通气', 'm_vent', 'action_hourly', 'vent_on', tol=False)

if want('steroid'):
    rows = [(r['drug_lower'], r['route']) for r in csv.DictReader(open(PROJ / 'spec/mappings/mimic_steroid_rx.csv')) if r['systemic_steroid'] == '1']
    con.execute("create temp table mapst(d varchar, r varchar)"); con.executemany("insert into mapst values (?,?)", rows)
    con.execute("""create temp table rx as select c.stay_id, date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.stoptime) b
        from src.mimiciv_hosp.prescriptions x join c on c.hadm_id = x.hadm_id join mapst m on m.d = lower(x.drug) and m.r = coalesce(x.route, '(null)')
        where x.starttime is not null""")
    con.execute("""create temp table m_st as select g.stay_id, g.hour, max(case when r.a is null then 0 when r.b is not null and r.b > r.a and r.a < g.he and r.b > g.hs then 1
              when (r.b is null or r.b <= r.a) and r.a >= g.hs and r.a < g.he then 1 else 0 end) v
        from g left join rx r on r.stay_id = g.stay_id and r.a < g.he group by 1,2""")
    cmp('steroid_on 激素', 'm_st', 'action_hourly', 'steroid_on', tol=False)
print('完成', f'{time.time()-T0:.0f}s')
