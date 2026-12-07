import csv, sys, time, duckdb
from pathlib import Path
ROOT = Path.home() / '数据库' / '重症数据库'
PROJ = Path.home() / 'Documents' / '研究项目' / 'icu_world_model'
MAP = PROJ / 'spec' / 'mappings'
OUT = Path.home() / '研究数据' / 'icu_world_model' / 'mimic'
TMP = (Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp'); TMP.mkdir(exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute(f"ATTACH '{ROOT / 'MIMIC-IV-3.1' / 'mimic.duckdb'}' AS src (READ_ONLY)")
con.execute("SET threads=8")
T0 = time.time()
def one(s): return con.execute(s).fetchone()
def ex(s): con.execute(s)
P = lambda t: f"read_parquet('{OUT / (t + '.parquet')}')"
only = set(sys.argv[1:])
def want(k): return not only or k in only
def rows(f): return list(csv.DictReader(open(MAP / f)))
ITEMS = rows('mimic_items.csv')
def ids(table, variable, note=None):
    return ','.join(r['itemid'] for r in ITEMS if r['table'] == table and r['variable'] == variable and (note is None or r['note'] == note))
COLS = {(r['table'], r['column']): r for r in csv.DictReader(open(PROJ / 'spec' / 'columns.csv'))}
def rng(col, t='state_hourly'):
    r = COLS[(t, col)]; return float(r['range_lo']), float(r['range_hi'])
NBAD = [0]
def cmp(name, mine, table, col, tol=True):
    c = f"(abs(a.{col}-m.v) > 1e-4*greatest(1, abs(m.v)))" if tol else f"(a.{col} <> m.v)"
    r = one(f"""select count(*), count(a.{col}), count(m.v), count(*) filter (where (a.{col} is null) <> (m.v is null)),
            count(*) filter (where a.{col} is not null and m.v is not null and {c})
        from {P(table)} a left join {mine} m using (stay_id, hour)""")
    extra = one(f"select count(*) from {mine} m anti join {P(table)} a using (stay_id, hour) where m.v is not null")[0]
    ok = r[3] == 0 and r[4] == 0 and extra == 0
    if not ok: NBAD[0] += 1
    print(f"[{'OK ' if ok else 'DIFF'}] {table[:6]}.{name:24s} 提取非空 {r[1]:>9,} | 我算非空 {r[2]:>9,} | 一空一非空 {r[3]:>6,} | 数值不同 {r[4]:>6,} | 网格外 {extra} | {time.time()-T0:4.0f}s", flush=True)
def cmp1(name, mine, table, col, kind='exact'):
    c = {'exact': f"a.{col} is distinct from m.v", 'num': f"(a.{col} is null) <> (m.v is null) or abs(a.{col} - m.v) > 1e-3 * greatest(1, abs(m.v))"}[kind]
    r = one(f"select count(*), count(a.{col}), count(m.v), count(*) filter (where {c}) from {P(table)} a left join {mine} m using (stay_id)")
    ok = r[3] == 0
    if not ok: NBAD[0] += 1
    print(f"[{'OK ' if ok else 'DIFF'}] {table[:7]}.{name:26s} 住院 {r[0]:>7,} | 提取非空 {r[1]:>7,} | 我算非空 {r[2]:>7,} | 不同 {r[3]:>6,} | {time.time()-T0:4.0f}s", flush=True)

ex(f"""create temp table c as select *, least(out_s, case when my_icu_death then dt_s else 999999999 end, 604800) e_s from (
  select o.stay_id, i.subject_id, i.hadm_id, i.intime, i.outtime, i.first_careunit, date_diff('second', i.intime, i.outtime) out_s,
     a.admittime, a.dischtime, a.admission_type, a.race, a.hospital_expire_flag hef, p.gender, p.anchor_age, p.anchor_year, p.anchor_year_group,
     coalesce(a.deathtime, case when a.hospital_expire_flag = 1 then a.dischtime end) dt,
     date_diff('second', i.intime, coalesce(a.deathtime, case when a.hospital_expire_flag = 1 then a.dischtime end)) dt_s,
     (coalesce(a.deathtime, case when a.hospital_expire_flag = 1 then a.dischtime end) >= i.intime
       and coalesce(a.deathtime, case when a.hospital_expire_flag = 1 then a.dischtime end) <= i.outtime + interval 1 hour) is true my_icu_death
  from {P('outcome')} o join src.mimiciv_icu.icustays i using (stay_id)
  join src.mimiciv_hosp.admissions a on a.hadm_id = i.hadm_id join src.mimiciv_hosp.patients p on p.subject_id = i.subject_id)""")
ex("""create temp table rel2 as select c.stay_id, c.e_s, cast(split_part(c.anchor_year_group, ' - ', 1) as int) + (year(c.intime) - c.anchor_year) ylo,
      cast(split_part(c.anchor_year_group, ' - ', 2) as int) + (year(c.intime) - c.anchor_year) yhi,
      ie.n is not null has_in, ie.last_h, pe.n is not null has_pr
    from c left join (select stay_id, count(*) n, max(date_diff('second', c.intime, x.endtime))/3600.0 last_h from src.mimiciv_icu.inputevents x join c using (stay_id) group by 1) ie using (stay_id)
    left join (select stay_id, count(*) n from src.mimiciv_icu.procedureevents group by 1) pe using (stay_id)""")
ex("""create temp table g as select c.stay_id, h as hour, h*3600 hs, least((h+1)*3600, c.e_s) he, (r.has_in or r.ylo <= 2017)::int in_rel, (r.has_pr or r.ylo <= 2017)::int pr_rel,
      case when not (r.has_in or r.ylo <= 2017) then 'U' when r.ylo >= 2018 and r.has_in and h >= r.last_h + 24 then 'U' else 'F' end base
    from c join rel2 r using (stay_id), unnest(range(((c.e_s + 3599) // 3600)::bigint)) t(h)""")
print('网格行数', one('select count(*) from g')[0])

if want('state'):
    need = ','.join([ids('chartevents', v) for v in ('dbp', 'rr', 'gcs_eye', 'gcs_verbal', 'gcs_motor', 'rass')])
    ex(f"""create temp table ce as select x.stay_id, x.itemid, x.valuenum v, x.value, date_diff('second', c.intime, x.charttime) s
        from src.mimiciv_icu.chartevents x join c using (stay_id)
        where x.itemid in ({need}) and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    lo, hi = rng('dbp')
    ex(f"""create temp table m_dbp as select stay_id, hour, coalesce(inv, non) v from (select stay_id, s//3600 as hour,
          median(v) filter (where itemid in ({ids('chartevents','dbp','invasive')})) inv, median(v) filter (where itemid in ({ids('chartevents','dbp','noninvasive')})) non
        from ce where itemid in ({ids('chartevents','dbp')}) and v between {lo} and {hi} group by 1,2)""")
    cmp('dbp', 'm_dbp', 'state_hourly', 'dbp')
    lo, hi = rng('rr')
    ex(f"create temp table m_rr as select stay_id, s//3600 as hour, median(v) v from ce where itemid in ({ids('chartevents','rr')}) and v between {lo} and {hi} group by 1,2")
    cmp('rr', 'm_rr', 'state_hourly', 'rr')
    ex("""create temp table m_rass as select stay_id, hour, v from (select stay_id, s//3600 as hour, min(v) v, row_number() over (partition by stay_id, s//3600 order by s desc) rn
        from ce where itemid = 228096 and v between -5 and 4 group by stay_id, s) where rn = 1""")
    cmp('rass', 'm_rass', 'state_hourly', 'rass', tol=False)
    ex("""create temp table gr as select stay_id, s, itemid, v, value from ce where (itemid = 220739 and v between 1 and 4) or (itemid = 223900 and v between 1 and 5) or (itemid = 223901 and v between 1 and 6)""")
    ex("""create temp table ga as select stay_id, s, s//3600 as hour, min(v) filter (where itemid = 220739) e, min(v) filter (where itemid = 223900) vb, min(v) filter (where itemid = 223901) mo
        from gr group by 1,2""")
    ex("""create temp table gtot as select * from (select *, e + vb + mo tot, row_number() over (partition by stay_id, hour order by e + vb + mo, s desc) rn from ga
        where e is not null and vb is not null and mo is not null) where rn = 1""")
    ex("""create temp table glast as select stay_id, hour, arg_max(e, s) filter (where e is not null) e, arg_max(vb, s) filter (where vb is not null) vb, arg_max(mo, s) filter (where mo is not null) mo from ga group by 1,2""")
    ex("""create temp table gh as select l.stay_id, l.hour, t.tot, case when t.stay_id is not null then t.e else l.e end e, case when t.stay_id is not null then t.vb else l.vb end vb,
          case when t.stay_id is not null then t.mo else l.mo end mo from glast l left join gtot t using (stay_id, hour)""")
    for col, f in [('gcs', 'tot'), ('gcs_eye', 'e'), ('gcs_verbal', 'vb'), ('gcs_motor', 'mo')]:
        ex(f"create or replace temp table mm as select stay_id, hour, {f} v from gh"); cmp(col, 'mm', 'state_hourly', col, tol=False)
    ex("create temp table m_unt as select stay_id, s//3600 as hour, max((itemid = 223900 and value = 'No Response-ETT')::int) v from gr group by 1,2")
    cmp('gcs_verbal_untestable', 'm_unt', 'state_hourly', 'gcs_verbal_untestable', tol=False)
    ex(f"""create temp table oe as select x.stay_id, x.itemid, x.value v, date_diff('second', c.intime, x.charttime)//3600 as hour
        from src.mimiciv_icu.outputevents x join c using (stay_id)
        where x.itemid in ({ids('outputevents','urine')},{ids('outputevents','urine_irrig')}) and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    ex(f"""create temp table m_un as select g.stay_id, g.hour, coalesce(o.n, 0) v, coalesce(o.ir, 0) ir from g left join (
          select stay_id, hour, count(*) filter (where itemid in ({ids('outputevents','urine')}) and v between 0 and 5000) n, max((itemid in ({ids('outputevents','urine_irrig')}))::int) ir from oe group by 1,2) o using (stay_id, hour)""")
    cmp('urine_n', 'm_un', 'state_hourly', 'urine_n', tol=False)
    ex("create temp table m_ir as select stay_id, hour, ir v from m_un"); cmp('urine_irrig', 'm_ir', 'state_hourly', 'urine_irrig', tol=False)

if want('labs'):
    labrows = [r for r in ITEMS if r['table'] == 'labevents' and r['variable'] not in ('specimen type', 'fio2')]
    ex("create temp table mapl(itemid int, variable varchar, lvl int)")
    con.executemany("insert into mapl values (?,?,?)", [(int(r['itemid']), r['variable'], 2 if r['unit_or_fluid_category'].endswith('Blood Gas') else 1) for r in labrows])
    ex("create temp table rngs(variable varchar, lo double, hi double)")
    con.executemany("insert into rngs values (?,?,?)", [(r['column'], float(r['range_lo']), float(r['range_hi'])) for (t, c_), r in COLS.items() if t == 'lab_hourly_avail' and r['range_lo'] != '' and c_ != 'hour'])
    print('化验对照: 项目', one('select count(*), count(distinct variable) from mapl'), '范围', one('select count(*) from rngs'))
    r = one("select count(*) from (select specimen_id from src.mimiciv_hosp.labevents where itemid = 52033 and value is not null group by 1 having count(distinct value) > 1)")
    print('同一标本有多个不同标本类型取值的标本数:', '<10' if 0 < r[0] < 10 else r[0])
    ex("create temp table spec as select specimen_id, max((value = 'ART.')::int) art from src.mimiciv_hosp.labevents where itemid = 52033 and value is not null group by 1")
    ex("""create temp table cand as
        select c.stay_id, m.variable, x.itemid::varchar as source, m.lvl, date_diff('second', c.intime, x.charttime) s,
               case when x.storetime >= x.charttime then date_diff('second', c.intime, x.storetime) end st, x.valuenum v,
               case when m.lvl = 2 then sp.art end art, c.e_s
        from src.mimiciv_hosp.labevents x join mapl m on m.itemid = x.itemid join c on c.subject_id = x.subject_id
        left join spec sp on sp.specimen_id = x.specimen_id
        where x.valuenum is not null and x.charttime >= c.intime - interval 7 day and date_diff('second', c.intime, x.charttime) < c.e_s
        union all
        select c.stay_id, 'glucose', 'chart:225664', 3, date_diff('second', c.intime, x.charttime),
               case when x.storetime >= x.charttime then date_diff('second', c.intime, x.storetime) end, x.valuenum, null, c.e_s
        from src.mimiciv_icu.chartevents x join c using (stay_id)
        where x.itemid = 225664 and x.valuenum is not null and x.charttime >= c.intime - interval 7 day and date_diff('second', c.intime, x.charttime) < c.e_s""")
    ex("create temp table cand2 as select d.* from cand d join rngs r using (variable) where d.v between r.lo and r.hi")
    r = one(f"""with a as (select stay_id, variable, source, round(draw_min*60)::bigint s, round(avail_min*60)::bigint st, value::float v, arterial art, count(*) n from {P('lab_events')} group by all),
                 b as (select stay_id, variable, source, s, st, v::float v, art, count(*) n from cand2 group by all)
            select (select sum(n) from a), (select sum(n) from b), count(*) filter (where a.n is null), count(*) filter (where b.n is null), count(*) filter (where a.n <> b.n)
            from a full join b on a.stay_id = b.stay_id and a.variable = b.variable and a.source = b.source and a.s = b.s and a.st is not distinct from b.st and a.v = b.v and a.art is not distinct from b.art""")
    okl = r[0] == r[1] and r[2] == 0 and r[3] == 0 and r[4] == 0
    if not okl: NBAD[0] += 1
    print(f"[{'OK ' if okl else 'DIFF'}] lab_events 明细：提取 {r[0]:,} 行 | 我算 {r[1]:,} 行 | 只在我这边的组 {r[2]} | 只在提取那边的组 {r[3]} | 条数不同的组 {r[4]} | {time.time()-T0:.0f}s", flush=True)
    ex("""create temp table ded as select stay_id, variable, lvl, s, min(st) st, median(v) v, bool_or(art is null) art_unknown, any_value(e_s) e_s from (
          select *, rank() over (partition by stay_id, variable, lvl, s order by st nulls last) rk from cand2
          where not (variable in ('ph','pao2','paco2','be') and art is not distinct from 0)) where rk = 1 group by 1,2,3,4""")
    ex("""create temp table hs as select stay_id, variable, hour, v, lvl, art_unknown from (select *, s//3600 as hour, row_number() over (partition by stay_id, variable, s//3600 order by lvl, s desc) rn from ded where s >= 0) where rn = 1""")
    ex("""create temp table ha as select stay_id, variable, hour, v from (select *, st//3600 as hour, row_number() over (partition by stay_id, variable, st//3600 order by lvl, s desc) rn from ded where s >= 0 and st is not null and st < e_s) where rn = 1""")
    for var in [r[0] for r in con.execute("select variable from rngs order by 1").fetchall()]:
        ex(f"create or replace temp table mm as select stay_id, hour, v from hs where variable = '{var}'"); cmp(var, 'mm', 'state_hourly', var)
        ex(f"create or replace temp table mm as select stay_id, hour, v from ha where variable = '{var}'"); cmp(var + '(可得时间)', 'mm', 'lab_hourly_avail', var)
    ex("create temp table m_bg as select stay_id, hour, max(art_unknown::int) v from hs where variable in ('ph','pao2','paco2','be') group by 1,2")
    cmp('bg_specimen_unknown', 'm_bg', 'state_hourly', 'bg_specimen_unknown', tol=False)

if want('action'):
    inp = [r for r in ITEMS if r['table'] == 'inputevents' and not r['variable'].startswith('fluid')]
    ex("create temp table mapi(itemid int, variable varchar, anyrow boolean)")
    con.executemany("insert into mapi values (?,?,?)", [(int(r['itemid']), r['variable'], r['note'] == 'any row') for r in inp])
    ex("""create temp table ie as select x.stay_id, x.itemid, m.variable, x.rate, x.rateuom, x.patientweight pw,
          date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.endtime) b
        from src.mimiciv_icu.inputevents x join mapi m on m.itemid = x.itemid join c using (stay_id)
        where m.anyrow or x.ordercategorydescription = 'Continuous Med'""")
    for var in ['epi', 'phenyl', 'dopa', 'dobutamine', 'milrinone', 'antihtn', 'nmb', 'diuretic', 'k_repl', 'mg_repl', 'bicarb']:
        ex(f"""create or replace temp table mm as select g.stay_id, g.hour, case when count(i.a) > 0 then 1 when any_value(g.base) = 'U' then null else 0 end v
            from g left join (select * from ie where variable = '{var}') i on i.stay_id = g.stay_id
              and i.a < g.he and (case when i.b > i.a then i.b else i.a + 1 end) > g.hs group by 1,2""")
        cmp(var + '_on', 'mm', 'action_hourly', var + '_on', tol=False)
    dose = {'epi': ("case when rateuom = 'mcg/kg/min' then rate end", 5), 'dopa': ("case when rateuom = 'mcg/kg/min' then rate end", 50),
            'phenyl': ("case when rateuom = 'mcg/kg/min' then rate when rateuom = 'mcg/min' and pw > 0 then rate / pw end", 20),
            'vasopressin': ("case when rateuom = 'units/hour' then rate / 60 when rateuom = 'units/min' then rate end", 0.2)}
    for var, (d, cap) in dose.items():
        ex(f"""create or replace temp table mm as select g.stay_id, g.hour,
              case when count(i.a) = 0 then (case when any_value(g.base) = 'U' then null else 0 end)
                   when any_value(g.base) = 'U' then null when bool_or(i.d is null or i.d > {cap} or i.d < 0) then null
                   else sum(case when i.b > i.a then i.d * (least(i.b, g.he) - greatest(i.a, g.hs)) else 0 end) / (any_value(g.he) - any_value(g.hs)) end v
            from g left join (select *, {d} d from ie where variable = '{var}') i on i.stay_id = g.stay_id
              and i.a < g.he and (case when i.b > i.a then i.b else i.a + 1 end) > g.hs group by 1,2""")
        cmp(var + '_rate', 'mm', 'action_hourly', var + '_rate')
    fl = [(int(r['itemid']), r['ordercategoryname'], r['amountuom_lower']) for r in rows('mimic_fluid_items.csv') if r['counts_as_fluid_volume'] == '1']
    ex("create temp table mapf(itemid int, cat varchar, uom varchar)"); con.executemany("insert into mapf values (?,?,?)", fl)
    ex("""create temp table fe as select x.stay_id, x.amount, date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.endtime) b
        from src.mimiciv_icu.inputevents x join mapf m on m.itemid = x.itemid and m.cat = x.ordercategoryname and m.uom = lower(x.amountuom) join c using (stay_id) where x.amount > 0""")
    ex("""create temp table m_fl as select g.stay_id, g.hour, case when any_value(g.base) = 'U' then null else coalesce(sum(case when f.b > f.a then f.amount * (least(f.b, g.he) - greatest(f.a, g.hs)) / (f.b - f.a) else f.amount end), 0) end v
        from g left join fe f on f.stay_id = g.stay_id and f.a < g.he and (case when f.b > f.a then f.b else f.a + 1 end) > g.hs group by 1,2""")
    cmp('fluid_ml', 'm_fl', 'action_hourly', 'fluid_ml')
    ex("create temp table m_fk as select stay_id, hour, (v is not null)::int v from m_fl"); cmp('fluid_known', 'm_fk', 'action_hourly', 'fluid_known', tol=False)
    abx = ','.join(r['itemid'] for r in rows('mimic_abx_items.csv') if r['is_antibiotic'] == '1')
    ex(f"""create temp table ab as select stay_id, itemid, min(a) a from (select x.stay_id, x.itemid, date_diff('second', c.intime, x.starttime) a, c.e_s
          from src.mimiciv_icu.inputevents x join c using (stay_id) where x.ordercategoryname = '08-Antibiotics (IV)' and x.itemid in ({abx})) where a >= 0 and a < e_s group by 1,2""")
    ex("""create temp table m_ab as select g.stay_id, g.hour, case when g.base = 'U' then null when h.stay_id is not null then 1 else 0 end v
        from g left join (select distinct stay_id, a//3600 as hour from ab) h using (stay_id, hour)""")
    cmp('abx_start', 'm_ab', 'action_hourly', 'abx_start', tol=False)
    ex(f"""create temp table ce2 as select x.stay_id, x.itemid, x.valuenum v, x.value, date_diff('second', c.intime, x.charttime) s
        from src.mimiciv_icu.chartevents x join c using (stay_id)
        where x.itemid in (223835, 220339, 223834, 227582, {ids('chartevents','rrt_on')}) and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    conv = "case when v between 0.2 and 1 then v * 100 when v between 21 and 100 then v end"
    ex(f"create temp table f1 as select stay_id, s//3600 as hour, median({conv}) v from ce2 where itemid = 223835 and {conv} is not null group by 1,2")
    ex(f"""create temp table f2 as select stay_id, s//3600 as hour, median({conv}) v from (select c.stay_id, x.valuenum v, date_diff('second', c.intime, x.charttime) s
          from src.mimiciv_hosp.labevents x join c on c.subject_id = x.subject_id where x.itemid = 50816 and x.valuenum is not null and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s)
        where {conv} is not null group by 1,2""")
    ex("create temp table m_fio2 as select stay_id, hour, coalesce(f1.v, f2.v) v from f1 full join f2 using (stay_id, hour)")
    cmp('fio2', 'm_fio2', 'action_hourly', 'fio2')
    ex("create temp table m_peep as select stay_id, s//3600 as hour, median(v) v from ce2 where itemid = 220339 and v between 0 and 30 group by 1,2"); cmp('peep', 'm_peep', 'action_hourly', 'peep')
    ex("create temp table m_flow as select stay_id, s//3600 as hour, median(v) v from ce2 where itemid in (223834, 227582) and v between 0 and 80 group by 1,2"); cmp('o2_flow', 'm_flow', 'action_hourly', 'o2_flow')
    ex(f"""create temp table rr1 as select distinct g.stay_id, g.hour from g join (select stay_id, s from ce2 where itemid in ({ids('chartevents','rrt_on')}) and value is not null and (itemid <> 225965 or value = 'In use')) e
        on e.stay_id = g.stay_id and e.s < g.he and e.s + 14400 > g.hs""")
    ex(f"""create temp table rr2 as select distinct g.stay_id, g.hour from g join (select x.stay_id, date_diff('second', c.intime, x.starttime) a, date_diff('second', c.intime, x.endtime) b
          from src.mimiciv_icu.procedureevents x join c using (stay_id) where x.itemid in ({ids('procedureevents','rrt_on')})) p
        on p.stay_id = g.stay_id and p.a < g.he and (case when p.b > p.a then p.b else p.a + 1 end) > g.hs where g.pr_rel = 1""")
    ex("""create temp table m_rrt as select g.stay_id, g.hour, case when a.stay_id is not null or b.stay_id is not null then 1 when g.pr_rel = 1 then 0 end v
        from g left join rr1 a using (stay_id, hour) left join rr2 b using (stay_id, hour)""")
    cmp('rrt_on', 'm_rrt', 'action_hourly', 'rrt_on', tol=False)
    ex("create temp table mapc(source varchar, val varchar, lvl int)"); con.executemany("insert into mapc values (?,?,?)", [(r['source'], r['value'], int(r['care_limit_level'])) for r in rows('mimic_code_status.csv') if r['care_limit_level'] != ''])
    ex("""create temp table cl as select stay_id, s, max(lvl) lvl from (
          select c.stay_id, date_diff('second', c.intime, x.charttime) s, m.lvl from src.mimiciv_icu.chartevents x join c on c.hadm_id = x.hadm_id
            join mapc m on m.source = 'chartevents ' || x.itemid::varchar and m.val = x.value where x.itemid in (223758, 228687)
          union all
          select c.stay_id, date_diff('second', c.intime, o.ordertime), m.lvl from src.mimiciv_hosp.poe o join c on c.hadm_id = o.hadm_id
            join src.mimiciv_hosp.poe_detail d on d.poe_id = o.poe_id and d.field_name = 'Code status'
            join mapc m on m.source = 'poe ' || o.transaction_type and m.val = d.field_value
          where o.order_type = 'General Care' and o.order_subtype = 'Code status' and o.transaction_type in ('New', 'Change')) group by 1,2""")
    ex("create temp table m_cl as select g.stay_id, g.hour, e.lvl v from g asof left join cl e on e.stay_id = g.stay_id and e.s < g.he")
    cmp('care_limit', 'm_cl', 'action_hourly', 'care_limit', tol=False)

if want('static'):
    S = 'static'
    ex("""create temp table st as select c.stay_id, c.subject_id::varchar patient_id, r.ylo, r.yhi, least(c.anchor_age + year(c.intime) - c.anchor_year, 90) age, c.gender sex, c.race,
          greatest(date_diff('second', c.admittime, c.intime) / 3600.0, 0) pre_h, hour(c.intime) clock,
          case c.first_careunit when 'Medical Intensive Care Unit (MICU)' then 'medical' when 'Surgical Intensive Care Unit (SICU)' then 'surgical' when 'Trauma SICU (TSICU)' then 'surgical'
            when 'Cardiac Vascular Intensive Care Unit (CVICU)' then 'cardiac' when 'Coronary Care Unit (CCU)' then 'cardiac' when 'Neuro Surgical Intensive Care Unit (Neuro SICU)' then 'neuro'
            when 'Medical/Surgical Intensive Care Unit (MICU/SICU)' then 'mixed' when 'Intensive Care Unit (ICU)' then 'mixed' end unit_type,
          case when r.yhi <= 2016 then 'train' when r.ylo >= 2017 then 'test' else 'straddle' end split_time
        from c join rel2 r using (stay_id)""")
    for col, f, k in [('patient_id', 'patient_id', 'exact'), ('stay_year_lo', 'ylo', 'exact'), ('stay_year_hi', 'yhi', 'exact'), ('age', 'age', 'exact'), ('sex', 'sex', 'exact'), ('race', 'race', 'exact'),
                      ('pre_icu_hours', 'pre_h', 'num'), ('admit_clock_hour', 'clock', 'exact'), ('unit_type', 'unit_type', 'exact'), ('split_time', 'split_time', 'exact')]:
        ex(f"create or replace temp table mm as select stay_id, {f} v from st"); cmp1(col, 'mm', S, col, k)
    r = one(f"select count(*) filter (where db <> 'mimic'), count(*) filter (where first_stay_certain <> 1) from {P(S)}"); print('   db 不是 mimic 的行', r[0], '| first_stay_certain 不是 1 的行', r[1])
    ex("""create or replace temp table mm as select stay_id, case when rn <= (70 * n) // 100 then 'train' when rn <= (70 * n) // 100 + (15 * n) // 100 then 'val' else 'test' end v from (
          select stay_id, row_number() over (partition by hef order by md5('20261109-' || subject_id::varchar)) rn, count(*) over (partition by hef) n from c)""")
    cmp1('split', 'mm', S, 'split')
    ex("""create temp table cw as select x.stay_id, x.itemid, x.valuenum v, date_diff('second', c.intime, x.charttime) s from src.mimiciv_icu.chartevents x join c using (stay_id)
        where x.itemid in (220045, 226512, 226531, 224639, 226730) and x.valuenum is not null and date_diff('second', c.intime, x.charttime) >= -86400""")
    ex("create or replace temp table mm as select stay_id, min(s) / 60.0 v from cw where itemid = 220045 and s >= 0 group by 1"); cmp1('first_hr_min', 'mm', S, 'first_hr_min', 'num')
    ex("""create temp table wt as select stay_id, pri, s, median(kg) kg from (select stay_id, s, case itemid when 226512 then 1 when 226531 then 2 else 3 end pri, case when itemid = 226531 then v * 0.453592 else v end kg
          from cw where itemid in (226512, 226531, 224639) and s < 86400) where kg between 30 and 300 group by 1,2,3""")
    ex("create temp table wt1 as select stay_id, kg, s / 3600.0 h from (select *, row_number() over (partition by stay_id order by pri, s) rn from wt) where rn = 1")
    ex("create or replace temp table mm as select stay_id, kg v from wt1"); cmp1('weight_kg', 'mm', S, 'weight_kg', 'num')
    ex("create or replace temp table mm as select stay_id, h v from wt1"); cmp1('weight_h', 'mm', S, 'weight_h', 'num')
    ex("""create or replace temp table mm as select stay_id, v from (select stay_id, s, median(v) v, row_number() over (partition by stay_id order by s) rn from cw where itemid = 226730 and s < 86400 and v between 120 and 220 group by 1,2) where rn = 1""")
    cmp1('height_cm', 'mm', S, 'height_cm', 'num')
    ex("""create or replace temp table mm as select stay_id, curr_service v from (select c.stay_id, x.curr_service, row_number() over (partition by c.stay_id order by x.transfertime desc) rn
          from src.mimiciv_hosp.services x join c on c.hadm_id = x.hadm_id where x.transfertime <= c.intime) where rn = 1""")
    cmp1('service_at_admit', 'mm', S, 'service_at_admit')
    ex("create temp table mapp(et varchar, cu varchar, cls varchar)"); con.executemany("insert into mapp values (?,?,?)", [(r['previous_eventtype'], r['previous_careunit'], r['admit_source']) for r in rows('mimic_prev_location.csv')])
    ex("""create temp table prev as select stay_id, eventtype, careunit from (select c.stay_id, t.eventtype, t.careunit, row_number() over (partition by c.stay_id order by t.intime desc, (t.eventtype = 'discharge')::int, t.transfer_id desc) rn
          from src.mimiciv_hosp.transfers t join c on c.subject_id = t.subject_id where t.intime < c.intime and t.intime > c.intime - interval 14 day) where rn = 1""")
    ex("""create temp table adm as select c.stay_id, case when p.stay_id is null then 'direct' else m.cls end v, (p.stay_id is not null and m.cls is null) unmatched
        from c left join prev p using (stay_id) left join mapp m on m.et = p.eventtype and m.cu = coalesce(p.careunit, '')""")
    print('   入科来源对照表匹配不上的住院:', one('select count(*) from adm where unmatched')[0])
    cmp1('admit_source', 'adm', S, 'admit_source')
    ex("create or replace temp table mm as select stay_id, (v = 'operating_room')::int v from adm"); cmp1('surgical', 'mm', S, 'surgical')
    ex("create or replace temp table mm as select a.stay_id, (a.v = 'operating_room' and c.admission_type in ('ELECTIVE', 'SURGICAL SAME DAY ADMISSION'))::int v from adm a join c using (stay_id)"); cmp1('elective_surgery', 'mm', S, 'elective_surgery')
    CM = {'diabetes': (['250'], ['E08', 'E09', 'E10', 'E11', 'E13']), 'hiv': (['042'], ['B20', 'B21', 'B22', 'B23', 'B24']), 'copd': (['491', '492', '496'], ['J41', 'J42', 'J43', 'J44']),
          'chronic_dialysis': (['5856', 'V4511', 'V4512', 'V560', 'V568'], ['N186', 'Z992']), 'chf': (['428'], ['I50']), 'ckd': (['585'], ['N18']),
          'cirrhosis': (['5712', '5715', '5716'], ['K703', 'K717', 'K743', 'K744', 'K745', 'K746']), 'metastatic_cancer': (['196', '197', '198', '199'], ['C77', 'C78', 'C79', 'C80']),
          'lymphoma': (['200', '201', '202'], ['C81', 'C82', 'C83', 'C84', 'C85', 'C88', 'C96']), 'leukemia': (['204', '205', '206', '207', '208'], ['C91', 'C92', 'C93', 'C94', 'C95']),
          'immunosupp': (['279', 'V42', 'V5865', 'V5812'], ['D80', 'D81', 'D82', 'D83', 'D84', 'D89', 'Z94', 'Z7952', 'Z9221'])}
    def cond(a9, a10):
        c9 = ' or '.join(f"starts_with(d.icd_code, '{p}')" for p in a9); c10 = ' or '.join(f"starts_with(d.icd_code, '{p}')" for p in a10)
        return f"((d.icd_version = 9 and ({c9})) or (d.icd_version = 10 and ({c10})))"
    sel = ', '.join(f"max(({cond(*v)})::int) {k}" for k, v in CM.items())
    ex(f"create temp table dx_idx as select c.stay_id, {sel} from c join src.mimiciv_hosp.diagnoses_icd d on d.hadm_id = c.hadm_id group by 1")
    ex(f"""create temp table dx_pri as select c.stay_id, {sel} from c join src.mimiciv_hosp.admissions a on a.subject_id = c.subject_id and a.dischtime < c.intime
        join src.mimiciv_hosp.diagnoses_icd d on d.hadm_id = a.hadm_id group by 1""")
    for k in CM:
        ex(f"create or replace temp table mm as select stay_id, {k} v from dx_idx"); cmp1(k, 'mm', S, k)
        ex(f"create or replace temp table mm as select stay_id, {k} v from dx_pri"); cmp1(k + '_prior', 'mm', S, k + '_prior')

if want('outcome'):
    O = 'outcome'
    ex("""create temp table oc as select stay_id, out_s / 3600.0 los, case when my_icu_death then dt_s / 3600.0 end dh, case when hef = 1 then dt_s / 3600.0 end hdh,
          case when least(out_s, case when my_icu_death then dt_s else 999999999 end) > 604800 then 'truncated_168h' when my_icu_death then 'death' else 'discharge' end er from c""")
    for col, f, k in [('icu_los_h', 'los', 'num'), ('death_hour', 'dh', 'num'), ('hosp_death_hour', 'hdh', 'num'), ('end_reason', 'er', 'exact')]:
        ex(f"create or replace temp table mm as select stay_id, {f} v from oc"); cmp1(col, 'mm', O, col, k)
    ex("create temp table mapn(et varchar, cu varchar, cls varchar)"); con.executemany("insert into mapn values (?,?,?)", [(r['next_eventtype'], r['next_careunit'], r['icu_disch_to'].split(' (')[0]) for r in rows('mimic_next_location.csv')])
    ex("""create temp table nx as select stay_id, eventtype, careunit from (select c.stay_id, t.eventtype, t.careunit, row_number() over (partition by c.stay_id order by t.intime, t.transfer_id) rn
          from src.mimiciv_hosp.transfers t join c on c.hadm_id = t.hadm_id where t.intime >= c.outtime) where rn = 1""")
    ex("""create or replace temp table mm as select c.stay_id, case when c.my_icu_death then 'death' else m.cls end v from c left join nx n using (stay_id) left join mapn m on m.et = n.eventtype and m.cu = coalesce(n.careunit, '')""")
    cmp1('icu_disch_to', 'mm', O, 'icu_disch_to')
    ex("""create or replace temp table mm as select c.stay_id, min(date_diff('second', c.outtime, i.intime)) / 3600.0 v from c join src.mimiciv_icu.icustays i on i.hadm_id = c.hadm_id and i.stay_id <> c.stay_id and i.intime >= c.outtime group by 1""")
    cmp1('icu_readmit_gap_h', 'mm', O, 'icu_readmit_gap_h', 'num')

if want('cohort'):
    r = one("""with s as (select i.*, p.anchor_age + (year(i.intime) - p.anchor_year) age from src.mimiciv_icu.icustays i join src.mimiciv_hosp.patients p using (subject_id)
      where first_careunit in ('Medical Intensive Care Unit (MICU)','Medical/Surgical Intensive Care Unit (MICU/SICU)','Cardiac Vascular Intensive Care Unit (CVICU)','Surgical Intensive Care Unit (SICU)','Coronary Care Unit (CCU)','Trauma SICU (TSICU)','Neuro Surgical Intensive Care Unit (Neuro SICU)','Intensive Care Unit (ICU)')),
    f as (select * from (select *, row_number() over (partition by subject_id order by intime, outtime nulls last, stay_id) rn from s where age >= 18) where rn = 1),
    g6 as (select f.stay_id, f.intime, f.outtime from f join src.mimiciv_hosp.admissions a using (hadm_id) where f.outtime > f.intime and (a.deathtime is null or a.deathtime >= f.intime)),
    hb as (select x.stay_id, max((x.itemid = 220045)::int) hr, max((x.itemid <> 220045)::int) bp from src.mimiciv_icu.chartevents x join g6 using (stay_id)
           where x.itemid in (220045,220050,220051,220052,225309,225310,225312,220179,220180,220181) and x.valuenum is not null and x.charttime >= g6.intime and x.charttime < least(g6.outtime, g6.intime + interval 24 hour) group by 1),
    g7 as (select stay_id from hb where hr = 1 and bp = 1)
    select (select count(*) from g7), (select count(*) from g7 anti join c using (stay_id)), (select count(*) from c anti join g7 using (stay_id))""")
    okc = r == (60069, 0, 0)
    if not okc: NBAD[0] += 1
    print(f"[{'OK ' if okc else 'DIFF'}] 人群七步全部独立重筛：得到 {r[0]:,} 次；我有而提取没有 {r[1]}；提取有而我没有 {r[2]}")
print('完成', f'{time.time()-T0:.0f}s', '| 有差异的检查项数:', NBAD[0])
