import csv, sys, time, duckdb
from pathlib import Path
ROOT = Path.home() / '数据库' / '重症数据库'
PROJ = Path.home() / 'Documents' / '研究项目' / 'icu_world_model'
MAP = PROJ / 'spec' / 'mappings'
OUT = Path.home() / '研究数据' / 'icu_world_model' / 'eicu'
TMP = (Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp'); TMP.mkdir(exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute(f"ATTACH '{ROOT / 'eicu_v2.duckdb'}' AS src (READ_ONLY)")
con.execute("SET threads=8")
T0 = time.time()
def one(s): return con.execute(s).fetchone()
def ex(s): con.execute(s)
def many(sql, data): con.executemany(sql, data)
P = lambda t: f"read_parquet('{OUT / (t + '.parquet')}')"
only = set(sys.argv[1:])
def want(k): return not only or k in only
def rows(f): return list(csv.DictReader(open(MAP / f)))
ITEMS = rows('eicu_items.csv')
COLS = {(r['table'], r['column']): r for r in csv.DictReader(open(PROJ / 'spec' / 'columns.csv'))}
def rng(col, t='state_hourly'):
    r = COLS[(t, col)]; return float(r['range_lo']), float(r['range_hi'])
def q(s): return "'" + s.replace("'", "''") + "'"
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

ex(f"""create temp table c as select o.stay_id, p.* exclude (patientunitstayid), least(p.unitdischargeoffset, 10080) e
    from {P('outcome')} o join src.eicu.patient p on p.patientunitstayid = o.stay_id""")
ex("create temp table g as select c.stay_id, h as hour, h*60 hs, least((h+1)*60, c.e) he, c.hospitalid from c, unnest(range(((c.e + 59) // 60)::bigint)) t(h)")
print('网格行数', one('select count(*) from g')[0], flush=True)

ex("create temp table mapinf(drugname varchar, cls varchar, unit varchar)"); many("insert into mapinf values (?,?,?)", [(r['drugname'], r['drug_class'], r['unit_class']) for r in rows('eicu_infusion_names.csv')])
ex("create temp table mapio(cellpath varchar, class varchar)"); many("insert into mapio values (?,?)", [(r['cellpath'], r['class']) for r in rows('eicu_io_paths.csv') if r['class'] in ('urine', 'fluid', 'blood', 'dialysis')])
ex("create temp table maptr(ts varchar, class varchar)"); many("insert into maptr values (?,?)", [(r['treatmentstring'], r['class']) for r in rows('eicu_treatment_strings.csv')])
ex("create temp table mapname(cls varchar, nm varchar)"); many("insert into mapname values (?,?)", [(r['class'], r['drugname_lower']) for r in rows('eicu_medication_names.csv')])
ex("create temp table maphicl(cls varchar, h bigint)"); many("insert into maphicl values (?,?)", [(r['class'], int(r['drughiclseqno'])) for r in rows('eicu_medication_hicl.csv')])
ex("create temp table maprt(rt varchar, cls varchar)"); many("insert into maprt values (?,?)", [(r['routeadmin_lower_trimmed'], r['route_class']) for r in rows('eicu_routes.csv')])
VS = ','.join(q(r['label']) for r in ITEMS if r['variable'] == 'vent_setting')
FIO = ','.join(q(r['label']) for r in ITEMS if r['table'] == 'respiratorycharting' and r['variable'] == 'fio2')
ex("""create temp table med as select x.medicationid, x.patientunitstayid stay_id, k.cls, x.drugordercancelled canc, x.prn, nullif(x.drugstartoffset, 0) a, nullif(x.drugstopoffset, 0) b,
      r.cls route, case when x.drughiclseqno > 0 then 'h' || x.drughiclseqno::varchar else 'n' || lower(trim(x.drugname)) end drugid
    from src.eicu.medication x join c on c.stay_id = x.patientunitstayid
    join (select medicationid, m.cls from src.eicu.medication y join mapname m on m.nm = lower(y.drugname)
          union select medicationid, m.cls from src.eicu.medication y join maphicl m on m.h = y.drughiclseqno) k using (medicationid)
    left join maprt r on r.rt = lower(trim(coalesce(x.routeadmin, '')))""")
ex(f"""create temp table item_stay as
    select distinct x.patientunitstayid stay_id, 'vent_settings' item from src.eicu.respiratorycharting x where x.respchartvaluelabel in ({VS})
    union select distinct x.patientunitstayid, 'fio2' from src.eicu.respiratorycharting x where x.respchartvaluelabel in ({FIO})
    union select distinct x.patientunitstayid, 'o2_device' from src.eicu.respiratorycharting x where x.respchartvaluelabel in ('O2 Device', 'Oxygen Delivery Method')
    union select distinct x.patientunitstayid, 'o2_flow' from src.eicu.respiratorycharting x where x.respchartvaluelabel = 'LPM O2'
    union select distinct x.patientunitstayid, 'o2_device' from src.eicu.nursecharting x where x.nursingchartcelltypevallabel = 'O2 Admin Device' and x.nursingchartcelltypevalname = 'O2 Admin Device'
    union select distinct x.patientunitstayid, 'o2_flow' from src.eicu.nursecharting x where x.nursingchartcelltypevallabel = 'O2 L/%' and x.nursingchartcelltypevalname = 'O2 L/%'
    union select distinct x.patientunitstayid, case when m.cls in ('norepi','epi','phenyl','dopa','vasopressin','dobutamine','milrinone') then 'inf_vasoactive' when m.cls in ('sedative','opioid') then 'inf_sedative_opioid' when m.cls = 'insulin' then 'inf_insulin' end
        from src.eicu.infusiondrug x join mapinf m on m.drugname = x.drugname where m.cls in ('norepi','epi','phenyl','dopa','vasopressin','dobutamine','milrinone','sedative','opioid','insulin')
    union select distinct x.patientunitstayid, 'inf_any' from src.eicu.infusiondrug x join mapinf m on m.drugname = x.drugname where m.cls not like '%(%'
    union select distinct x.patientunitstayid, 'io_' || m.class from src.eicu.intakeoutput x join mapio m on m.cellpath = x.cellpath
    union select distinct x.patientunitstayid, case m.class when 'transfusion' then 'trt_blood' else 'trt_dialysis' end from src.eicu.treatment x join maptr m on m.ts = x.treatmentstring where m.class in ('transfusion', 'rrt')
    union select distinct stay_id, 'med_' || cls from med where canc is not true
    union select distinct x.patientunitstayid, 'care_limit' from src.eicu.careplangeneral x where x.cplgroup = 'Care Limitation'""")
ex("""create temp table hi as select h.hospitalid, i.item, h.n n_stays, coalesce(w.n, 0) n_with, (coalesce(w.n, 0) >= 5)::int reported
    from (select hospitalid, count(*) n from c group by 1) h cross join (select distinct item from item_stay) i
    left join (select c.hospitalid, s.item, count(*) n from item_stay s join c using (stay_id) group by 1,2) w using (hospitalid, item)""")
r = one(f"""select (select count(*) from {P('hospital_items')}), (select count(*) from hi), count(*) filter (where a.hospital_id is null or b.hospitalid is null),
      count(*) filter (where a.n_stays <> b.n_stays), count(*) filter (where a.n_with_item <> b.n_with), count(*) filter (where a.reported <> b.reported)
    from {P('hospital_items')} a full join hi b on a.hospital_id = b.hospitalid and a.item = b.item""")
okh = r[0] == r[1] and r[2] == 0 and r[3] == 0 and r[4] == 0 and r[5] == 0
if not okh: NBAD[0] += 1
print(f"[{'OK ' if okh else 'DIFF'}] hospital_items：提取 {r[0]} 行 | 我算 {r[1]} 行 | 对不上的行 {r[2]} | n_stays 不同 {r[3]} | n_with_item 不同 {r[4]} | reported 不同 {r[5]} | {time.time()-T0:.0f}s", flush=True)
def rep(item): return f"(select hospitalid, reported from hi where item = '{item}')"

if want('state'):
    ex("""create temp table nc as select x.patientunitstayid stay_id, x.nursingchartoffset ofs, x.nursingchartentryoffset eofs, x.nursingchartcelltypevallabel as label, x.nursingchartcelltypevalname vname, x.nursingchartvalue val
        from src.eicu.nursecharting x join c on c.stay_id = x.patientunitstayid
        where x.nursingchartoffset >= 0 and x.nursingchartoffset < c.e and x.nursingchartcelltypevallabel in (select distinct label from (values """ +
       ','.join('(' + q(r['label']) + ')' for r in ITEMS if r['table'] == 'nursecharting') + """) t(label))""")
    print('护理记录取出行数', one('select count(*) from nc')[0], f'{time.time()-T0:.0f}s', flush=True)
    for var in ['sbp', 'dbp', 'rr', 'spo2', 'temp']:
        parts = []
        for r in ITEMS:
            if r['variable'] != var: continue
            inv = 1 if r['note'] == 'invasive' else 0
            if r['table'] in ('vitalperiodic', 'vitalaperiodic'):
                parts.append(f"select v.patientunitstayid stay_id, v.observationoffset ofs, v.{r['label']}::double v, {inv} inv from src.eicu.{r['table']} v join c on c.stay_id = v.patientunitstayid where v.{r['label']} is not null and v.observationoffset >= 0 and v.observationoffset < c.e")
            else:
                parts.append(f"select stay_id, ofs, try_cast(val as double) v, {inv} inv from nc where label = {q(r['label'])} and vname = {q(r['value_name'])}")
        lo, hi_ = rng(var)
        vexp = "case when v between 80 and 115 then (v - 32) / 1.8 else v end" if var == 'temp' else 'v'
        agg = "coalesce(median(v) filter (where inv = 1), median(v) filter (where inv = 0))" if var in ('sbp', 'dbp') else "median(v)"
        ex(f"create or replace temp table mm as select stay_id, ofs//60 as hour, {agg} v from (select stay_id, ofs, {vexp} v, inv from ({' union all '.join(parts)})) where v between {lo} and {hi_} group by 1,2")
        cmp(var, 'mm', 'state_hourly', var)
    ex("create temp table mapg(label varchar, vname varchar, val varchar, sf varchar)"); many("insert into mapg values (?,?,?,?)", [(r['label'], r['value_name'], r['value'], r['score_or_flag']) for r in rows('eicu_gcs_values.csv') if r['score_or_flag'] != ''])
    ex("create temp table mapgv(label varchar, vname varchar, variable varchar)"); many("insert into mapgv values (?,?,?)", [(r['label'], r['value_name'], r['variable']) for r in ITEMS if r['variable'].startswith('gcs')])
    ex("""create temp table gr as select n.stay_id, n.ofs, v.variable, try_cast(m.sf as int) sc, m.sf from nc n join mapgv v on v.label = n.label and v.vname = n.vname
        join mapg m on m.label = n.label and m.vname = n.vname and m.val = n.val""")
    ex("""create temp table ga as select stay_id, ofs, ofs//60 as hour, min(sc) filter (where variable = 'gcs') tot0, min(sc) filter (where variable = 'gcs_eye') e, min(sc) filter (where variable = 'gcs_verbal') vb, min(sc) filter (where variable = 'gcs_motor') mo
        from gr group by 1,2""")
    ex("create temp table ga2 as select *, coalesce(tot0, e + vb + mo) tot from ga")
    ex("create temp table gtot as select * from (select *, row_number() over (partition by stay_id, hour order by tot, ofs desc) rn from ga2 where tot is not null) where rn = 1")
    ex("create temp table glast as select stay_id, hour, arg_max(e, ofs) filter (where e is not null) e, arg_max(vb, ofs) filter (where vb is not null) vb, arg_max(mo, ofs) filter (where mo is not null) mo from ga2 group by 1,2")
    ex("""create temp table gh as select l.stay_id, l.hour, t.tot, case when t.stay_id is not null then t.e else l.e end e, case when t.stay_id is not null then t.vb else l.vb end vb,
          case when t.stay_id is not null then t.mo else l.mo end mo from glast l left join gtot t using (stay_id, hour)""")
    for col, f in [('gcs', 'tot'), ('gcs_eye', 'e'), ('gcs_verbal', 'vb'), ('gcs_motor', 'mo')]:
        ex(f"create or replace temp table mm as select stay_id, hour, {f} v from gh"); cmp(col, 'mm', 'state_hourly', col, tol=False)
    for col in ['gcs_verbal_untestable', 'gcs_unable']:
        ex(f"create or replace temp table mm as select stay_id, ofs//60 as hour, max((sf = 'flag:{col}')::int) v from gr group by 1,2"); cmp(col + '[严格读法]', 'mm', 'state_hourly', col, tol=False)
        ex(f"""create or replace temp table mm as select n.stay_id, n.ofs//60 as hour, max(coalesce(m.sf = 'flag:{col}', false)::int) v from nc n join mapgv v on v.label = n.label and v.vname = n.vname
            left join mapg m on m.label = n.label and m.vname = n.vname and m.val = n.val group by 1,2""")
        cmp(col + '[提取的读法]', 'mm', 'state_hourly', col, tol=False)
    if 'diag' in only:
        S_ = P('state_hourly')
        ex(f"create or replace temp table dg as select h.stay_id, h.hour, t.ofs from gh h join gtot t using (stay_id, hour) join {S_} a using (stay_id, hour) where a.gcs is null and h.tot is not null")
        r = one("""select count(*), count(distinct d.stay_id) from dg d""")
        print('GCS 总分：我有值而提取为空的格子', r[0], '涉及住院', '<10' if 0 < r[1] < 10 else r[1])
        r = one("""select bool_and(k.tot0 is null), bool_and(k.has_total_row), bool_and(k.has_flag), bool_and(k.unmapped_total) from (
            select d.stay_id, d.hour, any_value(a.tot0) tot0, bool_or(v.variable = 'gcs') has_total_row, bool_or(m.sf like 'flag:%') has_flag, bool_or(v.variable = 'gcs' and m.sf is null) unmapped_total
            from dg d join ga2 a on a.stay_id = d.stay_id and a.ofs = d.ofs join nc n on n.stay_id = d.stay_id and n.ofs = d.ofs join mapgv v on v.label = n.label and v.vname = n.vname
            left join mapg m on m.label = n.label and m.vname = n.vname and m.val = n.val group by 1,2) k""")
        print('  这些格子选中的那次评分：我的总分全是三项相加得来:', r[0], '| 同一时刻全都另有一条“总分”条目:', r[1], '| 全都带标记:', r[2], '| 总分条目的取值全都对不上对照表:', r[3])
    ex("""create temp table rs as select stay_id, ofs, try_cast(val as double) v from nc where label = 'RASS' and vname = 'Value'
        union all select a.stay_id, a.ofs, try_cast(a.val as double) from nc a join (select distinct stay_id, ofs from nc where label = 'Sedation Scale/Score/Goal' and vname = 'Sedation Scale' and lower(trim(val)) = 'rass') b using (stay_id, ofs)
          where a.label = 'Sedation Scale/Score/Goal' and a.vname = 'Sedation Score'""")
    ex("create or replace temp table mm as select stay_id, hour, v from (select stay_id, ofs//60 as hour, min(v) v, row_number() over (partition by stay_id, ofs//60 order by ofs desc) rn from rs where v between -5 and 4 group by stay_id, ofs) where rn = 1")
    cmp('rass', 'mm', 'state_hourly', 'rass', tol=False)
    ex("""create or replace temp table mm as select g.stay_id, g.hour, coalesce(u.n, 0) v from g left join (select x.patientunitstayid stay_id, x.intakeoutputoffset//60 as hour, count(*) n
          from src.eicu.intakeoutput x join c on c.stay_id = x.patientunitstayid join mapio m on m.cellpath = x.cellpath
          where m.class = 'urine' and x.cellvaluenumeric between 0 and 5000 and x.intakeoutputoffset >= 0 and x.intakeoutputoffset < c.e group by 1,2) u using (stay_id, hour)""")
    cmp('urine_n', 'mm', 'state_hourly', 'urine_n', tol=False)
    r = one(f"select count(urine_irrig) from {P('state_hourly')}"); print('   urine_irrig 非空行数（应为 0）:', r[0])

if want('labs'):
    labmap = []
    for r in ITEMS:
        if r['table'] != 'lab' or r['variable'] in ('(not extracted)', 'fio2'): continue
        lvl = 2 if 'rank 2' in r['note'] else 3 if 'rank 3' in r['note'] else 1
        labmap.append((r['label'], r['variable'], lvl))
    ex("create temp table mapl(labname varchar, variable varchar, lvl int)"); many("insert into mapl values (?,?,?)", labmap)
    ex("create temp table rngs(variable varchar, lo double, hi double)")
    many("insert into rngs values (?,?,?)", [(r['column'], float(r['range_lo']), float(r['range_hi'])) for (t, c_), r in COLS.items() if t == 'lab_hourly_avail' and r['range_lo'] != '' and c_ != 'hour'])
    ex("""create temp table hl as select c.hospitalid, bool_or(x.labname = 'Base Deficit') has_bd, bool_or(x.labname = 'bicarbonate') has_bic
        from src.eicu.lab x join c on c.stay_id = x.patientunitstayid group by 1""")
    ex("""create temp table hica as select c.hospitalid, count(*) n, median(x.labresult) md from src.eicu.lab x join c on c.stay_id = x.patientunitstayid
        where x.labname = 'ionized calcium' and x.labresult is not null and x.labresultoffset >= -10080 and x.labresultoffset < c.e group by 1""")
    r = one("""select (select count(*) from (select c.hospitalid from src.eicu.lab x join c on c.stay_id = x.patientunitstayid group by 1 having bool_or(x.labname = 'Base Excess') and not bool_or(x.labname = 'Base Deficit'))),
          (select count(distinct c.hospitalid) from src.eicu.lab x join c on c.stay_id = x.patientunitstayid join hl using (hospitalid) where x.labname = 'Total CO2' and not hl.has_bic),
          (select count(*) from hica where n >= 20 and md < 2), (select count(*) from hica where n >= 20 and md >= 3), (select count(*) from hica where n < 20)""")
    print(f"按医院的规则：碱剩余可用医院 {r[0]}（应 127）| 用 Total CO2 的医院 {r[1]}（应 7）| 离子钙按 mmol {r[2]}（应 29）| 除以 4.008 {r[3]}（应 73）| 条数不足 {r[4]}（应 39）", flush=True)
    ex("""create temp table cand as
        select c.stay_id, m.variable, x.labname as source, m.lvl, x.labresultoffset s, case when x.labresultrevisedoffset >= x.labresultoffset then x.labresultrevisedoffset end st, c.e,
          case when m.variable = 'mg' and lower(trim(x.labmeasurenameinterface)) = 'meq/l' then x.labresult * 1.215
               when m.variable = 'ica' then (case when hica.n >= 20 and hica.md < 2 then x.labresult when hica.n >= 20 and hica.md >= 3 then x.labresult / 4.008 end)
               when m.variable = 'be' then (case when not hl.has_bd then x.labresult end)
               when x.labname = 'Total CO2' then (case when not hl.has_bic then x.labresult end)
               else x.labresult end v
        from src.eicu.lab x join mapl m on m.labname = x.labname join c on c.stay_id = x.patientunitstayid
        left join hl on hl.hospitalid = c.hospitalid left join hica on hica.hospitalid = c.hospitalid
        where x.labresult is not null and x.labresultoffset >= -10080 and x.labresultoffset < c.e
        union all
        select c.stay_id, 'glucose', 'nurse:Bedside Glucose', 3, x.nursingchartoffset, case when x.nursingchartentryoffset >= x.nursingchartoffset then x.nursingchartentryoffset end, c.e, try_cast(x.nursingchartvalue as double)
        from src.eicu.nursecharting x join c on c.stay_id = x.patientunitstayid
        where x.nursingchartcelltypevallabel = 'Bedside Glucose' and x.nursingchartcelltypevalname = 'Bedside Glucose' and x.nursingchartoffset >= -10080 and x.nursingchartoffset < c.e""")
    ex("create temp table cand2 as select d.* from cand d join rngs r using (variable) where d.v between r.lo and r.hi")
    r = one(f"""with a as (select stay_id, variable, source, round(draw_min)::bigint s, round(avail_min)::bigint st, value::float v, count(*) n, count(arterial) na from {P('lab_events')} group by all),
                 b as (select stay_id, variable, source, s, st, v::float v, count(*) n from cand2 group by all)
            select (select sum(n) from a), (select sum(n) from b), count(*) filter (where a.n is null), count(*) filter (where b.n is null), count(*) filter (where a.n <> b.n), (select sum(na) from a)
            from a full join b on a.stay_id = b.stay_id and a.variable = b.variable and a.source = b.source and a.s = b.s and a.st is not distinct from b.st and a.v = b.v""")
    okl = r[0] == r[1] and r[2] == 0 and r[3] == 0 and r[4] == 0 and r[5] == 0
    if not okl: NBAD[0] += 1
    print(f"[{'OK ' if okl else 'DIFF'}] lab_events 明细：提取 {r[0]:,} 行 | 我算 {r[1]:,} 行 | 只在提取那边的组 {r[3]} | 只在我这边的组 {r[2]} | 条数不同的组 {r[4]} | arterial 非空 {r[5]} | {time.time()-T0:.0f}s", flush=True)
    ex("""create temp table ded as select stay_id, variable, lvl, s, min(st) st, median(v) v, any_value(e) e from (
          select *, rank() over (partition by stay_id, variable, lvl, s order by st nulls last) rk from cand2) where rk = 1 group by 1,2,3,4""")
    ex("create temp table hs as select stay_id, variable, hour, v from (select *, s//60 as hour, row_number() over (partition by stay_id, variable, s//60 order by lvl, s desc) rn from ded where s >= 0) where rn = 1")
    ex("create temp table ha as select stay_id, variable, hour, v from (select *, st//60 as hour, row_number() over (partition by stay_id, variable, st//60 order by lvl, s desc) rn from ded where s >= 0 and st is not null and st < e) where rn = 1")
    for var in [r[0] for r in con.execute("select variable from rngs order by 1").fetchall()]:
        ex(f"create or replace temp table mm as select stay_id, hour, v from hs where variable = '{var}'"); cmp(var, 'mm', 'state_hourly', var)
        ex(f"create or replace temp table mm as select stay_id, hour, v from ha where variable = '{var}'"); cmp(var + '(可得时间)', 'mm', 'lab_hourly_avail', var)
    ex("create or replace temp table mm as select distinct stay_id, hour, 1 v from hs where variable in ('ph','pao2','paco2','be')"); cmp('bg_specimen_unknown', 'mm', 'state_hourly', 'bg_specimen_unknown', tol=False)

if want('action'):
    def tri(cls, item, cap=None, units=None):
        dose = 'null'
        if units: dose = 'case ' + ' '.join(f"when unit = '{u}' then {e_}" for u, e_ in units.items()) + ' end'
        ex(f"""create or replace temp table r0 as select x.patientunitstayid stay_id, x.infusionoffset ofs, try_cast(x.drugrate as double) r, lower(trim(x.drugrate)) txt, m.unit,
              case when x.patientweight between 30 and 300 then x.patientweight when c.admissionweight between 30 and 300 then c.admissionweight end w
            from src.eicu.infusiondrug x join c on c.stay_id = x.patientunitstayid join mapinf m on m.drugname = x.drugname
            where m.cls = '{cls}' and x.infusionoffset >= -240 and x.infusionoffset < c.e""")
        ex(f"""create or replace temp table r1 as select stay_id, ofs, bool_or(r > 0) is_on, median(d) filter (where r > 0 and d is not null) dose, coalesce(bool_or(r > 0 and d > {cap or 1e18}), false) over_cap
            from (select *, {dose} d from r0 where r > 0 or r = 0 or txt = 'off') group by 1,2""")
        ex("create or replace temp table r2 as select r1.*, lead(ofs) over (partition by stay_id order by ofs) nxt, c.e from r1 join c using (stay_id)")
        ex("""create or replace temp table seg as
            select stay_id, 'ON' st, ofs a, least(coalesce(nxt, 1e12), ofs + 240) b, dose, over_cap from r2 where is_on
            union all select stay_id, 'UNK', ofs + 240, coalesce(nxt, e), null, false from r2 where is_on and coalesce(nxt, e) > ofs + 240
            union all select stay_id, 'OFF', ofs, coalesce(nxt, e), null, false from r2 where not is_on""")
        ex("create or replace temp table fst as select stay_id, min(ofs) first_ofs from r1 group by 1")
        ex("""create or replace temp table hh as select g.stay_id, g.hour, any_value(g.hs) hs, any_value(g.he) he, any_value(g.hospitalid) hospitalid,
              coalesce(bool_or(s.st = 'ON'), false) has_on, coalesce(bool_or(s.st = 'UNK'), false) has_unk, coalesce(bool_or(s.st = 'ON' and (s.dose is null or s.over_cap)), false) bad_dose,
              sum(case when s.st = 'ON' then s.dose * (least(s.b, g.he) - greatest(s.a, g.hs)) end) wsum
            from g left join seg s on s.stay_id = g.stay_id and s.a < g.he and s.b > g.hs group by 1,2""")
        ex(f"""create or replace temp table tri_{cls} as select h.*, (coalesce(hi.reported, 0) = 0 and (f.first_ofs is null or f.first_ofs > h.hs)) base_unk,
              case when has_on then 1 when has_unk or (coalesce(hi.reported, 0) = 0 and (f.first_ofs is null or f.first_ofs > h.hs)) then null else 0 end v_on
            from hh h left join fst f using (stay_id) left join {rep(item)} hi using (hospitalid)""")
    U = {'mcg/kg/min': 'r', 'mcg/min': 'r / w'}
    for cls, item, cap, units in [('epi', 'inf_vasoactive', 5, U), ('phenyl', 'inf_vasoactive', 20, U), ('dopa', 'inf_vasoactive', 50, U), ('dobutamine', 'inf_vasoactive', None, None),
                                  ('milrinone', 'inf_vasoactive', None, None), ('antihtn', 'inf_vasoactive', None, None), ('opioid', 'inf_sedative_opioid', None, None), ('nmb', 'inf_sedative_opioid', None, None),
                                  ('diuretic', 'inf_any', None, None), ('bicarb', 'inf_any', None, None)]:
        tri(cls, item, cap, units)
        if cls in ('diuretic', 'bicarb'): continue
        ex(f"create or replace temp table mm as select stay_id, hour, v_on v from tri_{cls}"); cmp(cls + '_on', 'mm', 'action_hourly', cls + '_on', tol=False)
        if units:
            ex(f"create or replace temp table mm as select stay_id, hour, case when has_on then (case when has_unk or base_unk or bad_dose then null else wsum / (he - hs) end) else v_on end v from tri_{cls}")
            cmp(cls + '_rate', 'mm', 'action_hourly', cls + '_rate')
    ex("create temp table mo as select * from med where canc is not true and prn is not true and a is not null")
    def valid_hours(cls, routes):
        ex(f"""create or replace temp table vh as select distinct g.stay_id, g.hour from g join (select stay_id, a, case when b is not null and b > a then b else a + 1 end b from mo where cls = '{cls}' and route in ({routes})) m
            on m.stay_id = g.stay_id and m.a < g.he and m.b > g.hs""")
    for col, cls, item in [('k_repl_on', 'potassium', 'med_potassium'), ('mg_repl_on', 'magnesium', 'med_magnesium')]:
        valid_hours(cls, "'iv'")
        ex(f"create or replace temp table mm as select g.stay_id, g.hour, case when v.stay_id is not null then 1 when coalesce(hi.reported, 0) = 1 then 0 end v from g left join vh v using (stay_id, hour) left join {rep(item)} hi using (hospitalid)")
        cmp(col, 'mm', 'action_hourly', col, tol=False)
    valid_hours('bicarbonate', "'iv'")
    ex(f"""create or replace temp table mm as select t.stay_id, t.hour, case when v.stay_id is not null or t.has_on then 1 when t.v_on is null then null when coalesce(hi.reported, 0) = 1 then 0 end v
        from tri_bicarb t left join vh v using (stay_id, hour) left join {rep('med_bicarbonate')} hi using (hospitalid)""")
    cmp('bicarb_on', 'mm', 'action_hourly', 'bicarb_on', tol=False)
    ex("create or replace temp table ds as select distinct stay_id, a//60 as hour from mo join c using (stay_id) where cls = 'loop_diuretic' and route = 'iv' and a >= 0 and a < c.e")
    ex(f"""create or replace temp table mm as select t.stay_id, t.hour, case when v.stay_id is not null or t.has_on then 1 when t.v_on is null then null when coalesce(hi.reported, 0) = 1 then 0 end v
        from tri_diuretic t left join ds v using (stay_id, hour) left join {rep('med_loop_diuretic')} hi using (hospitalid)""")
    cmp('diuretic_on', 'mm', 'action_hourly', 'diuretic_on', tol=False)
    ex("create or replace temp table ab as select distinct stay_id, a//60 as hour from (select stay_id, drugid, min(a) a from mo where cls = 'antibiotic' and route = 'iv' group by 1,2) join c using (stay_id) where a >= 0 and a < c.e")
    ex(f"create or replace temp table mm as select g.stay_id, g.hour, case when v.stay_id is not null then 1 when coalesce(hi.reported, 0) = 1 then 0 end v from g left join ab v using (stay_id, hour) left join {rep('med_antibiotic')} hi using (hospitalid)")
    cmp('abx_start', 'mm', 'action_hourly', 'abx_start', tol=False)
    ex("""create temp table ioe as select x.patientunitstayid stay_id, x.intakeoutputoffset ofs, m.class, x.cellvaluenumeric v from src.eicu.intakeoutput x join c on c.stay_id = x.patientunitstayid join mapio m on m.cellpath = x.cellpath
        where x.intakeoutputoffset >= 0 and x.intakeoutputoffset < c.e and m.class in ('dialysis', 'blood', 'fluid')""")
    ex("""create temp table tre as select x.patientunitstayid stay_id, x.treatmentoffset ofs, m.class from src.eicu.treatment x join c on c.stay_id = x.patientunitstayid join maptr m on m.ts = x.treatmentstring
        where x.treatmentoffset >= 0 and x.treatmentoffset < c.e and m.class in ('rrt', 'transfusion', 'vent_invasive')""")
    ex("""create temp table rre as select distinct g.stay_id, g.hour from g join (select stay_id, ofs from ioe where class = 'dialysis' union all select stay_id, ofs from tre where class = 'rrt') e
        on e.stay_id = g.stay_id and e.ofs < g.he and e.ofs + 240 > g.hs""")
    ex(f"""create or replace temp table mm as select g.stay_id, g.hour, case when v.stay_id is not null then 1 when coalesce(h1.reported, 0) = 1 or coalesce(h2.reported, 0) = 1 then 0 end v
        from g left join rre v using (stay_id, hour) left join {rep('io_dialysis')} h1 using (hospitalid) left join {rep('trt_dialysis')} h2 using (hospitalid)""")
    cmp('rrt_on', 'mm', 'action_hourly', 'rrt_on', tol=False)
    ex("create temp table ble as select distinct stay_id, ofs//60 as hour from (select stay_id, ofs from ioe where class = 'blood' and v > 0 union all select stay_id, ofs from tre where class = 'transfusion')")
    ex(f"""create or replace temp table mm as select g.stay_id, g.hour, case when v.stay_id is not null then 1 when coalesce(h1.reported, 0) = 1 or coalesce(h2.reported, 0) = 1 then 0 end v
        from g left join ble v using (stay_id, hour) left join {rep('io_blood')} h1 using (hospitalid) left join {rep('trt_blood')} h2 using (hospitalid)""")
    cmp('blood_on', 'mm', 'action_hourly', 'blood_on', tol=False)
    ex("create or replace temp table mm as select g.stay_id, g.hour, (f.stay_id is not null)::int v from g left join (select distinct stay_id, ofs//60 as hour from ioe where class = 'fluid' and v between 0 and 5000) f using (stay_id, hour)")
    cmp('fluid_known', 'mm', 'action_hourly', 'fluid_known', tol=False)
    ex(f"""create temp table rc as select x.patientunitstayid stay_id, x.respchartoffset ofs, x.respchartvaluelabel as label, x.respchartvalue val from src.eicu.respiratorycharting x join c on c.stay_id = x.patientunitstayid
        where x.respchartoffset >= 0 and x.respchartoffset < c.e and x.respchartvaluelabel in ({FIO}, 'PEEP', 'LPM O2')""")
    conv = "case when v <= 1 then v * 100 else v end"
    ex(f"create temp table f1 as select stay_id, ofs//60 as hour, median({conv}) v from (select stay_id, ofs, try_cast(replace(val, '%', '') as double) v from rc where label in ({FIO})) where {conv} between 21 and 100 group by 1,2")
    ex(f"""create temp table f2 as select stay_id, ofs//60 as hour, median({conv}) v from (select x.patientunitstayid stay_id, x.labresultoffset ofs, x.labresult v from src.eicu.lab x join c on c.stay_id = x.patientunitstayid
          where x.labname = 'FiO2' and x.labresult is not null and x.labresultoffset >= 0 and x.labresultoffset < c.e) where {conv} between 21 and 100 group by 1,2""")
    ex("create or replace temp table mm as select stay_id, hour, coalesce(f1.v, f2.v) v from f1 full join f2 using (stay_id, hour)"); cmp('fio2', 'mm', 'action_hourly', 'fio2')
    ex("create or replace temp table mm as select stay_id, ofs//60 as hour, median(v) v from (select stay_id, ofs, try_cast(val as double) v from rc where label = 'PEEP') where v between 0 and 30 group by 1,2"); cmp('peep', 'mm', 'action_hourly', 'peep')
    ex("""create or replace temp table mm as select stay_id, ofs//60 as hour, median(v) v from (
          select stay_id, ofs, try_cast(val as double) v from rc where label = 'LPM O2' and try_cast(val as double) between 0 and 80
          union all select x.patientunitstayid, x.nursingchartoffset, try_cast(x.nursingchartvalue as double) from src.eicu.nursecharting x join c on c.stay_id = x.patientunitstayid
            where x.nursingchartcelltypevallabel = 'O2 L/%' and x.nursingchartcelltypevalname = 'O2 L/%' and x.nursingchartoffset >= 0 and x.nursingchartoffset < c.e and try_cast(x.nursingchartvalue as double) between 0 and 15) group by 1,2""")
    cmp('o2_flow', 'mm', 'action_hourly', 'o2_flow')

if want('static'):
    S = 'static'
    ex("create temp table mapu(col varchar, val varchar, cls varchar)"); many("insert into mapu values (?,?,?)", [(r['column'], r['value'], r['class'] or None) for r in rows('eicu_unit_maps.csv')])
    ex("create temp table pv as select patientunitstayid stay_id, max(electivesurgery) es, max(diabetes) diabetes, max(aids) hiv, max(cirrhosis) cirrhosis, max(metastaticcancer) metastatic_cancer, max(lymphoma) lymphoma, max(leukemia) leukemia, max(immunosuppression) immunosupp from src.eicu.apachepredvar group by 1")
    ex("create temp table av as select patientunitstayid stay_id, max(dialysis) chronic_dialysis from src.eicu.apacheapsvar group by 1")
    ex("""create temp table st as select c.stay_id, c.uniquepid patient_id, c.hospitalid hospital_id, nullif(h.region, '') region, h.teachingstatus::int teaching, nullif(h.numbedscategory, '') bed_size,
          c.hospitaldischargeyear yr, nullif(c.ethnicity, '') race, nullif(c.apacheadmissiondx, '') dx,
          case when c.age = '> 89' then 90 else least(try_cast(nullif(trim(c.age), '') as int), 90) end age, case c.gender when 'Male' then 'M' when 'Female' then 'F' end sex,
          case when c.admissionweight between 30 and 300 then c.admissionweight end wt, case when c.admissionheight between 120 and 220 then c.admissionheight end ht,
          mu.cls unit_type, ma.cls admit_source, greatest(-c.hospitaladmitoffset / 60.0, 0) pre_h, try_cast(substr(c.unitadmittime24, 1, 2) as int) clock, pv.es
        from c left join src.eicu.hospital h on h.hospitalid = c.hospitalid left join mapu mu on mu.col = 'unittype' and mu.val = coalesce(c.unittype, '')
        left join mapu ma on ma.col = 'unitadmitsource' and ma.val = coalesce(c.unitadmitsource, '') left join pv using (stay_id)""")
    ex("""create temp table st2 as select *, case when admit_source = 'operating_room' or es is not null then 1 when admit_source is not null then 0 end surgical from st""")
    ex("create temp table st3 as select *, case when es = 1 then 1 when surgical = 1 and es is null then null when surgical is null then null else 0 end elective from st2")
    for col, f, k in [('patient_id', 'patient_id', 'exact'), ('hospital_id', 'hospital_id', 'exact'), ('region', 'region', 'exact'), ('teaching', 'teaching', 'exact'), ('bed_size', 'bed_size', 'exact'),
                      ('stay_year_lo', 'yr', 'exact'), ('stay_year_hi', 'yr', 'exact'), ('race', 'race', 'exact'), ('admit_dx_raw', 'dx', 'exact'), ('age', 'age', 'exact'), ('sex', 'sex', 'exact'),
                      ('weight_kg', 'wt', 'num'), ('height_cm', 'ht', 'num'), ('unit_type', 'unit_type', 'exact'), ('admit_source', 'admit_source', 'exact'), ('pre_icu_hours', 'pre_h', 'num'),
                      ('admit_clock_hour', 'clock', 'exact'), ('surgical', 'surgical', 'exact'), ('elective_surgery', 'elective', 'exact')]:
        ex(f"create or replace temp table mm as select stay_id, {f} v from st3"); cmp1(col, 'mm', S, col, k)
    r = one(f"select count(*) filter (where db <> 'eicu'), count(*) filter (where split <> 'external') from {P(S)}"); print('   db 不是 eicu 的行', r[0], '| split 不是 external 的行', r[1])
    ex("""create or replace temp table mm as select stay_id, min(o) v from (
          select v.patientunitstayid stay_id, min(v.observationoffset) o from src.eicu.vitalperiodic v join c on c.stay_id = v.patientunitstayid where v.heartrate is not null and v.observationoffset >= 0 group by 1
          union all select n.patientunitstayid, min(n.nursingchartoffset) from src.eicu.nursecharting n join c on c.stay_id = n.patientunitstayid where n.nursingchartcelltypevallabel = 'Heart Rate' and n.nursingchartoffset >= 0 group by 1) group by 1""")
    cmp1('first_hr_min', 'mm', S, 'first_hr_min', 'num')
    ex("create temp table mapph(cm varchar, path varchar)"); many("insert into mapph values (?,?)", [(r['comorbidity'], r['pasthistorypath']) for r in rows('eicu_pasthistory_paths.csv')])
    ex("create temp table ph_any as select distinct x.patientunitstayid stay_id from src.eicu.pasthistory x join c on c.stay_id = x.patientunitstayid where x.pasthistoryenteredoffset <= 1440")
    ex("create temp table ph_pos as select distinct x.patientunitstayid stay_id, m.cm from src.eicu.pasthistory x join c on c.stay_id = x.patientunitstayid join mapph m on m.path = x.pasthistorypath where x.pasthistoryenteredoffset <= 1440")
    for cm in ['diabetes', 'hiv', 'copd', 'chronic_dialysis', 'chf', 'ckd', 'cirrhosis', 'metastatic_cancer', 'lymphoma', 'leukemia', 'immunosupp']:
        ap = 'av' if cm == 'chronic_dialysis' else 'pv' if cm not in ('copd', 'chf', 'ckd') else None
        apos = f"coalesce(ap.{cm} = 1, false)" if ap else 'false'
        ahas = "ap.stay_id is not null" if ap else 'false'
        apj = f"left join {ap} ap using (stay_id)" if ap else ''
        ex(f"""create or replace temp table mm as select c.stay_id, case when p.stay_id is not null or {apos} then 1 when a.stay_id is not null or {ahas} then 0 end v
            from c left join (select stay_id from ph_pos where cm = '{cm}') p using (stay_id) left join ph_any a using (stay_id) {apj}""")
        cmp1(cm, 'mm', S, cm)

if want('outcome'):
    O = 'outcome'
    ex("""create temp table nxt as select stay_id, n_type, gap from (select c.stay_id, n.unitstaytype n_type, (c.hospitaladmitoffset - n.hospitaladmitoffset) - c.unitdischargeoffset gap,
          row_number() over (partition by c.stay_id order by n.unitvisitnumber, n.hospitaladmitoffset desc, n.patientunitstayid) rn
        from c join src.eicu.patient n on n.patienthealthsystemstayid = c.patienthealthsystemstayid and n.unitvisitnumber > c.unitvisitnumber) where rn = 1""")
    ex("create temp table mapu2(col varchar, val varchar, cls varchar)"); many("insert into mapu2 values (?,?,?)", [(r['column'], r['value'], r['class'] or None) for r in rows('eicu_unit_maps.csv')])
    ex("""create temp table oc as select c.stay_id, c.unitdischargeoffset / 60.0 los, case c.unitdischargestatus when 'Expired' then 1 when 'Alive' then 0 end icd, case c.hospitaldischargestatus when 'Expired' then 1 when 'Alive' then 0 end hd,
          c.unitdischargeoffset udo, c.hospitaldischargeoffset hdo, m.cls loc, n.n_type, n.gap
        from c left join mapu2 m on m.col = 'unitdischargelocation' and m.val = coalesce(c.unitdischargelocation, '') left join nxt n using (stay_id)""")
    ex("""create temp table oc2 as select stay_id, los, case when icd = 1 then udo / 60.0 end dh, case when hd = 1 and hdo >= udo then hdo / 60.0 end hdh, gap / 60.0 gap_h,
          case when udo > 10080 then 'truncated_168h' when icd = 1 then 'death' when loc = 'other_icu' or (n_type = 'transfer' and gap < 360) then 'transfer_icu' else 'discharge' end er,
          case when icd = 1 then 'death' else loc end dto, (icd = 1 and hd = 0) is true dc from oc""")
    for col, f, k in [('icu_los_h', 'los', 'num'), ('death_hour', 'dh', 'num'), ('hosp_death_hour', 'hdh', 'num'), ('icu_readmit_gap_h', 'gap_h', 'num'), ('end_reason', 'er', 'exact'), ('icu_disch_to', 'dto', 'exact')]:
        ex(f"create or replace temp table mm as select stay_id, {f} v from oc2"); cmp1(col, 'mm', O, col, k)
    ex("create or replace temp table mm as select stay_id, dc::int v from oc2"); cmp1('death_conflict', 'mm', O, 'death_conflict')
    ex("create temp table mapdev(source varchar, val varchar, lvl int)"); many("insert into mapdev values (?,?,?)", [(r['source'], r['value_lower_trimmed'], int(r['o2_support_level'])) for r in rows('eicu_o2_device.csv') if r['o2_support_level'] != ''])
    ex(f"""create temp table l3 as
        select distinct x.patientunitstayid stay_id from src.eicu.respiratorycharting x join c on c.stay_id = x.patientunitstayid
          left join mapdev d on d.source = 'respiratorycharting|' || x.respchartvaluelabel and d.val = lower(trim(x.respchartvalue))
          where x.respchartoffset >= 0 and x.respchartoffset < c.e and ((x.respchartvaluelabel in ({VS}) and try_cast(x.respchartvalue as double) > 0)
            or (x.respchartvaluelabel = 'RT Vent On/Off' and lower(trim(x.respchartvalue)) in ('start', 'continued')) or d.lvl = 3)
        union select distinct n.patientunitstayid from src.eicu.nursecharting n join c on c.stay_id = n.patientunitstayid
          join mapdev d on d.source = 'nursecharting|O2 Admin Device' and d.val = lower(trim(n.nursingchartvalue)) and d.lvl = 3
          where n.nursingchartcelltypevallabel = 'O2 Admin Device' and n.nursingchartcelltypevalname = 'O2 Admin Device' and n.nursingchartoffset >= 0 and n.nursingchartoffset < c.e""")
    ex("""create temp table sp as select distinct x.patientunitstayid stay_id from src.eicu.treatment x join c on c.stay_id = x.patientunitstayid join maptr m on m.ts = x.treatmentstring
          where m.class = 'vent_invasive' and x.treatmentoffset >= 0 and x.treatmentoffset < c.e
        union select distinct x.patientunitstayid from src.eicu.careplangeneral x join c on c.stay_id = x.patientunitstayid
          where x.cplgroup = 'Ventilation' and starts_with(x.cplitemvalue, 'Ventilated -') and x.cplitemoffset >= 0 and x.cplitemoffset < c.e""")
    ex("create or replace temp table mm as select c.stay_id, (s.stay_id is not null and l.stay_id is null)::int v from c left join sp s using (stay_id) left join l3 l using (stay_id)")
    cmp1('vent_sparse_only', 'mm', O, 'vent_sparse_only')

if want('cohort'):
    ex("create temp table p0 as select *, case when age = '> 89' then 90 else try_cast(nullif(trim(age), '') as integer) end age_y, (hospitaldischargestatus = 'Expired')::int ex from src.eicu.patient")
    ex("""create temp table q1 as select * from (select *, row_number() over (partition by patienthealthsystemstayid order by unitvisitnumber, hospitaladmitoffset desc) rn,
          count(*) over (partition by patienthealthsystemstayid, unitvisitnumber, hospitaladmitoffset) nt from p0) where rn = 1 and nt = 1""")
    ex("""create temp table q2 as select * from (select *, row_number() over w rn2, lead(hospitaldischargeyear) over w y2, lead(coalesce(ex, 0) * 1000 + coalesce(age_y, 999)) over w k2, coalesce(ex, 0) * 1000 + coalesce(age_y, 999) k1 from q1
          window w as (partition by uniquepid order by hospitaldischargeyear, ex, age_y nulls last, md5('20261109-' || patienthealthsystemstayid::varchar))) where rn2 = 1""")
    ex("create temp table q6 as select *, (k2 is null or y2 > hospitaldischargeyear or k2 > k1)::int fsc from q2 where unitstaytype = 'admit' and age_y >= 18 and unitdischargeoffset > 0")
    steps = one("""select (select count(*) from p0), (select count(*) from q1), (select count(*) from q2), (select count(*) from q2 where unitstaytype = 'admit'),
          (select count(*) from q2 where unitstaytype = 'admit' and age_y >= 18), (select count(*) from q6)""")
    ex("""create temp table hrbp as
        select v.patientunitstayid id, max((v.heartrate is not null)::int) hr, max((coalesce(v.systemicmean, v.systemicsystolic) is not null)::int) bp from src.eicu.vitalperiodic v join q6 on q6.patientunitstayid = v.patientunitstayid
          where v.observationoffset >= 0 and v.observationoffset < least(q6.unitdischargeoffset, 1440) group by 1
        union all select v.patientunitstayid, 0, max((coalesce(v.noninvasivemean, v.noninvasivesystolic) is not null)::int) from src.eicu.vitalaperiodic v join q6 on q6.patientunitstayid = v.patientunitstayid
          where v.observationoffset >= 0 and v.observationoffset < least(q6.unitdischargeoffset, 1440) group by 1
        union all select n.patientunitstayid, max((n.nursingchartcelltypevallabel = 'Heart Rate')::int), max((n.nursingchartcelltypevallabel in ('Non-Invasive BP', 'Invasive BP'))::int) from src.eicu.nursecharting n join q6 on q6.patientunitstayid = n.patientunitstayid
          where n.nursingchartoffset >= 0 and n.nursingchartoffset < least(q6.unitdischargeoffset, 1440) and n.nursingchartcelltypevallabel in ('Heart Rate', 'Non-Invasive BP', 'Invasive BP') group by 1""")
    ex("create temp table q7 as select q6.patientunitstayid stay_id, q6.fsc from q6 join (select id from hrbp group by 1 having max(hr) = 1 and max(bp) = 1) k on k.id = q6.patientunitstayid")
    r = one("select (select count(*) from q7), (select count(*) from q7 anti join c using (stay_id)), (select count(*) from c anti join q7 using (stay_id))")
    okc = steps == (200859, 166355, 139367, 129098, 128622, 128332) and r == (126696, 0, 0)
    if not okc: NBAD[0] += 1
    print(f"[{'OK ' if okc else 'DIFF'}] 人群七步独立重筛：各步 {steps} → 最终 {r[0]:,}；我有而提取没有 {r[1]}；提取有而我没有 {r[2]}")
    ex("create or replace temp table mm as select stay_id, fsc v from q7"); cmp1('first_stay_certain', 'mm', 'static', 'first_stay_certain')
print('完成', f'{time.time()-T0:.0f}s', '| 有差异的检查项数:', NBAD[0])
