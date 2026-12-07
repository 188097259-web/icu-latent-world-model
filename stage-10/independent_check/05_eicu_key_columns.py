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
P = lambda t: f"read_parquet('{OUT / (t + '.parquet')}')"
only = set(sys.argv[1:])
def want(k): return not only or k in only
def rows(f): return list(csv.DictReader(open(MAP / f)))

def cmp(name, mine, table, col, tol=True):
    c = f"(abs(a.{col}-m.v) > 1e-4*greatest(1, abs(m.v)))" if tol else f"(a.{col} <> m.v)"
    r = one(f"""select count(*), count(a.{col}), count(m.v),
            count(*) filter (where (a.{col} is null) <> (m.v is null)),
            count(*) filter (where a.{col} is not null and m.v is not null and {c})
        from {P(table)} a left join {mine} m using (stay_id, hour)""")
    extra = one(f"select count(*) from {mine} m anti join {P(table)} a using (stay_id, hour) where m.v is not null")[0]
    flag = 'OK ' if r[3] == 0 and r[4] == 0 and extra == 0 else 'DIFF'
    print(f"[{flag}] {name:26s} 格子 {r[0]:>9,} | 提取非空 {r[1]:>9,} | 我算非空 {r[2]:>9,} | 一空一非空 {r[3]:>7,} | 数值不同 {r[4]:>7,} | 网格外 {extra} | {time.time()-T0:4.0f}s", flush=True)

con.execute(f"""create temp table c as select o.stay_id, p.hospitalid, p.unitdischargeoffset, least(p.unitdischargeoffset, 10080) e,
      o.obs_hours, o.icu_death, o.hosp_death, p.unitdischargestatus uds, p.hospitaldischargestatus hds, p.admissionweight aw, p.unitstaytype, p.age
    from {P('outcome')} o join src.eicu.patient p on p.patientunitstayid = o.stay_id""")
r = one("""select count(*), count(*) filter (where (e + 59)//60 <> obs_hours),
     count(*) filter (where (case uds when 'Expired' then 1 when 'Alive' then 0 end) is distinct from icu_death),
     count(*) filter (where (case hds when 'Expired' then 1 when 'Alive' then 0 end) is distinct from hosp_death),
     count(*) filter (where unitstaytype <> 'admit' or unitdischargeoffset <= 0 or coalesce(case when age = '> 89' then 90 else try_cast(nullif(trim(age),'') as int) end, 0) < 18)
     from c""")
print(f"人群 {r[0]:,}；obs_hours 不符 {r[1]}；ICU 死亡不符 {r[2]}；住院死亡不符 {r[3]}；不满足入选条件④⑤⑥的 {r[4]}")
r = one("""select count(*) from (select uniquepid from src.eicu.patient p join c on c.stay_id = p.patientunitstayid group by 1 having count(*) > 1)""")
print(f"同一患者出现多次的: {r[0]}")
con.execute("create temp table g as select c.stay_id, h as hour, h*60 hs, least((h+1)*60, c.e) he, c.hospitalid from c, unnest(range(c.obs_hours)) t(h)")
con.execute(f"create temp table hi as select hospital_id hospitalid, item, reported from {P('hospital_items')}")

if want('vitals'):
    con.execute("""create temp table v_hr as
        select v.patientunitstayid stay_id, v.observationoffset ofs, v.heartrate::double v from src.eicu.vitalperiodic v join c on c.stay_id = v.patientunitstayid
          where v.heartrate is not null and v.observationoffset >= 0 and v.observationoffset < c.e
        union all
        select n.patientunitstayid, n.nursingchartoffset, try_cast(n.nursingchartvalue as double) from src.eicu.nursecharting n join c on c.stay_id = n.patientunitstayid
          where ((n.nursingchartcelltypevallabel = 'Heart Rate' and n.nursingchartcelltypevalname = 'Heart Rate') or (n.nursingchartcelltypevallabel = 'Pulse' and n.nursingchartcelltypevalname = 'Value'))
            and n.nursingchartoffset >= 0 and n.nursingchartoffset < c.e""")
    con.execute("create temp table m_hr as select stay_id, ofs//60 as hour, median(v) v from v_hr where v between 20 and 250 group by 1,2")
    cmp('hr 心率', 'm_hr', 'state_hourly', 'hr')
    con.execute("""create temp table v_map as
        select v.patientunitstayid stay_id, v.observationoffset ofs, v.systemicmean::double v, 1 inv from src.eicu.vitalperiodic v join c on c.stay_id = v.patientunitstayid
          where v.systemicmean is not null and v.observationoffset >= 0 and v.observationoffset < c.e
        union all
        select v.patientunitstayid, v.observationoffset, v.noninvasivemean::double, 0 from src.eicu.vitalaperiodic v join c on c.stay_id = v.patientunitstayid
          where v.noninvasivemean is not null and v.observationoffset >= 0 and v.observationoffset < c.e
        union all
        select n.patientunitstayid, n.nursingchartoffset, try_cast(n.nursingchartvalue as double),
               case when n.nursingchartcelltypevalname = 'Non-Invasive BP Mean' then 0 else 1 end
          from src.eicu.nursecharting n join c on c.stay_id = n.patientunitstayid
          where ((n.nursingchartcelltypevallabel = 'Non-Invasive BP' and n.nursingchartcelltypevalname = 'Non-Invasive BP Mean')
              or (n.nursingchartcelltypevallabel = 'Invasive BP' and n.nursingchartcelltypevalname = 'Invasive BP Mean')
              or (n.nursingchartcelltypevallabel in ('MAP (mmHg)', 'Arterial Line MAP (mmHg)') and n.nursingchartcelltypevalname = 'Value'))
            and n.nursingchartoffset >= 0 and n.nursingchartoffset < c.e""")
    con.execute("""create temp table m_map as select stay_id, ofs//60 as hour, coalesce(median(v) filter (where inv = 1), median(v) filter (where inv = 0)) v
        from v_map where v between 20 and 250 group by 1,2""")
    cmp('map 平均动脉压', 'm_map', 'state_hourly', 'map')

if want('urine'):
    io = rows('eicu_io_paths.csv')
    con.execute("create temp table mapio(cellpath varchar, class varchar)"); con.executemany("insert into mapio values (?,?)", [(r['cellpath'], r['class']) for r in io if r['class'] in ('urine', 'fluid', 'blood', 'dialysis')])
    con.execute("""create temp table ioe as select x.patientunitstayid stay_id, x.intakeoutputoffset//60 as hour, m.class, x.cellvaluenumeric v
        from src.eicu.intakeoutput x join c on c.stay_id = x.patientunitstayid join mapio m on m.cellpath = x.cellpath
        where x.intakeoutputoffset >= 0 and x.intakeoutputoffset < c.e""")
    con.execute("create temp table m_ur as select stay_id, hour, sum(v) v from ioe where class = 'urine' and v between 0 and 5000 group by 1,2")
    cmp('urine 尿量', 'm_ur', 'state_hourly', 'urine')
    con.execute("create temp table m_fl as select stay_id, hour, sum(v) v from ioe where class = 'fluid' and v between 0 and 5000 group by 1,2")
    cmp('fluid_ml 液体量', 'm_fl', 'action_hourly', 'fluid_ml')

if want('labs'):
    for var, name, lo, hi in [('creat', 'creatinine', 0.1, 25), ('k', 'potassium', 1.5, 10), ('lactate', 'lactate', 0.1, 30), ('plt', 'platelets x 1000', 1, 2000)]:
        con.execute(f"""create or replace temp table lab0 as select x.patientunitstayid stay_id, x.labresultoffset s, x.labresult v,
              case when x.labresultrevisedoffset >= x.labresultoffset then x.labresultrevisedoffset end st
            from src.eicu.lab x join c on c.stay_id = x.patientunitstayid
            where x.labname = '{name}' and x.labresult is not null and x.labresultoffset >= 0 and x.labresultoffset < c.e and x.labresult between {lo} and {hi}""")
        con.execute("""create or replace temp table lab1 as select stay_id, s, median(v) v from (
              select *, rank() over (partition by stay_id, s order by st nulls last) rk from lab0) where rk = 1 group by 1,2""")
        con.execute(f"""create or replace temp table m_{var} as select stay_id, "hour", v from (
              select stay_id, s//60 as hour, v, row_number() over (partition by stay_id, s//60 order by s desc) rn from lab1) where rn = 1""")
        cmp(f'{var} 化验', f'm_{var}', 'state_hourly', var)

if want('infusions'):
    inf = rows('eicu_infusion_names.csv')
    con.execute("create temp table mapinf(drugname varchar, cls varchar, unit varchar)"); con.executemany("insert into mapinf values (?,?,?)", [(r['drugname'], r['drug_class'], r['unit_class']) for r in inf])
    def tri(cls, item, ratecol=None, cap=None, units=None):
        dose = 'null'
        if units:
            dose = 'case ' + ' '.join(f"when unit = '{u}' then {ex}" for u, ex in units.items()) + ' end'
        con.execute(f"""create or replace temp table r0 as select x.patientunitstayid stay_id, x.infusionoffset ofs, try_cast(x.drugrate as double) r, lower(trim(x.drugrate)) txt, m.unit,
              case when x.patientweight between 30 and 300 then x.patientweight when c.aw between 30 and 300 then c.aw end w
            from src.eicu.infusiondrug x join c on c.stay_id = x.patientunitstayid join mapinf m on m.drugname = x.drugname
            where m.cls = '{cls}' and x.infusionoffset >= -240 and x.infusionoffset < c.e""")
        con.execute(f"""create or replace temp table r1 as select stay_id, ofs, bool_or(r > 0) is_on,
              median(d) filter (where r > 0 and d is not null) dose, coalesce(bool_or(r > 0 and d > {cap or 1e18}), false) over_cap
            from (select *, {dose} d from r0 where r > 0 or r = 0 or txt = 'off') group by 1,2""")
        con.execute("""create or replace temp table r2 as select r1.*, lead(ofs) over (partition by stay_id order by ofs) nxt, min(ofs) over (partition by stay_id) first_off, c.e
            from r1 join c using (stay_id)""")
        con.execute("""create or replace temp table seg as
            select stay_id, 'ON' st, ofs a, least(coalesce(nxt, 1e12), ofs + 240) b, dose, over_cap from r2 where is_on
            union all select stay_id, 'UNK', ofs + 240, coalesce(nxt, e), null, false from r2 where is_on and coalesce(nxt, e) > ofs + 240
            union all select stay_id, 'OFF', ofs, coalesce(nxt, e), null, false from r2 where not is_on""")
        con.execute("create or replace temp table fst as select stay_id, min(ofs) first_off from r1 group by 1")
        con.execute(f"""create or replace temp table hh as select g.stay_id, g.hour, any_value(g.hs) hs, any_value(g.he) he,
              coalesce(bool_or(s.st = 'ON'), false) has_on, coalesce(bool_or(s.st = 'UNK'), false) has_unk,
              coalesce(bool_or(s.st = 'ON' and (s.dose is null or s.over_cap)), false) bad_dose,
              sum(case when s.st = 'ON' then s.dose * (least(s.b, g.he) - greatest(s.a, g.hs)) end) wsum
            from g left join seg s on s.stay_id = g.stay_id and s.a < g.he and s.b > g.hs group by 1,2""")
        con.execute(f"""create or replace temp table hh2 as select h.*, (coalesce(hi.reported, 0) = 0 and (f.first_off is null or f.first_off > h.hs)) base_unk
            from hh h join c using (stay_id) left join fst f using (stay_id) left join hi on hi.hospitalid = c.hospitalid and hi.item = '{item}'""")
        con.execute(f"create or replace temp table m_on as select stay_id, hour, case when has_on then 1 when has_unk or base_unk then null else 0 end v from hh2")
        cmp(f'{cls}_on', 'm_on', 'action_hourly', f'{cls}_on', tol=False)
        if ratecol:
            con.execute(f"""create or replace temp table m_rate as select stay_id, hour, case when has_on then (case when has_unk or base_unk or bad_dose then null else wsum / (he - hs) end)
                  when has_unk or base_unk then null else 0 end v from hh2""")
            cmp(ratecol, 'm_rate', 'action_hourly', ratecol)
    tri('norepi', 'inf_vasoactive', 'norepi_rate', 5, {'mcg/kg/min': 'r', 'mcg/min': 'r / w'})
    tri('vasopressin', 'inf_vasoactive', 'vasopressin_rate', 0.2, {'units/min': 'r', 'units/hr': 'r / 60'})
    tri('sedative', 'inf_sedative_opioid')
    tri('insulin', 'inf_insulin')

if want('o2'):
    its = rows('eicu_items.csv')
    vs = [r['label'] for r in its if r['variable'] == 'vent_setting']
    dev = [(r['source'], r['value_lower_trimmed'], int(r['o2_support_level'])) for r in rows('eicu_o2_device.csv') if r['o2_support_level'] != '']
    con.execute("create temp table mapdev(source varchar, val varchar, lvl int)"); con.executemany("insert into mapdev values (?,?,?)", dev)
    vsl = ','.join("'" + v.replace("'", "''") + "'" for v in vs)
    con.execute(f"""create temp table o2r as
        select x.patientunitstayid stay_id, x.respchartoffset ofs,
               case when x.respchartvaluelabel in ({vsl}) and try_cast(x.respchartvalue as double) > 0 then 3
                    when x.respchartvaluelabel = 'RT Vent On/Off' and lower(trim(x.respchartvalue)) in ('start', 'continued') then 3
                    when x.respchartvaluelabel in ('O2 Device', 'Oxygen Delivery Method') then d.lvl end lvl,
               (x.respchartvaluelabel = 'RT Vent On/Off' and lower(trim(x.respchartvalue)) in ('off', 'suspended')) stop
        from src.eicu.respiratorycharting x join c on c.stay_id = x.patientunitstayid
        left join mapdev d on d.source = 'respiratorycharting|' || x.respchartvaluelabel and d.val = lower(trim(x.respchartvalue))
        where (x.respchartvaluelabel in ({vsl}) or x.respchartvaluelabel in ('RT Vent On/Off', 'O2 Device', 'Oxygen Delivery Method'))
          and x.respchartoffset >= -840 and x.respchartoffset < c.e
        union all
        select n.patientunitstayid, n.nursingchartoffset, d.lvl, false
        from src.eicu.nursecharting n join c on c.stay_id = n.patientunitstayid
        join mapdev d on d.source = 'nursecharting|O2 Admin Device' and d.val = lower(trim(n.nursingchartvalue))
        where n.nursingchartcelltypevallabel = 'O2 Admin Device' and n.nursingchartcelltypevalname = 'O2 Admin Device'
          and n.nursingchartoffset >= -840 and n.nursingchartoffset < c.e""")
    con.execute("create temp table o2e as select stay_id, ofs, max(lvl) lvl, bool_or(stop) stop from o2r where lvl is not null or stop group by 1,2")
    con.execute("create temp table o2in as select g.stay_id, g.hour, max(e.lvl) lvl, bool_or(e.stop) stop from g join o2e e on e.stay_id = g.stay_id and e.ofs >= g.hs and e.ofs < g.he group by 1,2")
    con.execute("create temp table o2prev as select g.stay_id, g.hour, e.lvl, e.stop, e.ofs from g asof join o2e e on e.stay_id = g.stay_id and e.ofs < g.hs")
    con.execute("""create temp table o2h as select g.stay_id, g.hour, g.hospitalid,
          case when i.stay_id is not null then i.lvl when p.ofs + 840 > g.hs then p.lvl end lvl,
          case when i.stay_id is not null then (i.lvl is null) when p.ofs + 840 > g.hs then (p.lvl is null) else false end stopped
        from g left join o2in i using (stay_id, hour) left join o2prev p using (stay_id, hour)""")
    con.execute("create temp table m_o2 as select stay_id, hour, lvl v from o2h")
    cmp('o2_support 吸氧方式', 'm_o2', 'action_hourly', 'o2_support', tol=False)
    con.execute("""create temp table m_vent as select h.stay_id, h.hour, case when lvl = 3 then 1 when lvl is not null or stopped then 0 when coalesce(hi.reported, 0) = 1 then 0 end v
        from o2h h left join hi on hi.hospitalid = h.hospitalid and hi.item = 'vent_settings'""")
    cmp('vent_on 有创通气', 'm_vent', 'action_hourly', 'vent_on', tol=False)

if want('care'):
    cl = [(r['cplitemvalue'], int(r['care_limit_level'])) for r in rows('eicu_care_limitation.csv') if r['care_limit_level'] != '']
    con.execute("create temp table mapcl(val varchar, lvl int)"); con.executemany("insert into mapcl values (?,?)", cl)
    con.execute("""create temp table cl0 as select x.patientunitstayid stay_id, x.cplitemoffset ofs, max(m.lvl) lvl
        from src.eicu.careplangeneral x join c on c.stay_id = x.patientunitstayid join mapcl m on m.val = x.cplitemvalue
        where x.cplgroup = 'Care Limitation' and x.cplitemoffset < c.e group by 1,2""")
    con.execute("""create temp table cl1 as select stay_id, ofs, max(lvl) over (partition by stay_id, grp order by ofs) st from (
          select *, sum((lvl = 0)::int) over (partition by stay_id order by ofs) grp from cl0)""")
    con.execute("create temp table m_cl as select g.stay_id, g.hour, e.st v from g asof left join cl1 e on e.stay_id = g.stay_id and e.ofs < g.he")
    cmp('care_limit 治疗限制', 'm_cl', 'action_hourly', 'care_limit', tol=False)

if want('steroid'):
    con.execute("create temp table mapname(cls varchar, nm varchar)"); con.executemany("insert into mapname values (?,?)", [(r['class'], r['drugname_lower']) for r in rows('eicu_medication_names.csv')])
    con.execute("create temp table maphicl(cls varchar, h bigint)"); con.executemany("insert into maphicl values (?,?)", [(r['class'], int(r['drughiclseqno'])) for r in rows('eicu_medication_hicl.csv')])
    con.execute("create temp table maprt(rt varchar, cls varchar)"); con.executemany("insert into maprt values (?,?)", [(r['routeadmin_lower_trimmed'], r['route_class']) for r in rows('eicu_routes.csv')])
    con.execute("""create temp table md as select x.patientunitstayid stay_id, nullif(x.drugstartoffset, 0) a, nullif(x.drugstopoffset, 0) b
        from src.eicu.medication x join c on c.stay_id = x.patientunitstayid
        join maprt r on r.rt = lower(trim(coalesce(x.routeadmin, ''))) and r.cls in ('iv', 'enteral', 'im')
        where x.drugordercancelled is not true and x.prn is not true and nullif(x.drugstartoffset, 0) is not null
          and (lower(x.drugname) in (select nm from mapname where cls = 'steroid') or x.drughiclseqno in (select h from maphicl where cls = 'steroid'))""")
    con.execute("""create temp table st1 as select distinct g.stay_id, g.hour from g join md m on m.stay_id = g.stay_id and m.a < g.he
        and ((m.b is not null and m.b > m.a and m.b > g.hs) or ((m.b is null or m.b <= m.a) and m.a >= g.hs))""")
    con.execute("""create temp table m_st as select g.stay_id, g.hour, case when s.stay_id is not null then 1 when coalesce(hi.reported, 0) = 1 then 0 end v
        from g left join st1 s using (stay_id, hour) left join hi on hi.hospitalid = g.hospitalid and hi.item = 'med_steroid'""")
    cmp('steroid_on 激素', 'm_st', 'action_hourly', 'steroid_on', tol=False)
print('完成', f'{time.time()-T0:.0f}s')
