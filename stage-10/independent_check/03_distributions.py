import csv, duckdb
from pathlib import Path
ROOT = Path.home()/'数据库'/'重症数据库'; PROJ = Path.home()/'Documents'/'研究项目'/'icu_world_model'; OUT = Path.home()/'研究数据'/'icu_world_model'
con = duckdb.connect(config={'temp_directory': str((Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp'))})
con.execute(f"ATTACH '{ROOT/'MIMIC-IV-3.1'/'mimic.duckdb'}' AS m (READ_ONLY)"); con.execute(f"ATTACH '{ROOT/'eicu_v2.duckdb'}' AS e (READ_ONLY)")
P = lambda db,t: f"read_parquet('{OUT/db/(t+'.parquet')}')"
one = lambda s: con.execute(s).fetchone()
con.execute(f"""create temp table a as select c.stay_id, case when x.itemid=52024 then 2 else 1 end lvl, date_diff('second', i.intime, x.charttime) s, x.valuenum v,
   case when x.storetime>=x.charttime then date_diff('second', i.intime, x.storetime) end st, (c.obs_end_h*3600)::bigint e
   from {P('mimic','outcome')} c join m.mimiciv_icu.icustays i using(stay_id) join m.mimiciv_hosp.labevents x on x.subject_id=i.subject_id
   where x.itemid in (50912,52546,52024) and x.valuenum between 0.1 and 25 and x.charttime>=i.intime""")
con.execute(f"""create temp table a2 as select stay_id, lvl, s, min(st) st, median(v) v, any_value(e) e from (select *, rank() over (partition by stay_id,lvl,s order by st nulls last) rk from a) where rk=1 group by 1,2,3""")
con.execute(f"""create temp table a3 as select stay_id, hr as hour, v from (select stay_id, st//3600 hr, v, row_number() over (partition by stay_id, st//3600 order by lvl, s desc) rn from a2 x join {P('mimic','outcome')} o using(stay_id) where st is not null and st < round(o.obs_end_h*3600) and s < round(o.obs_end_h*3600)*0+1e12) where rn=1""")
r = one(f"select count(o.creat), count(a3.v), count(*) filter (where (o.creat is null)<>(a3.v is null)), count(*) filter (where abs(o.creat-a3.v)>1e-4) from {P('mimic','lab_hourly_avail')} o left join a3 using(stay_id,hour)")
print('MIMIC lab_hourly_avail.creat: 提取非空',r[0],'我算非空',r[1],'一空一非空',r[2],'数值不同',r[3])
con.execute(f"""create temp table b as select c.stay_id, x.labresultoffset s, x.labresult v, case when x.labresultrevisedoffset>=x.labresultoffset then x.labresultrevisedoffset end st, least(p.unitdischargeoffset,10080) e
   from {P('eicu','outcome')} c join e.eicu.patient p on p.patientunitstayid=c.stay_id join e.eicu.lab x on x.patientunitstayid=c.stay_id
   where x.labname='creatinine' and x.labresult between 0.1 and 25 and x.labresultoffset>=0""")
con.execute("create temp table b2 as select stay_id, s, min(st) st, median(v) v, any_value(e) e from (select *, rank() over (partition by stay_id,s order by st nulls last) rk from b) where rk=1 group by 1,2")
con.execute("create temp table b3 as select stay_id, hr as hour, v from (select stay_id, st//60 hr, v, row_number() over (partition by stay_id, st//60 order by s desc) rn from b2 where st is not null and st < e) where rn=1")
r = one(f"select count(o.creat), count(b3.v), count(*) filter (where (o.creat is null)<>(b3.v is null)), count(*) filter (where abs(o.creat-b3.v)>1e-4) from {P('eicu','lab_hourly_avail')} o left join b3 using(stay_id,hour)")
print('eICU  lab_hourly_avail.creat: 提取非空',r[0],'我算非空',r[1],'一空一非空',r[2],'数值不同',r[3])
cols = list(csv.DictReader(open(PROJ/'spec'/'columns.csv')))
print('\n数值列：非空小时占比 | 中位数 [P25, P75]      （MIMIC ‖ eICU）')
for t in ['state_hourly','action_hourly']:
    for r in cols:
        if r['table']!=t or r['dtype'] not in('float32',) : continue
        c=r['column']; o=[]
        for db in ['mimic','eicu']:
            x=one(f'select 100.0*count("{c}")/count(*), quantile_cont("{c}",0.5), quantile_cont("{c}",0.25), quantile_cont("{c}",0.75) from {P(db,t)}')
            o.append(f'{x[0]:5.1f}% | {x[1]:.4g} [{x[2]:.4g}, {x[3]:.4g}]' if x[1] is not None else f'{x[0]:5.1f}% | -')
        print(f'  {c:18s} {r["comparability"]:2s} {o[0]:34s} ‖ {o[1]}')
print('\n0/1 和分级列：取1的小时% / 取0的% / 空的%   （MIMIC ‖ eICU）')
for r in cols:
    if r['table']!='action_hourly' or r['dtype']!='int8' or r['column'] in('fluid_known',): continue
    c=r['column']; o=[]
    for db in ['mimic','eicu']:
        x=one(f'select 100.0*count(*) filter (where "{c}">=1)/count(*), 100.0*count(*) filter (where "{c}"=0)/count(*), 100.0*(count(*)-count("{c}"))/count(*) from {P(db,"action_hourly")}')
        o.append(f'{x[0]:5.1f} / {x[1]:5.1f} / {x[2]:5.1f}')
    print(f'  {c:16s} {r["comparability"]:2s} {o[0]:24s} ‖ {o[1]}')
print('\n住院层面：曾经出现过的比例 %（MIMIC ‖ eICU）')
for c in ['vent_on','norepi_on','rrt_on','sedative_on','steroid_on','blood_on']:
    o=[]
    for db in ['mimic','eicu']:
        x=one(f'select 100.0*count(distinct stay_id) filter (where "{c}"=1)/count(distinct stay_id), 100.0*count(distinct stay_id) filter (where "{c}" is not null)/count(distinct stay_id) from {P(db,"action_hourly")}')
        o.append(f'用过 {x[0]:4.1f}（有非空记录的住院 {x[1]:5.1f}）')
    print(f'  {c:14s} {o[0]} ‖ {o[1]}')
for db in ['mimic','eicu']:
    x=one(f"select 100.0*avg(icu_death), 100.0*avg(hosp_death), median(icu_los_h), median(age), 100.0*avg((sex='M')::int) from {P(db,'outcome')} join {P(db,'static')} using(stay_id)")
    print(f'  {db}: ICU 死亡 {x[0]:.1f}%  住院死亡 {x[1]:.1f}%  ICU 时长中位数 {x[2]:.1f} h  年龄中位数 {x[3]:.0f}  男性 {x[4]:.1f}%')
