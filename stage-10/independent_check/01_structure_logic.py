import csv, sys, duckdb, pyarrow.parquet as pq
from pathlib import Path

PROJ = Path.home() / 'Documents' / '研究项目' / 'icu_world_model'
OUT = Path.home() / '研究数据' / 'icu_world_model'
TMP = (Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp')
TMP.mkdir(exist_ok=True)
con = duckdb.connect()
con.execute(f"SET temp_directory='{TMP}'")
con.execute("SET threads=6")

cols = list(csv.DictReader(open(PROJ / 'spec' / 'columns.csv')))
tables = {}
for r in cols:
    tables.setdefault(r['table'], []).append(r)

def q(sql):
    return con.execute(sql).fetchall()

def one(sql):
    return con.execute(sql).fetchone()[0]

TYPEMAP = {'int64': 'int64', 'int32': 'int32', 'int8': 'int8', 'int16': 'int16',
           'float32': 'float', 'float64': 'double', 'string': ('string', 'large_string')}
bad = []
def report(db, name, n, extra=''):
    flag = 'OK ' if n == 0 else 'BAD'
    if n != 0:
        bad.append((db, name, n))
    print(f'[{flag}] {db:5s} {name}: {n} {extra}')

for db in ['mimic', 'eicu']:
    print('=' * 20, db)
    P = lambda t: f"read_parquet('{OUT / db / (t + '.parquet')}')"
    for t, rows in tables.items():
        f = OUT / db / f'{t}.parquet'
        if not f.exists():
            if t == 'hospital_items' and db == 'mimic':
                continue
            report(db, f'A1 {t} 文件缺失', 1)
            continue
        sch = pq.ParquetFile(f).schema_arrow
        exp = [r['column'] for r in sorted(rows, key=lambda r: int(r['position']))]
        report(db, f'A1 {t} 列名和顺序不一致', int(sch.names != exp), f'(共 {len(sch.names)} 列)')
        nt = 0
        for r in rows:
            if r['column'] in sch.names:
                got = str(sch.field(r['column']).type)
                want = TYPEMAP.get(r['dtype'], r['dtype'])
                ok = got in want if isinstance(want, tuple) else got == want
                if not ok:
                    nt += 1
                    print('     类型不符:', t, r['column'], '期望', r['dtype'], '实得', got)
        report(db, f'A1 {t} 类型不符的列数', nt)
    for t, key in [('static', 'stay_id'), ('outcome', 'stay_id'), ('state_hourly', 'stay_id, hour'),
                   ('action_hourly', 'stay_id, hour'), ('lab_hourly_avail', 'stay_id, hour')]:
        n = one(f"select count(*) from (select {key} from {P(t)} group by {key} having count(*)>1)")
        report(db, f'A2 {t} 主键重复', n)
        k1 = key.split(',')[0]
        report(db, f'A2 {t} 主键为空', one(f"select count(*) from {P(t)} where stay_id is null" + (" or hour is null" if 'hour' in key else '')))
    report(db, 'A2 static.patient_id 重复（每人应只有一次住院）',
           one(f"select count(*) from (select patient_id from {P('static')} group by 1 having count(*)>1)"))
    report(db, 'A3 static 与 outcome 的住院集合不同',
           one(f"select count(*) from {P('static')} s full join {P('outcome')} o using(stay_id) where s.stay_id is null or o.stay_id is null"))
    for t in ['state_hourly', 'action_hourly', 'lab_hourly_avail']:
        n = one(f"""select count(*) from {P('outcome')} o left join
              (select stay_id, count(*) n, min(hour) mn, max(hour) mx from {P(t)} group by 1) h using(stay_id)
              where coalesce(h.n,0) <> o.obs_hours or (o.obs_hours>0 and (h.mn<>0 or h.mx<>o.obs_hours-1))""")
        report(db, f'A3 {t} 行数或小时编号与 obs_hours 不符的住院', n)
    for t, rows in tables.items():
        if not (OUT / db / f'{t}.parquet').exists():
            continue
        total = one(f"select count(*) from {P(t)}")
        sel = []
        for r in rows:
            c = r['column']
            avail = r[db]
            if avail == 'null':
                sel.append((f'A4 {t}.{c} 应全空却有值', f'count("{c}")'))
            if '不为空' in r['meaning'] and not ('MIMIC 不为空' in r['meaning'] and db == 'eicu'):
                sel.append((f'A4 {t}.{c} 不应为空却有空', f'count(*) - count("{c}")'))
            lo, hi = r['range_lo'], r['range_hi']
            if lo != '' or hi != '':
                cond = []
                if lo != '':
                    cond.append(f'"{c}" < {lo}')
                if hi != '':
                    cond.append(f'"{c}" > {hi}')
                sel.append((f'B1 {t}.{c} 超出范围[{lo},{hi}]', f'count(*) filter (where {" or ".join(cond)})'))
            if r['kind'] in ('flag',):
                sel.append((f'B2 {t}.{c} 标记列出现 0/1 以外的值', f'count(*) filter (where "{c}" not in (0,1))'))
            if r['dtype'] in ('float32', 'float64'):
                sel.append((f'B  {t}.{c} 出现 NaN 或无穷', f'count(*) filter (where isnan("{c}") or isinf("{c}"))'))
        if sel:
            res = con.execute(f"select {', '.join(s for _, s in sel)} from {P(t)}").fetchone()
            nb = 0
            for (name, _), v in zip(sel, res):
                if v != 0:
                    nb += 1
                    report(db, name, v, f'/ {total}')
            print(f'[..] {db:5s} {t}: A4/B 共查 {len(sel)} 项，违反 {nb} 项')
    report(db, 'B2 o2_support 不在 0-3', one(f"select count(*) from {P('action_hourly')} where o2_support not in (0,1,2,3)"))
    report(db, 'B2 care_limit 不在 0-2', one(f"select count(*) from {P('action_hourly')} where care_limit not in (0,1,2)"))
    S, A, O, ST = P('state_hourly'), P('action_hourly'), P('outcome'), P('static')
    report(db, 'C bp_invasive 空 <=> map 空', one(f"select count(*) from {S} where (bp_invasive is null) <> (map is null)"))
    report(db, 'C urine 非空 => urine_n>=1', one(f"select count(*) from {S} where urine is not null and coalesce(urine_n,0)<1"))
    report(db, 'C urine_irrig=1 => urine 空', one(f"select count(*) from {S} where urine_irrig=1 and urine is not null"))
    report(db, 'C bg_specimen_unknown 空 <=> 四项血气全空',
           one(f"select count(*) from {S} where (bg_specimen_unknown is null) <> (ph is null and pao2 is null and paco2 is null and be is null)"))
    if db == 'mimic':
        report(db, 'C gcs = 三项之和', one(f"select count(*) from {S} where gcs is not null and (gcs_eye is null or gcs_verbal is null or gcs_motor is null or gcs <> gcs_eye+gcs_verbal+gcs_motor)"))
    for d in ['norepi', 'epi', 'phenyl', 'dopa', 'vasopressin']:
        report(db, f'C {d}: on 空 => rate 空', one(f"select count(*) from {A} where {d}_on is null and {d}_rate is not null"))
        report(db, f'C {d}: on=0 => rate=0', one(f"select count(*) from {A} where {d}_on=0 and ({d}_rate is null or {d}_rate<>0)"))
        report(db, f'C {d}: on=1 => rate 空或>0', one(f"select count(*) from {A} where {d}_on=1 and {d}_rate is not null and {d}_rate<=0"))
    report(db, 'C o2_support=3 => vent_on=1', one(f"select count(*) from {A} where o2_support=3 and (vent_on is null or vent_on<>1)"))
    report(db, 'C fluid_known=1 <=> fluid_ml 非空', one(f"select count(*) from {A} where (coalesce(fluid_known,0)=1) <> (fluid_ml is not null)"))
    report(db, 'C care_limit 一旦非空之后都非空',
           one(f"""select count(*) from (select stay_id, hour, care_limit, min(case when care_limit is not null then hour end) over (partition by stay_id) f from {A}) where hour>f and care_limit is null"""))
    report(db, 'C obs_hours = ceil(obs_end_h)', one(f"select count(*) from {O} where obs_hours <> ceil(obs_end_h)"))
    report(db, 'C obs_end_h <= 168 且 <= icu_los_h', one(f"select count(*) from {O} where obs_end_h>168 or obs_end_h>icu_los_h+1e-4"))
    report(db, 'C death_hour 非空 <=> icu_death=1', one(f"select count(*) from {O} where (death_hour is not null) <> (coalesce(icu_death,0)=1)"))
    report(db, 'C truncated_168h <=> obs_end_h=168 且停留>168', one(f"select count(*) from {O} where (end_reason='truncated_168h') <> (obs_end_h=168 and icu_los_h>168)"))
    if db == 'mimic':
        report(db, 'C icu_death=1 => hosp_death=1', one(f"select count(*) from {O} where icu_death=1 and coalesce(hosp_death,0)<>1"))
        inp = ['norepi_on','epi_on','phenyl_on','dopa_on','vasopressin_on','dobutamine_on','milrinone_on','antihtn_on',
               'sedative_on','opioid_on','nmb_on','insulin_on','diuretic_on','blood_on','k_repl_on','mg_repl_on','bicarb_on','abx_start','fluid_ml']
        anyv = ' or '.join(f'a.{c} is not null' for c in inp)
        report(db, 'C input_reliable=0 的住院，用药列应全空',
               one(f"select count(*) from {A} a join {ST} s using(stay_id) where s.input_reliable=0 and ({anyv})"))
        anyn = ' or '.join(f'a.{c} is null' for c in inp)
        n = one(f"select count(*) from {A} a join {ST} s using(stay_id) where s.input_reliable=1 and ({anyn})")
        print(f'[..] mimic input_reliable=1 的住院里用药列有空的小时数: {n}（参考：防截断置空 967 小时）')
        report(db, 'C steroid_on 有空值', one(f"select count(*) from {A} where steroid_on is null"))

print()
print('违反合计:', len(bad))
for b in bad:
    print('  ', b)
