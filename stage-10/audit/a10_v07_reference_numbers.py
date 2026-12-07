import csv, duckdb
from pathlib import Path
ROOT = Path.home() / '数据库' / '重症数据库'
OUT = Path.home() / '研究数据' / 'icu_world_model'
SPEC = Path(__file__).resolve().parents[2] / 'spec'
TMP = OUT / '_work' / 'audit_tmp'; TMP.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute(f"ATTACH '{ROOT / 'MIMIC-IV-3.1' / 'mimic.duckdb'}' AS m (READ_ONLY)")
con.execute(f"ATTACH '{ROOT / 'eicu_v2.duckdb'}' AS e (READ_ONLY)")
P = lambda db, t: f"read_parquet('{OUT / db / (t + '.parquet')}')"
def one(s): return con.execute(s).fetchone()
REF = []
def ref(db, table, metric, value, tol='0', unit='count'):
    REF.append([db, table, metric, value, tol, unit, 'a10']); print(f'  {db}.{table}.{metric} = {value}')

con.execute(f"create temp table mc as select o.stay_id, i.intime, round(o.obs_end_h * 3600)::bigint e_s from {P('mimic', 'outcome')} o join m.mimiciv_icu.icustays i using (stay_id)")
con.execute("""create temp table hw as select x.stay_id, x.itemid, x.valuenum v, date_diff('second', c.intime, x.charttime) s
    from m.mimiciv_icu.chartevents x join mc c using (stay_id)
    where x.itemid in (226512, 226531, 224639, 226730) and x.valuenum is not null
      and date_diff('second', c.intime, x.charttime) >= -86400 and date_diff('second', c.intime, x.charttime) < 86400""")
con.execute("""create temp table wt as select stay_id, kg, s / 3600.0 h, pri from (
      select *, row_number() over (partition by stay_id order by pri, s) rn from (
        select stay_id, pri, s, median(kg) kg from (
          select stay_id, s, case itemid when 226512 then 1 when 226531 then 2 else 3 end pri, case when itemid = 226531 then v * 0.453592 else v end kg
          from hw where itemid in (226512, 226531, 224639)) where kg between 30 and 300 group by 1, 2, 3)) where rn = 1""")
con.execute("""create temp table ht as select stay_id, cm from (select stay_id, s, median(v) cm, row_number() over (partition by stay_id order by s) rn
      from hw where itemid = 226730 and v between 120 and 220 group by 1, 2) where rn = 1""")
print('MIMIC 静态表')
r = one("select count(*), count(*) filter (where h < 0), sum(kg), count(*) filter (where pri = 1), count(*) filter (where pri = 2), count(*) filter (where pri = 3) from wt")
ref('mimic', 'static', 'weight_kg_nonnull', r[0]); ref('mimic', 'static', 'weight_h_negative', r[1]); ref('mimic', 'static', 'weight_kg_sum', round(r[2], 1), '0.01%', 'kg')
print(f'    （说明用，不进验收）来源：入院体重 226512 {r[3]:,}；磅 226531 {r[4]:,}；日常体重 224639 {r[5]:,}')
r = one("select count(*), sum(cm) from ht"); ref('mimic', 'static', 'height_cm_nonnull', r[0]); ref('mimic', 'static', 'height_cm_sum', round(r[1], 1), '0.01%', 'cm')
r = one(f"select count(weight_kg), count(height_cm) from {P('mimic', 'static')}"); print(f'    （对照）v0.6 提取结果：体重非空 {r[0]:,}，身高非空 {r[1]:,}')

print('MIMIC 动作表')
for col, item, lo, hi in [('vt_set', 224684, 100, 2000), ('rr_set', 224688, 1, 60)]:
    r = one(f"""select count(*), count(distinct stay_id), sum(v) from (select x.stay_id, date_diff('second', c.intime, x.charttime) // 3600 as hour, median(x.valuenum) v
          from m.mimiciv_icu.chartevents x join mc c using (stay_id)
          where x.itemid = {item} and x.valuenum between {lo} and {hi} and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s group by 1, 2)""")
    ref('mimic', 'action', f'{col}_nonnull_hours', r[0]); ref('mimic', 'action', f'{col}_nonnull_stays', r[1]); ref('mimic', 'action', f'{col}_sum', round(r[2], 1), '0.01%', 'mL' if col == 'vt_set' else '/min')
    k = one(f"""select count(*), count(*) filter (where x.valuenum < {lo} or x.valuenum > {hi}) from m.mimiciv_icu.chartevents x join mc c using (stay_id)
          where x.itemid = {item} and x.valuenum is not null and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s""")
    print(f'    （说明用）窗口内记录 {k[0]:,} 条，被范围丢掉 {k[1]:,} 条（{100 * k[1] / k[0]:.2f}%）')

print('eICU 动作表')
con.execute(f"create temp table ec as select o.stay_id, least(p.unitdischargeoffset, 10080) e from {P('eicu', 'outcome')} o join e.eicu.patient p on p.patientunitstayid = o.stay_id")
vs = {r['label']: r['variable'] for r in csv.DictReader(open(SPEC / 'mappings' / 'vent_settings.csv')) if r['db'] == 'eicu'}
for col, lo, hi in [('vt_set', 100, 2000), ('rr_set', 1, 60)]:
    labels = ','.join("'" + k.replace("'", "''") + "'" for k, v in vs.items() if v == col)
    conv = "case when v > 0 and v < 5 then v * 1000 else v end" if col == 'vt_set' else 'v'
    con.execute(f"""create or replace temp table rc as select x.patientunitstayid stay_id, x.respchartoffset // 60 as hour, try_cast(x.respchartvalue as double) v
        from e.eicu.respiratorycharting x join ec c on c.stay_id = x.patientunitstayid
        where x.respchartvaluelabel in ({labels}) and x.respchartoffset >= 0 and x.respchartoffset < c.e and try_cast(x.respchartvalue as double) is not null""")
    r = one(f"select count(*), count(distinct stay_id), sum(v) from (select stay_id, hour, median({conv}) v from rc where {conv} between {lo} and {hi} group by 1, 2)")
    ref('eicu', 'action', f'{col}_nonnull_hours', r[0]); ref('eicu', 'action', f'{col}_nonnull_stays', r[1]); ref('eicu', 'action', f'{col}_sum', round(r[2], 1), '0.01%', 'mL' if col == 'vt_set' else '/min')
    k = one(f"select count(*), count(*) filter (where not ({conv} between {lo} and {hi})), count(*) filter (where v > 0 and v < 5) from rc")
    print(f'    （说明用）窗口内能转成数的记录 {k[0]:,} 条，被范围丢掉 {k[1]:,} 条（{100 * k[1] / k[0]:.2f}%）' + (f'；按升记录、乘 1000 的 {k[2]:,} 条' if col == 'vt_set' else ''))
    if col == 'vt_set': ref('eicu', 'action', 'vt_set_rows_converted_from_litres', k[2])

with open(SPEC / 'expected_numbers_v0.7.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['db', 'table', 'metric', 'expected', 'tolerance', 'unit', 'source']); w.writerows(REF)
print(f'已写 spec/expected_numbers_v0.7.csv：{len(REF)} 条')
