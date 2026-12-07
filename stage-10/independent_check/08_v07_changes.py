import csv, hashlib, json, re, time, duckdb
from pathlib import Path
ROOT = Path.home() / '数据库' / '重症数据库'
PROJ = Path.home() / 'Documents' / '研究项目' / 'icu_world_model'
DATA = Path.home() / '研究数据' / 'icu_world_model'
ARC = DATA / '_archive_v0.6'
TMP = DATA / '_work' / 'independent_check_tmp'; TMP.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute(f"ATTACH '{ROOT / 'MIMIC-IV-3.1' / 'mimic.duckdb'}' AS m (READ_ONLY)")
con.execute(f"ATTACH '{ROOT / 'eicu_v2.duckdb'}' AS e (READ_ONLY)")
con.execute("SET threads=8")
T0 = time.time()
def one(s): return con.execute(s).fetchone()
def ex(s): con.execute(s)
P = lambda db, t: f"read_parquet('{DATA / db / (t + '.parquet')}')"
A = lambda db, t: f"read_parquet('{ARC / db / (t + '.parquet')}')"
COLS = list(csv.DictReader(open(PROJ / 'spec' / 'columns.csv')))
def cols(t): return [r['column'] for r in COLS if r['table'] == t]
def n(x): return '<10' if (x is not None and 0 < x < 10) else f'{x:,}'
def q(xs, d=1): return ' / '.join('—' if x is None else f'{x:.{d}f}' for x in xs)
NBAD = [0]
def flag(ok, text):
    if not ok: NBAD[0] += 1
    print(f"[{'OK ' if ok else 'DIFF'}] {text} | {time.time() - T0:4.0f}s", flush=True)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

print('== 1. 没有受影响的文件：现在的文件、v0.6 存档、v0.6 meta.json 里记的校验值，三者应相同')
UNCH = {'mimic': ['state_hourly', 'outcome', 'lab_events', 'lab_hourly_avail'],
        'eicu': ['state_hourly', 'outcome', 'lab_events', 'lab_hourly_avail', 'static', 'hospital_items']}
for db, files in UNCH.items():
    meta = json.load(open(ARC / db / 'meta.json'))
    for t in files:
        rec = [v for v in json.dumps(meta['outputs'][t + '.parquet']).replace('"', ' ').split() if re.fullmatch(r'[0-9a-f]{64}', v)]
        cur, arc = sha(DATA / db / (t + '.parquet')), sha(ARC / db / (t + '.parquet'))
        flag(cur == arc and cur in rec, f'{db}.{t}: 现在 = 存档 {cur == arc}；= v0.6 meta 记录 {cur in rec}')
for db in ('mimic', 'eicu'):
    for t in ('static', 'action_hourly'):
        if (db, t) == ('eicu', 'static'): continue
        meta = json.load(open(ARC / db / 'meta.json'))
        rec = [v for v in json.dumps(meta['outputs'][t + '.parquet']).replace('"', ' ').split() if re.fullmatch(r'[0-9a-f]{64}', v)]
        flag(sha(ARC / db / (t + '.parquet')) in rec, f'{db}.{t}: 存档文件确实是 v0.6 meta 记录的那一份（用作对照的基准）')

print('== 2. 改过的三个文件里，不该变的列逐格和 v0.6 存档比较（空对空，数值完全相等）')
def regress(db, t, keys, keep):
    k = ', '.join(keys)
    r = one(f"select (select count(*) from {P(db, t)}), (select count(*) from {A(db, t)}), (select count(*) from {P(db, t)} a anti join {A(db, t)} b using ({k})), (select count(*) from {A(db, t)} b anti join {P(db, t)} a using ({k}))")
    d = one(f"select {', '.join(f'count(*) filter (where a.{c} is distinct from b.{c})' for c in keep)} from {P(db, t)} a join {A(db, t)} b using ({k})")
    bad = [c for c, x in zip(keep, d) if x]
    flag(r[0] == r[1] and r[2] == 0 and r[3] == 0 and not bad, f'{db}.{t}: 行数 {r[0]:,} = 存档 {r[1]:,}；只在一边的行 {r[2]}/{r[3]}；比较 {len(keep)} 列，有差异的列 {len(bad)} 个 {bad[:5]}')
CH = ('weight_kg', 'weight_h', 'height_cm')
regress('mimic', 'static', ['stay_id'], [c for c in cols('static') if c not in CH and c != 'stay_id'])
old35 = [c for c in cols('action_hourly') if c not in ('vt_set', 'rr_set', 'stay_id', 'hour')]
regress('mimic', 'action_hourly', ['stay_id', 'hour'], old35)
regress('eicu', 'action_hourly', ['stay_id', 'hour'], old35)
for db in ('mimic', 'eicu'):
    names = [r[0] for r in con.execute(f"describe select * from {P(db, 'action_hourly')}").fetchall()]
    flag(names == cols('action_hourly') and names[-2:] == ['vt_set', 'rr_set'] and len(names) == 37, f'{db}.action_hourly: 共 {len(names)} 列，顺序与列清单一致，新列在表尾')

print('== 3. MIMIC 体重、身高：回源库按 v0.7 规则重算，逐次住院比较')
ex(f"create temp table mc as select o.stay_id, i.intime, round(o.obs_end_h * 3600)::bigint e_s from {P('mimic', 'outcome')} o join m.mimiciv_icu.icustays i using (stay_id)")
ex("""create temp table hw as select x.stay_id, x.itemid, x.valuenum v, date_diff('second', c.intime, x.charttime) s
    from m.mimiciv_icu.chartevents x join mc c using (stay_id)
    where x.itemid in (226512, 226531, 224639, 226730) and x.valuenum is not null
      and date_diff('second', c.intime, x.charttime) >= -86400 and date_diff('second', c.intime, x.charttime) < 86400""")
ex("""create temp table wt as select stay_id, kg, s / 3600.0 h, pri from (
      select *, row_number() over (partition by stay_id order by pri, s) rn from (
        select stay_id, pri, s, median(kg) kg from (
          select stay_id, s, case itemid when 226512 then 1 when 226531 then 2 else 3 end pri, case when itemid = 226531 then v * 0.453592 else v end kg
          from hw where itemid in (226512, 226531, 224639)) where kg between 30 and 300 group by 1, 2, 3)) where rn = 1""")
ex("""create temp table ht as select stay_id, cm from (select stay_id, s, median(v) cm, row_number() over (partition by stay_id order by s) rn
      from hw where itemid = 226730 and v between 120 and 220 group by 1, 2) where rn = 1""")
def cmp1(col, mine, expr):
    r = one(f"""select count(*), count(a.{col}), count(x.v), count(*) filter (where (a.{col} is null) <> (x.v is null)),
          count(*) filter (where a.{col} is not null and x.v is not null and abs(a.{col} - x.v) > 1e-4 * greatest(1, abs(x.v)))
        from {P('mimic', 'static')} a left join (select stay_id, {expr} v from {mine}) x using (stay_id)""")
    flag(r[3] == 0 and r[4] == 0, f'static.{col:10s} 提取非空 {r[1]:,} | 我算非空 {r[2]:,} | 一空一非空 {r[3]} | 数值不同 {r[4]}')
cmp1('weight_kg', 'wt', 'kg'); cmp1('weight_h', 'wt', 'h'); cmp1('height_cm', 'ht', 'cm')
r = one("select count(*) filter (where pri = 1), count(*) filter (where pri = 2), count(*) filter (where pri = 3), count(*) filter (where h < 0) from wt")
print(f'   体重来源：入院体重 {n(r[0])}；磅记录 {n(r[1])}；日常体重 {n(r[2])}；记在入科之前的 {n(r[3])}')
r = one(f"select quantile_cont(weight_h, [0.05, 0.25, 0.5, 0.75, 0.95]), min(weight_h), max(weight_h) from {P('mimic', 'static')}")
print(f'   weight_h（小时）P5/P25/P50/P75/P95：{q(r[0], 2)}；最小 {r[1]:.2f}，最大 {r[2]:.2f}')
r = one(f"""select count(*), count(*) filter (where abs(a.weight_kg - b.weight_kg) < 0.05), quantile_cont(abs(a.weight_kg - b.weight_kg), [0.5, 0.9, 0.99]),
      count(*) filter (where abs(a.weight_kg - b.weight_kg) > 10) from {P('mimic', 'static')} a join {A('mimic', 'static')} b using (stay_id) where a.weight_kg is not null and b.weight_kg is not null""")
print(f'   v0.6 和 v0.7 都有体重的 {r[0]:,} 次：数值相同 {r[1]:,}（{100 * r[1] / r[0]:.1f}%）；差值绝对值 P50/P90/P99：{q(r[2])} kg；差超过 10 kg 的 {n(r[3])}（{100 * r[3] / r[0]:.2f}%）')
r = one(f"select count(*) filter (where b.weight_kg is not null and a.weight_kg is null), count(*) filter (where b.height_cm is not null and a.height_cm is null) from {P('mimic', 'static')} a join {A('mimic', 'static')} b using (stay_id)")
flag(r[0] == 0 and r[1] == 0, f'v0.6 有值而 v0.7 变空的：体重 {r[0]}，身高 {r[1]}（应为 0）')

print('== 4. 设定潮气量、设定呼吸频率：回源库重算，逐小时逐格比较')
def cmph(db, col, mine):
    r = one(f"""select count(*), count(a.{col}), count(x.v), count(*) filter (where (a.{col} is null) <> (x.v is null)),
          count(*) filter (where a.{col} is not null and x.v is not null and a.{col} <> x.v::float),
          count(*) filter (where a.{col} is not null and x.v is not null and abs(a.{col} - x.v) > 1e-4 * greatest(1, abs(x.v)))
        from {P(db, 'action_hourly')} a left join {mine} x using (stay_id, hour)""")
    extra = one(f"select count(*) from {mine} x anti join {P(db, 'action_hourly')} a using (stay_id, hour)")[0]
    flag(r[3] == 0 and r[5] == 0 and extra == 0, f'{db}.{col:7s} 提取非空 {r[1]:,} | 我算非空 {r[2]:,} | 一空一非空 {r[3]} | 数值不同 {r[5]}（按 32 位浮点逐位比较不同 {r[4]}）| 网格外 {extra}')
for col, item, lo, hi in [('vt_set', 224684, 100, 2000), ('rr_set', 224688, 1, 60)]:
    ex(f"""create or replace temp table mh as select x.stay_id, date_diff('second', c.intime, x.charttime) // 3600 as hour, median(x.valuenum) v
        from m.mimiciv_icu.chartevents x join mc c using (stay_id)
        where x.itemid = {item} and x.valuenum between {lo} and {hi} and x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.e_s group by 1, 2""")
    cmph('mimic', col, 'mh')
ex(f"create temp table ec as select o.stay_id, least(p.unitdischargeoffset, 10080) e from {P('eicu', 'outcome')} o join e.eicu.patient p on p.patientunitstayid = o.stay_id")
vs = {r['label']: r['variable'] for r in csv.DictReader(open(PROJ / 'spec' / 'mappings' / 'vent_settings.csv')) if r['db'] == 'eicu'}
for col, lo, hi in [('vt_set', 100, 2000), ('rr_set', 1, 60)]:
    labels = ','.join("'" + k.replace("'", "''") + "'" for k, v in vs.items() if v == col)
    conv = "case when v > 0 and v < 5 then v * 1000 else v end" if col == 'vt_set' else 'v'
    ex(f"""create or replace temp table mh as select stay_id, hour, median({conv}) v from (
          select x.patientunitstayid stay_id, x.respchartoffset // 60 as hour, try_cast(x.respchartvalue as double) v
          from e.eicu.respiratorycharting x join ec c on c.stay_id = x.patientunitstayid
          where x.respchartvaluelabel in ({labels}) and x.respchartoffset >= 0 and x.respchartoffset < c.e)
        where v is not null and {conv} between {lo} and {hi} group by 1, 2""")
    cmph('eicu', col, 'mh')

print('== 5. 合理性描述')
for db in ('mimic', 'eicu'):
    S, AH, SH = P(db, 'static'), P(db, 'action_hourly'), P(db, 'state_hourly')
    print(f'-- {db}')
    r = one(f"select quantile_cont(vt_set, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), quantile_cont(rr_set, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]) from {AH}")
    print(f'   vt_set（mL）P1/P5/P25/P50/P75/P95/P99：{q(r[0], 0)}'); print(f'   rr_set（次/分）P1/P5/P25/P50/P75/P95/P99：{q(r[1], 0)}')
    r = one(f"select count(*), count(*) filter (where vt_set < 250), count(*) filter (where vt_set > 800) from {AH} where vt_set is not null")
    print(f'   vt_set 小于 250 mL 的小时占 {100 * r[1] / r[0]:.2f}%；大于 800 mL 的占 {100 * r[2] / r[0]:.2f}%')
    r = one(f"""select count(*), quantile_cont(vt / pbw, [0.05, 0.25, 0.5, 0.75, 0.95]), count(*) filter (where vt / pbw > 10), count(*) filter (where vt / pbw < 4), count(distinct stay_id) from (
          select a.stay_id, a.vt_set vt, case s.sex when 'M' then 50 else 45.5 end + 0.91 * (s.height_cm - 152.4) pbw from {AH} a join {S} s using (stay_id)
          where a.vt_set is not null and s.height_cm is not null and s.sex in ('M', 'F')) where pbw > 20""")
    print(f'   按理想体重算的潮气量（mL/kg，{r[0]:,} 小时，{r[4]:,} 次住院）P5/P25/P50/P75/P95：{q(r[1])}；大于 10 的占 {100 * r[2] / r[0]:.1f}%；小于 4 的占 {100 * r[3] / r[0]:.1f}%')
    r = one(f"select count(*), count(*) filter (where vent_on = 1), count(*) filter (where vent_on = 0), count(*) filter (where vent_on is null), count(*) filter (where o2_support = 3), count(*) filter (where o2_support = 2) from {AH} where vt_set is not null")
    print(f'   有 vt_set 的 {r[0]:,} 小时里：vent_on=1 占 {100 * r[1] / r[0]:.1f}%，=0 占 {100 * r[2] / r[0]:.1f}%，为空占 {100 * r[3] / r[0]:.1f}%；o2_support=3 占 {100 * r[4] / r[0]:.1f}%，=2 占 {100 * r[5] / r[0]:.1f}%')
    r = one(f"select count(*), count(vt_set), count(rr_set), count(fio2), count(peep) from {AH} where vent_on = 1")
    print(f'   vent_on=1 的 {r[0]:,} 小时里：有 vt_set {100 * r[1] / r[0]:.1f}%，有 rr_set {100 * r[2] / r[0]:.1f}%（对照：有 fio2 {100 * r[3] / r[0]:.1f}%，有 peep {100 * r[4] / r[0]:.1f}%）')
    r = one(f"""select count(*) filter (where v), count(*) filter (where v and t), count(*) filter (where t), count(*) filter (where t and not v) from (
          select stay_id, coalesce(max(vent_on), 0) = 1 v, count(vt_set) > 0 t from {AH} group by 1)""")
    print(f'   通气过的住院 {r[0]:,} 次，其中至少有一次 vt_set 的 {r[1]:,}（{100 * r[1] / r[0]:.1f}%）；有 vt_set 的住院 {r[2]:,} 次，其中从未 vent_on=1 的 {n(r[3])}（{100 * r[3] / r[2]:.1f}%）')
    r = one(f"""select count(*), quantile_cont(s.rr - a.rr_set, [0.05, 0.25, 0.5, 0.75, 0.95]), count(*) filter (where s.rr < a.rr_set - 2) from {AH} a join {SH} s using (stay_id, hour) where a.rr_set is not null and s.rr is not null""")
    print(f'   实测呼吸频率减设定频率（{r[0]:,} 小时）P5/P25/P50/P75/P95：{q(r[1])}；实测比设定低 2 次以上的占 {100 * r[2] / r[0]:.1f}%')
    r = one(f"""select count(*), quantile_cont(bmi, [0.01, 0.25, 0.5, 0.75, 0.99]), count(*) filter (where bmi < 12 or bmi > 70) from (select weight_kg / (height_cm / 100) ^ 2 bmi from {S} where weight_kg is not null and height_cm is not null)""")
    print(f'   BMI（{r[0]:,} 次住院）P1/P25/P50/P75/P99：{q(r[1])}；小于 12 或大于 70 的占 {100 * r[2] / r[0]:.2f}%')
r = con.execute(f"""select count(*), count(*) filter (where sh >= 0.8), count(*) filter (where sh >= 0.5 and sh < 0.8), count(*) filter (where sh > 0 and sh < 0.5), count(*) filter (where sh = 0),
      sum(nv), sum(nv) filter (where sh >= 0.8), sum(nv) filter (where sh = 0) from (
      select s.hospital_id, count(*) nv, avg(t::int) as sh from (select stay_id, coalesce(max(vent_on), 0) = 1 v, count(vt_set) > 0 t from {P('eicu', 'action_hourly')} group by 1) x
      join {P('eicu', 'static')} s using (stay_id) where x.v group by 1 having count(*) >= 20)""").fetchone()
print(f'-- eICU 通气住院不少于 20 次的医院共 {r[0]} 家（{r[5]:,} 次通气住院）：其中有 vt_set 的住院比例 ≥80% 的 {r[1]} 家（{r[6]:,} 次）；50–80% 的 {r[2]} 家；0–50% 的 {r[3]} 家；完全没有的 {r[4]} 家（{r[7] or 0:,} 次）')

print(f'== 结束：需要关注的差异 {NBAD[0]} 项；用时 {time.time() - T0:.0f}s')
