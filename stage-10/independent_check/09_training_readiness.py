import time, duckdb
from pathlib import Path
DATA = Path.home() / '研究数据' / 'icu_world_model'
TMP = DATA / '_work' / 'independent_check_tmp'; TMP.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(config={'temp_directory': str(TMP)})
con.execute("SET threads=8")
T0 = time.time()
def one(s): return con.execute(s).fetchone()
def many(s): return con.execute(s).fetchall()
P = lambda db, t: f"read_parquet('{DATA / db / (t + '.parquet')}')"
def n(x): return '—' if x is None else ('<10' if 0 < x < 10 else f'{x:,}')
def pc(a, b): return '—' if not b or a is None else f'{100 * a / b:.1f}%'
def q(xs, d=1): return ' / '.join('—' if x is None else f'{x:.{d}f}' for x in xs)
DBS = ('mimic', 'eicu')

print('== 1. 规模、数据划分、序列长度')
for db in DBS:
    S, O = P(db, 'static'), P(db, 'outcome')
    print(f'-- {db}')
    for r in many(f"""select s.split, count(*), sum(o.obs_hours), avg(o.icu_death) * 100, avg(o.hosp_death) * 100, count(distinct s.patient_id), median(s.age)
            from {S} s join {O} o using (stay_id) group by 1 order by 2 desc"""):
        print(f'   划分 {r[0]:9s} 住院 {r[1]:>7,} | 患者 {r[5]:>7,} | 小时行 {r[2]:>9,} | ICU 死亡 {r[3]:.1f}% | 住院死亡 {r[4]:.1f}% | 年龄中位数 {r[6]:.0f}')
    r = one(f"select count(*) from (select patient_id from {S} group by 1 having count(distinct split) > 1)"); print(f'   同一患者出现在不同划分里的：{r[0]}')
    if db == 'mimic':
        print('   按年份的划分 split_time：' + '；'.join(f'{a} {n(b)}' for a, b in many(f"select split_time, count(*) from {S} group by 1 order by 2 desc")))
        print('   入院年份下界分组：' + '；'.join(f'{a} 年起 {n(b)} 次（用药记录不可靠 {pc(c, b)}）' for a, b, c in many(f"select stay_year_lo, count(*), count(*) filter (where input_reliable = 0) from {S} group by 1 order by 1")))
    r = one(f"""select quantile_cont(obs_hours, [0.1, 0.25, 0.5, 0.75, 0.9]), count(*), count(*) filter (where obs_hours < 12), count(*) filter (where obs_hours < 24), count(*) filter (where obs_hours >= 48), count(*) filter (where obs_hours = 168),
          count(*) filter (where obs_end_h < obs_hours), median(obs_end_h - (obs_hours - 1)) filter (where obs_end_h < obs_hours) from {O}""")
    print(f'   每次住院的小时数 P10/P25/P50/P75/P90：{q(r[0], 0)}；不足 12 小时 {pc(r[2], r[1])}，不足 24 小时 {pc(r[3], r[1])}，48 小时及以上 {pc(r[4], r[1])}，满 168 小时 {pc(r[5], r[1])}')
    print(f'   最后一小时不满 60 分钟的住院 {pc(r[6], r[1])}，这些住院最后一小时实际覆盖的中位数 {r[7] * 60:.0f} 分钟')
    print('   序列怎么结束：' + '；'.join(f'{a} {pc(b, r[1])}' for a, b in many(f"select end_reason, count(*) from {O} group by 1 order by 2 desc")))
    r = one(f"select count(*) filter (where icu_death = 1), count(*) filter (where icu_death = 1 and death_hour <= 168), count(*) filter (where hosp_death = 1 and coalesce(icu_death, 0) = 0), count(*) filter (where icu_death is null), count(*) filter (where hosp_death is null) from {O}")
    print(f'   ICU 内死亡 {n(r[0])} 次，其中发生在 7 天窗口内 {n(r[1])}；出 ICU 后在院内死亡 {n(r[2])}；ICU 结局未知 {n(r[3])}，住院结局未知 {n(r[4])}')

print('== 2. 静态背景：各列缺失比例（MIMIC ‖ eICU）')
SC = ['age', 'sex', 'weight_kg', 'height_cm', 'unit_type', 'admit_source', 'surgical', 'elective_surgery', 'pre_icu_hours', 'race', 'diabetes', 'chf', 'ckd', 'cirrhosis', 'metastatic_cancer', 'immunosupp', 'diabetes_prior']
res = {db: one(f"select count(*), {', '.join(f'count({c})' for c in SC)} from {P(db, 'static')}") for db in DBS}
for i, c in enumerate(SC): print(f"   {c:20s} 缺失 {100 - 100 * res['mimic'][i + 1] / res['mimic'][0]:5.1f}% ‖ {100 - 100 * res['eicu'][i + 1] / res['eicu'][0]:5.1f}%")
for db in DBS:
    print(f'   {db} ICU 类型：' + '；'.join(f'{a} {pc(b, res[db][0])}' for a, b in many(f"select unit_type, count(*) from {P(db, 'static')} group by 1 order by 2 desc")))

print('== 3. 状态变量：多久测一次、住院层面有没有、入科时有没有、相邻两次之间的跳变')
VARS = [('hr', 1, 50), ('map', 1, 40), ('spo2', 1, 15), ('rr', 1, 20), ('temp', 6, 2), ('gcs', 6, 6), ('rass', 6, None), ('urine', 1, None), ('glucose', 6, 200), ('lactate', 12, 5), ('creat', 24, 2), ('na', 24, 10), ('k', 24, 2), ('hgb', 24, 4), ('plt', 24, None), ('bili', 48, None), ('ph', 12, 0.25), ('pao2', 12, None)]
for db in DBS:
    SH = P(db, 'state_hourly'); ns = one(f"select count(*) from {P(db, 'static')}")[0]
    print(f'-- {db}（间隔 = 同一住院相邻两次有值的小时差）')
    for v, gap, thr in VARS:
        r = one(f"""select count(distinct stay_id), quantile_cont(g, [0.5, 0.9]), count(g), count(*) filter (where g <= {gap} and abs(d) > {thr if thr is not None else 1e18}), count(*) filter (where g <= {gap}),
              count(distinct stay_id) filter (where hour <= 5), stddev(d) filter (where g = 1)
            from (select stay_id, hour, {v} - lag({v}) over w d, hour - lag(hour) over w g from {SH} where {v} is not null window w as (partition by stay_id order by hour))""")
        jump = f' | {gap} 小时内变化超过 {thr} 的占 {100 * r[3] / r[4]:.2f}%' if thr is not None and r[4] else ''
        print(f'   {v:8s} 至少测过一次的住院 {pc(r[0], ns):>6s} | 入科 6 小时内有值的住院 {pc(r[5], ns):>6s} | 间隔中位数 {r[1][0]:.0f} 小时，P90 {r[1][1]:.0f} 小时{jump}' + (f' | 相邻小时差值的标准差 {r[6]:.1f}' if v in ('hr', 'map', 'spo2', 'rr') else ''))
    r = one(f"select count(*), count(*) filter (where bp_invasive = 1) from {SH} where map is not null"); print(f'   有平均压的小时里来自有创测压的占 {pc(r[1], r[0])}')
    r = one(f"select count(*), count(*) filter (where a.sedative_on = 1), count(*) filter (where s.gcs_verbal_untestable = 1), count(*) filter (where a.vent_on = 1) from {SH} s join {P(db, 'action_hourly')} a using (stay_id, hour) where s.gcs is not null")
    print(f'   有 GCS 总分的小时里：正在泵镇静药 {pc(r[1], r[0])}，言语项不可评 {pc(r[2], r[0])}，正在有创通气 {pc(r[3], r[0])}')
    r = one(f"select count(distinct stay_id), count(distinct stay_id) filter (where variable = 'creat'), count(distinct stay_id) filter (where variable = 'lactate') from {P(db, 'lab_events')} where draw_min < 0")
    print(f'   入科前已有化验的住院 {pc(r[0], ns)}（肌酐 {pc(r[1], ns)}，乳酸 {pc(r[2], ns)}）；这些只在化验明细表里，没有放进每小时表')

print('== 4. 化验结果从抽血到可得的延迟（化验明细表，分钟）')
for db in DBS:
    L = P(db, 'lab_events')
    for lab in ('全部', 'lactate', 'creat', 'ph', 'glucose'):
        w = '' if lab == '全部' else f"where variable = '{lab}'"
        r = one(f"select count(*), count(avail_min), quantile_cont(avail_min - draw_min, [0.25, 0.5, 0.75, 0.95]), count(*) filter (where avail_min - draw_min > 60), count(*) filter (where avail_min - draw_min = 0) from {L} {w}")
        print(f'   {db} {lab:8s} 结果 {r[0]:>10,} 条 | 没有可得时间 {pc(r[0] - r[1], r[0])} | 延迟 P25/P50/P75/P95：{q(r[2], 0)} | 延迟超过 1 小时 {pc(r[3], r[1])} | 延迟为 0 的 {pc(r[4], r[1])}')

print('== 5. 治疗动作：样本量和变化次数（学“治疗的作用”靠的是这些变化）')
ONS = ['norepi_on', 'epi_on', 'phenyl_on', 'dopa_on', 'vasopressin_on', 'dobutamine_on', 'milrinone_on', 'antihtn_on', 'vent_on', 'rrt_on', 'diuretic_on', 'blood_on', 'sedative_on', 'opioid_on', 'nmb_on', 'insulin_on', 'steroid_on', 'abx_start', 'k_repl_on', 'mg_repl_on', 'bicarb_on']
for db in DBS:
    AH = P(db, 'action_hourly'); ns = one(f"select count(*) from {P(db, 'static')}")[0]
    print(f'-- {db}')
    for c in ONS:
        r = one(f"""select count(distinct stay_id) filter (where c = 1), count(*) filter (where c = 1 and hour = 0), count(*) filter (where c = 1 and p = 0), count(*) filter (where c = 0 and p = 1),
              count(*) filter (where c = 1 and p is null and hour > 0), count(*) filter (where c is null and p = 1), count(distinct stay_id) filter (where c is not null)
            from (select stay_id, hour, {c} c, lag({c}) over (partition by stay_id order by hour) p from {AH})""")
        print(f'   {c:15s} 用过的住院 {n(r[0]):>7s}（{pc(r[0], ns):>5s}）| 入科第 0 小时已在用 {n(r[1]):>7s} | 观察到开始 {n(r[2]):>7s} 次 | 观察到停止 {n(r[3]):>7s} 次 | 从“不知道”直接变成在用 {n(r[4]):>6s} | 在用后变成“不知道” {n(r[5]):>6s} | 全程“不知道”的住院 {pc(ns - r[6], ns)}')
    for c in ['norepi', 'epi', 'phenyl', 'dopa', 'vasopressin']:
        r = one(f"""select count(*) filter (where o = 1), count(*) filter (where o = 1 and r is not null), count(*) filter (where o = 1 and po = 1 and r is not null and pr is not null),
              count(*) filter (where o = 1 and po = 1 and r is not null and pr > 0 and abs(r - pr) > 0.1 * pr), quantile_cont(r, [0.25, 0.5, 0.75, 0.95]) filter (where o = 1)
            from (select {c}_on o, {c}_rate r, lag({c}_on) over w po, lag({c}_rate) over w pr from {AH} window w as (partition by stay_id order by hour))""")
        print(f'   {c:12s} 在用 {r[0]:>8,} 小时，其中剂量已知 {pc(r[1], r[0])} | 连续两小时都有剂量 {r[2]:>8,} 对，其中剂量变化超过 10% 的 {pc(r[3], r[2])} | 剂量 P25/P50/P75/P95：{q(r[4], 3)}')
    for c in ['fio2', 'peep', 'vt_set', 'rr_set']:
        r = one(f"select count(*), count(*) filter (where d <> 0), count(distinct stay_id) filter (where d <> 0) from (select stay_id, {c} - lag({c}) over (partition by stay_id order by hour) d from {AH} where {c} is not null and vent_on = 1) where d is not null")
        print(f'   {c:8s}（有创通气期间）相邻两次记录 {r[0]:>8,} 对，其中数值有变化 {pc(r[1], r[0])}，涉及住院 {n(r[2])}')
    r = one(f"select count(*), count(fluid_ml), count(*) filter (where fluid_ml > 0), quantile_cont(fluid_ml, [0.5, 0.9, 0.99]) filter (where fluid_ml > 0), count(*) filter (where fluid_ml >= 500) from {AH}")
    print(f'   fluid_ml 已知的小时 {pc(r[1], r[0])}；大于 0 的小时 {pc(r[2], r[0])}，这些小时的 P50/P90/P99：{q(r[3], 0)} mL；一小时不少于 500 mL 的（近似快速补液）{n(r[4])} 小时')
    r = one(f"select count(*), count(*) filter (where n = 0), count(*) filter (where n = 1), count(*) filter (where n >= 2) from (select stay_id, sum(abx_start) n from {AH} group by 1)")
    print(f'   抗感染药：全程没有新开始 {pc(r[1], r[0])}，开始过 1 种 {pc(r[2], r[0])}，2 种及以上 {pc(r[3], r[0])}')

print('== 6. 治疗限制和临终撤药（模型容易把“撤药”学成“撤药导致死亡”）')
for db in DBS:
    AH, O = P(db, 'action_hourly'), P(db, 'outcome'); ns = one(f"select count(*) from {O}")[0]
    r = one(f"select count(distinct stay_id) filter (where care_limit >= 1), count(distinct stay_id) filter (where care_limit = 2), count(*) filter (where care_limit = 2), count(*), count(distinct stay_id) filter (where care_limit is not null) from {AH}")
    print(f'-- {db} 有过治疗限制的住院 {n(r[0])}（{pc(r[0], ns)}），其中仅舒适治疗 {n(r[1])}（{pc(r[1], ns)}），仅舒适治疗的小时占全部小时 {pc(r[2], r[3])}；有治疗限制记录（含“全力救治”）的住院 {pc(r[4], ns)}')
    r = one(f"""select count(*), count(*) filter (where cl = 2), count(*) filter (where cl = 1), count(*) filter (where cl = 0), count(*) filter (where cl is null) from (
          select o.stay_id, max(a.care_limit) cl from {O} o join {AH} a using (stay_id) where o.end_reason = 'death' group by 1)""")
    print(f'   在窗口内死于 ICU 的 {n(r[0])} 次住院里：死前已转为仅舒适治疗 {pc(r[1], r[0])}，限制部分治疗 {pc(r[2], r[0])}，一直全力救治 {pc(r[3], r[0])}，没有记录 {pc(r[4], r[0])}')
    for c in ('norepi_on', 'vent_on'):
        r = one(f"""select count(*), count(*) filter (where cl = 2), count(*) filter (where cl = 1), count(*) filter (where dead and remaining <= 6) from (
              select {c} c, lag({c}) over (partition by a.stay_id order by a.hour) p, a.care_limit cl, o.end_reason = 'death' dead, o.obs_hours - a.hour remaining from {AH} a join {O} o using (stay_id)) where c = 0 and p = 1""")
        print(f'   {c} 的 {n(r[0])} 次停止里：发生在仅舒适治疗期间 {pc(r[1], r[0])}，限制部分治疗期间 {pc(r[2], r[0])}；发生在死亡前 6 小时内 {pc(r[3], r[0])}')

print('== 7. eICU 各医院的规模')
r = one(f"select count(*), quantile_cont(k, [0.1, 0.25, 0.5, 0.75, 0.9]), count(*) filter (where k < 50), count(*) filter (where k >= 500), sum(k) filter (where k >= 500), sum(k), max(k) from (select hospital_id, count(*) k from {P('eicu', 'static')} group by 1)")
print(f'   医院 {r[0]} 家；每家住院数 P10/P25/P50/P75/P90：{q(r[1], 0)}；不足 50 次的 {r[2]} 家；500 次及以上的 {r[3]} 家，占全部住院 {pc(r[4], r[5])}；最大的一家占 {pc(r[6], r[5])}')
print('   地区：' + '；'.join(f'{a or "未知"} {pc(b, r[5])}' for a, b in many(f"select region, count(*) from {P('eicu', 'static')} group by 1 order by 2 desc")))
print('   教学医院：' + '；'.join(f'{a} {pc(b, r[5])}' for a, b in many(f"select case teaching when 1 then '是' when 0 then '否' else '未知' end, count(*) from {P('eicu', 'static')} group by 1 order by 2 desc")))
print(f'== 结束，用时 {time.time() - T0:.0f}s')

print('== 8. 补充：MIMIC 近年用药记录缺失对划分的影响；通气从“不知道”变成“在用”发生在第几小时')
S, AH = P('mimic', 'static'), P('mimic', 'action_hourly')
for col in ('split', 'split_time'):
    print(f'   按 {col}：' + '；'.join(f'{a} 共 {n(b)} 次，用药记录可靠 {pc(c, b)}' for a, b, c in many(f"select {col}, count(*), count(*) filter (where input_reliable = 1) from {S} group by 1 order by 2 desc")))
for db in DBS:
    r = one(f"select count(*), quantile_cont(hour, [0.5, 0.9]), count(*) filter (where hour <= 2) from (select hour, vent_on c, lag(vent_on) over (partition by stay_id order by hour) p from {P(db, 'action_hourly')}) where c = 1 and p is null and hour > 0")
    print(f'   {db} 通气从“不知道”变“在用”共 {n(r[0])} 次：发生的小时中位数 {r[1][0]:.0f}，P90 {r[1][1]:.0f}；发生在前 3 小时内的 {pc(r[2], r[0])}')
    r = one(f"select count(*), count(*) filter (where norepi_on is not null and vent_on is not null and sedative_on is not null), count(*) filter (where norepi_on is not null and vent_on is not null and sedative_on is not null and fluid_ml is not null) from {P(db, 'action_hourly')}")
    print(f'   {db} 升压药、通气、镇静三类都已知的小时 {pc(r[1], r[0])}；再加上液体量也已知的小时 {pc(r[2], r[0])}')
