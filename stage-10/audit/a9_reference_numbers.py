from common import *
import csv

OUT = Path(__file__).resolve().parents[2] / 'spec' / 'expected_numbers.csv'
EXP = []

def exp(db, tb, metric, value, tol='0', unit='count', how='a9'):
    EXP.append((db, tb, metric, value, tol, unit, how)); print(f'    [{db}] {tb}.{metric} = {value}  (tolerance {tol} {unit})')

SEED = '20261109'
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC cohort'); N = mimic_cohort(m)
for metric, t in [('step1_all_icustays', 's0'), ('step2_true_icu', 's1'), ('step3_adult', 's2'), ('step4_first_stay', 's3'), ('step5_valid_outtime', 's4'), ('step6_death_not_before_icu', 's5'), ('step7_final', 'coh')]:
    exp('mimic', 'cohort', metric, m.execute(f'select count(*) from {t}').fetchone()[0])

say('MIMIC outcome and time grid (all times in whole seconds from intime)')
m.execute("""create temp table g0 as select c.*, p.anchor_year, cast(substr(c.era,1,4) as int) + year(c.intime) - p.anchor_year yr_lo, cast(substr(c.era,8,4) as int) + year(c.intime) - p.anchor_year yr_hi,
      coalesce(c.deathtime, case when c.hospital_expire_flag=1 then c.dischtime end) dt, date_diff('second', c.intime, c.outtime) out_s
   from coh c join mimiciv_hosp.patients p using(subject_id)""")
m.execute("""create temp table g1 as select *, (dt is not null and dt >= intime and dt <= outtime + interval 1 hour) icu_d, date_diff('second', intime, dt) death_s from g0""")
m.execute("""create temp table g as select *, least(out_s, case when icu_d then death_s else out_s end, 604800) end_s,
      least(out_s, case when icu_d then death_s else out_s end) > 604800 trunc from g1""")
m.execute("alter table g add column obs_hours bigint"); m.execute("update g set obs_hours = (end_s + 3599) // 3600")
r = m.execute("select count(*), sum(icu_d::int), sum(hospital_expire_flag), sum((deathtime is null and hospital_expire_flag=1)::int), sum((deathtime is null and hospital_expire_flag=1 and icu_d)::int), sum(obs_hours), sum((obs_hours=0)::int), sum((end_s<=0)::int), min(end_s), sum((icu_d and death_s > out_s)::int) from g").fetchone()
print(f'    stays {r[0]:,}; ICU deaths {r[1]:,}; hospital deaths {r[2]:,}; flag without deathtime {r[3]} (of which ICU death by dischtime: {r[4]}); hourly rows {r[5]:,}; stays with 0 rows {r[6]} (end <= 0 s: {r[7]}; min end {r[8]} s); ICU deaths with death time after outtime {r[9]}')
exp('mimic', 'outcome', 'icu_death_1', r[1]); exp('mimic', 'outcome', 'hosp_death_1', r[2]); exp('mimic', 'hourly', 'rows_state_and_action', r[5]); exp('mimic', 'outcome', 'obs_hours_0', r[6])
for k, n in m.execute("select case when trunc then 'truncated_168h' when icu_d then 'death' else 'discharge' end k, count(*) from g group by 1 order by 1").fetchall(): exp('mimic', 'outcome', f'end_reason_{k}', n)
print('    obs_hours quantiles (p5, p25, p50, p75, p95):', m.execute("select quantile_cont(obs_hours,0.05), quantile_cont(obs_hours,0.25), median(obs_hours), quantile_cont(obs_hours,0.75), quantile_cont(obs_hours,0.95) from g").fetchone())
print('    last hour shorter than 60 min (% of stays):', m.execute("select round(100.0*avg((end_s % 3600 <> 0)::int),1) from g").fetchone()[0])
r = m.execute("""select count(distinct c.stay_id) from g c join mimiciv_icu.icustays i on i.hadm_id=c.hadm_id and i.stay_id<>c.stay_id and i.intime>=c.outtime""").fetchone()[0]
exp('mimic', 'outcome', 'icu_readmit_gap_h_nonnull', r)
print('    cross-check of cohort step 7 without EXISTS (must equal the cohort size):', m.execute("""select count(*) from s5 c where c.stay_id in (select x.stay_id from mimiciv_icu.chartevents x join s5 k on k.stay_id=x.stay_id where x.itemid=220045 and x.valuenum is not null and x.charttime>=k.intime and x.charttime<least(k.outtime, k.intime+interval 24 hour))
   and c.stay_id in (select x.stay_id from mimiciv_icu.chartevents x join s5 k on k.stay_id=x.stay_id where x.itemid in (220050,220051,220052,225309,225310,225312,220179,220180,220181) and x.valuenum is not null and x.charttime>=k.intime and x.charttime<least(k.outtime, k.intime+interval 24 hour))""").fetchone()[0])

say('MIMIC split (70/15/15 by patient, stratified by hospital death, md5 order) and split_time')
m.execute(f"""create temp table sp as select stay_id, hospital_expire_flag d, row_number() over (partition by hospital_expire_flag order by md5('{SEED}-' || subject_id::varchar)) rn, count(*) over (partition by hospital_expire_flag) n from g""")
for k, n, d in m.execute("select case when rn <= (70*n)//100 then 'train' when rn <= (70*n)//100 + (15*n)//100 then 'val' else 'test' end k, count(*), sum(d) from sp group by 1 order by 1").fetchall():
    exp('mimic', 'static', f'split_{k}', n); exp('mimic', 'static', f'split_{k}_hosp_deaths', d)
for k, n in m.execute("select case when yr_hi <= 2016 then 'train' when yr_lo >= 2017 then 'test' else 'straddle' end k, count(*) from g group by 1 order by 1").fetchall(): exp('mimic', 'static', f'split_time_{k}', n)

say('MIMIC record availability flags')
m.execute("""create temp table av as select c.stay_id, c.yr_lo, c.end_s, c.obs_hours, (select max(date_diff('second', c.intime, x.endtime)) from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) last_in_s,
      exists(select 1 from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) has_in, exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id) has_pr from g c""")
r = m.execute("select sum((has_in or yr_lo<=2017)::int), sum((has_pr or yr_lo<=2017)::int), sum(has_in::int), sum(has_pr::int), sum((yr_lo<=2017 and not has_in)::int), sum((yr_lo<=2017 and not has_pr)::int) from av").fetchone()
print(f'    input_reliable {r[0]:,}; proc_reliable {r[1]:,}; has inputevents {r[2]:,}; has procedureevents {r[3]:,}; year <= 2017 without inputevents {r[4]}; without procedureevents {r[5]}')
exp('mimic', 'static', 'input_reliable_1', r[0]); exp('mimic', 'static', 'proc_reliable_1', r[1]); exp('mimic', 'static', 'input_last_h_nonnull', r[2])
r = m.execute("""select count(*) filter (where nh>0), sum(nh) from (select greatest(0, obs_hours - cast(ceil(last_in_s/3600.0 + 24) as bigint)) nh from av where has_in and yr_lo>=2018)""").fetchone()
print(f'    truncation guard (year >= 2018, has inputevents): stays with at least one hour set to NULL {r[0]:,}; hours set to NULL {r[1]:,}')
exp('mimic', 'action', 'truncation_guard_stays', r[0]); exp('mimic', 'action', 'truncation_guard_hours', r[1])
r = m.execute("select sum(case when has_in or yr_lo<=2017 then 0 else obs_hours end) from av").fetchone()[0]
exp('mimic', 'action', 'hours_in_input_unreliable_stays', r)

say('MIMIC location before the ICU: event type of the latest earlier transfers row and whether it belongs to the same admission')
m.execute("""create temp table pv as select * from (select c.stay_id, c.hadm_id h0, t.eventtype ev, t.careunit cu, t.hadm_id h1, row_number() over (partition by c.stay_id order by t.intime desc, (t.eventtype='discharge')::int, t.transfer_id desc) rn
   from coh c join mimiciv_hosp.transfers t on t.subject_id=c.subject_id and t.intime < c.intime and t.intime > c.intime - interval 14 day) where rn=1""")
table(m.execute("select ev, case when h1 is null then 'no admission id' when h1=h0 then 'same admission' else 'other admission' end k, count(*) n from pv group by 1,2 order by 1,2").fetchall(), ['previous event type', 'admission of that row', 'stays'], minn=(2, 10))
def src(ev, cu):
    if ev is None or ev == 'discharge': return 'direct'
    if ev == 'ED' or (cu or '').startswith('Emergency Department'): return 'emergency'
    if cu in ('PACU', 'Discharge Lounge'): return 'operating_room'
    return 'ward_or_other_unit'
cnt = {}
for ev, cu, n in m.execute("select pv.ev, pv.cu, count(*) from coh c left join pv using(stay_id) group by 1,2").fetchall(): cnt[src(ev, cu)] = cnt.get(src(ev, cu), 0) + n
print('    admit_source with "previous row is a discharge" counted as direct:', {k: (v, round(100*v/N, 1)) for k, v in sorted(cnt.items())})
for k, v in sorted(cnt.items()): exp('mimic', 'static', f'admit_source_{k}', v)

say('MIMIC location after the ICU (first transfers row of the admission at or after outtime; smaller transfer_id on ties)')
table(m.execute("""with nx as (select stay_id, ev, cu from (select c.stay_id, t.eventtype ev, t.careunit cu, row_number() over (partition by c.stay_id order by t.intime, t.transfer_id) rn from g c join mimiciv_hosp.transfers t on t.hadm_id=c.hadm_id and t.intime >= c.outtime) where rn=1)
   select case when c.icu_d then 'death' when nx.ev is null then '(no later row)' when nx.ev='discharge' then 'left_hospital' when regexp_matches(nx.cu,'Intermediate|Stepdown|Step') then 'stepdown' else 'ward_or_other_unit' end k, count(*) n from g c left join nx using(stay_id) group by 1 order by 1""").fetchall(), ['icu_disch_to', 'stays'], minn=(1, 10))
print('    unit_type:', m.execute("select list(k || ' ' || n order by k) from (select case first_careunit when 'Medical Intensive Care Unit (MICU)' then 'medical' when 'Surgical Intensive Care Unit (SICU)' then 'surgical' when 'Trauma SICU (TSICU)' then 'surgical' when 'Cardiac Vascular Intensive Care Unit (CVICU)' then 'cardiac' when 'Coronary Care Unit (CCU)' then 'cardiac' when 'Neuro Surgical Intensive Care Unit (Neuro SICU)' then 'neuro' else 'mixed' end k, count(*) n from g group by 1)").fetchone()[0])
for k, n in m.execute("select case first_careunit when 'Medical Intensive Care Unit (MICU)' then 'medical' when 'Surgical Intensive Care Unit (SICU)' then 'surgical' when 'Trauma SICU (TSICU)' then 'surgical' when 'Cardiac Vascular Intensive Care Unit (CVICU)' then 'cardiac' when 'Coronary Care Unit (CCU)' then 'cardiac' when 'Neuro Surgical Intensive Care Unit (Neuro SICU)' then 'neuro' else 'mixed' end k, count(*) n from g group by 1 order by 1").fetchall(): exp('mimic', 'static', f'unit_type_{k}', n)
exp('mimic', 'static', 'age_90', m.execute("select count(*) from g where least(age, 90) = 90").fetchone()[0])
exp('mimic', 'static', 'pre_icu_hours_0', m.execute("select count(*) from g where intime <= admittime").fetchone()[0])

for k, n in m.execute("""with nx as (select stay_id, ev, cu from (select c.stay_id, t.eventtype ev, t.careunit cu, row_number() over (partition by c.stay_id order by t.intime, t.transfer_id) rn from g c join mimiciv_hosp.transfers t on t.hadm_id=c.hadm_id and t.intime >= c.outtime) where rn=1)
   select case when c.icu_d then 'death' when nx.ev is null then 'null' when nx.ev='discharge' then 'left_hospital' when regexp_matches(nx.cu,'Intermediate|Stepdown|Step') then 'stepdown' else 'ward_or_other_unit' end k, count(*) n from g c left join nx using(stay_id) group by 1 order by 1""").fetchall(): exp('mimic', 'outcome', f'icu_disch_to_{k}', n)

say('MIMIC hourly tables: stay-hours with a value (independent re-computation of simple cases; window = [0, end_s) seconds)')
HS = "cast(floor(date_diff('second', c.intime, x.charttime) / 3600.0) as integer)"
INW = "x.charttime >= c.intime and date_diff('second', c.intime, x.charttime) < c.end_s"
def hours(db, con, metric, sql):
    n = con.execute(f"select count(*) from (select distinct sid, h from ({sql}))").fetchone()[0]; exp(db, 'state' if not metric.endswith('_on_1') and not metric.startswith('care') else 'action', metric, n)
hours('mimic', m, 'hr_nonnull_hours', f"select c.stay_id sid, {HS} h from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid=220045 and x.valuenum between 20 and 250 and {INW}")
hours('mimic', m, 'map_nonnull_hours', f"select c.stay_id sid, {HS} h from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (220052,225312,220181) and x.valuenum between 20 and 250 and {INW}")
hours('mimic', m, 'temp_nonnull_hours', f"""select c.stay_id sid, {HS} h from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (223761,223762) and {INW}
   and (case when x.itemid=223761 then (case when x.valuenum between 25 and 45 then x.valuenum else (x.valuenum-32)/1.8 end) else (case when x.valuenum between 80 and 115 then (x.valuenum-32)/1.8 else x.valuenum end) end) between 30 and 43""")
hours('mimic', m, 'gcs_nonnull_hours', f"""select sid, h from (select c.stay_id sid, {HS} h, x.charttime from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where {INW}
   and ((x.itemid=220739 and x.valuenum between 1 and 4) or (x.itemid=223900 and x.valuenum between 1 and 5) or (x.itemid=223901 and x.valuenum between 1 and 6)) group by 1,2,3 having count(distinct x.itemid)=3)""")
m.execute(f"""create temp table uo as select c.stay_id sid, {HS} h, bool_or(x.itemid in (227488,227489)) irr, count(*) filter (where x.itemid not in (227488,227489) and x.value between 0 and 5000) n_ok
   from g c join mimiciv_icu.outputevents x on x.stay_id=c.stay_id where x.itemid in (226559,226560,226561,226584,226563,226564,226565,226567,226557,226558,227488,227489) and {INW} group by 1,2""")
r = m.execute("select count(*) filter (where n_ok>0 and not irr), count(*) filter (where irr), count(distinct sid) filter (where irr), sum(n_ok) from uo").fetchone()
exp('mimic', 'state', 'urine_nonnull_hours', r[0]); exp('mimic', 'state', 'urine_irrig_1_hours', r[1]); exp('mimic', 'state', 'urine_n_total', r[3]); print(f'    stays with a bladder-irrigation hour: {r[2]}')
LAB = "g c join mimiciv_hosp.labevents x on x.subject_id=c.subject_id"
hours('mimic', m, 'creat_nonnull_hours', f"select c.stay_id sid, {HS} h from {LAB} where x.itemid in (50912,52546,52024) and x.valuenum between 0.1 and 25 and {INW}")
hours('mimic', m, 'lactate_nonnull_hours', f"select c.stay_id sid, {HS} h from {LAB} where x.itemid in (50813,53154) and x.valuenum between 0.1 and 30 and {INW}")
m.execute(f"""create temp table ph as select c.stay_id sid, {HS} h, sp.v spec from {LAB} left join (select specimen_id, max(value) v, count(distinct value) nv from mimiciv_hosp.labevents where itemid=52033 and value is not null group by 1) sp on sp.specimen_id=x.specimen_id
   where x.itemid=50820 and x.valuenum between 6.5 and 8.0 and {INW}""")
r = m.execute("select count(*), count(*) filter (where spec='ART.'), count(*) filter (where spec is null), count(*) filter (where spec is not null and spec<>'ART.') from ph").fetchone()
print(f'    pH results in window and in range: {r[0]:,}; arterial {r[1]:,}; no specimen row {r[2]:,}; other specimen (excluded from the hourly table) {r[3]:,}')
print('    specimen ids with more than one distinct specimen-type value:', m.execute("select count(*) from (select specimen_id from mimiciv_hosp.labevents where itemid=52033 and value is not null group by 1 having count(distinct value)>1)").fetchone()[0])
hours('mimic', m, 'ph_nonnull_hours', "select sid, h from ph where spec='ART.' or spec is null")
m.execute("""create temp table ne as select c.stay_id sid, greatest(date_diff('second', c.intime, x.starttime), 0) a, least(date_diff('second', c.intime, x.endtime), c.end_s) b
   from g c join mimiciv_icu.inputevents x on x.stay_id=c.stay_id where x.itemid=221906 and x.ordercategorydescription='Continuous Med' and x.endtime > x.starttime""")
exp('mimic', 'action', 'norepi_on_1_hours', m.execute("select count(*) from (select distinct sid, unnest(range(cast(a // 3600 as bigint), cast((b + 3599) // 3600 as bigint))) h from ne where b > a)").fetchone()[0])
exp('mimic', 'action', 'norepi_on_1_stays', m.execute("select count(distinct sid) from ne where b > a").fetchone()[0])
fl = [(int(r['itemid']), r['ordercategoryname'], r['amountuom_lower']) for r in csv.DictReader(open(OUT.parent / 'mappings' / 'mimic_fluid_items.csv', encoding='utf-8')) if r['counts_as_fluid_volume'] == '1']
m.execute('create temp table flm(itemid integer, ocn varchar, uom varchar)'); m.executemany('insert into flm values (?,?,?)', fl)
r = m.execute("""select round(sum(case when b0 <= a0 then (case when a0 >= 0 and a0 < end_s then amount else 0 end) else amount * greatest(least(b0, end_s) - greatest(a0, 0), 0) / (b0 - a0) end)), count(*) from (
   select x.amount, date_diff('second', c.intime, x.starttime) a0, date_diff('second', c.intime, x.endtime) b0, c.end_s from g c join mimiciv_icu.inputevents x on x.stay_id=c.stay_id
     join flm f on f.itemid=x.itemid and f.ocn=x.ordercategoryname and f.uom=lower(x.amountuom) where x.amount > 0)""").fetchone()
exp('mimic', 'action', 'fluid_ml_total', int(r[0]), tol='0.01%', unit='mL', how='a9; sum of prorated amounts inside the window over all stays'); print(f'    fluid rows used: {r[1]:,}')

say('MIMIC GCS: components charted at the same time (charttime groups in the window)')
table(m.execute("""select n_comp, count(*) n, round(100.0*count(*)/sum(count(*)) over (),2) pct from (select c.stay_id, x.charttime, count(distinct x.itemid) n_comp from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id
   where x.itemid in (220739,223900,223901) and x.valuenum is not null and x.charttime>=c.intime and x.charttime < c.intime + to_seconds(c.end_s) group by 1,2) group by 1 order by 1""").fetchall(), ['components present', 'charttime groups', '%'])
print('    stays with an oxygen-device / ventilator-mode record in the 14 h before intime (same stay_id):', m.execute("""select count(distinct c.stay_id) from g c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (226732,223849,229314) and x.value is not null and x.charttime < c.intime and x.charttime >= c.intime - interval 14 hour""").fetchone()[0])
print('    index admission without any diagnosis row; stays with an earlier discharged admission; of those, earlier admissions all without diagnosis rows:', m.execute("""select (select count(*) from g c where not exists (select 1 from mimiciv_hosp.diagnoses_icd d where d.hadm_id=c.hadm_id)),
   count(*), count(*) filter (where not has_dx) from (select c.stay_id, bool_or(exists(select 1 from mimiciv_hosp.diagnoses_icd d where d.hadm_id=a.hadm_id)) has_dx from g c join mimiciv_hosp.admissions a on a.subject_id=c.subject_id and a.dischtime < c.intime group by 1)""").fetchone())
r = m.execute("""select count(*) from g c where exists (select 1 from mimiciv_hosp.admissions a join mimiciv_hosp.diagnoses_icd d using(hadm_id) where a.subject_id=c.subject_id and a.dischtime < c.intime)""").fetchone()[0]
exp('mimic', 'static', 'comorbidity_prior_nonnull', r)
r = m.execute("select count(*) from g c where exists (select 1 from mimiciv_hosp.diagnoses_icd d where d.hadm_id=c.hadm_id)").fetchone()[0]
exp('mimic', 'static', 'comorbidity_index_nonnull', r)

e = connect('eicu_v2.duckdb')
say('eICU cohort'); NE = eicu_cohort(e)
for metric, t in [('step1_all_unit_stays', 'p0'), ('step2_first_segment', 'h1'), ('step3_one_hospital_stay', 'h2'), ('step4_admit_type', 'h3'), ('step5_adult', 'h4'), ('step6_positive_discharge_offset', 'h5'), ('step7_final', 'coh')]:
    exp('eicu', 'cohort', metric, e.execute(f'select count(*) from {t}').fetchone()[0])
exp('eicu', 'static', 'first_stay_certain_0', e.execute("select sum((not first_stay_certain)::int) from coh").fetchone()[0])
exp('eicu', 'static', 'hospitals', e.execute("select count(distinct hospitalid) from coh").fetchone()[0])

print('    cross-check of cohort step 7 without EXISTS (must equal the cohort size):', e.execute("""with hr as (select v.patientunitstayid p from eicu.vitalperiodic v join h5 k on k.patientunitstayid=v.patientunitstayid where v.heartrate is not null and v.observationoffset>=0 and v.observationoffset<least(k.unitdischargeoffset,1440)
        union select n.patientunitstayid from eicu.nursecharting n join h5 k on k.patientunitstayid=n.patientunitstayid where n.nursingchartcelltypevallabel='Heart Rate' and n.nursingchartoffset>=0 and n.nursingchartoffset<least(k.unitdischargeoffset,1440)),
     bp as (select v.patientunitstayid p from eicu.vitalperiodic v join h5 k on k.patientunitstayid=v.patientunitstayid where coalesce(v.systemicmean, v.systemicsystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(k.unitdischargeoffset,1440)
        union select v.patientunitstayid from eicu.vitalaperiodic v join h5 k on k.patientunitstayid=v.patientunitstayid where coalesce(v.noninvasivemean, v.noninvasivesystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(k.unitdischargeoffset,1440)
        union select n.patientunitstayid from eicu.nursecharting n join h5 k on k.patientunitstayid=n.patientunitstayid where n.nursingchartcelltypevallabel in ('Non-Invasive BP','Invasive BP') and n.nursingchartoffset>=0 and n.nursingchartoffset<least(k.unitdischargeoffset,1440))
   select count(*) from h5 where patientunitstayid in (select p from hr) and patientunitstayid in (select p from bp)""").fetchone()[0])

for k, n in e.execute("select m.class, count(*) from coh c join (values ('MICU','medical'),('SICU','surgical'),('CCU-CTICU','cardiac'),('Cardiac ICU','cardiac'),('CSICU','cardiac'),('CTICU','cardiac'),('Neuro ICU','neuro'),('Med-Surg ICU','mixed')) m(v, class) on m.v=c.unittype group by 1 order by 1").fetchall(): exp('eicu', 'static', f'unit_type_{k}', n)
for k, n in e.execute("""select coalesce(m.class,'(null)'), count(*) from coh c left join (values ('Emergency Department','emergency'),('Chest Pain Center','emergency'),('Observation','emergency'),('Operating Room','operating_room'),('Recovery Room','operating_room'),('PACU','operating_room'),
     ('Floor','ward_or_other_unit'),('Acute Care/Floor','ward_or_other_unit'),('Step-Down Unit (SDU)','ward_or_other_unit'),('Other ICU','ward_or_other_unit'),('ICU','ward_or_other_unit'),('ICU to SDU','ward_or_other_unit'),('Direct Admit','direct'),('Other Hospital','direct')) m(v, class) on m.v=c.unitadmitsource group by 1 order by 1""").fetchall(): exp('eicu', 'static', f'admit_source_{k}', n)
exp('eicu', 'static', 'age_90', e.execute("select count(*) from coh where age_y = 90").fetchone()[0])
exp('eicu', 'static', 'weight_kg_nonnull', e.execute("select count(*) from coh where admissionweight between 30 and 300").fetchone()[0])
exp('eicu', 'static', 'height_cm_nonnull', e.execute("select count(*) from coh where admissionheight between 120 and 220").fetchone()[0])
exp('eicu', 'static', 'sex_null', e.execute("select count(*) from coh where gender not in ('Male','Female') or gender is null").fetchone()[0])

say('eICU outcome and time grid (offsets in minutes)')
e.execute("""create temp table nx as select * from (select c.patientunitstayid, p.unitstaytype typ, (c.hospitaladmitoffset - p.hospitaladmitoffset) - c.unitdischargeoffset gap,
      row_number() over (partition by c.patientunitstayid order by p.unitvisitnumber, p.hospitaladmitoffset desc, p.patientunitstayid) rn
   from coh c join eicu.patient p on p.patienthealthsystemstayid=c.patienthealthsystemstayid and p.unitvisitnumber > c.unitvisitnumber) where rn=1""")
e.execute("""create temp table g as select c.*, least(c.unitdischargeoffset, 10080) end_m, (least(c.unitdischargeoffset, 10080) + 59) // 60 obs_hours, nx.typ nx_typ, nx.gap nx_gap from coh c left join nx using(patientunitstayid)""")
r = e.execute("select count(*), sum(obs_hours), sum((obs_hours=0)::int), sum((icu_death=1)::int), sum((icu_death is null)::int), sum((hosp_death=1)::int), sum((hosp_death is null)::int), sum((icu_death=1 and hosp_death=0)::int), sum((nx_gap is not null)::int), sum((nx_gap<0)::int) from g").fetchone()
print(f'    stays {r[0]:,}; hourly rows {r[1]:,}; stays with 0 rows {r[2]}; ICU deaths {r[3]:,} (unknown {r[4]}); hospital deaths {r[5]:,} (unknown {r[6]}); ICU death but discharged alive {r[7]}; later unit stay {r[8]:,} (negative gap {r[9]})')
exp('eicu', 'hourly', 'rows_state_and_action', r[1]); exp('eicu', 'outcome', 'obs_hours_0', r[2]); exp('eicu', 'outcome', 'icu_death_1', r[3]); exp('eicu', 'outcome', 'icu_death_null', r[4])
exp('eicu', 'outcome', 'hosp_death_1', r[5]); exp('eicu', 'outcome', 'hosp_death_null', r[6]); exp('eicu', 'outcome', 'death_conflict_1', r[7]); exp('eicu', 'outcome', 'icu_readmit_gap_h_nonnull', r[8])
for k, n in e.execute("""select case when icu_death=1 then 'death' else coalesce(m.class, 'null') end k, count(*) from g c left join (values ('Death','death'),('Floor','ward_or_other_unit'),('Acute Care/Floor','ward_or_other_unit'),('Telemetry','ward_or_other_unit'),
     ('Step-Down Unit (SDU)','stepdown'),('Other ICU','other_icu'),('ICU','other_icu'),('Other ICU (CABG)','other_icu'),('Home','left_hospital'),('Other Hospital','left_hospital'),('Other External','left_hospital'),
     ('Skilled Nursing Facility','left_hospital'),('Rehabilitation','left_hospital'),('Nursing Home','left_hospital')) m(v, class) on m.v=c.unitdischargelocation group by 1 order by 1""").fetchall(): exp('eicu', 'outcome', f'icu_disch_to_{k}', n)
for k, n in e.execute("""select case when unitdischargeoffset > 10080 then 'truncated_168h' when icu_death=1 then 'death'
      when unitdischargelocation in ('Other ICU','ICU','Other ICU (CABG)') or (nx_typ='transfer' and nx_gap < 360) then 'transfer_icu' else 'discharge' end k, count(*) from g group by 1 order by 1""").fetchall(): exp('eicu', 'outcome', f'end_reason_{k}', n)
print('    transfer_icu by rule (location only / next-stay rule only / both), among stays not truncated and not ICU deaths:', e.execute("""select count(*) filter (where a and not b), count(*) filter (where b and not a), count(*) filter (where a and b) from (
   select unitdischargelocation in ('Other ICU','ICU','Other ICU (CABG)') a, coalesce(nx_typ='transfer' and nx_gap < 360, false) b from g where unitdischargeoffset <= 10080 and icu_death is distinct from 1)""").fetchone())
print('    unit discharge location "Death" but ICU status not Expired; status Expired but location not "Death":', e.execute("select sum((unitdischargelocation='Death' and icu_death is distinct from 1)::int), sum((icu_death=1 and unitdischargelocation is distinct from 'Death')::int) from g").fetchone())

say('eICU comorbidity sources: which stays have a record at all (past history entered within 24 h; APACHE rows)')
table(e.execute("""select ph, ap, aps, count(*) n, round(100.0*count(*)/sum(count(*)) over (),2) pct from (select c.patientunitstayid,
     exists(select 1 from eicu.pasthistory h where h.patientunitstayid=c.patientunitstayid and h.pasthistoryenteredoffset <= 1440) ph,
     exists(select 1 from eicu.apachepredvar a where a.patientunitstayid=c.patientunitstayid) ap, exists(select 1 from eicu.apacheapsvar a where a.patientunitstayid=c.patientunitstayid) aps from coh c) group by 1,2,3 order by 4 desc""").fetchall(),
      ['past history <= 24 h', 'apachepredvar row', 'apacheapsvar row', 'stays', '%'], minn=(3, 10))
r = e.execute("""select count(*) filter (where ph), count(*) filter (where ph or ap), count(*) filter (where ph or aps) from (select c.patientunitstayid,
     exists(select 1 from eicu.pasthistory h where h.patientunitstayid=c.patientunitstayid and h.pasthistoryenteredoffset <= 1440) ph,
     exists(select 1 from eicu.apachepredvar a where a.patientunitstayid=c.patientunitstayid) ap, exists(select 1 from eicu.apacheapsvar a where a.patientunitstayid=c.patientunitstayid) aps from coh c)""").fetchone()
exp('eicu', 'static', 'copd_chf_ckd_nonnull', r[0]); exp('eicu', 'static', 'apachepredvar_backed_comorbidity_nonnull', r[1]); exp('eicu', 'static', 'chronic_dialysis_nonnull', r[2])
print('    apache flag value sets (must be 0/1 only):', {c: e.execute(f"select list(distinct a.{c} order by a.{c}) from coh c join eicu.apachepredvar a using(patientunitstayid)").fetchone()[0] for c in ('diabetes', 'aids', 'cirrhosis', 'metastaticcancer', 'lymphoma', 'leukemia', 'immunosuppression')},
      e.execute("select list(distinct a.dialysis order by a.dialysis) from coh c join eicu.apacheapsvar a using(patientunitstayid)").fetchone()[0])

say('eICU hourly tables: stay-hours with a value (independent re-computation of simple cases; window = [0, end_m) minutes)')
def eh(metric, sql, tb='state'):
    n = e.execute(f"select count(*) from (select distinct sid, h from ({sql}))").fetchone()[0]; exp('eicu', tb, metric, n)
NC = "g c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset >= 0 and n.nursingchartoffset < c.end_m"
VPJ = "g c join eicu.vitalperiodic v on v.patientunitstayid=c.patientunitstayid and v.observationoffset >= 0 and v.observationoffset < c.end_m"
VAJ = "g c join eicu.vitalaperiodic v on v.patientunitstayid=c.patientunitstayid and v.observationoffset >= 0 and v.observationoffset < c.end_m"
eh('hr_nonnull_hours', f"""select c.patientunitstayid sid, v.observationoffset // 60 h from {VPJ} where v.heartrate between 20 and 250
   union all select c.patientunitstayid, n.nursingchartoffset // 60 from {NC} where ((n.nursingchartcelltypevallabel='Heart Rate' and n.nursingchartcelltypevalname='Heart Rate') or (n.nursingchartcelltypevallabel='Pulse' and n.nursingchartcelltypevalname='Value')) and try_cast(n.nursingchartvalue as double) between 20 and 250""")
eh('map_nonnull_hours', f"""select c.patientunitstayid sid, v.observationoffset // 60 h from {VPJ} where v.systemicmean between 20 and 250
   union all select c.patientunitstayid, v.observationoffset // 60 from {VAJ} where v.noninvasivemean between 20 and 250
   union all select c.patientunitstayid, n.nursingchartoffset // 60 from {NC} where ((n.nursingchartcelltypevallabel='Invasive BP' and n.nursingchartcelltypevalname='Invasive BP Mean') or (n.nursingchartcelltypevallabel='Non-Invasive BP' and n.nursingchartcelltypevalname='Non-Invasive BP Mean')
        or (n.nursingchartcelltypevallabel in ('MAP (mmHg)','Arterial Line MAP (mmHg)') and n.nursingchartcelltypevalname='Value')) and try_cast(n.nursingchartvalue as double) between 20 and 250""")
TC = "(case when {x} between 80 and 115 then ({x}-32)/1.8 else {x} end) between 30 and 43"
eh('temp_nonnull_hours', f"""select c.patientunitstayid sid, v.observationoffset // 60 h from {VPJ} where {TC.format(x='v.temperature')}
   union all select c.patientunitstayid, n.nursingchartoffset // 60 from {NC} where n.nursingchartcelltypevallabel='Temperature' and n.nursingchartcelltypevalname='Temperature (C)' and {TC.format(x='try_cast(n.nursingchartvalue as double)')}""")
io = [(r['cellpath'], r['class']) for r in csv.DictReader(open(OUT.parent / 'mappings' / 'eicu_io_paths.csv', encoding='utf-8'))]
e.execute('create temp table iom(cellpath varchar, cls varchar)'); e.executemany('insert into iom values (?,?)', io)
eh('urine_nonnull_hours', """select c.patientunitstayid sid, x.intakeoutputoffset // 60 h from g c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset >= 0 and x.intakeoutputoffset < c.end_m
   join iom on iom.cellpath=x.cellpath and iom.cls='urine' where x.cellvaluenumeric between 0 and 5000""")
eh('creat_nonnull_hours', "select c.patientunitstayid sid, l.labresultoffset // 60 h from g c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset >= 0 and l.labresultoffset < c.end_m where l.labname='creatinine' and l.labresult between 0.1 and 25")
r = e.execute("""select sum(c.obs_hours - greatest(f.o, 0) // 60), count(*) from g c join (select g2.patientunitstayid p, min(cp.cplitemoffset) o from g g2 join eicu.careplangeneral cp on cp.patientunitstayid=g2.patientunitstayid
     where cp.cplgroup='Care Limitation' and cp.cplitemvalue <> 'Advance directives' and cp.cplitemoffset < g2.end_m group by 1) f on f.p=c.patientunitstayid""").fetchone()
exp('eicu', 'action', 'care_limit_nonnull_hours', r[0]); exp('eicu', 'action', 'care_limit_nonnull_stays', r[1])

say('eICU hospital-level rules: lab units and names (final cohort)')
r = e.execute("""select count(*) filter (where be and not bd), count(*) filter (where be and bd), count(*) filter (where bd and not be) from (select c.hospitalid, bool_or(l.labname='Base Excess') be, bool_or(l.labname='Base Deficit') bd
   from g c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Base Excess','Base Deficit') group by 1)""").fetchone()
exp('eicu', 'hospital_rules', 'be_usable_hospitals', r[0]); print(f'    hospitals with both names {r[1]}; Base Deficit only {r[2]}')
exp('eicu', 'hospital_rules', 'total_co2_as_hco3_hospitals', e.execute("""select count(*) from (select c.hospitalid from g c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Total CO2','bicarbonate') group by 1 having bool_or(l.labname='Total CO2') and not bool_or(l.labname='bicarbonate'))""").fetchone()[0])
for k, n in e.execute("""select case when n < 20 then 'null_too_few' when md < 2 then 'mmol' when md >= 3 then 'mgdl_divide_4.008' else 'null_ambiguous' end k, count(*) from (select c.hospitalid, count(*) n, median(l.labresult) md
   from g c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset >= -10080 and l.labresultoffset < c.end_m where l.labname='ionized calcium' and l.labresult is not null group by 1) group by 1 order by 1""").fetchall(): exp('eicu', 'hospital_rules', f'ica_hospitals_{k}', n)

say('eICU hospital_items: hospitals with >= 5 cohort stays showing the item (mapping files; any time in the stay)')
def load(name, cols, where=lambda r: True):
    return [tuple(r[c] for c in cols) for r in csv.DictReader(open(OUT.parent / 'mappings' / name, encoding='utf-8')) if where(r)]
e.execute('create temp table trm(s varchar, cls varchar)'); e.executemany('insert into trm values (?,?)', load('eicu_treatment_strings.csv', ('treatmentstring', 'class')))
e.execute('create temp table mdn(cls varchar, dn varchar)'); e.executemany('insert into mdn values (?,?)', load('eicu_medication_names.csv', ('class', 'drugname_lower')))
e.execute('create temp table mdh(cls varchar, h integer)'); e.executemany('insert into mdh values (?,?)', [(a, int(b)) for a, b in load('eicu_medication_hicl.csv', ('class', 'drughiclseqno'))])
e.execute('create temp table itm(tb varchar, lab varchar, nam varchar, var varchar)'); e.executemany('insert into itm values (?,?,?,?)', load('eicu_items.csv', ('table', 'label', 'value_name', 'variable')))
names_all = load('eicu_infusion_names.csv', ('drugname', 'drug_class'), lambda r: '(' not in r['drug_class'])
e.execute('create temp table ina(drugname varchar, cls varchar)'); e.executemany('insert into ina values (?,?)', names_all)
e.execute("create temp table st_inf as select distinct i.patientunitstayid p, n.cls from eicu.infusiondrug i join ina n on n.drugname=i.drugname join g c on c.patientunitstayid=i.patientunitstayid")
e.execute("create temp table st_io as select distinct x.patientunitstayid p, iom.cls from eicu.intakeoutput x join iom on iom.cellpath=x.cellpath join g c on c.patientunitstayid=x.patientunitstayid")
e.execute("create temp table st_tr as select distinct t.patientunitstayid p, trm.cls from eicu.treatment t join trm on trm.s=t.treatmentstring join g c on c.patientunitstayid=t.patientunitstayid")
e.execute("""create temp table st_md as select distinct x.patientunitstayid p, k.cls from eicu.medication x join g c on c.patientunitstayid=x.patientunitstayid
   join (select cls, dn, null::integer h from mdn union all select cls, null, h from mdh) k on (k.dn is not null and k.dn = lower(x.drugname)) or (k.h is not null and k.h = x.drughiclseqno)
   where x.drugordercancelled is distinct from true""")
print('    drugordercancelled values in the table:', e.execute("select drugordercancelled, count(*) from eicu.medication group by 1 order by 2 desc").fetchall())
e.execute("create temp table st_rc as select distinct r.patientunitstayid p, itm.var from eicu.respiratorycharting r join itm on itm.tb='respiratorycharting' and itm.lab=r.respchartvaluelabel join g c on c.patientunitstayid=r.patientunitstayid")
e.execute("create temp table st_nc as select distinct n.patientunitstayid p, itm.var from eicu.nursecharting n join itm on itm.tb='nursecharting' and itm.lab=n.nursingchartcelltypevallabel and itm.nam=n.nursingchartcelltypevalname join g c on c.patientunitstayid=n.patientunitstayid")
ITEMS = {'vent_settings': "select p from st_rc where var='vent_setting'", 'o2_device': "select p from st_rc where var='o2_device' union select p from st_nc where var='o2_device'",
         'fio2': "select p from st_rc where var='fio2'", 'o2_flow': "select p from st_rc where var='o2_flow' union select p from st_nc where var='o2_flow'",
         'inf_vasoactive': "select p from st_inf where cls in ('norepi','epi','phenyl','dopa','vasopressin','dobutamine','milrinone')", 'inf_sedative_opioid': "select p from st_inf where cls in ('sedative','opioid')",
         'inf_insulin': "select p from st_inf where cls='insulin'", 'inf_any': "select p from st_inf",
         'io_urine': "select p from st_io where cls='urine'", 'io_fluid': "select p from st_io where cls='fluid'", 'io_blood': "select p from st_io where cls='blood'", 'io_dialysis': "select p from st_io where cls='dialysis'",
         'trt_blood': "select p from st_tr where cls='transfusion'", 'trt_dialysis': "select p from st_tr where cls='rrt'",
         'med_steroid': "select p from st_md where cls='steroid'", 'med_antibiotic': "select p from st_md where cls='antibiotic'", 'med_potassium': "select p from st_md where cls='potassium'",
         'med_magnesium': "select p from st_md where cls='magnesium'", 'med_loop_diuretic': "select p from st_md where cls='loop_diuretic'", 'med_bicarbonate': "select p from st_md where cls='bicarbonate'",
         'care_limit': "select distinct cp.patientunitstayid p from eicu.careplangeneral cp join g c using(patientunitstayid) where cp.cplgroup='Care Limitation'"}
print('    item | hospitals reporting (>= 5 stays) | cohort stays in those hospitals (% of cohort) | stays with the item')
for k, q in ITEMS.items():
    r = e.execute(f"""with it as (select distinct p from ({q})), h as (select c.hospitalid, count(*) n, count(it.p) k from g c left join it on it.p=c.patientunitstayid group by 1)
       select count(*) filter (where k>=5), coalesce(sum(n) filter (where k>=5),0), sum(k) from h""").fetchone()
    print(f'    {k:22s} {r[0]:>4} | {r[1]:>7,} ({100*r[1]/NE:5.1f}%) | {r[2]:,}')
    exp('eicu', 'hospital_items', f'{k}_hospitals_reported', r[0]); exp('eicu', 'hospital_items', f'{k}_stays_in_reporting_hospitals', r[1]); exp('eicu', 'hospital_items', f'{k}_stays_with_item', r[2])

say('eICU infusion records: several records of one drug class at the same offset (uses the mapping file)')
names = [(r['drugname'], r['drug_class'], r['unit_class']) for r in csv.DictReader(open(OUT.parent / 'mappings' / 'eicu_infusion_names.csv', encoding='utf-8')) if '(' not in r['drug_class']]
e.execute('create temp table inm(drugname varchar, cls varchar, uc varchar)'); e.executemany('insert into inm values (?,?,?)', names)
e.execute("""create temp table inf as select c.patientunitstayid p, n.cls, n.uc, i.infusionoffset o, try_cast(i.drugrate as double) r from g c join eicu.infusiondrug i on i.patientunitstayid=c.patientunitstayid and i.infusionoffset >= -240 and i.infusionoffset < c.end_m
   join inm n on n.drugname = i.drugname""")
table(e.execute("""select cls, count(*) time_points, round(100.0*avg((n>1)::int),2) pct_with_several_records, round(100.0*avg((n_conv>1)::int),3) pct_with_several_dose_unit_records, round(100.0*avg((n_conv>1 and n_val>1)::int),3) pct_those_differ
   from (select p, cls, o, count(*) n, count(*) filter (where r>0 and uc in ('mcg/kg/min','mcg/min','units/min','units/hr')) n_conv, count(distinct r) filter (where r>0 and uc in ('mcg/kg/min','mcg/min','units/min','units/hr')) n_val from inf
         where cls in ('norepi','epi','phenyl','dopa','vasopressin') group by 1,2,3) group by 1 order by 1""").fetchall(), ['class', 'stay-time points', '% with > 1 record', '% with > 1 dose-unit record', '% where those differ'])
table(e.execute("""select cls, uc, count(*) n, round(100.0*count(*)/sum(count(*)) over (partition by cls),1) pct from inf where r>0 and cls in ('norepi','epi','phenyl','dopa','vasopressin') group by 1,2 order by 1,3 desc""").fetchall(), ['class', 'unit class', 'running records', '% within class'], minn=(2, 10))

with open(OUT, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['db', 'table', 'metric', 'expected', 'tolerance', 'unit', 'source']); w.writerows(EXP)
say(f'wrote {OUT} ({len(EXP)} lines)')
