from common import *
import sys
if '--eicu-only' in sys.argv:
    src = open(__file__, encoding='utf-8').read()
    exec(src[src.rindex("e = connect('eicu_v2.duckdb')"):]); sys.exit(0)
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC cohort (v0.5 rules)'); N = mimic_cohort(m)
r = m.execute("""select count(*) filter (where hr and bp), count(*) filter (where not hr), count(*) filter (where not bp) from (
   select c.stay_id,
     exists(select 1 from mimiciv_icu.chartevents x where x.stay_id=c.stay_id and x.itemid=220045 and x.valuenum is not null and x.charttime>=c.intime and x.charttime<least(c.outtime, c.intime+interval 24 hour)) hr,
     exists(select 1 from mimiciv_icu.chartevents x where x.stay_id=c.stay_id and x.itemid in (220050,220051,220052,225309,225310,225312,220179,220180,220181) and x.valuenum is not null and x.charttime>=c.intime and x.charttime<least(c.outtime, c.intime+interval 24 hour)) bp
   from coh c)""").fetchone()
print(f'    HR and BP within first 24h (or stay): {r[0]:,} kept; no HR {r[1]:,}; no BP {r[2]:,}')
say('MIMIC cohort by ICU length of stay x ICU death'); table(m.execute("""select case when los_h<6 then '<6h' when los_h<24 then '6-24h' when los_h<168 then '1-7d' else '>7d' end b, count(*) n, sum(icu_death::int) icu_deaths, sum(hospital_expire_flag) hosp_deaths from coh group by 1 order by min(los_h)""").fetchall(), ['los', 'n', 'icu_death', 'hosp_death'])
say('MIMIC outcome consistency'); table(m.execute("""select count(*) n, sum(icu_death::int) icu_death, sum(hospital_expire_flag) hosp_death,
   sum((icu_death and hospital_expire_flag=0)::int) icu_death_but_flag0, sum((hospital_expire_flag=1 and deathtime is null)::int) flag1_no_deathtime,
   sum((deathtime is not null and hospital_expire_flag=0)::int) deathtime_but_flag0,
   sum((hospital_expire_flag=1 and deathtime > outtime + interval 1 hour and deathtime <= outtime + interval 24 hour)::int) died_1_24h_after_icu from coh""").fetchall(),
   ['n','icu_death','hosp_death','icu_death&flag0','flag1&no_deathtime','deathtime&flag0','died 1-24h after ICU'])
say('MIMIC return to ICU within the same admission after the cohort stay'); table(m.execute("""with nx as (select c.stay_id, min(i.intime) nxt from coh c join mimiciv_icu.icustays i on i.hadm_id=c.hadm_id and i.intime>=c.outtime and i.stay_id<>c.stay_id group by 1)
   select count(*) n_any, count(*) filter (where date_diff('minute', c.outtime, nxt)<360) lt6h, count(*) filter (where date_diff('minute', c.outtime, nxt)<1440) lt24h from coh c join nx using(stay_id)""").fetchall(), ['any','<6h','<24h'])
say('MIMIC era x action_reliable (any inputevents or procedureevents row)'); table(m.execute("""select era, count(*) n, round(100*avg((exists(select 1 from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) or exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id))::int),1) pct_reliable,
   round(100*avg(icu_death::int),1) icu_death_pct, round(median(los_h),1) med_los_h, round(median(age)) med_age from coh c group by 1 order by 1""").fetchall(), ['era','n','reliable%','icu_death%','med_los_h','med_age'])
say('MIMIC static: category value sets')
for col in ['first_careunit', 'admission_location', 'admission_type', 'gender']:
    print('  ', col); table(m.execute(f"select coalesce({col},'(null)'), count(*) n from coh group by 1 order by 2 desc").fetchall(), minn=(1, 10))
print('   service at ICU admission (last services row with transfertime <= intime + 1h)')
table(m.execute("""with sv as (select c.stay_id, arg_max(s.curr_service, s.transfertime) svc from coh c join mimiciv_hosp.services s on s.hadm_id=c.hadm_id and s.transfertime <= c.intime + interval 1 hour group by 1)
   select coalesce(svc,'(none before ICU admission)'), count(*) n from coh c left join sv using(stay_id) group by 1 order by 2 desc""").fetchall(), minn=(1, 10))
say('MIMIC static: age, pre-ICU hours, admit clock hour'); table(m.execute("""select min(age), quantile_cont(age,0.25), median(age), quantile_cont(age,0.75), max(age), sum((anchor_age=91)::int) n_censored, sum((age>90)::int) n_gt90,
   round(quantile_cont(date_diff('minute',admittime,intime)/60.0,0.05),1), round(median(date_diff('minute',admittime,intime)/60.0),1), round(quantile_cont(date_diff('minute',admittime,intime)/60.0,0.95),1), round(quantile_cont(date_diff('minute',admittime,intime)/60.0,0.999)),
   sum((intime<admittime)::int) n_icu_before_admit from coh""").fetchall(), ['age min','p25','p50','p75','max','anchor91','age>90','preICU h p5','p50','p95','p99.9','ICU before admit'])
print('   admit clock hour histogram (% of stays, hour 0..23):', [r[0] for r in m.execute("select round(100.0*count(*)/sum(count(*)) over (),1) from coh group by hour(intime) order by hour(intime)").fetchall()])
say('MIMIC static: weight and height sources (first value within ICU stay; kg)')
table(m.execute("""with w as (select c.stay_id, x.itemid, arg_min(x.valuenum, x.charttime) v, min(date_diff('minute', c.intime, x.charttime))/60.0 h from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid in (226512,226531,224639,226730,226707) and x.valuenum is not null group by 1,2)
   select itemid, count(*) stays, round(100.0*count(*)/(select count(*) from coh),1) pct, round(quantile_cont(v,0.01),1) p1, round(median(v),1) p50, round(quantile_cont(v,0.99),1) p99, round(median(h),1) med_hours_after_intime, round(quantile_cont(h,0.9),1) p90_hours from w group by 1 order by 1""").fetchall(), ['itemid','stays','%','p1','p50','p99','first record h after intime (median)','p90'])
r = m.execute("""with w as (select c.stay_id, max((x.itemid=226512)::int) kg, max((x.itemid=226531)::int) lb, max((x.itemid=224639)::int) dw from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid in (226512,226531,224639) and x.valuenum>0 group by 1)
   select count(*), sum(kg), sum((kg=0 and lb=1)::int), sum((kg=0 and lb=0 and dw=1)::int) from w""").fetchone()
print(f'    any weight {r[0]:,}/{N:,}; has 226512 {r[1]:,}; only lbs item {r[2]:,}; only daily weight {r[3]:,}')
r = m.execute("""select count(*), round(median(abs(a.v - b.v*0.453592)),2), round(quantile_cont(abs(a.v - b.v*0.453592),0.95),2) from
   (select stay_id, arg_min(valuenum, charttime) v from mimiciv_icu.chartevents where itemid=226512 and valuenum>0 and stay_id in (select stay_id from coh) group by 1) a
   join (select stay_id, arg_min(valuenum, charttime) v from mimiciv_icu.chartevents where itemid=226531 and valuenum>0 and stay_id in (select stay_id from coh) group by 1) b using(stay_id)""").fetchone()
print(f'    stays with both kg and lbs admission weight: {r[0]:,}; |kg - lbs*0.4536| median {r[1]}, p95 {r[2]}')
say('MIMIC static: chronic comorbidities from ICD codes of the same admission (prevalence %)')
ICD = {'cirrhosis': ("icd_code in ('5712','5715','5716')", "regexp_matches(icd_code,'^(K703|K717|K743|K744|K745|K746)')"),
       'metastatic_cancer': ("regexp_matches(icd_code,'^(196|197|198|199)')", "regexp_matches(icd_code,'^(C77|C78|C79|C80)')"),
       'lymphoma': ("regexp_matches(icd_code,'^(200|201|202)')", "regexp_matches(icd_code,'^(C81|C82|C83|C84|C85|C88|C96)')"),
       'leukemia': ("regexp_matches(icd_code,'^(204|205|206|207|208)')", "regexp_matches(icd_code,'^(C91|C92|C93|C94|C95)')"),
       'aids': ("regexp_matches(icd_code,'^042')", "regexp_matches(icd_code,'^(B20|B21|B22|B23|B24)')"),
       'diabetes': ("regexp_matches(icd_code,'^250')", "regexp_matches(icd_code,'^(E08|E09|E10|E11|E13)')"),
       'chf': ("regexp_matches(icd_code,'^428')", "regexp_matches(icd_code,'^I50')"),
       'copd': ("regexp_matches(icd_code,'^(491|492|496)')", "regexp_matches(icd_code,'^(J41|J42|J43|J44)')"),
       'ckd': ("regexp_matches(icd_code,'^585')", "regexp_matches(icd_code,'^N18')"),
       'chronic_dialysis': ("icd_code in ('5856','V4511','V4512','V560','V568')", "regexp_matches(icd_code,'^(N186|Z992)')"),
       'immunosupp(candidate)': ("regexp_matches(icd_code,'^(279|V42|V5865|V5812)')", "regexp_matches(icd_code,'^(D80|D81|D82|D83|D84|D89|Z94|Z7952|Z9221)')")}
sel = ', '.join(f"round(100*avg(coalesce(f{i},0)),2)" for i in range(len(ICD)))
flags = ', '.join(f"max(((d.icd_version=9 and {v[0]}) or (d.icd_version=10 and {v[1]}))::int) f{i}" for i, v in enumerate(ICD.values()))
m.execute(f"create temp table cm as select c.stay_id, c.era, {flags} from coh c left join mimiciv_hosp.diagnoses_icd d on d.hadm_id=c.hadm_id group by 1,2")
print('    ' + ' | '.join(ICD)); table(m.execute(f"select {sel} from cm").fetchall())
print('    by era:'); table(m.execute(f"select era, count(*), {sel} from cm group by 1 order by 1").fetchall())
r = m.execute("select round(100*avg((v=9)::int),1) from (select c.stay_id, max(d.icd_version) v from coh c join mimiciv_hosp.diagnoses_icd d on d.hadm_id=c.hadm_id group by 1)").fetchone()
print(f'    stays coded only in ICD-9: {r[0]}%;  stays with no diagnosis rows: {m.execute("select count(*) from coh c where not exists (select 1 from mimiciv_hosp.diagnoses_icd d where d.hadm_id=c.hadm_id)").fetchone()[0]}')

e = connect('eicu_v2.duckdb')
say('eICU cohort (v0.5 rules)'); NE = eicu_cohort(e)
r = e.execute("select sum((not first_stay_certain)::int), count(distinct hospitalid) from coh").fetchone(); print(f'    first stay not provable (several hospital stays in the earliest year): {r[0]:,} of {NE:,}; hospitals {r[1]}')
r = e.execute("""select count(*) filter (where hr and bp), count(*) filter (where not hr), count(*) filter (where not bp) from (select c.patientunitstayid,
     (exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and v.heartrate is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
      or exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel='Heart Rate' and n.nursingchartoffset>=0 and n.nursingchartoffset<least(c.unitdischargeoffset,1440))) hr,
     (exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and coalesce(v.systemicmean, v.systemicsystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
      or exists(select 1 from eicu.vitalaperiodic v where v.patientunitstayid=c.patientunitstayid and coalesce(v.noninvasivemean, v.noninvasivesystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
      or exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel in ('Non-Invasive BP','Invasive BP') and n.nursingchartoffset>=0 and n.nursingchartoffset<least(c.unitdischargeoffset,1440))) bp
   from coh c)""").fetchone()
print(f'    HR and BP within first 24h (or stay): {r[0]:,} kept; no HR {r[1]:,}; no BP {r[2]:,}')
say('eICU cohort by ICU length of stay x outcome'); table(e.execute("""select case when los_h<6 then '<6h' when los_h<24 then '6-24h' when los_h<168 then '1-7d' else '>7d' end b, count(*) n, sum(icu_death) icu_deaths, sum((icu_death is null)::int) icu_unknown, sum(hosp_death) hosp_deaths, sum((hosp_death is null)::int) hosp_unknown from coh group by 1 order by min(los_h)""").fetchall(), ['los','n','icu_death','icu_unknown','hosp_death','hosp_unknown'])
say('eICU outcome consistency'); table(e.execute("""select count(*), sum((icu_death=1 and hosp_death=0)::int) icu_dead_hosp_alive, sum((hospitaldischargeoffset<unitdischargeoffset)::int) hosp_dc_before_unit_dc,
   sum((hosp_death=1 and icu_death=0)::int) died_after_icu, round(median(case when hosp_death=1 and icu_death=0 then (hospitaldischargeoffset-unitdischargeoffset)/60.0 end),1) med_h_after_icu from coh""").fetchall(), ['n','ICU dead & hosp alive','hosp dc < unit dc','died after ICU','median h after ICU'])
say('eICU later unit stay in the same hospital stay'); table(e.execute("""select count(*) n_any, count(*) filter (where gap<360) lt6h, count(*) filter (where gap<1440) lt24h from (
   select c.patientunitstayid, min((c.hospitaladmitoffset - p.hospitaladmitoffset) - c.unitdischargeoffset) gap from coh c join eicu.patient p on p.patienthealthsystemstayid=c.patienthealthsystemstayid and p.patientunitstayid<>c.patientunitstayid and p.unitvisitnumber>c.unitvisitnumber group by 1)""").fetchall(), ['any','<6h','<24h'])
say('eICU static: category value sets')
for col in ['unittype', 'unitadmitsource', 'gender', 'hospitaldischargeyear', 'unitstaytype']:
    print('  ', col); table(e.execute(f"select coalesce(nullif(cast({col} as varchar),''),'(empty)'), count(*) n from coh group by 1 order by 2 desc").fetchall(), minn=(1, 10))
say('eICU static: age, weight, height, pre-ICU hours, admit clock'); table(e.execute("""select min(age_y), median(age_y), max(age_y), sum((age='> 89')::int),
   round(100*avg((admissionweight is null)::int),1), round(quantile_cont(admissionweight,0.001),1), round(median(admissionweight),1), round(quantile_cont(admissionweight,0.999),1), sum((admissionweight<30 or admissionweight>300)::int),
   round(100*avg((admissionheight is null)::int),1), round(quantile_cont(admissionheight,0.01),1), round(median(admissionheight),1), round(quantile_cont(admissionheight,0.99),1), sum((admissionheight<120 or admissionheight>220)::int),
   sum((hospitaladmitoffset>0)::int), round(quantile_cont(-hospitaladmitoffset/60.0,0.05),1), round(median(-hospitaladmitoffset/60.0),1), round(quantile_cont(-hospitaladmitoffset/60.0,0.95),1), round(quantile_cont(-hospitaladmitoffset/60.0,0.999)) from coh""").fetchall(),
   ['age min','p50','max','>89','wt null%','wt p0.1','p50','p99.9','wt out 30-300','ht null%','ht p1','p50','p99','ht out 120-220','admitoffset>0','preICU h p5','p50','p95','p99.9'])
print('   admit clock hour histogram (% of stays, hour 0..23):', [r[0] for r in e.execute("select round(100.0*count(*)/sum(count(*)) over (),1) from coh group by try_cast(substr(unitadmittime24,1,2) as int) order by 1").fetchall()])
say('eICU static: APACHE comorbidity flags (value sets and prevalence among stays with a row)')
r = e.execute("select count(*), count(a.patientunitstayid) from coh c left join eicu.apachepredvar a using(patientunitstayid)").fetchone(); print(f'    stays with apachepredvar row: {r[1]:,}/{r[0]:,}')
for col in ['aids','hepaticfailure','lymphoma','metastaticcancer','leukemia','immunosuppression','cirrhosis','diabetes','electivesurgery']:
    print(f'    {col:18s}', e.execute(f"select a.{col}, count(*) from coh c join eicu.apachepredvar a using(patientunitstayid) group by 1 order by 1").fetchall())
print('    apacheapsvar.dialysis ', e.execute("select a.dialysis, count(*) from coh c join eicu.apacheapsvar a using(patientunitstayid) group by 1 order by 1").fetchall())
r = e.execute("select count(*) from (select patientunitstayid from eicu.apachepredvar group by 1 having count(*)>1)").fetchone()[0]; print(f'    apachepredvar stays with >1 row: {r}')
say('eICU pasthistory: paths for CHF / COPD / renal / dialysis / diabetes (dictionary level: path, stays)')
table(e.execute("""select h.pasthistorypath, count(distinct h.patientunitstayid) n from eicu.pasthistory h join coh c using(patientunitstayid)
   where regexp_matches(lower(h.pasthistorypath),'chf|congestive|copd|renal (insuff|failure)|dialysis|cirrhosis|insulin dependent diabetes') group by 1 having n>=10 order by 2 desc limit 40""").fetchall())
r = e.execute("select count(distinct h.patientunitstayid), round(median(h.pasthistoryoffset)/60.0,1), round(quantile_cont(h.pasthistoryoffset,0.9)/60.0,1) from eicu.pasthistory h join coh c using(patientunitstayid)").fetchone()
print(f'    stays with any pasthistory {r[0]:,}/{NE:,}; entry time median {r[1]} h after unit admit, p90 {r[2]} h')
say('done')
