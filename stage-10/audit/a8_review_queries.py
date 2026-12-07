from common import *
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC cohort'); N = mimic_cohort(m, verbose=False)
m.execute("""create temp table yr as select c.stay_id, cast(substr(c.era,1,4) as int) + year(c.intime) - p.anchor_year lo from coh c join mimiciv_hosp.patients p using(subject_id)""")
m.execute("""create temp table cov as select c.stay_id, c.los_h, c.outtime, c.intime,
      (select max(x.endtime) from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) last_in, (select min(x.starttime) from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) first_in,
      exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id) has_proc from coh c""")
say('Q1a. MIMIC input / procedure coverage by the earliest possible calendar year of the stay')
table(m.execute("""select case when lo<=2016 then '<=2016' else lo::varchar end yr, count(*) n, round(100.0*avg((last_in is not null and has_proc)::int),1) both_pct, round(100.0*avg((last_in is not null and not has_proc)::int),1) input_only,
      round(100.0*avg((last_in is null and has_proc)::int),1) proc_only, round(100.0*avg((last_in is null and not has_proc)::int),1) neither from cov join yr using(stay_id) group by 1 order by 1""").fetchall(),
      ['stay year (lower bound)', 'stays', 'both %', 'inputevents only %', 'procedureevents only %', 'neither %'])
say('Q1b. does input charting stop before the stay ends? hours between the last inputevents end and ICU out, among stays with input rows and ICU stay >= 48 h')
table(m.execute("""select case when lo<=2016 then '<=2016' when lo=2017 then '2017' else '>=2018' end yr, count(*) n, round(median(date_diff('minute', last_in, outtime))/60.0,1) med_h, round(quantile_cont(date_diff('minute', last_in, outtime),0.9)/60.0,1) p90_h,
      round(100.0*avg((date_diff('hour', last_in, outtime) > 24)::int),1) gap_over_24h_pct, round(100.0*avg((date_diff('hour', last_in, outtime) > 72)::int),1) gap_over_72h_pct
   from cov join yr using(stay_id) where last_in is not null and los_h>=48 group by 1 order by 1""").fetchall(), ['stay year', 'stays', 'median h', 'p90 h', 'gap > 24 h %', 'gap > 72 h %'])
say('Q1c. inputevents status values for vasopressor items; overlapping rows of the same item in one stay')
print('   ', m.execute("select statusdescription, count(*) from mimiciv_icu.inputevents where itemid in (221906,221289,221749,229630,229632,221662,222315) group by 1 order by 2 desc").fetchall())
print('    norepinephrine rows that overlap another norepinephrine row of the same stay by more than 1 minute (rows, % of rows):', m.execute("""select count(*), round(100.0*count(*)/(select count(*) from mimiciv_icu.inputevents where itemid=221906),2) from (
   select a.stay_id from mimiciv_icu.inputevents a join mimiciv_icu.inputevents b on a.stay_id=b.stay_id and a.itemid=221906 and b.itemid=221906 and a.orderid<>b.orderid and a.starttime < b.endtime - interval 1 minute and b.starttime < a.endtime - interval 1 minute and a.starttime<=b.starttime)""").fetchone())

say('Q3. MIMIC comorbidity codes: index admission vs admissions discharged before this ICU admission')
ICD = {'diabetes': ("regexp_matches(icd_code,'^250')", "regexp_matches(icd_code,'^(E08|E09|E10|E11|E13)')"), 'hiv': ("regexp_matches(icd_code,'^042')", "regexp_matches(icd_code,'^(B20|B21|B22|B23|B24)')"),
       'copd': ("regexp_matches(icd_code,'^(491|492|496)')", "regexp_matches(icd_code,'^(J41|J42|J43|J44)')"), 'chronic_dialysis': ("icd_code in ('5856','V4511','V4512','V560','V568')", "regexp_matches(icd_code,'^(N186|Z992)')"),
       'chf': ("regexp_matches(icd_code,'^428')", "regexp_matches(icd_code,'^I50')"), 'ckd': ("regexp_matches(icd_code,'^585')", "regexp_matches(icd_code,'^N18')"),
       'cirrhosis': ("icd_code in ('5712','5715','5716')", "regexp_matches(icd_code,'^(K703|K717|K743|K744|K745|K746)')"), 'metastatic_cancer': ("regexp_matches(icd_code,'^(196|197|198|199)')", "regexp_matches(icd_code,'^(C77|C78|C79|C80)')")}
m.execute("create temp table prior as select c.stay_id, a.hadm_id from coh c join mimiciv_hosp.admissions a on a.subject_id=c.subject_id and a.dischtime < c.intime")
r = m.execute("select count(distinct stay_id) from prior").fetchone()[0]
print(f'    stays with at least one earlier admission in the database: {r:,} ({100*r/N:.1f}%)')
print('    condition | index-admission prevalence % | of those flagged: have an earlier admission % | of those with an earlier admission: code already present earlier % | prevalence among stays with an earlier admission, by earlier codes %')
for k, (i9, i10) in ICD.items():
    cond = f"((d.icd_version=9 and {i9}) or (d.icd_version=10 and {i10}))"
    q = m.execute(f"""with idx as (select distinct c.stay_id from coh c join mimiciv_hosp.diagnoses_icd d on d.hadm_id=c.hadm_id where {cond}),
         pri as (select distinct p.stay_id from prior p join mimiciv_hosp.diagnoses_icd d on d.hadm_id=p.hadm_id where {cond}), hp as (select distinct stay_id from prior)
       select (select count(*) from idx), (select count(*) from idx join hp using(stay_id)), (select count(*) from idx join pri using(stay_id)), (select count(*) from pri)""").fetchone()
    print(f'    {k:18s} {100*q[0]/N:5.1f} | {100*q[1]/max(q[0],1):5.1f} | {100*q[2]/max(q[1],1):5.1f} | {100*q[3]/r:5.1f}')
ACT = (226499, 224154, 225183, 227438, 224191, 225806, 225807, 228004, 228005, 228006, 224144, 224145, 224153, 226457)
print('    chronic_dialysis flagged stays: RRT evidence in the first 24 h of the ICU stay / only later / none in window (%):', m.execute(f"""with f as (select distinct c.stay_id, c.intime, c.endt from coh c join mimiciv_hosp.diagnoses_icd d on d.hadm_id=c.hadm_id where (d.icd_version=9 and d.icd_code in ('5856','V4511','V4512','V560','V568')) or (d.icd_version=10 and regexp_matches(d.icd_code,'^(N186|Z992)'))),
     ev as (select f.stay_id, min(date_diff('minute', f.intime, x.charttime))/60.0 h from f join mimiciv_icu.chartevents x on x.stay_id=f.stay_id where x.itemid in {ACT} and x.charttime>=f.intime and x.charttime<f.endt group by 1
            union all select f.stay_id, min(date_diff('minute', f.intime, p.starttime))/60.0 from f join mimiciv_icu.procedureevents p on p.stay_id=f.stay_id where p.itemid in (225441,225802,225803,225805,225809,225955) and p.starttime<f.endt group by 1),
     e2 as (select stay_id, min(h) h from ev group by 1)
   select round(100.0*avg((h<24)::int),1), round(100.0*avg((h>=24)::int),1), round(100.0*avg((h is null)::int),1), count(*) from f left join e2 using(stay_id)""").fetchone())

say('Q5a. MIMIC grid ends: ICU out time minus death time among ICU deaths; hourly rows that would fall after death')
print('    outtime - deathtime, hours (p5, p50, p95); deaths with outtime > deathtime + 1 h; total hours after death:', m.execute("""select round(quantile_cont(d,0.05),2), round(median(d),2), round(quantile_cont(d,0.95),2), sum((d>1)::int), round(sum(greatest(d,0))) from (select date_diff('minute', deathtime, outtime)/60.0 d from coh where icu_death)""").fetchone())
print('    heart-rate available in hour 0 / 1 / 2 (% of stays present in that hour):', [m.execute(f"select round(100.0*count(distinct x.stay_id)/(select count(*) from coh where los_h>{h}),1) from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid=220045 and x.valuenum is not null and x.charttime>=c.intime + interval {h} hour and x.charttime<c.intime + interval {h+1} hour and c.los_h>{h}").fetchone()[0] for h in (0, 1, 2)])

e = connect('eicu_v2.duckdb')
say('eICU cohort'); NE = eicu_cohort(e, verbose=False)
say('Q5b. eICU heart rate available in hour 0 / 1 / 2 (% of stays present in that hour), monitor or nurse')
print('   ', [e.execute(f"""select round(100.0*count(*)/(select count(*) from coh where los_h>{h}),1) from coh c where c.los_h>{h} and (exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and v.heartrate is not null and v.observationoffset>={60*h} and v.observationoffset<{60*h+60})
      or exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel='Heart Rate' and n.nursingchartoffset>={60*h} and n.nursingchartoffset<{60*h+60}))""").fetchone()[0] for h in (0, 1, 2)])

say('Q2. eICU GCS verbal while invasively ventilated (hours with a ventilator-setting or ventilator-device record)')
e.execute("""create temp table vh as select distinct c.patientunitstayid p, cast(floor(r.respchartoffset/60.0) as integer) h from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm
   where (r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate') and try_cast(r.respchartvalue as double)>0) or (r.respchartvaluelabel='O2 Device' and r.respchartvalue in ('Ventilator','ETT'))""")
e.execute("""create temp table gv as select c.patientunitstayid p, cast(floor(n.nursingchartoffset/60.0) as integer) h, n.nursingchartcelltypevalname nam, n.nursingchartvalue v from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm
   where n.nursingchartcelltypevallabel='Glasgow coma score'""")
table(e.execute("""select grp, v, count(*) n, round(100.0*count(*)/sum(count(*)) over (partition by grp),1) pct from (
   select case when vh.p is not null then 'ventilated hour' else 'other hour' end grp, gv.v from gv left join vh using(p,h) where gv.nam='Verbal') group by 1,2 order by 1 desc, 3 desc""").fetchall(), ['hour type', 'Verbal value', 'rows', '% within hour type'], minn=(2, 10))
table(e.execute("""select case when vh.p is not null then 'ventilated hour' else 'other hour' end grp, round(100.0*avg((try_cast(gv.v as double) is null)::int),1) non_numeric_pct, median(try_cast(gv.v as double)) med, quantile_cont(try_cast(gv.v as double),0.25) p25, quantile_cont(try_cast(gv.v as double),0.75) p75, count(*) n
   from gv left join vh using(p,h) where gv.nam='GCS Total' group by 1 order by 1 desc""").fetchall(), ['hour type', 'GCS Total non-numeric %', 'median', 'p25', 'p75', 'rows'])
print('    any value containing "intub" or "trach" under the GCS labels (label, value, rows):', e.execute("""select nursingchartcelltypevallabel, nursingchartvalue, count(*) from eicu.nursecharting where nursingchartcelltypevallabel in ('Glasgow coma score','Best Verbal Response','Verbal Response','Score (Glasgow Coma Scale)') and regexp_matches(lower(nursingchartvalue),'intub|trach') group by 1,2 order by 3 desc limit 5""").fetchall())

say('Q4a. eICU item-level reporting by hospital: hospitals with >= 5 cohort stays showing the item, and the cohort stays in those hospitals')
ITEMS = {'vent settings (respchart TV set / Vent Rate)': "select distinct r.patientunitstayid from eicu.respiratorycharting r where r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate','Set Vt (Servo,LTV)','Set Vt (Drager)','Adult Con Setting Set Vt','Adult Con Setting Set RR')",
         'O2 device (nurse or respchart)': "select distinct n.patientunitstayid from eicu.nursecharting n where n.nursingchartcelltypevallabel='O2 Admin Device' union select distinct r.patientunitstayid from eicu.respiratorycharting r where r.respchartvaluelabel in ('O2 Device','Oxygen Delivery Method')",
         'FiO2 (respchart)': "select distinct r.patientunitstayid from eicu.respiratorycharting r where r.respchartvaluelabel in ('FiO2','FIO2 (%)','O2 Percentage','Set Fraction of Inspired Oxygen (FIO2)')",
         'oxygen flow (LPM O2 or O2 L/%)': "select distinct r.patientunitstayid from eicu.respiratorycharting r where r.respchartvaluelabel='LPM O2' union select distinct n.patientunitstayid from eicu.nursecharting n where n.nursingchartcelltypevallabel='O2 L/%'",
         'vasoactive infusion': "select distinct i.patientunitstayid from eicu.infusiondrug i where regexp_matches(lower(i.drugname),'norepi|levophed|epineph|phenyleph|neo[- ]?syn|dopamine|vasopressin|dobu|milr')",
         'sedative / opioid infusion': "select distinct i.patientunitstayid from eicu.infusiondrug i where regexp_matches(lower(i.drugname),'propofol|midazolam|versed|lorazepam|dexmedetomidine|precedex|ketamine|fentanyl|morphine|hydromorphone') and not regexp_matches(lower(i.drugname),'epidural')",
         'insulin infusion': "select distinct i.patientunitstayid from eicu.infusiondrug i where regexp_matches(lower(i.drugname),'insulin')",
         'urine output (I&O)': "select distinct x.patientunitstayid from eicu.intakeoutput x where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|%' and regexp_matches(lower(x.celllabel),'urin|foley|void|cath')",
         'IV fluid volume (I&O)': "select distinct x.patientunitstayid from eicu.intakeoutput x where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' and regexp_matches(lower(trim(x.celllabel)),'^(ns|nss|normal saline|0\\.9|sodium chloride|lr|lactated|d5|crystalloid|ivf|volume \\(ml\\)-(0\\.9|sodium chloride|lactated))')",
         'blood product (I&O)': "select distinct x.patientunitstayid from eicu.intakeoutput x where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' and regexp_matches(lower(x.celllabel),'prbc|rbc|ffp|platelet|cryo|transfus')",
         'blood product (treatment)': "select distinct t.patientunitstayid from eicu.treatment t where lower(t.treatmentstring) like '%blood product administration%'",
         'dialysis (I&O)': "select distinct x.patientunitstayid from eicu.intakeoutput x where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Dialysis (ml)|%'",
         'dialysis (treatment)': "select distinct t.patientunitstayid from eicu.treatment t where regexp_matches(lower(t.treatmentstring),'\\|dialysis\\|(hemodialysis|c v v h|peritoneal dialysis|ultrafiltration)')",
         'mechanical ventilation (treatment)': "select distinct t.patientunitstayid from eicu.treatment t where lower(t.treatmentstring) like '%mechanical ventilation%' and lower(t.treatmentstring) not like '%non-invasive%'",
         'steroid order (medication)': "select distinct x.patientunitstayid from eicu.medication x where regexp_matches(lower(x.drugname),'hydrocortisone|methylprednisolone|dexamethasone|prednisone|solu-')",
         'care limitation (care plan)': "select distinct g.patientunitstayid from eicu.careplangeneral g where g.cplgroup='Care Limitation'",
         'GCS (nurse charting)': "select distinct n.patientunitstayid from eicu.nursecharting n where n.nursingchartcelltypevallabel in ('Glasgow coma score','Score (Glasgow Coma Scale)','Best Motor Response','Motor Response')",
         'RASS / sedation score': "select distinct n.patientunitstayid from eicu.nursecharting n where n.nursingchartcelltypevallabel in ('Sedation Scale/Score/Goal','RASS')"}
print('    item | hospitals with >=5 stays | cohort stays in those hospitals (% of cohort) | stays with the item in those hospitals % | hospitals with 1-4 stays')
for k, q in ITEMS.items():
    r = e.execute(f"""with it as ({q}), h as (select c.hospitalid, count(*) n, count(it.patientunitstayid) k from coh c left join it using(patientunitstayid) group by 1)
       select count(*) filter (where k>=5), sum(n) filter (where k>=5), sum(k) filter (where k>=5), count(*) filter (where k between 1 and 4) from h""").fetchone()
    print(f'    {k:42s} {r[0]:>4} | {r[1]:>7,} ({100*r[1]/NE:5.1f}%) | {100*r[2]/max(r[1],1):5.1f} | {r[3]}')
say('Q4b. eICU vasopressor infusion gaps longer than 4 h: are the neighbouring rates non-zero (drug probably still running)?')
print('   ', e.execute("""with s as (select i.patientunitstayid p, lower(i.drugname) d, i.infusionoffset o, try_cast(i.drugrate as double) r, lead(i.infusionoffset) over (partition by i.patientunitstayid, i.drugname order by i.infusionoffset) o2,
        lead(try_cast(i.drugrate as double)) over (partition by i.patientunitstayid, i.drugname order by i.infusionoffset) r2 from eicu.infusiondrug i join coh c using(patientunitstayid)
        where regexp_matches(lower(i.drugname),'norepi|levophed|epineph|phenyleph|dopamine|vasopressin') and i.infusionoffset>=0 and i.infusionoffset<c.endm)
   select count(*) gaps, count(*) filter (where o2-o>240) over4h, count(*) filter (where o2-o>240 and r>0 and r2>0) over4h_both_running, count(*) filter (where o2-o>240 and r>0 and r2=0) over4h_then_off, round(100.0*count(*) filter (where o2-o>240 and r>0)/count(*) filter (where r>0),2) pct_of_running_records from s where o2 is not null""").fetchone(),
   '(gaps, >4h, >4h and both rates >0, >4h then 0, % of running records followed by a >4h gap)')
print('    last record of a drug in a stay: share with rate > 0 (no stop marker at all):', e.execute("""with s as (select i.patientunitstayid p, i.drugname d, try_cast(i.drugrate as double) r, row_number() over (partition by i.patientunitstayid, i.drugname order by i.infusionoffset desc) rn from eicu.infusiondrug i join coh c using(patientunitstayid)
        where regexp_matches(lower(i.drugname),'norepi|levophed|epineph|phenyleph|dopamine|vasopressin') and i.infusionoffset>=0 and i.infusionoffset<c.endm) select round(100.0*avg((r>0)::int),1), count(*) from s where rn=1""").fetchone())

say('Q6. Base Excess / Base Deficit by hospital reporting pattern')
table(e.execute("""with hp as (select c.hospitalid, bool_or(l.labname='Base Excess') be, bool_or(l.labname='Base Deficit') bd from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Base Excess','Base Deficit') group by 1)
   select case when be and bd then 'both names' when be then 'Base Excess only' else 'Base Deficit only' end pat, l.labname, count(distinct c.hospitalid) nh, count(*) n, round(100.0*avg((l.labresult<0)::int),1) negative_pct, round(median(l.labresult),1) med
   from coh c join hp using(hospitalid) join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Base Excess','Base Deficit') and l.labresult is not null group by 1,2 order by 1,2""").fetchall(),
   ['hospital pattern', 'lab name', 'hospitals', 'rows', 'negative %', 'median'])
print('    in "both names" hospitals: same draw has both a Base Excess and a Base Deficit row (draws), and how the two relate (median BE, median BD):', e.execute("""with hp as (select c.hospitalid from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Base Excess','Base Deficit') group by 1 having bool_or(l.labname='Base Excess') and bool_or(l.labname='Base Deficit')),
     a as (select l.patientunitstayid p, l.labresultoffset o, l.labresult v from eicu.lab l join coh c using(patientunitstayid) join hp using(hospitalid) where l.labname='Base Excess'),
     b as (select l.patientunitstayid p, l.labresultoffset o, l.labresult v from eicu.lab l join coh c using(patientunitstayid) join hp using(hospitalid) where l.labname='Base Deficit')
   select count(*), round(median(a.v),1), round(median(b.v),1), round(100.0*avg((abs(a.v + b.v) < 0.11)::int),1) pct_be_equals_minus_bd, round(100.0*avg((abs(a.v - b.v) < 0.11)::int),1) pct_be_equals_bd from a join b using(p,o)""").fetchone())
print('    Base Deficit rows without a Base Excess row in the same draw: relation to HCO3 (median BD when HCO3 < 18 / 22-26 / > 30; rows):', e.execute("""with b as (select l.patientunitstayid p, l.labresultoffset o, l.labresult v from eicu.lab l join coh c using(patientunitstayid) where l.labname='Base Deficit' and l.labresult is not null),
     a as (select distinct l.patientunitstayid p, l.labresultoffset o from eicu.lab l where l.labname='Base Excess'), h as (select l.patientunitstayid p, l.labresultoffset o, l.labresult v from eicu.lab l where l.labname='HCO3' and l.labresult is not null)
   select round(median(b.v) filter (where h.v<18),1), round(median(b.v) filter (where h.v between 22 and 26),1), round(median(b.v) filter (where h.v>30),1), count(*) from b join h using(p,o) left join a using(p,o) where a.p is null""").fetchone())
say('done')
