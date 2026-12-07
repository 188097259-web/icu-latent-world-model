from common import *
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC cohort'); N = mimic_cohort(m, verbose=False)

say('M1. anchor_year_group is the period of the ANCHOR year, not of the stay: years between anchor year and ICU admission')
m.execute("""create temp table yr as select c.stay_id, c.era, year(c.intime) - p.anchor_year dy,
      cast(substr(c.era,1,4) as int) + year(c.intime) - p.anchor_year lo, cast(substr(c.era,8,4) as int) + year(c.intime) - p.anchor_year hi
   from coh c join mimiciv_hosp.patients p using(subject_id)""")
table(m.execute("select dy, count(*) n from yr group by 1 order by 1").fetchall(), ['years after anchor year', 'stays'], minn=(1, 10))
m.execute("""create temp table rel as select c.stay_id, (exists(select 1 from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) or exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id)) ok from coh c""")
print('    action_reliable by the possible calendar period of the STAY (lo-hi):')
table(m.execute("select lo || ' - ' || hi period, count(*) n, round(100.0*avg(ok::int),1) reliable_pct from yr join rel using(stay_id) group by 1, lo order by lo").fetchall(), ['stay period', 'stays', 'reliable %'], minn=(1, 10))
print('    by anchor group x years after anchor (reliable %):')
table(m.execute("select era, dy, count(*) n, round(100.0*avg(ok::int),1) from yr join rel using(stay_id) where era in ('2017 - 2019','2020 - 2022') group by 1,2 order by 1,2").fetchall(), ['anchor group', 'years after', 'stays', 'reliable %'], minn=(2, 10))

say('M2. stay-linked chart records shortly BEFORE icustays.intime (they would be dropped by a grid starting at intime)')
print('   ', m.execute("""select count(distinct c.stay_id) stays_with_hr_before, round(100.0*count(distinct c.stay_id)/(select count(*) from coh),1) pct, round(median(date_diff('minute', x.charttime, c.intime))) med_min_before, round(quantile_cont(date_diff('minute', x.charttime, c.intime),0.9)) p90
   from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid=220045 and x.charttime < c.intime""").fetchone(), '(stays, %, median minutes before, p90)')
print('    first heart-rate record relative to intime, minutes (p5, p25, p50, p75, p95):', m.execute("""select quantile_cont(d,0.05), quantile_cont(d,0.25), median(d), quantile_cont(d,0.75), quantile_cont(d,0.95) from (select min(date_diff('minute', c.intime, x.charttime)) d from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid=220045 group by c.stay_id)""").fetchone())
print('    heart-rate records after outtime (stays, median minutes after):', m.execute("select count(distinct c.stay_id), round(median(date_diff('minute', c.outtime, x.charttime))) from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid=220045 and x.charttime > c.outtime").fetchone())

say('M3. chart glucose items 220621 / 226537: are they copies of labevents results?')
for it, lab in [(220621, 50931), (226537, 50809)]:
    r = m.execute(f"""with ch as (select c.subject_id, x.charttime t, x.valuenum v from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id and x.itemid={it} and x.valuenum is not null and x.charttime>=c.intime and x.charttime<c.endt),
       lb as (select c.subject_id, l.charttime t, l.valuenum v from coh c join mimiciv_hosp.labevents l on l.subject_id=c.subject_id and l.itemid in ({lab}) and l.valuenum is not null and l.charttime>=c.intime - interval 2 hour and l.charttime<c.endt + interval 2 hour)
       select count(*), round(100.0*avg((ex)::int),1), round(100.0*avg((same_t)::int),1) from (select ch.subject_id, ch.t, ch.v,
          exists(select 1 from lb where lb.subject_id=ch.subject_id and lb.v=ch.v and abs(date_diff('minute', lb.t, ch.t))<=120) ex,
          exists(select 1 from lb where lb.subject_id=ch.subject_id and lb.v=ch.v and lb.t=ch.t) same_t from ch)""").fetchone()
    print(f'    chart item {it}: rows {r[0]:,}; identical lab value within 2 h {r[1]}%; identical value at the identical time {r[2]}%')

say('M4. hospital deaths without deathtime; chronic-dialysis code vs dialysis started during this ICU stay')
print('    flag=1 and deathtime null:', m.execute("select count(*) from coh where hospital_expire_flag=1 and deathtime is null").fetchone()[0])

e = connect('eicu_v2.duckdb')
say('eICU cohort'); NE = eicu_cohort(e, verbose=False)
say('E1. APACHE tables: share of stays WITH a row, by ICU length of stay and ICU death (missingness tied to the future?)')
table(e.execute("""select case when c.los_h<4 then '<4h' when c.los_h<6 then '4-6h' when c.los_h<24 then '6-24h' else '>=24h' end b, count(*) n,
      round(100.0*avg((a.patientunitstayid is not null)::int),1) predvar_pct, round(100.0*avg((s.patientunitstayid is not null)::int),1) apsvar_pct,
      round(100.0*avg(case when c.icu_death=1 then (a.patientunitstayid is not null)::int end),1) predvar_pct_among_deaths
   from coh c left join eicu.apachepredvar a using(patientunitstayid) left join eicu.apacheapsvar s using(patientunitstayid) group by 1 order by min(c.los_h)""").fetchall(), ['ICU LOS', 'stays', 'apachepredvar row %', 'apacheapsvar row %', 'among ICU deaths %'])
say('E2. pasthistory: when were items entered? (pasthistoryenteredoffset, minutes after unit admission)')
print('    first entry per stay: share within 6 h / within 24 h / later; stays with any:', e.execute("""select round(100.0*avg((o<=360)::int),1), round(100.0*avg((o<=1440)::int),1), round(100.0*avg((o>1440)::int),1), count(*) from (select min(h.pasthistoryenteredoffset) o from eicu.pasthistory h join coh c using(patientunitstayid) group by h.patientunitstayid)""").fetchone())
print('    stays with any past-history row, by ICU LOS band (%):', e.execute("""select case when c.los_h<6 then '<6h' when c.los_h<24 then '6-24h' else '>=24h' end b, round(100.0*avg((h.patientunitstayid is not null)::int),1) from coh c left join (select distinct patientunitstayid from eicu.pasthistory) h using(patientunitstayid) group by 1 order by min(c.los_h)""").fetchall())
print('    dialysis: apacheapsvar.dialysis=1 vs past-history dialysis path (both / apache only / history only):', e.execute("""select count(*) filter (where a=1 and h), count(*) filter (where a=1 and not h), count(*) filter (where coalesce(a,0)=0 and h) from (
   select c.patientunitstayid, s.dialysis a, exists(select 1 from eicu.pasthistory p where p.patientunitstayid=c.patientunitstayid and regexp_matches(lower(p.pasthistorypath),'hemodialysis|peritoneal dialysis')) h from coh c left join eicu.apacheapsvar s using(patientunitstayid))""").fetchone())
print('    comorbidity prevalence (%), past history vs APACHE flag vs either:')
PH = {'diabetes': ('insulin dependent diabetes|non-insulin dependent diabetes', 'diabetes'), 'cirrhosis': ('/cirrhosis/', 'cirrhosis'), 'hiv/aids': ('/aids|hiv \\(only\\)', 'aids'),
      'metastatic cancer': ('metastases', 'metastaticcancer'), 'leukemia': ('leukemia', 'leukemia'), 'lymphoma': ('lymphoma', 'lymphoma'), 'immunosuppression': ('immunosuppression within past 6 months|recent steroid use|chemotherapy', 'immunosuppression')}
for k, (pat, col) in PH.items():
    r = e.execute(f"""select round(100.0*avg(h::int),2), round(100.0*avg(coalesce(a,0)),2), round(100.0*avg((h or coalesce(a,0)=1)::int),2) from (select c.patientunitstayid, p.{col} a,
        exists(select 1 from eicu.pasthistory x where x.patientunitstayid=c.patientunitstayid and regexp_matches(lower(x.pasthistorypath),'{pat}')) h from coh c left join eicu.apachepredvar p using(patientunitstayid))""").fetchone()
    print(f'      {k:20s} history {r[0]:5.2f}   APACHE {r[1]:5.2f}   either {r[2]:5.2f}')
print('    oncology past-history sub-paths (top 12):'); table(e.execute("""select regexp_extract(h.pasthistorypath,'Hematology/Oncology \\(R\\)/(.*)$',1) p, count(distinct h.patientunitstayid) n from eicu.pasthistory h join coh c using(patientunitstayid) where h.pasthistorypath like '%Hematology/Oncology%' group by 1 order by 2 desc limit 12""").fetchall(), minn=(1, 10))

say('E3. lab units across hospitals: distribution of per-hospital medians (hospitals with >=30 results): min | p5 | p50 | p95 | max | hospitals')
for name in ['magnesium', 'lactate', 'creatinine', 'BUN', 'glucose', 'Hgb', 'WBC x 1000', 'platelets x 1000', 'total bilirubin', 'albumin', 'phosphate', 'sodium', 'potassium', 'bicarbonate', 'HCO3', 'calcium', 'PT - INR', 'paO2', 'paCO2', 'Base Excess', 'Base Deficit', 'AST (SGOT)']:
    r = e.execute("""select round(min(md),2), round(quantile_cont(md,0.05),2), round(median(md),2), round(quantile_cont(md,0.95),2), round(max(md),2), count(*) from (select c.hospitalid, median(l.labresult) md from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid
        where l.labname=? and l.labresult is not null group by 1 having count(*)>=30)""", [name]).fetchone()
    print(f'    {name:18s} {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]}')
print('    magnesium by unit label:', e.execute("select coalesce(l.labmeasurenamesystem,'(null)'), coalesce(l.labmeasurenameinterface,'(null)'), count(*), round(median(l.labresult),2) from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname='magnesium' group by 1,2 order by 3 desc limit 6").fetchall())
print('    ionized calcium by interface unit label:', e.execute("select coalesce(l.labmeasurenameinterface,'(null)'), count(*), round(median(l.labresult),2), count(distinct c.hospitalid) from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname='ionized calcium' group by 1 order by 2 desc limit 8").fetchall())
say('E4. Base Deficit sign: median value when the same draw has low vs high HCO3; hospitals reporting both names')
print('   ', e.execute("""with bd as (select patientunitstayid p, labresultoffset o, labresult v from eicu.lab where labname='Base Deficit' and labresult is not null), hc as (select patientunitstayid p, labresultoffset o, labresult v from eicu.lab where labname='HCO3' and labresult is not null)
   select round(median(bd.v) filter (where hc.v<18),1) bd_when_hco3_low, round(median(bd.v) filter (where hc.v between 22 and 26),1) bd_when_normal, round(median(bd.v) filter (where hc.v>30),1) bd_when_hco3_high, count(*) from bd join hc using(p,o)""").fetchone())
print('    Base Excess for comparison:', e.execute("""with be as (select patientunitstayid p, labresultoffset o, labresult v from eicu.lab where labname='Base Excess' and labresult is not null), hc as (select patientunitstayid p, labresultoffset o, labresult v from eicu.lab where labname='HCO3' and labresult is not null)
   select round(median(be.v) filter (where hc.v<18),1), round(median(be.v) filter (where hc.v between 22 and 26),1), round(median(be.v) filter (where hc.v>30),1), count(*) from be join hc using(p,o)""").fetchone())
print('    hospitals: BE only / BD only / both:', e.execute("""select count(*) filter (where be and not bd), count(*) filter (where bd and not be), count(*) filter (where be and bd) from (select c.hospitalid, bool_or(l.labname='Base Excess') be, bool_or(l.labname='Base Deficit') bd from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Base Excess','Base Deficit') group by 1)""").fetchone())
print('    Base Deficit: share of negative values, by hospital (hospitals with mostly negative / mostly positive):', e.execute("""select count(*) filter (where s>0.5), count(*) filter (where s<=0.5) from (select c.hospitalid, avg((l.labresult<0)::int) s from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname='Base Deficit' and l.labresult is not null group by 1 having count(*)>=20)""").fetchone())
print('    Total CO2: hospitals with Total CO2 but no bicarbonate; rows:', e.execute("""select count(*) filter (where t and not b), sum(nt) from (select c.hospitalid, bool_or(l.labname='Total CO2') t, bool_or(l.labname='bicarbonate') b, count(*) filter (where l.labname='Total CO2') nt from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid where l.labname in ('Total CO2','bicarbonate') group by 1)""").fetchone())

say('E5. respiratorycharting: Off / Suspended values and NIV labels; infusiondrug: zero / OFF rates and records before unit admission')
table(e.execute("""select r.respchartvaluelabel, lower(r.respchartvalue) v, count(*) n, count(distinct c.hospitalid) from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid where lower(r.respchartvalue) in ('off','suspended','on','standby') group by 1,2 order by 3 desc limit 8""").fetchall(), minn=(2, 10))
table(e.execute("""select r.respchartvaluelabel, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid
   where regexp_matches(lower(r.respchartvaluelabel),'niv|non-invasive|bipap|ipap|epap|cpap|vent mode|mode|o2 device|delivery') group by 1 order by 2 desc limit 14""").fetchall(), ['label','rows','stays','hospitals'], minn=(1, 10))
print('    respiratorycharting ventilator-mode style values (label = Mode / Vent Mode top values):'); table(e.execute("""select r.respchartvaluelabel, r.respchartvalue, count(*) n from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid where r.respchartvaluelabel in ('Mode','Vent Mode','Ventilator Type','Ventilator Support Mode','Mechanical Ventilator Mode','RT Vent On/Off','O2 Device') group by 1,2 order by 3 desc limit 22""").fetchall(), minn=(2, 10))
print('    vasoactive infusion rows: rate = 0 %, non-numeric %, and stays whose first record is before unit admission:', e.execute("""select round(100.0*avg((try_cast(i.drugrate as double)=0)::int),1), round(100.0*avg((try_cast(i.drugrate as double) is null)::int),1),
      (select count(distinct i2.patientunitstayid) from eicu.infusiondrug i2 join coh c2 using(patientunitstayid) where i2.infusionoffset<0 and i2.infusionoffset>=-240 and regexp_matches(lower(i2.drugname),'norepi|levophed|epinephrine|phenylephrine|dopamine|vasopressin'))
   from coh c join eicu.infusiondrug i using(patientunitstayid) where regexp_matches(lower(i.drugname),'norepi|levophed|epinephrine|phenylephrine|dopamine|vasopressin') and i.infusionoffset>=0 and i.infusionoffset<c.endm""").fetchone())
print('    same stay, same offset: an ml/hr row and a dose-unit row of norepinephrine together (offset groups):', e.execute("""select count(*) from (select i.patientunitstayid, i.infusionoffset from eicu.infusiondrug i join coh c using(patientunitstayid) where regexp_matches(lower(i.drugname),'norepi|levophed') group by 1,2
   having bool_or(regexp_matches(lower(i.drugname),'ml/hr')) and bool_or(regexp_matches(lower(i.drugname),'mcg')))""").fetchone()[0])

say('E6. first-stay ordering and care-limitation sequences')
print('    patients with several hospital stays in the earliest year: resolved by "the fatal stay is last" / by different age / still tied:', e.execute("""with hs as (select uniquepid, patienthealthsystemstayid, min(hospitaldischargeyear) y, max((hospitaldischargestatus='Expired')::int) dead, min(case when age='> 89' then 90 else try_cast(nullif(trim(age),'') as int) end) ag from eicu.patient group by 1,2),
     y0 as (select uniquepid, min(y) y from hs group by 1), c as (select hs.* from hs join y0 using(uniquepid, y)),
     k as (select uniquepid, count(*) n, sum(dead) nd, count(distinct ag) na, min(ag) mn, sum((ag=(select min(ag) from c c2 where c2.uniquepid=c.uniquepid))::int) n_min from c group by 1 having count(*)>1)
   select count(*), count(*) filter (where n=2 and nd=1), count(*) filter (where n_min=1 and not (n=2 and nd=1)), count(*) filter (where n_min>1 and not (n=2 and nd=1)) from k""").fetchone(), '(patients, fatal-last resolves, age resolves, still tied)')
print('    cohort stays whose hospital stay has no unitvisitnumber = 1 (selected segment number > 1), by unit stay type:', e.execute("select unitstaytype, count(*) from eicu.patient p where unitvisitnumber>1 and not exists (select 1 from eicu.patient q where q.patienthealthsystemstayid=p.patienthealthsystemstayid and q.unitvisitnumber<p.unitvisitnumber) group by 1 order by 2 desc").fetchall())
print('    care limitation: stays where a comfort-only entry is followed later by a lower-level entry other than Full therapy / by Full therapy:', e.execute("""with cl as (select c.patientunitstayid p, g.cplitemoffset o, g.cplitemvalue v from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid where g.cplgroup='Care Limitation'),
     cm as (select p, min(o) o from cl where v='Comfort measures only' group by 1)
   select count(distinct case when cl.v not in ('Comfort measures only','Full therapy') then cl.p end), count(distinct case when cl.v='Full therapy' then cl.p end), (select count(*) from cm) from cl join cm using(p) where cl.o > cm.o""").fetchone(), '(lower level later, full therapy later, stays with comfort-only)')
say('done')
