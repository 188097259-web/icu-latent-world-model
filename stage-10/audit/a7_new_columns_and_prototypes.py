from common import *

m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC cohort'); N = mimic_cohort(m, verbose=False)
m.execute("""create temp table rel as select c.stay_id, (exists(select 1 from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) or exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id)) ok from coh c""")
NR = m.execute("select count(*) from rel where ok").fetchone()[0]
HOURS = m.execute("select sum(ceil(least(los_h,168))) from coh").fetchone()[0]
m.execute("""create temp table ie as select c.stay_id, i.itemid, i.ordercategorydescription ocd, i.ordercategoryname ocn from coh c join mimiciv_icu.inputevents i on i.stay_id=c.stay_id where i.starttime < c.endt and i.endtime > c.intime""")
say('M1. new infusion columns: % of action-reliable stays with a CONTINUOUS infusion in the window')
G = {'sedative_on (propofol, midazolam, lorazepam, dexmedetomidine x2, ketamine)': (222168, 221668, 221385, 225150, 229420, 221712),
     'opioid_on (fentanyl x2, morphine, hydromorphone)': (221744, 225942, 225154, 221833), 'nmb_on (cisatracurium, rocuronium, vecuronium)': (221555, 229233, 222062),
     'sedation_on (v0.5: sedative or opioid)': (222168, 221668, 221385, 225150, 229420, 221712, 221744, 225942, 225154, 221833),
     'blood_on (RBC, plasma, platelets, cryo; any row)': (225168, 220970, 225170, 225171)}
for k, ids in G.items():
    cont = "" if 'blood' in k else "and ocd='Continuous Med'"
    r = m.execute(f"select count(distinct stay_id) from ie where itemid in {ids} {cont}").fetchone()[0]
    print(f'    {k:75s} {100*r/NR:5.1f}%')
print('    sedative and opioid together / sedative only / opioid only (stays):', m.execute("""select count(*) filter (where s and o), count(*) filter (where s and not o), count(*) filter (where o and not s) from (
   select stay_id, bool_or(itemid in (222168,221668,221385,225150,229420,221712)) s, bool_or(itemid in (221744,225942,225154,221833)) o from ie where ocd='Continuous Med' group by 1)""").fetchone())
print('    check: Continuous Med rows == 01-Drips rows:', m.execute("select count(*) filter (where ocd='Continuous Med'), count(*) filter (where ocn='01-Drips'), count(*) filter (where ocd='Continuous Med' and ocn='01-Drips') from ie").fetchone())

say('M2. oxygen flow (chartevents 223834 / 227582 / 227287): value by the O2 device charted at the same time')
m.execute("""create temp table ox as select c.stay_id, x.charttime, x.itemid, x.valuenum v, trim(x.value) val, cast(floor(date_diff('second', c.intime, x.charttime)/3600.0) as integer) h
   from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (223834,227582,227287,226732) and x.charttime>=c.intime and x.charttime<c.endt""")
table(m.execute("""select d.val device, count(*) n, round(quantile_cont(f.v,0.05),1) p5, round(median(f.v),1) p50, round(quantile_cont(f.v,0.95),1) p95, round(quantile_cont(f.v,0.999),1) p999
   from (select * from ox where itemid=223834 and v is not null) f join (select * from ox where itemid=226732) d using(stay_id, charttime) group by 1 order by 2 desc limit 14""").fetchall(), ['device at same time', 'flow records', 'p5', 'p50', 'p95', 'p99.9'], minn=(1, 10))
print('    flow records with / without a device at the same time:', m.execute("select count(*) filter (where d.stay_id is not null), count(*) filter (where d.stay_id is null) from (select * from ox where itemid=223834 and v is not null) f left join (select distinct stay_id, charttime from ox where itemid=226732) d using(stay_id, charttime)").fetchone())
print('    stays with O2 flow; stay-hours with O2 flow; values > 80 L/min; values = 0:', m.execute(f"select round(100.0*count(distinct stay_id)/{N},1), round(100.0*count(distinct stay_id::bigint*1000+h)/{HOURS},1), sum((v>80)::int), sum((v=0)::int) from ox where itemid in (223834,227582) and v is not null").fetchone())
print('    additional-cannula item 227287: records, stays, median:', m.execute("select count(*), count(distinct stay_id), median(v) from ox where itemid=227287 and v is not null").fetchone())

say('M3. location before the ICU (transfers) x surgical service x admission type')
m.execute("""create temp table pv as select c.stay_id, arg_max(t.careunit, t.intime) cu, arg_max(t.eventtype, t.intime) ev from coh c join mimiciv_hosp.transfers t on t.subject_id=c.subject_id and t.intime < c.intime and t.intime > c.intime - interval 14 day group by 1""")
m.execute("""create temp table sv as select c.stay_id, arg_max(s.curr_service, s.transfertime) svc from coh c join mimiciv_hosp.services s on s.hadm_id=c.hadm_id and s.transfertime <= c.intime + interval 1 hour group by 1""")
table(m.execute("""select case when pv.ev='ED' or pv.cu like 'Emergency Department%' then '1 emergency dept' when pv.cu='PACU' then '2 PACU' when pv.cu='Discharge Lounge' then '3 Discharge Lounge' when pv.stay_id is null then '4 no earlier row' else '5 ward / other unit' end src,
      count(*) n, round(100.0*avg((sv.svc like '%SURG%' or sv.svc='ORTHO')::int),1) surgical_service_pct, round(100.0*avg((c.admission_type in ('ELECTIVE','SURGICAL SAME DAY ADMISSION'))::int),1) elective_type_pct,
      round(100.0*avg((sv.svc='CSURG')::int),1) cardiac_surgery_pct, round(median(date_diff('minute', c.admittime, c.intime))/60.0,1) med_h_since_hosp_admit
   from coh c left join pv using(stay_id) left join sv using(stay_id) group by 1 order by 1""").fetchall(), ['previous location', 'stays', 'surgical service %', 'elective admission type %', 'cardiac surgery %', 'median h since hospital admission'])
print('    surgical flag overall (service contains SURG or = ORTHO) %, elective_surgery %:', m.execute("select round(100.0*avg((sv.svc like '%SURG%' or sv.svc='ORTHO')::int),1), round(100.0*avg(((sv.svc like '%SURG%' or sv.svc='ORTHO') and c.admission_type in ('ELECTIVE','SURGICAL SAME DAY ADMISSION'))::int),1) from coh c left join sv using(stay_id)").fetchone())

say('M4. ventilation episodes (evidence points linked when < 14 h apart and no non-invasive status in between)')
INV_MODE = ('(S) CMV','APRV','APRV/Biphasic+ApnPress','APRV/Biphasic+ApnVol','APV (cmv)','Ambient','Apnea Ventilation','CMV','CMV/ASSIST','CMV/ASSIST/AutoFlow','CMV/AutoFlow','CPAP/PPS','CPAP/PSV','CPAP/PSV+Apn TCPL','CPAP/PSV+ApnPres','CPAP/PSV+ApnVol','MMV','MMV/AutoFlow','MMV/PSV','MMV/PSV/AutoFlow','P-CMV','PCV+','PCV+/PSV','PCV+Assist','PRES/AC','PRVC/AC','PRVC/SIMV','PSV/SBT','SIMV','SIMV/AutoFlow','SIMV/PRES','SIMV/PSV','SIMV/PSV/AutoFlow','SIMV/VOL','SYNCHRON MASTER','SYNCHRON SLAVE','VOL/AC')
INV_HAM = ('APRV','APV (cmv)','Ambient','(S) CMV','P-CMV','SIMV','APV (simv)','P-SIMV','VS','ASV')
m.execute(f"""create temp table vr as select c.stay_id, date_diff('second', c.intime, x.charttime)/60.0 o,
      max(case when (x.itemid=226732 and trim(x.value)='Endotracheal tube') or (x.itemid=223849 and x.value in {INV_MODE}) or (x.itemid=229314 and x.value in {INV_HAM}) then 1
               when x.itemid=226732 and trim(x.value) in ('None','Nasal cannula','Face tent','Aerosol-cool','Non-rebreather','Venti mask','Medium conc mask','Oxymizer','High flow neb','Ultrasonic neb','Vapomist','Trach mask','Tracheostomy tube','T-piece','High flow nasal cannula','Bipap mask','CPAP mask') then 0
               when x.itemid=229314 and x.value in ('DuoPaP','NIV','NIV-ST') then 0 end) inv
   from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (226732,223849,229314) and x.value is not null and x.charttime>=c.intime and x.charttime<c.endt group by 1,2""")
def episodes(con, tbl, key, n_stays, hours):
    r = con.execute(f"""with e as (select {key} k, o, inv, lead(o) over (partition by {key} order by o) o2, lead(inv) over (partition by {key} order by o) inv2 from {tbl} where inv is not null),
         s as (select k, sum(case when inv=1 and inv2=1 and o2-o < 840 then o2-o else 0 end) linked, count(*) filter (where inv=1) pts from e group by 1 having count(*) filter (where inv=1) > 0)
       select count(*), round(median(greatest(linked,60))/60.0,1), round(quantile_cont(greatest(linked,60),0.25)/60.0,1), round(quantile_cont(greatest(linked,60),0.75)/60.0,1), round(sum(greatest(linked,60))/60.0), count(*) filter (where linked=0) from s""").fetchone()
    print(f'    stays with invasive ventilation {r[0]:,} ({100*r[0]/n_stays:.1f}%); ventilated hours per ventilated stay: median {r[1]} (IQR {r[2]}-{r[3]}); share of all stay-hours {100*r[4]/hours:.1f}%; stays with isolated evidence only {r[5]:,}')
episodes(m, 'vr', 'stay_id', N, HOURS)
print('    gap between consecutive invasive records, hours (p50, p90, p99, p99.9):', m.execute("select round(median(g)/60,1), round(quantile_cont(g,0.9)/60,1), round(quantile_cont(g,0.99)/60,1), round(quantile_cont(g,0.999)/60,1) from (select o - lag(o) over (partition by stay_id order by o) g from vr where inv=1) where g is not null").fetchone())

say('M5. renal replacement: stays with any evidence (chart active items or procedure) %')
ACT = (226499, 224154, 225183, 227438, 224191, 225806, 225807, 228004, 228005, 228006, 224144, 224145, 224153, 226457)
print('   ', m.execute(f"""select round(100.0*count(*)/{N},2) from (select distinct c.stay_id from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where (x.itemid in {ACT} or (x.itemid=225965 and x.value='In use')) and x.value is not null and x.charttime>=c.intime and x.charttime<c.endt
     union select distinct c.stay_id from coh c join mimiciv_icu.procedureevents p on p.stay_id=c.stay_id where p.itemid in (225441,225802,225803,225805,225809,225955) and p.starttime<c.endt and p.endtime>c.intime)""").fetchone())

e = connect('eicu_v2.duckdb')
say('eICU cohort'); NE = eicu_cohort(e, verbose=False)
HE = e.execute("select sum(ceil(least(los_h,168))) from coh").fetchone()[0]
say('E1. oxygen flow candidates: nursecharting "O2 L/%" and respiratorycharting "LPM O2"')
table(e.execute("""select case when x<=0 then '0' when x<=6 then '0-6' when x<=15 then '6-15' when x<21 then '15-21' when x<=60 then '21-60' when x<=100 then '60-100' else '>100' end band, count(*) n, count(distinct c.hospitalid) nh
   from coh c join (select patientunitstayid, try_cast(nursingchartvalue as double) x, nursingchartoffset o from eicu.nursecharting where nursingchartcelltypevallabel='O2 L/%') n on n.patientunitstayid=c.patientunitstayid and n.o>=0 and n.o<c.endm
   where x is not null group by 1 order by min(x)""").fetchall(), ['"O2 L/%" value band', 'rows', 'hospitals'])
table(e.execute("""select lower(d.v) device, count(*) n, round(quantile_cont(n.x,0.05),1), round(median(n.x),1), round(quantile_cont(n.x,0.95),1) from
   (select patientunitstayid p, nursingchartoffset o, try_cast(nursingchartvalue as double) x from eicu.nursecharting where nursingchartcelltypevallabel='O2 L/%') n
   join (select patientunitstayid p, nursingchartoffset o, nursingchartvalue v from eicu.nursecharting where nursingchartcelltypevallabel='O2 Admin Device') d using(p,o) join coh c on c.patientunitstayid=n.p
   where n.x is not null group by 1 order by 2 desc limit 12""").fetchall(), ['"O2 L/%" by device at same time', 'rows', 'p5', 'p50', 'p95'], minn=(1, 10))
table(e.execute("""select case when x<=0 then '0' when x<=6 then '0-6' when x<=15 then '6-15' when x<=60 then '15-60' when x<=100 then '60-100' else '>100' end band, count(*) n, count(distinct c.hospitalid) nh
   from coh c join (select patientunitstayid, try_cast(respchartvalue as double) x, respchartoffset o from eicu.respiratorycharting where respchartvaluelabel='LPM O2') r on r.patientunitstayid=c.patientunitstayid and r.o>=0 and r.o<c.endm
   where x is not null group by 1 order by min(x)""").fetchall(), ['"LPM O2" value band', 'rows', 'hospitals'])
print('    stays with LPM O2 / with O2 L/% / with either (% of cohort); hospitals with either:', e.execute(f"""select round(100.0*count(*) filter (where a)/{NE},1), round(100.0*count(*) filter (where b)/{NE},1), round(100.0*count(*) filter (where a or b)/{NE},1), count(distinct case when a or b then hospitalid end) from (
   select c.patientunitstayid, c.hospitalid, exists(select 1 from eicu.respiratorycharting r where r.patientunitstayid=c.patientunitstayid and r.respchartvaluelabel='LPM O2' and r.respchartoffset>=0 and r.respchartoffset<c.endm) a,
     exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel='O2 L/%' and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm) b from coh c)""").fetchone())

say('E2. infusions for the new columns: stays and hospitals (denominator: stays in infusion-reliable hospitals)')
e.execute("""create temp table hrel as select c.hospitalid, avg((x.patientunitstayid is not null)::int) >= 0.2 ok from coh c left join (select distinct i.patientunitstayid from eicu.infusiondrug i) x using(patientunitstayid) group by 1""")
NRE = e.execute("select count(*) from coh join hrel using(hospitalid) where ok").fetchone()[0]
for k, pat in {'sedative_on': 'propofol|diprivan|midazolam|versed|lorazepam|ativan|dexmedetomidine|precedex|ketamine', 'opioid_on': 'fentanyl|sublimaze|morphine|hydromorphone|dilaudid|remifentanil', 'nmb_on': 'cisatracurium|nimbex|atracurium|vecuronium|rocuronium|zemuron|pancuronium'}.items():
    r = e.execute(f"""select count(distinct i.patientunitstayid), count(distinct c.hospitalid) from coh c join hrel using(hospitalid) join eicu.infusiondrug i on i.patientunitstayid=c.patientunitstayid and i.infusionoffset>=0 and i.infusionoffset<c.endm
        where ok and regexp_matches(lower(i.drugname),'{pat}') and coalesce(try_cast(i.drugrate as double),1) > 0""").fetchone()
    print(f'    {k:12s} stays {r[0]:>6,} ({100*r[0]/NRE:4.1f}%)  hospitals {r[1]}')
    table(e.execute(f"""select i.drugname, count(*) n, count(distinct c.hospitalid) from coh c join eicu.infusiondrug i on i.patientunitstayid=c.patientunitstayid and i.infusionoffset>=0 and i.infusionoffset<c.endm where regexp_matches(lower(i.drugname),'{pat}') group by 1 order by 2 desc limit 6""").fetchall(), minn=(1, 10))

say('E3. ventilation episodes with the v0.5 evidence rule')
e.execute("""create temp table vr as
   select c.patientunitstayid p, r.respchartoffset o, 1 inv, 'resp' src from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm
     where (r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate') and try_cast(r.respchartvalue as double) > 0) or (r.respchartvaluelabel='RT Vent On/Off' and r.respchartvalue in ('Start','Continued')) or (r.respchartvaluelabel='O2 Device' and r.respchartvalue in ('Ventilator','ETT'))
   union all select c.patientunitstayid, r.respchartoffset, 0, 'resp' from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm
     where (r.respchartvaluelabel='RT Vent On/Off' and r.respchartvalue in ('Off','Suspended')) or (r.respchartvaluelabel='O2 Device' and r.respchartvalue not in ('Ventilator','ETT','Other (Comment)'))
   union all select c.patientunitstayid, n.nursingchartoffset, case when lower(trim(n.nursingchartvalue)) in ('ventilator','vent') then 1 else 0 end, 'nurse' from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm
     where n.nursingchartcelltypevallabel='O2 Admin Device' and lower(trim(n.nursingchartvalue)) not in ('other','')
   union all select c.patientunitstayid, t.treatmentoffset, 1, 'treatment' from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm
     where t.treatmentstring like 'pulmonary|ventilation and oxygenation|mechanical ventilation%' and t.treatmentstring not like '%non-invasive%'
   union all select c.patientunitstayid, t.treatmentoffset, 0, 'treatment' from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm
     where t.treatmentstring like 'pulmonary|ventilation and oxygenation|non-invasive ventilation%'
   union all select c.patientunitstayid, g.cplitemoffset, case when g.cplitemvalue like 'Ventilated -%' then 1 else 0 end, 'careplan' from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid and g.cplitemoffset>=0 and g.cplitemoffset<c.endm
     where g.cplgroup='Ventilation' and (g.cplitemvalue like 'Ventilated -%' or g.cplitemvalue like 'Spontaneous -%' or g.cplitemvalue='Non-invasive ventilation')""")
print('    evidence rows by source (invasive / end markers):', e.execute("select src, count(*) filter (where inv=1), count(*) filter (where inv=0), count(distinct p) filter (where inv=1) from vr group by 1 order by 1").fetchall())
print('  all sources:'); episodes(e, 'vr', 'p', NE, HE)
for srcs in ["('resp','nurse')", "('resp','nurse','treatment')", "('careplan')", "('treatment')"]:
    e.execute(f"create or replace temp table vr2 as select * from vr where src in {srcs}")
    print(f'  sources {srcs}:'); episodes(e, 'vr2', 'p', NE, HE)
print('    same stay-hour holds both an invasive record and an end marker (stay-hours):', e.execute("select count(*) from (select p, cast(floor(o/60.0) as integer) h from vr group by 1,2 having bool_or(inv=1) and bool_or(inv=0))").fetchone()[0])
print('    gap between consecutive invasive records, hours (p50, p90, p99), by source:', e.execute("select src, round(median(g)/60,1), round(quantile_cont(g,0.9)/60,1), round(quantile_cont(g,0.99)/60,1) from (select src, o - lag(o) over (partition by p, src order by o) g from vr where inv=1) where g>0 group by 1 order by 1").fetchall())

say('E4. renal replacement with the v0.5 rule: treatment whitelist + Dialysis (ml) intake/output rows')
e.execute("""create temp table rr as select c.patientunitstayid p, c.hospitalid, t.treatmentoffset o, 'treatment' src from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm
     where t.treatmentstring like 'renal|dialysis|hemodialysis%' or t.treatmentstring like 'renal|dialysis|C V V H%' or t.treatmentstring like 'renal|dialysis|peritoneal dialysis%' or t.treatmentstring like 'renal|dialysis|SLED%' or t.treatmentstring like 'renal|dialysis|ultrafiltration%'
   union all select c.patientunitstayid, c.hospitalid, x.intakeoutputoffset, 'io' from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
     where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Dialysis (ml)|%'""")
print('    stays: treatment / I&O / either (% of cohort); hospitals:', e.execute(f"select round(100.0*count(distinct case when src='treatment' then p end)/{NE},2), round(100.0*count(distinct case when src='io' then p end)/{NE},2), round(100.0*count(distinct p)/{NE},2), count(distinct hospitalid) from rr").fetchone())
print('    all treatment strings under renal|dialysis (string, stays):'); table(e.execute("select t.treatmentstring, count(distinct c.patientunitstayid) n from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid where t.treatmentstring like 'renal|dialysis|%' group by 1 order by 2 desc limit 20").fetchall(), minn=(1, 10))
print('    gap between consecutive evidence records, hours (p50, p90, p99):', e.execute("select round(median(g)/60,1), round(quantile_cont(g,0.9)/60,1), round(quantile_cont(g,0.99)/60,1) from (select o - lag(o) over (partition by p order by o) g from rr) where g>0").fetchone())

say('E5. IV fluids: label whitelist on the intake side')
FL = r"^(ns|nss|normal saline|0\.9|sodium chloride|nacl|lr|lactated|ringer|d5|d10|dextrose|1/2 ?ns|0\.45|plasma-?lyte|normosol|isolyte|albumin|hespan|hetastarch|crystalloid|colloid|ivf|iv fluid|bolus|volume \(ml\)-(0\.9|0\.45|sodium chloride|lactated|dextrose|plasma|albumin))"
EX = r"total|flush|p\.o\.|oral|enteral|tube|tpn|ppn|lipid|blood|prbc|ffp|platelet|med|propofol|fentanyl|norepi|insulin|heparin|kcl 20|with kcl|potassium"
e.execute(f"""create temp table fl as select c.patientunitstayid p, c.hospitalid, c.los_h, x.celllabel, x.cellvaluenumeric v, x.intakeoutputoffset o from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
   where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' and regexp_matches(lower(trim(x.celllabel)), '{FL}') and not regexp_matches(lower(x.celllabel), '{EX}') and x.cellvaluenumeric>0 and x.cellvaluenumeric<=5000""")
print('    stays with a whitelisted fluid row (%), hospitals, distinct labels:', e.execute(f"select round(100.0*count(distinct p)/{NE},1), count(distinct hospitalid), count(distinct celllabel) from fl").fetchone())
print('    first-24h total among stays >= 24 h with any row (median, p25, p75 mL; n):', e.execute("select round(median(s)), round(quantile_cont(s,0.25)), round(quantile_cont(s,0.75)), count(*) from (select p, sum(v) s from fl where los_h>=24 and o<1440 group by 1)").fetchone())
print('    per hospital: share of stays with a fluid row (hospitals by band 0 / <20% / 20-60% / >=60%):', e.execute("""select count(*) filter (where s=0), count(*) filter (where s>0 and s<0.2), count(*) filter (where s>=0.2 and s<0.6), count(*) filter (where s>=0.6) from (select c.hospitalid, avg((f.p is not null)::int) s from coh c left join (select distinct p from fl) f on f.p=c.patientunitstayid group by 1)""").fetchone())
print('    top whitelisted labels:'); table(e.execute("select celllabel, count(*) n, count(distinct hospitalid) from fl group by 1 order by 2 desc limit 12").fetchall(), minn=(1, 10))

say('E6. blood products: intake labels and treatment strings')
table(e.execute("""select x.celllabel, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
   where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' and regexp_matches(lower(x.cellpath),'blood|prbc|rbc|ffp|plasma|platelet|cryo') and not regexp_matches(lower(x.celllabel),'plasma-?lyte') group by 1 order by 2 desc limit 12""").fetchall(), ['intake label', 'rows', 'stays', 'hospitals'], minn=(1, 10))
print('    stays with a blood-product intake row / a transfusion treatment string / either (% of cohort):', e.execute(f"""select round(100.0*count(*) filter (where a)/{NE},1), round(100.0*count(*) filter (where b)/{NE},1), round(100.0*count(*) filter (where a or b)/{NE},1) from (select c.patientunitstayid,
   exists(select 1 from eicu.intakeoutput x where x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm and x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' and regexp_matches(lower(x.cellpath),'prbc|rbc|ffp|fresh frozen|platelet|cryo|blood product')) a,
   exists(select 1 from eicu.treatment t where t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm and regexp_matches(lower(t.treatmentstring),'blood product administration|transfusion')) b from coh c)""").fetchone())
print('    transfusion treatment strings (top):'); table(e.execute("select t.treatmentstring, count(distinct c.patientunitstayid) n from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid where regexp_matches(lower(t.treatmentstring),'blood product administration|transfusion') group by 1 order by 2 desc limit 8").fetchall(), minn=(1, 10))

say('E7. medication route normalisation (all non-cancelled orders in the cohort)')
table(e.execute("""select case when regexp_matches(lower(trim(routeadmin)),'^(iv|ivp|ivpb|intraven|iv push|iv piggyback|inj|intravenous|iv drip|iv infusion|iv-)') or regexp_matches(lower(routeadmin),'intraven|ivpb|iv push') then 'IV'
        when regexp_matches(lower(trim(routeadmin)),'^(po|oral|ng|og|per tube|peg|g tube|gt|feeding|by mouth|j tube|dobhoff|enteral|pt|ngt)') or regexp_matches(lower(routeadmin),'oral|tube|mouth') then 'enteral'
        when regexp_matches(lower(routeadmin),'subq|subcut|sc$|sq') then 'subcutaneous' when regexp_matches(lower(routeadmin),'topical|tp|ophth|eye|otic|ear|nasal|inhal|neb|rectal|pr$|vaginal|transderm|patch|mouth/throat') then 'local' when coalesce(trim(routeadmin),'')='' then '(empty)' else 'other' end cls,
      count(*) n, round(100.0*count(*)/sum(count(*)) over (),1) pct from coh c join eicu.medication x on x.patientunitstayid=c.patientunitstayid where x.drugordercancelled is distinct from true group by 1 order by 2 desc""").fetchall(), ['route class', 'orders', '%'])
print('    most frequent raw routes left in "other":', e.execute("""select routeadmin, count(*) from coh c join eicu.medication x on x.patientunitstayid=c.patientunitstayid where x.drugordercancelled is distinct from true
   and not regexp_matches(lower(routeadmin),'intraven|ivpb|iv push|oral|tube|mouth|subq|subcut|sq|topical|tp|ophth|eye|otic|ear|nasal|inhal|neb|rectal|vaginal|transderm|patch') and not regexp_matches(lower(trim(routeadmin)),'^(iv|ivp|inj|po|ng|og|peg|gt|sc|pr|pt)') and coalesce(trim(routeadmin),'')<>'' group by 1 order by 2 desc limit 12""").fetchall())
say('done')
