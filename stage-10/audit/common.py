from pathlib import Path
import duckdb, tempfile, time

ROOT = Path.home() / '数据库' / '重症数据库'
T0 = time.time()
ICU_UNITS = ('Medical Intensive Care Unit (MICU)', 'Medical/Surgical Intensive Care Unit (MICU/SICU)',
             'Cardiac Vascular Intensive Care Unit (CVICU)', 'Surgical Intensive Care Unit (SICU)',
             'Coronary Care Unit (CCU)', 'Trauma SICU (TSICU)', 'Neuro Surgical Intensive Care Unit (Neuro SICU)',
             'Intensive Care Unit (ICU)')

def connect(rel):
    return duckdb.connect(str(ROOT / rel), read_only=True, config={'temp_directory': tempfile.mkdtemp(prefix='icuwm-audit-')})

def say(msg):
    print(f'\n[{time.time()-T0:5.0f}s] {msg}', flush=True)

def table(rows, header=None, minn=None):
    if header: print('    ' + ' | '.join(header))
    for r in rows:
        if minn and r[minn[0]] is not None and r[minn[0]] < minn[1]:
            continue
        print('    ' + ' | '.join('' if v is None else (f'{v:.3g}' if isinstance(v, float) else str(v)) for v in r))

def mimic_cohort(con, verbose=True):
    steps = []
    con.execute("""create temp table s0 as select i.subject_id, i.hadm_id, i.stay_id, i.first_careunit, i.last_careunit, i.intime, i.outtime, i.los,
          p.gender, p.anchor_year_group era, p.anchor_age,
          p.anchor_age + date_diff('year', make_timestamp(p.anchor_year,1,1,0,0,0), i.intime) age
        from mimiciv_icu.icustays i join mimiciv_hosp.patients p on p.subject_id=i.subject_id""")
    steps.append(('all icustays', 's0'))
    con.execute('create temp table icu_units(u varchar)'); con.executemany('insert into icu_units values (?)', [(u,) for u in ICU_UNITS])
    con.execute('create temp table s1 as select * from s0 where first_careunit in (select u from icu_units)'); steps.append(('true ICU first_careunit', 's1'))
    con.execute('create temp table s2 as select * from s1 where age >= 18'); steps.append(('adult', 's2'))
    con.execute("""create temp table s3 as select * exclude(rn) from (select *, row_number() over (partition by subject_id order by intime, outtime nulls last, stay_id) rn from s2) where rn=1""")
    steps.append(('first true-ICU stay per patient', 's3'))
    con.execute('create temp table s4 as select * from s3 where outtime is not null and outtime > intime'); steps.append(('has valid outtime', 's4'))
    con.execute("""create temp table s5 as select s.*, a.admittime, a.dischtime, a.deathtime, a.hospital_expire_flag, a.admission_type, a.admission_location, a.discharge_location, a.race,
          date_diff('minute', s.intime, s.outtime)/60.0 los_h,
          least(s.outtime, s.intime + interval 168 hour) endt,
          (a.deathtime is not null and a.deathtime >= s.intime and a.deathtime <= s.outtime + interval 1 hour) icu_death
        from s4 s join mimiciv_hosp.admissions a on a.hadm_id=s.hadm_id
        where a.deathtime is null or a.deathtime >= s.intime""")
    steps.append(('death not before ICU admission', 's5'))
    con.execute("""create temp table coh as select c.* from s5 c
        where exists(select 1 from mimiciv_icu.chartevents x where x.stay_id=c.stay_id and x.itemid=220045 and x.valuenum is not null and x.charttime>=c.intime and x.charttime<least(c.outtime, c.intime+interval 24 hour))
          and exists(select 1 from mimiciv_icu.chartevents x where x.stay_id=c.stay_id and x.itemid in (220050,220051,220052,225309,225310,225312,220179,220180,220181) and x.valuenum is not null and x.charttime>=c.intime and x.charttime<least(c.outtime, c.intime+interval 24 hour))""")
    steps.append(('heart rate and blood pressure in first 24 h', 'coh'))
    if verbose:
        for label, t in steps:
            n, p, st = con.execute(f'select count(*), count(distinct subject_id), count(distinct stay_id) from {t}').fetchone()
            print(f'    {label:36s} rows {n:>7,}  patients {p:>7,}  stays {st:>7,}')
    n, k = con.execute('select count(*), count(distinct subject_id) from coh').fetchone(); assert n == k
    return n

def eicu_cohort(con, verbose=True):
    out = []
    con.execute("""create temp table p0 as select *, case when age='> 89' then 90 else try_cast(nullif(trim(age),'') as integer) end age_y from eicu.patient""")
    out.append(('all unit stays', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from p0').fetchone()))
    con.execute("""create temp table h1 as select * exclude(rn, n_tie) from (
          select *, row_number() over (partition by patienthealthsystemstayid order by unitvisitnumber, hospitaladmitoffset desc) rn,
                 count(*) over (partition by patienthealthsystemstayid, unitvisitnumber, hospitaladmitoffset) n_tie from p0) where rn=1 and n_tie=1""")
    out.append(('first ICU segment per hospital stay', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from h1').fetchone()))
    ORD = "hospitaldischargeyear, (hospitaldischargestatus='Expired')::int, age_y nulls last, md5('20261109-' || patienthealthsystemstayid::varchar)"
    KEY = "(hospitaldischargestatus='Expired')::int * 1000 + coalesce(age_y, 999)"
    con.execute(f"""create temp table h2 as select * exclude(rn, k1, k2, y2), (k2 is null or y2 > hospitaldischargeyear or k2 > k1) first_stay_certain from (
          select *, {KEY} k1, lead({KEY}) over (partition by uniquepid order by {ORD}) k2, lead(hospitaldischargeyear) over (partition by uniquepid order by {ORD}) y2,
                 row_number() over (partition by uniquepid order by {ORD}) rn from h1) where rn=1""")
    out.append(('one hospital stay per patient', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from h2').fetchone()))
    con.execute("create temp table h3 as select * from h2 where unitstaytype='admit'"); out.append(("unitstaytype = 'admit'", con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from h3').fetchone()))
    con.execute("create temp table h4 as select * from h3 where age_y >= 18"); out.append(('age known and >= 18', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from h4').fetchone()))
    con.execute("""create temp table h5 as select *, unitdischargeoffset/60.0 los_h, least(unitdischargeoffset, 10080) endm,
          case unitdischargestatus when 'Expired' then 1 when 'Alive' then 0 end icu_death,
          case hospitaldischargestatus when 'Expired' then 1 when 'Alive' then 0 end hosp_death from h4 where unitdischargeoffset > 0""")
    out.append(('unitdischargeoffset > 0', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from h5').fetchone()))
    con.execute("""create temp table coh as select c.* from h5 c where
        (exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and v.heartrate is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
         or exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel='Heart Rate' and n.nursingchartoffset>=0 and n.nursingchartoffset<least(c.unitdischargeoffset,1440)))
        and (exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and coalesce(v.systemicmean, v.systemicsystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
         or exists(select 1 from eicu.vitalaperiodic v where v.patientunitstayid=c.patientunitstayid and coalesce(v.noninvasivemean, v.noninvasivesystolic) is not null and v.observationoffset>=0 and v.observationoffset<least(c.unitdischargeoffset,1440))
         or exists(select 1 from eicu.nursecharting n where n.patientunitstayid=c.patientunitstayid and n.nursingchartcelltypevallabel in ('Non-Invasive BP','Invasive BP') and n.nursingchartoffset>=0 and n.nursingchartoffset<least(c.unitdischargeoffset,1440)))""")
    out.append(('heart rate and blood pressure in first 24 h', con.execute('select count(*), count(distinct uniquepid), count(distinct patienthealthsystemstayid) from coh').fetchone()))
    if verbose:
        for label, (n, p, h) in out: print(f'    {label:36s} unit stays {n:>7,}  patients {p:>7,}  hospital stays {h:>7,}')
    n, k = con.execute('select count(*), count(distinct uniquepid) from coh').fetchone(); assert n == k
    return n
