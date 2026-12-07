from common import *
import re
e = connect('eicu_v2.duckdb')
say('cohort'); N = eicu_cohort(e, verbose=False)
HOURS, NH = e.execute("select sum(ceil(least(los_h,168))), count(distinct hospitalid) from coh").fetchone()
print(f'    cohort {N:,} stays; {HOURS:,.0f} stay-hours in window; {NH} hospitals')
KEY = "c.patientunitstayid::bigint*1000 + cast(floor({ofs}/60.0) as integer)"

def numline(name, expr, frm, lo, hi, ofs, extra=''):
    r = e.execute(f"""select count({expr}), count(distinct case when {expr} is not null then c.patientunitstayid end), count(distinct case when {expr} is not null then {KEY.format(ofs=ofs)} end),
          count(distinct case when {expr} is not null then c.hospitalid end), 100.0*avg((({expr}) < {lo})::int), 100.0*avg((({expr}) > {hi})::int),
          quantile_cont({expr},0.001), quantile_cont({expr},0.01), median({expr}), quantile_cont({expr},0.99), quantile_cont({expr},0.999) {extra} from {frm}""").fetchone()
    if not r[0]: print(f'    {name:26s} | no rows'); return
    q = ' '.join(f'{x:.4g}' for x in r[6:11])
    print(f'    {name:26s} | {r[0]:>10,} | {100*r[1]/N:5.1f} | {100*r[2]/HOURS:5.1f} | {r[3]:>3} | {r[4] or 0:5.2f} | {r[5] or 0:5.2f} | {q}' + (' | ' + ' '.join(str(x) for x in r[11:]) if len(r) > 11 else ''))

HDR = 'source | rows | stays% | stay-hours% | hospitals | <lo% | >hi% | p0.1 p1 p50 p99 p99.9'
say('vitalperiodic (monitor, 5-min medians): ' + HDR)
VP = "coh c join eicu.vitalperiodic v on v.patientunitstayid=c.patientunitstayid and v.observationoffset>=0 and v.observationoffset<c.endm"
for name, col, lo, hi in [('heartrate', 'v.heartrate', 20, 250), ('respiration', 'v.respiration', 3, 70), ('sao2', 'v.sao2', 50, 100), ('temperature', 'v.temperature', 30, 43),
                          ('systemicsystolic', 'v.systemicsystolic', 40, 300), ('systemicdiastolic', 'v.systemicdiastolic', 10, 200), ('systemicmean', 'v.systemicmean', 20, 250)]:
    numline(name, col, VP, lo, hi, 'v.observationoffset')
print('    temperature rows by band:', e.execute(f"select count(*) filter (where v.temperature<25), count(*) filter (where v.temperature between 25 and 45), count(*) filter (where v.temperature>45 and v.temperature<80), count(*) filter (where v.temperature between 80 and 115), count(*) filter (where v.temperature>115) from {VP}").fetchone(), '(<25, 25-45, 45-80, 80-115, >115)')
say('vitalaperiodic (non-invasive BP): ' + HDR)
VA = "coh c join eicu.vitalaperiodic v on v.patientunitstayid=c.patientunitstayid and v.observationoffset>=0 and v.observationoffset<c.endm"
for name, col, lo, hi in [('noninvasivesystolic', 'v.noninvasivesystolic', 40, 300), ('noninvasivediastolic', 'v.noninvasivediastolic', 10, 200), ('noninvasivemean', 'v.noninvasivemean', 20, 250)]:
    numline(name, col, VA, lo, hi, 'v.observationoffset')
print('    hours with both invasive and non-invasive mean; median(inv - nin), p5, p95:', e.execute(f"""with a as (select c.patientunitstayid p, cast(floor(v.observationoffset/60.0) as integer) h, median(v.systemicmean) x from {VP} where v.systemicmean between 20 and 250 group by 1,2),
   b as (select c.patientunitstayid p, cast(floor(v.observationoffset/60.0) as integer) h, median(v.noninvasivemean) y from {VA} where v.noninvasivemean between 20 and 250 group by 1,2)
   select count(*), round(median(x-y),1), round(quantile_cont(x-y,0.05),1), round(quantile_cont(x-y,0.95),1) from a join b using(p,h)""").fetchone())

say('nursecharting dictionary: label / value-name pairs (rows, stays, hospitals) top 70 in the cohort window')
table(e.execute("""select n.nursingchartcelltypevallabel, n.nursingchartcelltypevalname, count(*) n, count(distinct c.patientunitstayid) ns, count(distinct c.hospitalid) nh
   from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm group by 1,2 order by 3 desc limit 70""").fetchall(), minn=(2, 10))
e.execute("""create temp table nc as select c.patientunitstayid, c.hospitalid, n.nursingchartcelltypevallabel lab, n.nursingchartcelltypevalname nam, n.nursingchartvalue val,
      n.nursingchartoffset ofs, n.nursingchartentryoffset - n.nursingchartoffset delay
   from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm
   where n.nursingchartcelltypevallabel in ('Temperature','Glasgow coma score','Score (Glasgow Coma Scale)','RASS','Sedation Scale/Score/Goal','SEDATION SCORE','Heart Rate','Respiratory Rate',
        'O2 Saturation','Non-Invasive BP','Invasive BP','O2 L/%','O2 Admin Device')""")
say('nursecharting numeric items: ' + HDR + ' | non-numeric% | entry delay min p50/p90')
NCF = "(select c.patientunitstayid, c.hospitalid, nc.ofs, try_cast(nc.val as double) x, nc.val, nc.delay from nc join coh c using(patientunitstayid) where {w}) v join coh c using(patientunitstayid)"
for name, w, lo, hi in [('Temperature (C)', "lab='Temperature' and nam='Temperature (C)'", 30, 43), ('Temperature (F) as C', "lab='Temperature' and nam='Temperature (F)'", 30, 43),
                        ('GCS Total', "lab='Glasgow coma score' and nam='GCS Total'", 3, 15), ('GCS Eyes', "lab='Glasgow coma score' and nam='Eyes'", 1, 4),
                        ('GCS Verbal', "lab='Glasgow coma score' and nam='Verbal'", 1, 5), ('GCS Motor', "lab='Glasgow coma score' and nam='Motor'", 1, 6),
                        ('Score (GCS) Value', "lab='Score (Glasgow Coma Scale)'", 3, 15), ('RASS label', "lab='RASS'", -5, 4), ('Sedation Score', "lab='Sedation Scale/Score/Goal' and nam='Sedation Score'", -5, 4),
                        ('Heart Rate', "lab='Heart Rate'", 20, 250), ('Respiratory Rate', "lab='Respiratory Rate'", 3, 70), ('O2 Saturation', "lab='O2 Saturation'", 50, 100),
                        ('NIBP Systolic', "lab='Non-Invasive BP' and nam='Non-Invasive BP Systolic'", 40, 300), ('NIBP Mean', "lab='Non-Invasive BP' and nam='Non-Invasive BP Mean'", 20, 250),
                        ('IBP Systolic', "lab='Invasive BP' and nam='Invasive BP Systolic'", 40, 300), ('IBP Mean', "lab='Invasive BP' and nam='Invasive BP Mean'", 20, 250),
                        ('O2 L/%', "lab='O2 L/%'", 0, 100)]:
    expr = '(v.x-32)*5/9' if 'as C' in name else 'v.x'
    numline(name, expr, NCF.format(w=w), lo, hi, 'v.ofs', extra=", round(100.0*avg((v.x is null)::int),1), round(median(v.delay)), round(quantile_cont(v.delay,0.9))")
say('GCS Total: non-numeric text values (value, rows)'); table(e.execute("select val, count(*) n from nc where lab='Glasgow coma score' and nam='GCS Total' and try_cast(val as double) is null group by 1 order by 2 desc limit 8").fetchall(), minn=(1, 10))
say('Sedation scale names in the cohort window (scale, rows, stays, hospitals)'); table(e.execute("select lower(val), count(*) n, count(distinct patientunitstayid), count(distinct hospitalid) from nc where lab='Sedation Scale/Score/Goal' and nam='Sedation Scale' group by 1 order by 2 desc limit 8").fetchall(), minn=(1, 10))
say('O2 Admin Device values (value, rows, stays)'); table(e.execute("select lower(val), count(*) n, count(distinct patientunitstayid) from nc where lab='O2 Admin Device' group by 1 order by 2 desc limit 25").fetchall(), minn=(1, 10))
say('monitor vs nurse-charted coverage (stays%): heart rate, respiration, SpO2')
for mon, lab in [('heartrate', 'Heart Rate'), ('respiration', 'Respiratory Rate'), ('sao2', 'O2 Saturation')]:
    r = e.execute(f"""select count(*) filter (where a and b), count(*) filter (where a and not b), count(*) filter (where b and not a), count(*) filter (where not a and not b) from (
        select c.patientunitstayid, exists(select 1 from eicu.vitalperiodic v where v.patientunitstayid=c.patientunitstayid and v.{mon} is not null and v.observationoffset>=0 and v.observationoffset<c.endm) a,
               exists(select 1 from nc where nc.patientunitstayid=c.patientunitstayid and nc.lab='{lab}') b from coh c)""").fetchone()
    print(f'    {mon:12s} both {r[0]:,}; monitor only {r[1]:,}; nurse only {r[2]:,}; neither {r[3]:,}')

say('lab: labname | rows | stays% | hospitals | no numeric% | pre-ICU% | <lo% | >hi% | p0.1 p1 p50 p99 p99.9 | units | revision delay min p50/p90/p99')
LB = [('lactate', 'lactate', 1, 0.1, 30), ('creatinine', 'creat', 1, 0.1, 25), ('BUN', 'bun', 1, 1, 300), ('sodium', 'na', 1, 100, 190), ('potassium', 'k', 1, 1.5, 10), ('chloride', 'cl', 1, 60, 150),
      ('bicarbonate', 'hco3', 1, 2, 60), ('HCO3', 'hco3', 1, 2, 60), ('glucose', 'glucose', 1, 20, 1500), ('bedside glucose', 'glucose', 1, 20, 1500), ('Hgb', 'hgb', 1, 2, 25),
      ('WBC x 1000', 'wbc', 1, 0.1, 200), ('platelets x 1000', 'plt', 1, 1, 2000), ('PT - INR', 'inr', 1, 0.5, 20), ('total bilirubin', 'bili', 1, 0.1, 70), ('albumin', 'alb', 1, 0.5, 7),
      ('magnesium', 'mg', 1, 0.3, 10), ('phosphate', 'phos', 1, 0.3, 20), ('AST (SGOT)', 'ast', 1, 1, 20000), ('ALT (SGPT)', 'alt', 1, 1, 20000), ('pH', 'ph', 1, 6.5, 8.0),
      ('paO2', 'pao2', 1, 20, 700), ('paCO2', 'paco2', 1, 5, 200), ('Base Excess', 'be', 1, -40, 40), ('Base Deficit', 'be', -1, -40, 40), ('ionized calcium', 'ica', 1/4.008, 0.3, 3), ('FiO2', 'fio2(lab)', 1, 21, 100)]
e.execute("""create temp table lb as select c.patientunitstayid, c.hospitalid, l.labname, l.labresult x, l.labresulttext txt, l.labmeasurenamesystem uom, l.labresultoffset ofs, l.labresultrevisedoffset - l.labresultoffset delay
   from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset >= -360 and l.labresultoffset < c.endm where l.labname in (%s)""" % ','.join("'" + n[0].replace("'", "''") + "'" for n in LB))
for name, var, f, lo, hi in LB:
    r = e.execute(f"""select count(*), count(distinct patientunitstayid), count(distinct hospitalid), 100.0*avg((x is null)::int), 100.0*avg((ofs<0)::int), 100.0*avg((x*{f} < {lo})::int), 100.0*avg((x*{f} > {hi})::int),
          quantile_cont(x*{f},0.001), quantile_cont(x*{f},0.01), median(x*{f}), quantile_cont(x*{f},0.99), quantile_cont(x*{f},0.999), median(delay), quantile_cont(delay,0.9), quantile_cont(delay,0.99) from lb where labname=?""", [name]).fetchone()
    if not r[0]: print(f'    {name:18s} | no rows'); continue
    units = e.execute("select coalesce(uom,'(null)'), count(*) from lb where labname=? group by 1 order by 2 desc limit 3", [name]).fetchall()
    q = ' '.join(f'{x:.4g}' for x in r[7:12])
    print(f'    {name:18s}->{var:9s} | {r[0]:>9,} | {100*r[1]/N:5.1f} | {r[2]:>3} | {r[3]:4.1f} | {r[4]:4.1f} | {r[5] or 0:5.2f} | {r[6] or 0:5.2f} | {q} | ' + ','.join(f'{u}:{n}' for u, n in units) + f' | {r[12]:.0f}/{r[13]:.0f}/{r[14]:.0f}')
say('combined lab coverage per variable (stays% with >=1 in-range value; results per stay-day)')
for var in dict.fromkeys(n[1] for n in LB):
    parts = ' or '.join(f"(labname='{n[0]}' and x*{n[2]} between {n[3]} and {n[4]})" for n in LB if n[1] == var)
    r = e.execute(f"select count(distinct patientunitstayid), count(*) from lb where {parts}").fetchone()
    print(f'    {var:10s} stays {100*r[0]/N:5.1f}%   results per stay-day {24*r[1]/HOURS:5.2f}')
say('lab duplicates and conflicts (same stay, lab, draw offset)')
print('   ', e.execute("select sum(n-1) extra_rows, sum((nv>1)::int) conflict_groups, sum((nv>1 and nd=1)::int) conflicts_same_revision_time from (select patientunitstayid, labname, ofs, count(*) n, count(distinct x) nv, count(distinct delay) nd from lb group by 1,2,3 having count(*)>1)").fetchone())
print('    text results with < or > sign:', e.execute("select count(*) filter (where regexp_matches(txt,'[<>]')), count(*) from lb").fetchone())
print('    FiO2 lab values <=1 / between 1 and 21:', e.execute("select count(*) filter (where x<=1), count(*) filter (where x>1 and x<21) from lb where labname='FiO2'").fetchone())

say('respiratorycharting dictionary: labels (rows, stays, hospitals) top 45 in the cohort window')
e.execute("""create temp table rc as select c.patientunitstayid, c.hospitalid, r.respchartvaluelabel lab, r.respchartvalue val, r.respchartoffset ofs, r.respchartentryoffset - r.respchartoffset delay
   from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm""")
table(e.execute("select lab, count(*) n, count(distinct patientunitstayid) ns, count(distinct hospitalid) nh from rc group by 1 order by 2 desc limit 45").fetchall(), minn=(1, 10))
say('respiratorycharting numeric items: ' + HDR + ' | non-numeric% | entry delay min p50/p90')
RCF = "(select rc.patientunitstayid, rc.ofs, try_cast(replace(rc.val,'%','') as double) x, rc.delay from rc where {w}) v join coh c using(patientunitstayid)"
for name, w, lo, hi, conv in [('FiO2', "lab='FiO2'", 21, 100, 'case when v.x<=1 then v.x*100 else v.x end'), ('FIO2 (%)', "lab='FIO2 (%)'", 21, 100, 'case when v.x<=1 then v.x*100 else v.x end'),
                              ('PEEP', "lab='PEEP'", 0, 30, 'v.x'), ('PEEP/CPAP', "lab='PEEP/CPAP'", 0, 30, 'v.x'), ('Total RR', "lab='Total RR'", 3, 70, 'v.x'), ('SaO2', "lab='SaO2'", 50, 100, 'v.x'),
                              ('LPM O2', "lab='LPM O2'", 0, 100, 'v.x')]:
    numline(name, conv, RCF.format(w=w), lo, hi, 'v.ofs', extra=", round(100.0*avg((v.x is null)::int),1), round(median(v.delay)), round(quantile_cont(v.delay,0.9))")

say('urine output (intakeoutput, official pivoted-uo cellpath list)')
sql = open(ROOT / 'eICU-2.0' / '文档' / '官方派生概念SQL_Postgres语法' / 'pivoted' / 'pivoted-uo.sql', encoding='utf-8').read()
paths = sorted({s for s in re.findall(r"'(flowsheet\|Flowsheet Cell Labels\|I&O\|Output \(ml\)\|[^'%]+)'", sql)})
print(f'    official list: {len(paths)} cell paths')
e.execute('create temp table uop(p varchar)'); e.executemany('insert into uop values (?)', [(p,) for p in paths])
e.execute("""create temp table uo as select c.patientunitstayid, c.hospitalid, c.los_h, x.cellpath, x.celllabel, x.cellvaluenumeric v, x.intakeoutputoffset ofs, x.intakeoutputentryoffset - x.intakeoutputoffset delay
   from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm where x.cellpath in (select p from uop)""")
table(e.execute("select celllabel, count(*) n, count(distinct patientunitstayid) ns, count(distinct hospitalid) nh, round(100.0*avg((v=0)::int),1) zero_pct, sum((v<0)::int) neg, round(median(v)) med, round(quantile_cont(v,0.99)) p99, round(quantile_cont(v,0.999)) p999, max(v) mx from uo group by 1 order by 2 desc limit 12").fetchall(),
      ['celllabel','rows','stays','hospitals','zero%','neg','median','p99','p99.9','max'], minn=(1, 10))
r = e.execute(f"select count(distinct patientunitstayid), count(distinct patientunitstayid::bigint*1000+cast(floor(ofs/60.0) as integer)), count(*), count(distinct hospitalid), round(median(delay)), round(quantile_cont(delay,0.9)) from uo").fetchone()
print(f'    stays with urine {100*r[0]/N:.1f}%; stay-hours with a record {100*r[1]/HOURS:.1f}%; records {r[2]:,}; hospitals {r[3]}; entry delay min p50/p90 {r[4]}/{r[5]}')
print('    exact duplicates (same stay, offset, cellpath, value) extra rows:', e.execute("select coalesce(sum(n-1),0) from (select count(*) n from uo group by patientunitstayid, ofs, cellpath, v having count(*)>1)").fetchone()[0])
print('    hourly sum distribution (hours with a record): median, p99, p99.9, n>2000:', e.execute("select round(median(s)), round(quantile_cont(s,0.99)), round(quantile_cont(s,0.999)), sum((s>2000)::int) from (select patientunitstayid, cast(floor(ofs/60.0) as integer) h, sum(v) s from uo group by 1,2)").fetchone())
print('    first-24h total among stays with ICU stay >= 24 h and any record (median, p25, p75 mL, n):', e.execute("select round(median(s)), round(quantile_cont(s,0.25)), round(quantile_cont(s,0.75)), count(*) from (select patientunitstayid, sum(v) s from uo where los_h>=24 and ofs<1440 group by 1)").fetchone())
print('    urine-like output paths NOT in the official list (celllabel, rows) top 10:')
table(e.execute("""select x.celllabel, count(*) n, count(distinct c.hospitalid) from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
   where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Output (ml)|%' and regexp_matches(lower(x.celllabel),'urin|foley|void') and x.cellpath not in (select p from uop) group by 1 order by 2 desc limit 10""").fetchall(), minn=(1, 10))

say('extra: admit clock hour histogram (% by hour 0..23), next unit stay type after the cohort stay, oncology/immune past-history paths')
print('   ', [r[1] for r in e.execute("select try_cast(substr(unitadmittime24,1,2) as int) h, round(100.0*count(*)/sum(count(*)) over (),1) from coh group by 1 order by 1").fetchall()])
table(e.execute("""with nx as (select c.patientunitstayid, arg_min(p.unitstaytype, p.unitvisitnumber) typ, arg_min(p.unittype, p.unitvisitnumber) ut, min((c.hospitaladmitoffset - p.hospitaladmitoffset) - c.unitdischargeoffset) gap
      from coh c join eicu.patient p on p.patienthealthsystemstayid=c.patienthealthsystemstayid and p.unitvisitnumber>c.unitvisitnumber group by 1)
   select typ, case when gap<60 then '<1h' when gap<360 then '1-6h' when gap<1440 then '6-24h' else '>=24h' end g, count(*) n from nx group by 1,2 order by 1,2""").fetchall(), ['next unit stay type','gap','n'], minn=(2, 10))
table(e.execute("""select c.unitdischargelocation, count(*) n from coh c group by 1 order by 2 desc limit 14""").fetchall(), ['unitdischargelocation','n'], minn=(1, 10))
table(e.execute("""select regexp_extract(h.pasthistorypath, 'Organ Systems/([^/]+/[^/]+)', 1) grp, count(distinct h.patientunitstayid) n from eicu.pasthistory h join coh c using(patientunitstayid)
   where regexp_matches(lower(h.pasthistorypath),'oncology|cancer|immun|aids|hiv|transplant|leukemia|lymphoma|metasta|chemo|steroid') group by 1 having n>=10 order by 2 desc limit 30""").fetchall(), ['past-history group','stays'])
say('done')
