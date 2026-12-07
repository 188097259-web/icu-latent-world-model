from common import *
e = connect('eicu_v2.duckdb')
say('cohort'); N = eicu_cohort(e, verbose=False)
NH = e.execute("select count(distinct hospitalid) from coh").fetchone()[0]
print(f'    cohort {N:,} stays; {NH} hospitals')

say('hospital-level reporting of each table: share of a hospital\'s cohort stays with >=1 row in the window')
SRC = {'infusiondrug': ('eicu.infusiondrug', 'infusionoffset'), 'medication': ('eicu.medication', 'drugstartoffset'), 'intakeoutput': ('eicu.intakeoutput', 'intakeoutputoffset'),
       'respiratorycharting': ('eicu.respiratorycharting', 'respchartoffset'), 'treatment': ('eicu.treatment', 'treatmentoffset'), 'careplangeneral': ('eicu.careplangeneral', 'cplitemoffset'),
       'nursecharting': ('eicu.nursecharting', 'nursingchartoffset'), 'lab': ('eicu.lab', 'labresultoffset'), 'respiratorycare': ('eicu.respiratorycare', 'respcarestatusoffset')}
for name, (tb, off) in SRC.items():
    e.execute(f"create or replace temp table has_{name} as select distinct c.patientunitstayid from coh c join {tb} x on x.patientunitstayid=c.patientunitstayid and x.{off} < c.endm and x.{off} >= -360")
    r = e.execute(f"""with h as (select c.hospitalid, count(*) n, avg((x.patientunitstayid is not null)::int) s from coh c left join has_{name} x using(patientunitstayid) group by 1)
       select count(*) filter (where s=0), count(*) filter (where s>0 and s<0.1), count(*) filter (where s>=0.1 and s<0.2), count(*) filter (where s>=0.2 and s<0.4), count(*) filter (where s>=0.4 and s<0.8), count(*) filter (where s>=0.8),
              sum(n) filter (where s>=0.2), sum(n) filter (where s>=0.1), sum(n) filter (where s>=0.4), round(100.0*sum(n*s)/sum(n),1) from h""").fetchone()
    print(f'    {name:20s} hospitals by share: 0 -> {r[0]:>3}; <10% -> {r[1]:>3}; 10-20% -> {r[2]:>3}; 20-40% -> {r[3]:>3}; 40-80% -> {r[4]:>3}; >=80% -> {r[5]:>3} | stays in hospitals >=20%: {r[6]:,} (>=10%: {r[7]:,}; >=40%: {r[8]:,}) | stays with rows {r[9]}%')
e.execute("""create temp table hrel as select hospitalid, avg((x.patientunitstayid is not null)::int) >= 0.2 inf_ok from coh c left join has_infusiondrug x using(patientunitstayid) group by 1""")
e.execute("""create temp table hmed as select hospitalid, avg((x.patientunitstayid is not null)::int) >= 0.2 med_ok from coh c left join has_medication x using(patientunitstayid) group by 1""")
NR = e.execute("select count(*) from coh join hrel using(hospitalid) where inf_ok").fetchone()[0]
NM = e.execute("select count(*) from coh join hmed using(hospitalid) where med_ok").fetchone()[0]
print(f'    infusion-reliable (>=20%) stays {NR:,}; medication-reliable (>=20%) stays {NM:,}')
print('    reliable vs not: n, ICU death %, median LOS h, median age:', e.execute("select inf_ok, count(*), round(100.0*avg(icu_death),1), round(median(los_h),1), median(age_y) from coh join hrel using(hospitalid) group by 1 order by 1").fetchall())

say('infusiondrug in the window: drug-name dictionary for vasoactive drugs (name, rows, stays, hospitals, numeric rate %, has concentration %, has weight %)')
e.execute("""create temp table inf as select c.patientunitstayid, c.hospitalid, c.admissionweight cw, i.drugname, i.drugrate, try_cast(i.drugrate as double) rate, i.infusionrate, i.drugamount, i.volumeoffluid, i.patientweight iw, i.infusionoffset ofs
   from coh c join eicu.infusiondrug i on i.patientunitstayid=c.patientunitstayid and i.infusionoffset>=0 and i.infusionoffset<c.endm""")
print(f'    rows {e.execute("select count(*) from inf").fetchone()[0]:,}; empty/NULL drugname rows: {e.execute("select count(*) from inf where coalesce(drugname,chr(0))=chr(0) or trim(drugname) = chr(0)").fetchone()[0]}; non-numeric drugrate top values:', e.execute("select drugrate, count(*) from inf where rate is null group by 1 order by 2 desc limit 6").fetchall())
DR = {'norepinephrine': 'norepi|levophed', 'epinephrine': '(^|[^r])epinephrine|adrenalin', 'phenylephrine': 'phenylephrine|neo-?synephrine|neosynephrine', 'dopamine': 'dopamine', 'vasopressin': 'vasopressin|pitressin',
      'dobutamine': 'dobutamine|dobutrex', 'milrinone': 'milrinone|primacor'}
for d, pat in DR.items():
    tot = e.execute(f"select count(*), count(distinct patientunitstayid), count(distinct hospitalid) from inf where regexp_matches(lower(drugname),'{pat}')").fetchone()
    print(f'  {d}: rows {tot[0]:,}, stays {tot[1]:,} ({100*tot[1]/NR:.1f}% of infusion-reliable stays), hospitals {tot[2]}')
    table(e.execute(f"""select drugname, count(*) n, count(distinct patientunitstayid), count(distinct hospitalid), round(100.0*avg((rate is not null)::int),1), round(100.0*avg((drugamount>0 and volumeoffluid>0)::int),1),
          round(100.0*avg((coalesce(iw,cw)>0)::int),1), round(median(rate),3), round(quantile_cont(rate,0.99),2) from inf where regexp_matches(lower(drugname),'{pat}') group by 1 order by 2 desc limit 7""").fetchall(), minn=(1, 10))
say('unit class per vasoactive drug (share of rows; dose computable = unit with weight or concentration available)')
UC = """case when regexp_matches(lower(drugname),'mcg/kg/min') then 'mcg/kg/min' when regexp_matches(lower(drugname),'mcg/min') then 'mcg/min' when regexp_matches(lower(drugname),'mcg/hr') then 'mcg/hr'
        when regexp_matches(lower(drugname),'mg/hr|mg/min') then 'mg/x' when regexp_matches(lower(drugname),'units/min') then 'units/min' when regexp_matches(lower(drugname),'units/hr') then 'units/hr'
        when regexp_matches(lower(drugname),'ml/hr') then 'ml/hr' when regexp_matches(drugname,'\\(\\)') then '()' else 'other' end"""
for d, pat in DR.items():
    print(f'    {d:15s}', e.execute(f"select {UC} u, round(100.0*count(*)/sum(count(*)) over (),1), count(distinct patientunitstayid) from inf where regexp_matches(lower(drugname),'{pat}') group by 1 order by 2 desc").fetchall())
r = e.execute(f"""with s as (select patientunitstayid, max(case when {UC}='mcg/kg/min' and rate is not null then 1 when {UC}='mcg/min' and rate is not null and coalesce(iw,cw)>0 then 1
        when {UC}='ml/hr' and rate is not null and drugamount>0 and volumeoffluid>0 and coalesce(iw,cw)>0 then 1 else 0 end) any_dose,
        min(case when {UC}='mcg/kg/min' and rate is not null then 1 when {UC}='mcg/min' and rate is not null and coalesce(iw,cw)>0 then 1
        when {UC}='ml/hr' and rate is not null and drugamount>0 and volumeoffluid>0 and coalesce(iw,cw)>0 then 1 else 0 end) all_dose from inf where regexp_matches(lower(drugname),'norepi|levophed') group by 1)
   select count(*), sum(any_dose), sum(all_dose) from s""").fetchone()
print(f'    norepinephrine stays {r[0]:,}: some rows with computable dose {r[1]:,}; ALL rows computable {r[2]:,}')
print('    norepinephrine dose after conversion (mcg/kg/min): mcg/kg/min rows p50/p99; mcg/min / weight p50/p99; ml/hr with concentration p50/p99:',
      e.execute(f"""select round(median(rate) filter (where {UC}='mcg/kg/min'),3), round(quantile_cont(rate,0.99) filter (where {UC}='mcg/kg/min'),2),
          round(median(rate/coalesce(iw,cw)) filter (where {UC}='mcg/min' and coalesce(iw,cw)>30),3), round(quantile_cont(rate/coalesce(iw,cw),0.99) filter (where {UC}='mcg/min' and coalesce(iw,cw)>30),2),
          round(median(rate*drugamount*1000/volumeoffluid/60/coalesce(iw,cw)) filter (where {UC}='ml/hr' and drugamount>0 and volumeoffluid>0 and coalesce(iw,cw)>30),3),
          round(quantile_cont(rate*drugamount*1000/volumeoffluid/60/coalesce(iw,cw),0.99) filter (where {UC}='ml/hr' and drugamount>0 and volumeoffluid>0 and coalesce(iw,cw)>30),2),
          count(*) filter (where {UC}='ml/hr' and drugamount>0 and volumeoffluid>0) from inf where regexp_matches(lower(drugname),'norepi|levophed') and rate>0""").fetchone())
print('    vasopressin units/min rows p50/p99:', e.execute(f"select round(median(rate),3), round(quantile_cont(rate,0.99),3), count(*) from inf where regexp_matches(lower(drugname),'vasopressin') and {UC}='units/min' and rate>0").fetchone())
print('    gap between consecutive records of the same drug in a stay, minutes (p50, p90, p99):', e.execute("select round(median(g)), round(quantile_cont(g,0.9)), round(quantile_cont(g,0.99)) from (select ofs - lag(ofs) over (partition by patientunitstayid, drugname order by ofs) g from inf where regexp_matches(lower(drugname),'norepi|levophed'))").fetchone())
say('other infusions: % of infusion-reliable stays, hospitals')
OT = {'sedative (propofol/midazolam/lorazepam/dexmedetomidine/ketamine)': 'propofol|diprivan|midazolam|versed|lorazepam|ativan|dexmedetomidine|precedex|ketamine',
      'opioid (fentanyl/morphine/hydromorphone)': 'fentanyl|morphine|hydromorphone|dilaudid', 'paralytic': 'cisatracurium|nimbex|vecuronium|rocuronium', 'insulin': 'insulin',
      'antihypertensive': 'nicardipine|cardene|clevidipine|cleviprex|labetalol|esmolol|brevibloc|nitroprusside|nipride|nitroglycerin', 'diuretic': 'furosemide|lasix|bumetanide|bumex',
      'heparin': 'heparin', 'amiodarone': 'amiodarone', 'fluid-like (NS/LR/D5)': '^(ns|lr|d5|nss|normal saline|sodium chloride|lactated)'}
for k, pat in OT.items():
    r = e.execute(f"select count(distinct patientunitstayid), count(distinct hospitalid) from inf where regexp_matches(lower(drugname),'{pat}')").fetchone()
    print(f'    {k:62s} stays {r[0]:>6,} ({100*r[0]/NR:4.1f}%)  hospitals {r[1]}')
print('    top 25 drug names overall:'); table(e.execute("select drugname, count(*) n, count(distinct patientunitstayid), count(distinct hospitalid) from inf group by 1 order by 2 desc limit 25").fetchall(), minn=(1, 10))

say('intakeoutput intake side: top labels (dictionary: celllabel, rows, stays, hospitals, median mL)')
table(e.execute("""select x.celllabel, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid), round(median(x.cellvaluenumeric)) from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
   where x.cellpath like 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%' group by 1 order by 2 desc limit 30""").fetchall(), minn=(1, 10))
print('    dialysis-related I&O paths:'); table(e.execute("""select regexp_extract(x.cellpath,'I&O\\|([^|]+)\\|',1) grp, x.celllabel, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm
   where regexp_matches(lower(x.cellpath),'dialysis|crrt|cvvh|ultrafiltr') group by 1,2 order by 3 desc limit 12""").fetchall(), minn=(2, 10))
print('    stays with dialysistotal <> 0:', e.execute("select count(distinct c.patientunitstayid) from coh c join eicu.intakeoutput x on x.patientunitstayid=c.patientunitstayid and x.intakeoutputoffset>=0 and x.intakeoutputoffset<c.endm where x.dialysistotal<>0").fetchone()[0])

say('ventilation evidence, stay level (stays, hospitals)')
EV = {'respchart vent settings (TV set / Vent Rate / PEEP / Pressure Support / Plateau)': "select distinct c.patientunitstayid from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm where r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate','PEEP','Pressure Support','Plateau Pressure','TV/kg IBW','Peak Insp. Pressure','Mean Airway Pressure')",
      'respchart Tidal Volume (set) or Vent Rate only': "select distinct c.patientunitstayid from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm where r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate')",
      'treatment mechanical ventilation': "select distinct c.patientunitstayid from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm where regexp_matches(lower(t.treatmentstring),'mechanical ventilation') and not regexp_matches(lower(t.treatmentstring),'non-invasive')",
      'nursecharting O2 device = ventilator': "select distinct c.patientunitstayid from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm where n.nursingchartcelltypevallabel='O2 Admin Device' and lower(n.nursingchartvalue) in ('ventilator','vent')",
      'respiratorycare airway ETT/trach or ventstart<>0': "select distinct c.patientunitstayid from coh c join eicu.respiratorycare r on r.patientunitstayid=c.patientunitstayid where lower(r.airwaytype) in ('oral ett','nasal ett','tracheostomy') or r.ventstartoffset<>0",
      'careplangeneral ventilated': "select distinct c.patientunitstayid from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid and g.cplitemoffset<c.endm where g.cplgroup='Ventilation' and regexp_matches(lower(g.cplitemvalue),'ventilated - |intubated')",
      'apachepredvar ventday1 = 1': "select c.patientunitstayid from coh c join eicu.apachepredvar a using(patientunitstayid) where a.ventday1=1",
      'apacheapsvar intubated = 1': "select c.patientunitstayid from coh c join eicu.apacheapsvar a using(patientunitstayid) where a.intubated=1"}
keys = list(EV)
for i, (k, q) in enumerate(EV.items()):
    e.execute(f"create or replace temp table ev{i} as {q}")
    r = e.execute(f"select count(*), count(distinct c.hospitalid) from ev{i} x join coh c using(patientunitstayid)").fetchone()
    print(f'    [{i}] {k:78s} stays {r[0]:>6,} ({100*r[0]/N:4.1f}%)  hospitals {r[1]}')
u = e.execute("select count(*) from (" + ' union '.join(f"select patientunitstayid from ev{i}" for i in (0, 2, 3, 4, 5)) + ")").fetchone()[0]
print(f'    union of [0,2,3,4,5]: {u:,} ({100*u/N:.1f}%)')
print('    agreement with [0] respchart settings: in both / only this source:', [(i, e.execute(f"select count(*) filter (where a.patientunitstayid is not null), count(*) filter (where a.patientunitstayid is null) from ev{i} x left join ev0 a using(patientunitstayid)").fetchone()) for i in (2, 3, 4, 5, 6, 7)])
print('    careplangeneral Ventilation values:'); table(e.execute("select g.cplitemvalue, count(*) n, count(distinct c.patientunitstayid) from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid where g.cplgroup='Ventilation' group by 1 order by 2 desc limit 8").fetchall(), minn=(1, 10))
print('    treatment strings with ventilation / oxygen (top 14):'); table(e.execute("""select t.treatmentstring, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm
   where regexp_matches(lower(t.treatmentstring),'ventilation|oxygen therapy|cpap|intubat') group by 1 order by 2 desc limit 14""").fetchall(), minn=(1, 10))
print('    respchart vent-setting records: gap between consecutive records within a stay, hours (p50, p90, p99):', e.execute("""select round(median(g)/60.0,1), round(quantile_cont(g,0.9)/60.0,1), round(quantile_cont(g,0.99)/60.0,1) from (select r.respchartoffset - lag(r.respchartoffset) over (partition by r.patientunitstayid order by r.respchartoffset) g
   from (select distinct c.patientunitstayid, r.respchartoffset from coh c join eicu.respiratorycharting r on r.patientunitstayid=c.patientunitstayid and r.respchartoffset>=0 and r.respchartoffset<c.endm where r.respchartvaluelabel in ('Tidal Volume (set)','Vent Rate','PEEP')) r) where g>0""").fetchone())

say('renal replacement evidence: treatment strings (top), stays')
table(e.execute("""select t.treatmentstring, count(*) n, count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm
   where regexp_matches(lower(t.treatmentstring),'dialysis|crrt|cvvh|hemofiltration|ultrafiltration') group by 1 order by 2 desc limit 12""").fetchall(), minn=(1, 10))
print('    stays with any such treatment:', e.execute("""select count(distinct c.patientunitstayid), count(distinct c.hospitalid) from coh c join eicu.treatment t on t.patientunitstayid=c.patientunitstayid and t.treatmentoffset>=0 and t.treatmentoffset<c.endm where regexp_matches(lower(t.treatmentstring),'dialysis|crrt|cvvh|hemofiltration|ultrafiltration')""").fetchone())

say('medication orders: name only vs name + HICL codes learned from named rows (stays in medication-reliable hospitals)')
e.execute("""create temp table med as select c.patientunitstayid, c.hospitalid, lower(x.drugname) dn, x.drughiclseqno h, x.routeadmin, x.drugstartoffset s, x.drugstopoffset t, x.drugorderoffset o, x.prn, x.frequency, c.endm
   from coh c join eicu.medication x on x.patientunitstayid=c.patientunitstayid where x.drugordercancelled is distinct from true and x.drugordercancelled is distinct from 'Yes'""")
print(f'    rows {e.execute("select count(*) from med").fetchone()[0]:,}; cancelled-order values in table:', e.execute("select drugordercancelled, count(*) from eicu.medication group by 1").fetchall())
print('    offsets: stop null or 0 %, stop < start %, start before ICU %, median (start - order) min:', e.execute("select round(100.0*avg((t is null or t=0)::int),1), round(100.0*avg((t<s)::int),1), round(100.0*avg((s<0)::int),1), median(s-o) from med").fetchone())
MP = {'steroid': 'hydrocortisone|solu-cortef|methylprednisolone|solu-medrol|dexamethasone|decadron|prednisone|prednisolone', 'loop diuretic': 'furosemide|lasix|bumetanide|bumex|torsemide',
      'potassium': 'potassium chl|kcl|k-dur|klor', 'magnesium': 'magnesium sulf|mag sulf', 'bicarbonate': 'sodium bicarb',
      'antibiotic (common)': 'vancomycin|piperacillin|zosyn|cefepime|maxipime|ceftriaxone|rocephin|meropenem|merrem|levofloxacin|levaquin|azithromycin|zithromax|metronidazole|flagyl|cefazolin|ancef|ciprofloxacin|cipro|ampicillin|unasyn|clindamycin|gentamicin|tobramycin|linezolid|zyvox|ertapenem|imipenem|aztreonam|ceftazidime|doxycycline|bactrim|sulfamethoxazole'}
for k, pat in MP.items():
    e.execute(f"create or replace temp table hc as select h from med where h is not null and h>0 and dn is not null and dn<>'' group by 1 having avg(regexp_matches(dn,'{pat}')::int) > 0.9")
    r = e.execute(f"""select count(distinct patientunitstayid) filter (where regexp_matches(dn,'{pat}')), count(distinct patientunitstayid) filter (where regexp_matches(dn,'{pat}') or h in (select h from hc)),
          count(distinct hospitalid) filter (where regexp_matches(dn,'{pat}') or h in (select h from hc)), (select count(*) from hc) from med where s < endm""").fetchone()
    print(f'    {k:22s} name only {r[0]:>6,} ({100*r[0]/NM:4.1f}%)   name+HICL {r[1]:>6,} ({100*r[1]/NM:4.1f}%)   hospitals {r[2]}   HICL codes learned {r[3]}')
print('    steroid route values (top):', e.execute(f"select routeadmin, count(*) from med where regexp_matches(dn,'{MP['steroid']}') group by 1 order by 2 desc limit 12").fetchall())
print('    steroid order length h (p50, p90), prn share %:', e.execute(f"select round(median((t-s)/60.0)), round(quantile_cont((t-s)/60.0,0.9)), round(100.0*avg(prn::int),1) from med where regexp_matches(dn,'{MP['steroid']}') and t>s").fetchone())

say('care limitation (careplangeneral)')
table(e.execute("select g.cplitemvalue, count(*) n, count(distinct c.patientunitstayid) from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid where g.cplgroup='Care Limitation' group by 1 order by 2 desc").fetchall(), minn=(1, 10))
e.execute("""create temp table cl as select c.patientunitstayid, g.cplitemoffset o, case when g.cplitemvalue='Full therapy' then 0 when g.cplitemvalue='Comfort measures only' then 2 else 1 end lv, g.activeupondischarge act
   from coh c join eicu.careplangeneral g on g.patientunitstayid=c.patientunitstayid where g.cplgroup='Care Limitation'""")
print('    stays with any record in window; known within first hour; any limitation in window; CMO in window (% of cohort):', e.execute(f"""select round(100.0*count(distinct case when o<c.endm then cl.patientunitstayid end)/{N},1), round(100.0*count(distinct case when o<=60 then cl.patientunitstayid end)/{N},1),
   round(100.0*count(distinct case when o<c.endm and lv>=1 then cl.patientunitstayid end)/{N},1), round(100.0*count(distinct case when o<c.endm and lv=2 then cl.patientunitstayid end)/{N},1) from cl join coh c using(patientunitstayid)""").fetchone())
print('    records entered before unit admission (offset<0) %, records per stay p50/p99:', e.execute("select round(100.0*avg((o<0)::int),1) from cl").fetchone(), e.execute("select median(n), quantile_cont(n,0.99) from (select count(*) n from cl group by patientunitstayid)").fetchone())
table(e.execute("""select coalesce(a.mx::varchar,'no record') lvl, count(*) n, round(100.0*count(*)/sum(count(*)) over (),1) from coh c left join (select cl.patientunitstayid, max(lv) mx from cl join coh k using(patientunitstayid) where o<k.endm group by 1) a using(patientunitstayid)
   where c.icu_death=1 and c.los_h<=168 group by 1 order by 1""").fetchall(), ['ICU deaths within window: max level','n','%'])
print('    hours from first limitation to ICU death (p10, p50, p90):', e.execute("select round(quantile_cont(h,0.1),1), round(median(h),1), round(quantile_cont(h,0.9),1), count(*) from (select (any_value(c.unitdischargeoffset) - min(o))/60.0 h from cl join coh c using(patientunitstayid) where lv>=1 and c.icu_death=1 and o<=c.unitdischargeoffset group by cl.patientunitstayid)").fetchone())
print('    same offset with several different values (stay-offset groups):', e.execute("select count(*) from (select patientunitstayid, o from cl group by 1,2 having count(distinct lv)>1)").fetchone()[0])

say('extra: ionized calcium unit check (raw values), admit clock by region, alternative GCS labels')
table(e.execute("""select case when l.labresult<0.5 then '<0.5' when l.labresult<2 then '0.5-2 (mmol/L-like)' when l.labresult<3 then '2-3' when l.labresult<7 then '3-7 (mg/dL-like)' else '>=7' end band, count(*) n, count(distinct c.hospitalid) nh, round(median(l.labresult),2)
   from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset>=-360 and l.labresultoffset<c.endm where l.labname='ionized calcium' and l.labresult is not null group by 1 order by 1""").fetchall(), ['raw value band','rows','hospitals','median'])
table(e.execute("""select case when med<2 then 'hospital median <2' when med<3 then '2-3' else '>=3' end grp, count(*) hospitals, sum(n) results from (select c.hospitalid, median(l.labresult) med, count(*) n
   from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset>=-360 and l.labresultoffset<c.endm where l.labname='ionized calcium' and l.labresult is not null group by 1 having count(*)>=20) group by 1 order by 1""").fetchall(), ['hospital group','hospitals','results'])
print('    mixed-unit hospitals (>=20 results; share of values <2 between 5% and 95%):', e.execute("""select count(*) from (select c.hospitalid, avg((l.labresult<2)::int) s from coh c join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset>=-360 and l.labresultoffset<c.endm where l.labname='ionized calcium' and l.labresult is not null group by 1 having count(*)>=20) where s between 0.05 and 0.95""").fetchone()[0])
print('    admit clock: hour of the minimum and maximum share, by hospital region:', e.execute("""with a as (select coalesce(h.region,'(unknown)') region, try_cast(substr(c.unitadmittime24,1,2) as int) hr, count(*) n from coh c join eicu.hospital h using(hospitalid) group by 1,2)
   select region, arg_min(hr, n), arg_max(hr, n), sum(n) from a group by 1 order by 1""").fetchall())
print('    lab draw clock (creatinine): hour with the most draws, by region (uses unit admit clock + offset):', e.execute("""with a as (select coalesce(h.region,'(unknown)') region, cast(floor(((try_cast(substr(c.unitadmittime24,1,2) as int)*60 + try_cast(substr(c.unitadmittime24,4,2) as int) + l.labresultoffset) % 1440 + 1440) % 1440 / 60) as int) hr, count(*) n
      from coh c join eicu.hospital h using(hospitalid) join eicu.lab l on l.patientunitstayid=c.patientunitstayid and l.labresultoffset between 0 and 10080 where l.labname='creatinine' group by 1,2)
   select region, arg_max(hr, n), sum(n) from a group by 1 order by 1""").fetchall())
for labn in ['Best Motor Response', 'Best Verbal Response', 'Best Eye Response', 'Motor Response', 'Eye Opening']:
    print(f'    {labn}:', e.execute("select n.nursingchartvalue, count(*) from coh c join eicu.nursecharting n on n.patientunitstayid=c.patientunitstayid and n.nursingchartoffset>=0 and n.nursingchartoffset<c.endm where n.nursingchartcelltypevallabel=? group by 1 order by 2 desc limit 7", [labn]).fetchall())
say('done')
