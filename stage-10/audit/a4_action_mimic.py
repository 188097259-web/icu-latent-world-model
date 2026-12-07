from common import *
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('cohort'); N = mimic_cohort(m, verbose=False)
m.execute("""create temp table rel as select c.stay_id, (exists(select 1 from mimiciv_icu.inputevents x where x.stay_id=c.stay_id) or exists(select 1 from mimiciv_icu.procedureevents x where x.stay_id=c.stay_id)) ok from coh c""")
NR = m.execute("select count(*) from rel where ok").fetchone()[0]
ERAS = [r[0] for r in m.execute("select distinct era from coh order by 1").fetchall()]
NERA = dict(m.execute("select c.era, count(*) from coh c join rel using(stay_id) where ok group by 1").fetchall())
NERA_ALL = dict(m.execute("select era, count(*) from coh group by 1").fetchall())
print(f'    cohort {N:,}; action-reliable stays {NR:,} ({100*NR/N:.1f}%)')
lab = dict(m.execute("select itemid, label from mimiciv_icu.d_items").fetchall())

say('scan inputevents (cohort stays, intervals overlapping the window)')
m.execute("""create temp table ie as select c.stay_id, c.era, i.itemid, i.starttime, i.endtime, i.rate, i.rateuom, i.amount, i.amountuom, i.ordercategoryname ocn, i.ordercategorydescription ocd,
      i.statusdescription sd, i.patientweight w, date_diff('second', i.starttime, i.endtime)/3600.0 dur_h, c.intime, c.endt, c.los_h
   from coh c join mimiciv_icu.inputevents i on i.stay_id=c.stay_id where i.starttime < c.endt and i.endtime > c.intime""")
print(f'    rows kept {m.execute("select count(*) from ie").fetchone()[0]:,};  ordercategorydescription:', m.execute("select ocd, count(*) from ie group by 1 order by 2 desc").fetchall())
print('    bad intervals (endtime <= starttime):', m.execute("select count(*) from mimiciv_icu.inputevents where endtime <= starttime").fetchone()[0], '; weight missing or outside 30-300 kg (rows):', m.execute("select count(*) filter (where w is null or w<30 or w>300), count(*) from ie").fetchone())

GROUPS = {'vasopressor': [221906, 221289, 221749, 229630, 229632, 221662, 222315, 229709, 229764], 'inotrope': [221653, 221986],
          'antihypertensive': [222042, 229624, 229234, 225153, 221429, 222051, 222056, 221468],
          'sedation/analgesia': [222168, 221668, 225150, 229420, 221744, 225942, 221712, 221385, 225154, 221833], 'paralytic': [221555, 229233, 222062],
          'insulin': [223258, 223262, 223260, 223259], 'diuretic': [221794, 228340, 229639], 'electrolyte': [225166, 227522, 225834, 222011, 227523, 220995, 227533]}
say('drug items: group | itemid label | rows | stays | % of reliable stays | continuous rows% (ocd=Continuous Med/IV) | rate unit(s) | rate p1 p50 p99 p99.9 (continuous rows) | no rate% | duration h p50/p99 | amount unit | % reliable stays by era')
for g, items in GROUPS.items():
    for it in items:
        r = m.execute(f"""select count(*), count(distinct stay_id), 100.0*avg((ocd in ('Continuous Med','Continuous IV'))::int),
              quantile_cont(rate,0.01) filter (where ocd in ('Continuous Med','Continuous IV')), median(rate) filter (where ocd in ('Continuous Med','Continuous IV')),
              quantile_cont(rate,0.99) filter (where ocd in ('Continuous Med','Continuous IV')), quantile_cont(rate,0.999) filter (where ocd in ('Continuous Med','Continuous IV')),
              100.0*avg((rate is null)::int), median(dur_h), quantile_cont(dur_h,0.99) from ie where itemid={it}""").fetchone()
        if not r[0]: print(f'    {g:18s} | {it} {lab[it][:28]:28s} | no rows'); continue
        ru = m.execute(f"select coalesce(rateuom,'(none)'), count(*) from ie where itemid={it} group by 1 order by 2 desc limit 3").fetchall()
        au = m.execute(f"select coalesce(amountuom,'(none)'), count(*) from ie where itemid={it} group by 1 order by 2 desc limit 2").fetchall()
        era = dict(m.execute(f"select era, count(distinct stay_id) from ie where itemid={it} group by 1").fetchall())
        q = ' '.join('NA' if x is None else f'{x:.3g}' for x in r[3:7])
        print(f'    {g:18s} | {it} {lab[it][:28]:28s} | {r[0]:>7,} | {r[1]:>6,} | {100*r[1]/NR:5.2f} | {r[2]:5.1f} | ' + ','.join(f'{u}:{n}' for u, n in ru) + f' | {q} | {r[7]:4.1f} | {r[8]:.2f}/{r[9]:.1f} | '
              + ','.join(f'{u}:{n}' for u, n in au) + ' | ' + ' '.join(f'{100*era.get(x,0)/NERA[x]:.1f}' for x in ERAS))
say('group prevalence, continuous infusions only vs any record (% of reliable stays)')
for g, items in GROUPS.items():
    r = m.execute(f"select count(distinct stay_id) filter (where ocd in ('Continuous Med','Continuous IV')), count(distinct stay_id) from ie where itemid in ({','.join(map(str,items))})").fetchone()
    print(f'    {g:18s} continuous {100*r[0]/NR:5.1f}%   any {100*r[1]/NR:5.1f}%')
say('phenylephrine: stays using only the variant items (229630/229632), never 221749')
print('   ', m.execute("select count(*) from (select stay_id from ie where itemid in (229630,229632) group by 1) a where stay_id not in (select stay_id from ie where itemid=221749)").fetchone())
say('norepinephrine-equivalent dose per vasopressor row (official formula), continuous rows: p50 p90 p99 p99.9; rows above 5')
print('   ', m.execute("""select round(median(x),3), round(quantile_cont(x,0.9),3), round(quantile_cont(x,0.99),3), round(quantile_cont(x,0.999),3), sum((x>5)::int), count(*) from (
   select case when itemid in (221906,221289) then rate when itemid in (221749,229630,229632) then rate/10 when itemid=221662 then rate/100 when itemid=222315 then (case when rateuom='units/min' then rate*60 else rate end)*2.5/60 end x
   from ie where itemid in (221906,221289,221749,229630,229632,221662,222315) and rate is not null)""").fetchone())

say('fluids: categories 02/03/04, rows by amount unit'); table(m.execute("select ocn, coalesce(amountuom,'(none)'), count(*) n, count(distinct stay_id) from ie where ocn in ('02-Fluids (Crystalloids)','03-IV Fluid Bolus','04-Fluids (Colloids)') group by 1,2 order by 1,3 desc").fetchall(), minn=(2, 10))
say('fluids (mL rows only): volume share by item, top 14'); table(m.execute("""select i.itemid, d.label, i.ocn, count(*) n, count(distinct stay_id) stays, round(100.0*sum(amount)/sum(sum(amount)) over (),1) vol_pct, round(median(amount)) med_ml, round(quantile_cont(amount,0.999)) p999, sum((amount<=0)::int) nonpos
   from ie i join mimiciv_icu.d_items d using(itemid) where ocn in ('02-Fluids (Crystalloids)','03-IV Fluid Bolus','04-Fluids (Colloids)') and lower(amountuom)='ml' group by 1,2,3 order by 6 desc limit 14""").fetchall(),
   ['itemid','label','category','rows','stays','% of volume','median mL','p99.9','<=0'])
print('    first-24h IV fluid volume, reliable stays with ICU stay >= 24 h (median, p25, p75, p99 mL; n; share with zero):', m.execute("""with v as (select stay_id, sum(amount * greatest(0, date_diff('second', greatest(starttime,intime), least(endtime,intime+interval 24 hour))) / nullif(date_diff('second', starttime, endtime),0)) ml
        from ie where ocn in ('02-Fluids (Crystalloids)','03-IV Fluid Bolus','04-Fluids (Colloids)') and lower(amountuom)='ml' and itemid not in (227528,227529) group by 1)
   select round(median(coalesce(ml,0))), round(quantile_cont(coalesce(ml,0),0.25)), round(quantile_cont(coalesce(ml,0),0.75)), round(quantile_cont(coalesce(ml,0),0.99)), count(*), round(100.0*avg((coalesce(ml,0)=0)::int),1)
   from coh c join rel using(stay_id) left join v using(stay_id) where ok and c.los_h>=24""").fetchone())
say('pre-admission / OR intake (category 16): stays, median volume'); table(m.execute("select d.label, count(*) n, count(distinct stay_id), round(median(amount)) from ie i join mimiciv_icu.d_items d using(itemid) where ocn='16-Pre Admission/Non-ICU' group by 1 order by 2 desc").fetchall(), minn=(1, 10))
say('blood products (category 07): items'); table(m.execute("select i.itemid, d.label, count(*) n, count(distinct stay_id) stays, round(median(amount)) from ie i join mimiciv_icu.d_items d using(itemid) where ocn='07-Blood Products' group by 1,2 order by 3 desc").fetchall(), minn=(2, 10))
say('antibiotics (category 08 IV): % of reliable stays by era; top items')
print('   ', m.execute("select era, round(100.0*count(distinct stay_id)/any_value(n),1) from ie join (select c.era, count(*) n from coh c join rel using(stay_id) where ok group by 1) using(era) where ocn='08-Antibiotics (IV)' group by 1 order by 1").fetchall())
table(m.execute("select d.label, count(distinct stay_id) stays from ie i join mimiciv_icu.d_items d using(itemid) where ocn='08-Antibiotics (IV)' group by 1 order by 2 desc limit 8").fetchall(), minn=(1, 10))
print('    all ordercategoryname values:', m.execute("select ocn, count(*) from ie group by 1 order by 2 desc").fetchall())

say('steroids from prescriptions (systemic routes) overlapping the window: % of ALL stays by era; interval quality')
ST = "hydrocortisone|methylprednisolone|dexamethasone|prednisone|prednisolone"
m.execute(f"""create temp table rx as select c.stay_id, c.era, lower(r.drug) drug, r.route, r.starttime, r.stoptime, c.intime, c.endt
   from coh c join mimiciv_hosp.prescriptions r on r.hadm_id=c.hadm_id where regexp_matches(lower(r.drug),'{ST}')""")
table(m.execute("select route, count(*) n, count(distinct stay_id) from rx group by 1 order by 2 desc limit 14").fetchall(), ['route','rows','stays'], minn=(1, 10))
SYS = "('IV','IV DRIP','PO','PO/NG','NG','ORAL','IV BOLUS','IVPB')"
print('    rows:', m.execute(f"select count(*), sum((starttime is null)::int) no_start, sum((stoptime is null)::int) no_stop, sum((stoptime<starttime)::int) stop_before_start, sum((stoptime=starttime)::int) zero_len from rx where route in {SYS}").fetchone(), '(n, no start, no stop, stop<start, zero length)')
print('    % stays with a systemic steroid order active in window, by era:', m.execute(f"select era, round(100.0*count(distinct stay_id)/any_value(n),1) from rx join (select era, count(*) n from coh group by 1) using(era) where route in {SYS} and starttime < endt and coalesce(stoptime, starttime + interval 1 day) > intime group by 1 order by 1").fetchall())
print('    order duration h (p50, p90, p99):', m.execute(f"select round(median(date_diff('hour',starttime,stoptime))), round(quantile_cont(date_diff('hour',starttime,stoptime),0.9)), round(quantile_cont(date_diff('hour',starttime,stoptime),0.99)) from rx where route in {SYS} and stoptime>starttime").fetchone())
r = m.execute(f"""with a as (select distinct stay_id from rx where route in {SYS} and starttime < endt and coalesce(stoptime, starttime + interval 1 day) > intime),
   b as (select distinct c.stay_id from coh c join mimiciv_hosp.emar e on e.hadm_id=c.hadm_id where regexp_matches(lower(e.medication),'{ST}') and e.event_txt in ('Administered','Confirmed','Started') and e.charttime>=c.intime and e.charttime<c.endt),
   em as (select distinct c.stay_id from coh c join mimiciv_hosp.emar e on e.hadm_id=c.hadm_id)
   select count(*) filter (where a.stay_id is not null and b.stay_id is not null), count(*) filter (where a.stay_id is not null and b.stay_id is null), count(*) filter (where a.stay_id is null and b.stay_id is not null), count(*)
   from em left join a using(stay_id) left join b using(stay_id)""").fetchone()
print(f'    among stays with any eMAR ({r[3]:,}): order & administered {r[0]:,}; order only {r[1]:,}; administered only {r[2]:,}')

say('ventilation from chartevents (official ventilation.sql logic at stay-hour level) vs procedureevents 225792')
INV_MODE = ('(S) CMV','APRV','APRV/Biphasic+ApnPress','APRV/Biphasic+ApnVol','APV (cmv)','Ambient','Apnea Ventilation','CMV','CMV/ASSIST','CMV/ASSIST/AutoFlow','CMV/AutoFlow','CPAP/PPS','CPAP/PSV','CPAP/PSV+Apn TCPL','CPAP/PSV+ApnPres','CPAP/PSV+ApnVol','MMV','MMV/AutoFlow','MMV/PSV','MMV/PSV/AutoFlow','P-CMV','PCV+','PCV+/PSV','PCV+Assist','PRES/AC','PRVC/AC','PRVC/SIMV','PSV/SBT','SIMV','SIMV/AutoFlow','SIMV/PRES','SIMV/PSV','SIMV/PSV/AutoFlow','SIMV/VOL','SYNCHRON MASTER','SYNCHRON SLAVE','VOL/AC')
INV_HAM = ('APRV','APV (cmv)','Ambient','(S) CMV','P-CMV','SIMV','APV (simv)','P-SIMV','VS','ASV')
m.execute(f"""create temp table vh as select c.stay_id, c.era, cast(floor(date_diff('second', c.intime, x.charttime)/3600.0) as integer) h,
      max(case when (x.itemid=226732 and x.value='Endotracheal tube') or (x.itemid=223849 and x.value in {INV_MODE}) or (x.itemid=229314 and x.value in {INV_HAM}) then 5
               when x.itemid=226732 and x.value in ('Tracheostomy tube','Trach mask ') then 4
               when (x.itemid=226732 and x.value in ('Bipap mask ','CPAP mask ')) or (x.itemid=229314 and x.value in ('DuoPaP','NIV','NIV-ST')) then 3
               when x.itemid=226732 and x.value='High flow nasal cannula' then 2
               when x.itemid=226732 and x.value in ('Non-rebreather','Face tent','Aerosol-cool','Venti mask ','Medium conc mask ','Ultrasonic neb','Vapomist','Oxymizer','High flow neb','Nasal cannula') then 1
               when x.itemid=226732 and x.value='None' then 0 else -1 end) lv,
      bool_or(x.itemid in (223849,229314)) has_mode, bool_or(x.itemid in (220339,224700)) has_peep
   from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (226732,223849,229314,220339,224700) and x.value is not null and x.charttime>=c.intime and x.charttime<c.endt group by 1,2,3""")
table(m.execute("select lv, count(*) stay_hours, count(distinct stay_id) stays, round(100.0*avg(has_mode::int),1) with_vent_mode_pct, round(100.0*avg(has_peep::int),1) with_peep_pct from vh group by 1 order by 1 desc").fetchall(),
      ['level (5 invasive,4 trach,3 NIV,2 HFNC,1 O2,0 none,-1 unmapped)','stay-hours','stays','% with vent mode','% with PEEP'])
m.execute("""create temp table vp as select distinct c.stay_id from coh c join mimiciv_icu.procedureevents p on p.stay_id=c.stay_id where p.itemid=225792 and p.starttime<c.endt and p.endtime>c.intime""")
table(m.execute("""select c.era, count(*) n, round(100.0*avg((a.stay_id is not null)::int),1) chart_invasive_pct, round(100.0*avg((p.stay_id is not null)::int),1) proc_pct,
      round(100.0*avg((a.stay_id is not null and p.stay_id is null)::int),1) chart_only, round(100.0*avg((a.stay_id is null and p.stay_id is not null)::int),1) proc_only,
      round(100.0*avg((t.stay_id is not null)::int),1) trach_pct
   from coh c left join (select distinct stay_id from vh where lv=5) a using(stay_id) left join vp p using(stay_id) left join (select distinct stay_id from vh where lv=4) t using(stay_id) group by 1 order by 1""").fetchall(),
   ['era','n','chart invasive %','procedure %','chart only %','procedure only %','trach device %'])
print('    tracheostomy-device hours that also have a ventilator mode or PEEP charted in the same hour:', m.execute("select count(*), round(100.0*avg((has_mode or has_peep)::int),1) from vh where lv=4").fetchone())
print('    stay-hours with any device/mode record:', m.execute("select count(*) from vh").fetchone()[0], 'of', m.execute("select sum(ceil(least(los_h,168))) from coh").fetchone()[0])

say('renal replacement: official rrt.sql chart items (dialysis_active) vs procedureevents, stays in window, by era')
ACT = (226499, 224154, 225183, 227438, 224191, 225806, 225807, 228004, 228005, 228006, 224144, 224145, 224153, 226457)
m.execute(f"create temp table rc as select distinct c.stay_id from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where (x.itemid in {ACT} or (x.itemid=225965 and x.value='In use')) and x.value is not null and x.charttime>=c.intime and x.charttime<c.endt")
m.execute("create temp table rp as select distinct c.stay_id from coh c join mimiciv_icu.procedureevents p on p.stay_id=c.stay_id where p.itemid in (225441,225802,225803,225805,225809,225955) and p.starttime<c.endt and p.endtime>c.intime")
table(m.execute("""select c.era, count(*), round(100.0*avg((a.stay_id is not null)::int),2), round(100.0*avg((p.stay_id is not null)::int),2), round(100.0*avg((a.stay_id is not null and p.stay_id is null)::int),2), round(100.0*avg((a.stay_id is null and p.stay_id is not null)::int),2)
   from coh c left join rc a using(stay_id) left join rp p using(stay_id) group by 1 order by 1""").fetchall(), ['era','n','chart %','procedure %','chart only %','procedure only %'])
table(m.execute("select d.label, count(distinct p.stay_id) from mimiciv_icu.procedureevents p join mimiciv_icu.d_items d using(itemid) join coh c using(stay_id) where p.itemid in (225441,225802,225803,225805,225809,225955) group by 1 order by 2 desc").fetchall(), ['procedure','stays'], minn=(1, 10))

say('code status: chartevents + provider orders (New/Change), cohort')
m.execute("""create temp table cs as
   select c.stay_id, x.charttime t, case when x.value='Full code' then 0 when x.value='Comfort measures only' then 2 else 1 end lv, 'chart' src from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id where x.itemid in (223758,228687) and x.value is not null
   union all
   select c.stay_id, o.ordertime, case when regexp_matches(lower(d.field_value),'full code') then 0 else 1 end, 'poe' from coh c join mimiciv_hosp.poe o on o.hadm_id=c.hadm_id
      join mimiciv_hosp.poe_detail d on d.poe_id=o.poe_id and d.field_name='Code status' where o.order_type='General Care' and o.order_subtype='Code status' and o.transaction_type in ('New','Change')""")
table(m.execute("""select c.era, count(*) n, round(100.0*avg((a.stay_id is not null)::int),1) any_record_before_end, round(100.0*avg((b.stay_id is not null)::int),1) known_at_icu_admission, round(100.0*avg((coalesce(a.mx,0)>=1)::int),1) limitation_in_window, round(100.0*avg((coalesce(a.mx,0)=2)::int),1) cmo_in_window
   from coh c left join (select cs.stay_id, max(lv) mx from cs join coh k using(stay_id) where t < k.endt group by 1) a using(stay_id)
   left join (select distinct cs.stay_id from cs join coh k using(stay_id) where t <= k.intime + interval 1 hour) b using(stay_id) group by 1 order by 1""").fetchall(),
   ['era','n','any record %','known by ICU admission+1h %','any limitation %','CMO %'])
table(m.execute("""select coalesce(a.mx::varchar,'no record') max_level, count(*) n, round(100.0*count(*)/sum(count(*)) over (),1) pct from coh c left join (select cs.stay_id, max(lv) mx from cs join coh k using(stay_id) where t < k.endt group by 1) a using(stay_id) where c.icu_death and c.los_h<=168 group by 1 order by 1""").fetchall(), ['ICU deaths within window: max level','n','%'])
print('    hours from first limitation (level>=1) to ICU death, among ICU deaths (p10, p50, p90):', m.execute("""select round(quantile_cont(h,0.1),1), round(median(h),1), round(quantile_cont(h,0.9),1), count(*) from (select date_diff('minute', min(t), any_value(c.deathtime))/60.0 h from cs join coh c using(stay_id) where lv>=1 and c.icu_death and t<=c.deathtime group by cs.stay_id)""").fetchone())
print('    source of records:', m.execute("select src, count(*), count(distinct stay_id) from cs group by 1").fetchall())

say('extra: first vs last care unit of the cohort stays; location before the ICU stay (from transfers)')
table(m.execute("select case when last_careunit in (select u from icu_units) then 'last unit is an ICU' else last_careunit end, count(*) n from coh group by 1 order by 2 desc").fetchall(), minn=(1, 10))
table(m.execute("""with pv as (select c.stay_id, arg_max(t.careunit, t.intime) cu, arg_max(t.eventtype, t.intime) ev, max(t.intime) pt from coh c join mimiciv_hosp.transfers t on t.subject_id=c.subject_id and t.intime < c.intime and t.intime > c.intime - interval 14 day group by 1)
   select coalesce(ev,'(no earlier transfer row)') ev, coalesce(cu,'-') cu, count(*) n, round(median(date_diff('minute', pt, c.intime))/60.0,1) med_h_before from coh c left join pv using(stay_id) group by 1,2 order by 3 desc limit 25""").fetchall(),
   ['previous event','previous care unit','stays','median h before ICU'], minn=(2, 10))
say('done')
