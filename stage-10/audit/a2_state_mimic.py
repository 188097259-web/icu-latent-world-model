from common import *
m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('cohort'); N = mimic_cohort(m, verbose=False)
HOURS = m.execute("select sum(ceil(least(los_h,168))) from coh").fetchone()[0]
ERAS = [r[0] for r in m.execute("select distinct era from coh order by 1").fetchall()]
NERA = dict(m.execute("select era, count(*) from coh group by 1").fetchall())
print(f'    cohort {N:,} stays; {HOURS:,.0f} stay-hours in window; eras {ERAS}')

CH = [('hr', 220045, 'v', 20, 250),
      ('sbp', 220050, 'v', 40, 300), ('sbp', 225309, 'v', 40, 300), ('sbp', 220179, 'v', 40, 300),
      ('dbp', 220051, 'v', 10, 200), ('dbp', 225310, 'v', 10, 200), ('dbp', 220180, 'v', 10, 200),
      ('map', 220052, 'v', 20, 250), ('map', 225312, 'v', 20, 250), ('map', 220181, 'v', 20, 250),
      ('rr', 220210, 'v', 3, 70), ('rr', 224690, 'v', 3, 70),
      ('spo2', 220277, 'v', 50, 100),
      ('temp', 223762, 'v', 30, 43), ('temp', 223761, '(v-32)*5/9', 30, 43),
      ('gcs_eye', 220739, 'v', 1, 4), ('gcs_verbal', 223900, 'v', 1, 5), ('gcs_motor', 223901, 'v', 1, 6),
      ('rass', 228096, 'v', -5, 4),
      ('glucose', 225664, 'v', 20, 1500), ('glucose', 220621, 'v', 20, 1500), ('glucose', 226537, 'v', 20, 1500),
      ('fio2', 223835, 'case when v<=1 then v*100 else v end', 21, 100),
      ('peep', 220339, 'v', 0, 30), ('peep', 224700, 'v', 0, 30),
      ('o2_flow', 223834, 'v', 0, 100), ('o2_flow', 227582, 'v', 0, 100), ('o2_flow', 227287, 'v', 0, 100)]
TXT = [226732, 223849, 229314, 223758, 228687]
ids = sorted({c[1] for c in CH} | set(TXT))
say('scan chartevents (cohort stays, window)')
m.execute(f"""create temp table ce as select c.stay_id, c.era, x.itemid, x.valuenum v, x.value,
      cast(floor(date_diff('second', c.intime, x.charttime)/3600.0) as integer) h,
      date_diff('second', x.charttime, x.storetime)/60.0 delay_min, x.warning
   from coh c join mimiciv_icu.chartevents x on x.stay_id=c.stay_id
   where x.itemid in ({','.join(map(str, ids))}) and x.charttime >= c.intime and x.charttime < c.endt""")
lab = dict(m.execute("select itemid, label from mimiciv_icu.d_items").fetchall())
print(f'    rows kept {m.execute("select count(*) from ce").fetchone()[0]:,}')
say('chart items: var | itemid label | rows | stays% | stay-hours% | non-numeric% | <lo% | >hi% | p0.1 p1 p50 p99 p99.9 (converted) | entry delay min p50/p90 | stays% by era')
for var, it, conv, lo, hi in CH:
    e = conv.replace('v', 'v')
    r = m.execute(f"""select count(*), count(distinct stay_id), count(distinct stay_id::bigint*1000+h), 100.0*avg((v is null)::int),
          100.0*avg((({e}) < {lo})::int), 100.0*avg((({e}) > {hi})::int),
          quantile_cont({e},0.001), quantile_cont({e},0.01), median({e}), quantile_cont({e},0.99), quantile_cont({e},0.999),
          median(delay_min), quantile_cont(delay_min,0.9) from ce where itemid={it}""").fetchone()
    if not r[0]: print(f'    {var:10s} | {it} {lab[it][:26]:26s} | no rows'); continue
    era = dict(m.execute(f"select era, count(distinct stay_id) from ce where itemid={it} group by 1").fetchall())
    print(f'    {var:10s} | {it} {lab[it][:26]:26s} | {r[0]:>9,} | {100*r[1]/N:5.1f} | {100*r[2]/HOURS:5.1f} | {r[3]:4.1f} | {r[4] or 0:5.2f} | {r[5] or 0:5.2f} | '
          f'{r[6]:.4g} {r[7]:.4g} {r[8]:.4g} {r[9]:.4g} {r[10]:.4g} | {r[11]:.0f}/{r[12]:.0f} | ' + ' '.join(f'{100*era.get(x,0)/NERA[x]:.0f}' for x in ERAS))
say('combined coverage per variable (stays% with >=1 in-range value; stay-hours% with >=1 in-range value)')
for var in dict.fromkeys(c[0] for c in CH):
    parts = ' or '.join(f"(itemid={it} and ({conv}) between {lo} and {hi})" for v2, it, conv, lo, hi in CH if v2 == var)
    r = m.execute(f"select count(distinct stay_id), count(distinct stay_id::bigint*1000+h) from ce where {parts}").fetchone()
    print(f'    {var:10s} stays {100*r[0]/N:5.1f}%   stay-hours {100*r[1]/HOURS:5.1f}%')
say('temperature: Fahrenheit item values below 50 (probably Celsius typed into the F item) and Celsius item above 50')
print('   ', m.execute("select count(*) filter (where itemid=223761 and v<50), count(*) filter (where itemid=223761 and v between 25 and 45), count(*) filter (where itemid=223762 and v>50), count(*) filter (where itemid=223762 and v between 80 and 115) from ce").fetchone())
say('blood pressure: hours with both invasive and non-invasive MAP, and their difference')
print('   ', m.execute("""with a as (select stay_id, h, median(v) inv from ce where itemid in (220052,225312) and v between 20 and 250 group by 1,2),
     b as (select stay_id, h, median(v) nin from ce where itemid=220181 and v between 20 and 250 group by 1,2)
   select count(*) both_hours, round(median(inv-nin),1) med_diff, round(quantile_cont(inv-nin,0.05),1) p5, round(quantile_cont(inv-nin,0.95),1) p95 from a join b using(stay_id,h)""").fetchone())
say('GCS: text values of the verbal item, and share of charting times with all three components')
table(m.execute("select value, count(*) n from ce where itemid=223900 group by 1 order by 2 desc").fetchall(), minn=(1, 10))
print('   ', m.execute("""select count(*) times, round(100*avg((e and vb and mo)::int),1) pct_all3 from (select stay_id, h, bool_or(itemid=220739) e, bool_or(itemid=223900) vb, bool_or(itemid=223901) mo from ce where itemid in (220739,223900,223901) group by 1,2)""").fetchone())
say('text items: value sets (value, rows, stays)')
for it in TXT:
    print('  ', it, lab[it]); table(m.execute(f"select value, count(*) n, count(distinct stay_id) ns from ce where itemid={it} group by 1 order by 2 desc limit 45").fetchall(), minn=(1, 10))
say('O2 device: charting density (stay-hours% with a device record) and several devices charted at the same time')
print('   ', m.execute(f"select round(100.0*count(distinct stay_id::bigint*1000+h)/{HOURS},1) from ce where itemid=226732").fetchone())

LB = [('lactate', [50813, 52442, 53154], 0.1, 30), ('creat', [50912, 52546, 52024], 0.1, 25), ('bun', [51006, 52647], 1, 300),
      ('na', [50983, 52623, 50824, 52455], 100, 190), ('k', [50971, 52610, 50822, 52452], 1.5, 10), ('cl', [50902, 52535, 50806, 52434], 60, 150),
      ('hco3', [50882, 50803], 2, 60), ('glucose', [50931, 52569, 50809, 52027], 20, 1500), ('hgb', [51222, 50811, 51640], 2, 25),
      ('wbc', [51301, 51300], 0.1, 200), ('plt', [51265], 1, 2000), ('inr', [51237, 51675], 0.5, 20), ('bili', [50885], 0.1, 70),
      ('alb', [50862], 0.5, 7), ('mg', [50960], 0.3, 10), ('phos', [50970], 0.3, 20), ('ast', [50878], 1, 20000), ('alt', [50861], 1, 20000),
      ('ph', [50820], 6.5, 8.0), ('pao2', [50821], 20, 700), ('paco2', [50818], 5, 200), ('be', [50802], -40, 40), ('ica', [50808, 51624], 0.3, 3)]
lids = sorted({i for _, ii, _, _ in LB for i in ii} | {52033})
say('scan labevents (joined by subject_id and time, from 6 h before ICU admission)')
m.execute(f"""create temp table le as select c.stay_id, c.era, l.itemid, l.valuenum v, l.value, l.valueuom, l.specimen_id, l.flag,
      (l.hadm_id is null) no_hadm, date_diff('second', c.intime, l.charttime)/3600.0 hh,
      cast(floor(greatest(date_diff('second', c.intime, l.charttime),0)/3600.0) as integer) h,
      date_diff('second', l.charttime, l.storetime)/60.0 delay_min, (l.storetime is null) no_store
   from coh c join mimiciv_hosp.labevents l on l.subject_id=c.subject_id
   where l.itemid in ({','.join(map(str, lids))}) and l.charttime >= c.intime - interval 6 hour and l.charttime < c.endt""")
ll = dict(m.execute("select itemid, label || ' [' || coalesce(category,'') || ']' from mimiciv_hosp.d_labitems").fetchall())
print(f'    rows kept {m.execute("select count(*) from le").fetchone()[0]:,}')
say('lab items: var | itemid label | rows | stays% | non-numeric% | no hadm_id% | pre-ICU% | <lo% | >hi% | p0.1 p1 p50 p99 p99.9 | units | result delay min p50/p90/p99 | no storetime% | stays% by era')
for var, items, lo, hi in LB:
    for it in items:
        r = m.execute(f"""select count(*), count(distinct stay_id), 100.0*avg((v is null)::int), 100.0*avg(no_hadm::int), 100.0*avg((hh<0)::int), 100.0*avg((v<{lo})::int), 100.0*avg((v>{hi})::int),
              quantile_cont(v,0.001), quantile_cont(v,0.01), median(v), quantile_cont(v,0.99), quantile_cont(v,0.999),
              median(delay_min), quantile_cont(delay_min,0.9), quantile_cont(delay_min,0.99), 100.0*avg(no_store::int) from le where itemid={it}""").fetchone()
        if not r[0]: print(f'    {var:8s} | {it} {ll[it][:34]:34s} | no rows'); continue
        units = m.execute(f"select coalesce(valueuom,'(null)'), count(*) from le where itemid={it} group by 1 order by 2 desc").fetchall()
        era = dict(m.execute(f"select era, count(distinct stay_id) from le where itemid={it} group by 1").fetchall())
        q = ' '.join('NA' if x is None else f'{x:.4g}' for x in r[7:12])
        print(f'    {var:8s} | {it} {ll[it][:34]:34s} | {r[0]:>8,} | {100*r[1]/N:5.1f} | {r[2]:4.1f} | {r[3]:4.1f} | {r[4]:4.1f} | {r[5] or 0:5.2f} | {r[6] or 0:5.2f} | {q} | '
              + ','.join(f'{u}:{n}' for u, n in units[:3]) + f' | {r[12] or 0:.0f}/{r[13] or 0:.0f}/{r[14] or 0:.0f} | {r[15]:.1f} | ' + ' '.join(f'{100*era.get(x,0)/NERA[x]:.0f}' for x in ERAS))
say('combined lab coverage per variable (stays% with >=1 in-range value; mean in-range results per stay-day)')
for var, items, lo, hi in LB:
    r = m.execute(f"select count(distinct stay_id), count(*) from le where itemid in ({','.join(map(str, items))}) and v between {lo} and {hi}").fetchone()
    print(f'    {var:8s} stays {100*r[0]/N:5.1f}%   results per stay-day {24*r[1]/HOURS:5.2f}')
say('same variable from two analysers in the same hour: chemistry vs blood gas (hours with both, median difference gas - chem)')
for var, chem, gas in [('na', 50983, 50824), ('k', 50971, 50822), ('cl', 50902, 50806), ('glucose', 50931, 50809), ('hgb', 51222, 50811), ('creat', 50912, 52024), ('hco3', 50882, 50803)]:
    r = m.execute(f"""select count(*), round(median(g-c),2), round(quantile_cont(g-c,0.05),2), round(quantile_cont(g-c,0.95),2) from
        (select stay_id, h, median(v) c from le where itemid={chem} and v is not null group by 1,2) a join (select stay_id, h, median(v) g from le where itemid={gas} and v is not null group by 1,2) b using(stay_id,h)""").fetchone()
    print(f'    {var:8s} hours with both {r[0]:>7,}; gas - chem median {r[1]}, p5 {r[2]}, p95 {r[3]}')
say('blood gas specimen type (item 52033) attached to pO2 results via specimen_id')
table(m.execute("""select coalesce(s.sv,'(no specimen-type row)'), count(*) n, round(100.0*count(*)/sum(count(*)) over (),1) pct, round(median(p.v)) med_po2,
     round(100.0*count(*) filter (where p.hh<0)/count(*),1) pre_icu_pct
   from (select * from le where itemid=50821) p left join (select specimen_id, max("value") sv from le where itemid=52033 group by 1) s using(specimen_id) group by 1 order by 2 desc""").fetchall(), ['specimen','rows','%','median pO2','pre-ICU %'], minn=(1, 10))
print('    specimen-type coverage of pO2 rows by era:', m.execute("""select p.era, round(100.0*avg((s.specimen_id is not null)::int),1) from (select * from le where itemid=50821) p
   left join (select distinct specimen_id from le where itemid=52033) s using(specimen_id) group by 1 order by 1""").fetchall())
say('lab text results (valuenum null): top text values across audited items')
table(m.execute("select value, count(*) n from le where v is null and itemid<>52033 group by 1 order by 2 desc limit 12").fetchall(), minn=(1, 10))
say('duplicates: same stay, item and draw time with more than one row; with different values')
print('   ', m.execute("""select sum(n-1) extra_rows, sum((nv>1)::int) groups_with_conflict from (select stay_id, itemid, hh, count(*) n, count(distinct v) nv from le where itemid<>52033 group by 1,2,3 having count(*)>1)""").fetchone())

say('urine output (outputevents, official item list)')
UO = (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489)
m.execute(f"""create temp table uo as select c.stay_id, c.era, o.itemid, o.value v, cast(floor(date_diff('second', c.intime, o.charttime)/3600.0) as integer) h
   from coh c join mimiciv_icu.outputevents o on o.stay_id=c.stay_id where o.itemid in {UO} and o.charttime >= c.intime and o.charttime < c.endt""")
table(m.execute("""select u.itemid, d.label, count(*) n, count(distinct stay_id) stays, round(100.0*avg((v=0)::int),1) zero_pct, sum((v<0)::int) neg, round(median(v)) med, round(quantile_cont(v,0.99)) p99, round(quantile_cont(v,0.999)) p999, max(v) mx
   from uo u join mimiciv_icu.d_items d using(itemid) group by 1,2 order by 3 desc""").fetchall(), ['itemid','label','rows','stays','zero%','neg','median','p99','p99.9','max'])
r = m.execute(f"""select count(distinct stay_id), count(distinct stay_id::bigint*1000+h), count(*) from uo""").fetchone()
print(f'    stays with urine {100*r[0]/N:.1f}%; stay-hours with a record {100*r[1]/HOURS:.1f}%; records {r[2]:,}')
print('    hourly sum distribution (hours with a record):', m.execute("""select round(median(s)), round(quantile_cont(s,0.99)), round(quantile_cont(s,0.999)), sum((s>2000)::int), sum((s<0)::int) from (select stay_id, h, sum(case when itemid=227488 and v>0 then -v else v end) s from uo group by 1,2)""").fetchone(), '(median, p99, p99.9, n>2000, n<0)')
print('    first-24h total among stays with ICU stay >= 24 h and any record (median, p25, p75 mL):', m.execute("""select round(median(s)), round(quantile_cont(s,0.25)), round(quantile_cont(s,0.75)), count(*) from (select u.stay_id, sum(case when itemid=227488 and v>0 then -v else v end) s from uo u join coh c using(stay_id) where c.los_h>=24 and u.h<24 group by 1)""").fetchone())
print('    by era, stays% with urine:', m.execute("select era, round(100.0*count(distinct stay_id)/any_value(n),1) from uo join (select era, count(*) n from coh group by 1) using(era) group by 1 order by 1").fetchall())
say('done')
