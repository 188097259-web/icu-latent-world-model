import csv, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'audit'))
from common import *

OUT = Path(__file__).resolve().parents[2] / 'spec' / 'mappings'
OUT.mkdir(parents=True, exist_ok=True)

def dump(name, header, rows, stay_col=None, count_cols=()):
    n_sup = 0
    with open(OUT / name, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            r = list(r)
            if stay_col is not None and isinstance(r[stay_col], (int, float)) and r[stay_col] < 10:
                for c in count_cols: r[c] = '<10'
                n_sup += 1
            w.writerow(['' if v is None else v for v in r])
    print(f'    wrote {name}: {len(rows)} lines' + (f' ({n_sup} with counts suppressed)' if n_sup else ''))

def qa(title, rows, cls_i, n_i, top=8, label_i=0):
    tot = sum(r[n_i] for r in rows); done = sum(r[n_i] for r in rows if r[cls_i] not in (None, '', 'other', 'unmapped'))
    un = sorted([r for r in rows if r[cls_i] in (None, '', 'other', 'unmapped')], key=lambda r: -r[n_i])[:top]
    print(f'    {title}: {len(rows)} values; rows classified {100*done/max(tot,1):.1f}%; largest unclassified: ' + '; '.join(f'{str(r[label_i])[:40]} ({r[n_i]})' for r in un))

def first(pats, s):
    for cls, pat in pats:
        if re.search(pat, s): return cls
    return None

m = connect('MIMIC-IV-3.1/mimic.duckdb')
say('MIMIC: master item table (every itemid the extraction uses), labels read from the dictionaries')
CH = {220045: 'hr', 220050: 'sbp|invasive', 225309: 'sbp|invasive', 220051: 'dbp|invasive', 225310: 'dbp|invasive', 220052: 'map|invasive', 225312: 'map|invasive',
      220179: 'sbp|noninvasive', 220180: 'dbp|noninvasive', 220181: 'map|noninvasive', 220210: 'rr', 224690: 'rr', 220277: 'spo2', 223761: 'temp|fahrenheit', 223762: 'temp|celsius',
      220739: 'gcs_eye', 223900: 'gcs_verbal', 223901: 'gcs_motor', 228096: 'rass', 225664: 'glucose|fingerstick', 223835: 'fio2', 220339: 'peep', 226732: 'o2_device',
      223849: 'vent_mode', 229314: 'vent_mode|hamilton', 223834: 'o2_flow', 227582: 'o2_flow', 223758: 'care_limit', 228687: 'care_limit',
      226512: 'weight_kg|kg', 226531: 'weight_kg|lbs', 224639: 'weight_kg|kg daily', 226730: 'height_cm',
      **{i: 'rrt_on|chart active' for i in (226499, 224154, 225183, 227438, 224191, 225806, 225807, 228004, 228005, 228006, 224144, 224145, 224153, 226457)}, 225965: "rrt_on|value 'In use'"}
LB = {50813: 'lactate', 53154: 'lactate', 50912: 'creat', 52546: 'creat', 52024: 'creat|blood gas', 51006: 'bun', 52647: 'bun', 50983: 'na', 52623: 'na', 50824: 'na|blood gas',
      50971: 'k', 52610: 'k', 50822: 'k|blood gas', 50902: 'cl', 52535: 'cl', 50806: 'cl|blood gas', 50882: 'hco3', 50803: 'hco3|blood gas', 50931: 'glucose', 52569: 'glucose', 50809: 'glucose|blood gas',
      51222: 'hgb', 50811: 'hgb|blood gas', 51301: 'wbc', 51265: 'plt', 51237: 'inr', 50885: 'bili', 50862: 'alb', 50960: 'mg', 50970: 'phos', 50878: 'ast', 50861: 'alt',
      50820: 'ph|arterial only', 50821: 'pao2|arterial only', 50818: 'paco2|arterial only', 50802: 'be|arterial only', 50808: 'ica', 51624: 'ica', 52033: 'specimen type', 50816: 'fio2|supplement to chartevents 223835'}
OE = {**{i: 'urine' for i in (226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558)},
      227488: 'urine_irrig|any record in an hour: urine of that hour is NULL and urine_irrig = 1', 227489: 'urine_irrig|any record in an hour: urine of that hour is NULL and urine_irrig = 1'}
IE = {221906: 'norepi', 221289: 'epi', 221749: 'phenyl', 229630: 'phenyl', 229632: 'phenyl', 221662: 'dopa', 222315: 'vasopressin', 221653: 'dobutamine', 221986: 'milrinone',
      222042: 'antihtn', 229624: 'antihtn', 229234: 'antihtn', 225153: 'antihtn', 221429: 'antihtn', 222051: 'antihtn', 222056: 'antihtn',
      222168: 'sedative', 221668: 'sedative', 221385: 'sedative', 225150: 'sedative', 229420: 'sedative', 221712: 'sedative', 221744: 'opioid', 225942: 'opioid', 225154: 'opioid', 221833: 'opioid',
      221555: 'nmb', 229233: 'nmb', 222062: 'nmb', 223258: 'insulin', 221794: 'diuretic|any row', 228340: 'diuretic|any row', 229639: 'diuretic|any row',
      225168: 'blood|any row', 220970: 'blood|any row', 225170: 'blood|any row', 225171: 'blood|any row',
      225166: 'k_repl|any row', 227522: 'k_repl|any row', 225834: 'k_repl|any row', 222011: 'mg_repl|any row', 227523: 'mg_repl|any row', 220995: 'bicarb|any row', 227533: 'bicarb|any row',
      227528: 'fluid|EXCLUDED (CRRT citrate)', 227529: 'fluid|EXCLUDED (CRRT citrate)'}
PE = {225792: 'vent_on', 225441: 'rrt_on', 225802: 'rrt_on', 225803: 'rrt_on', 225805: 'rrt_on', 225809: 'rrt_on', 225955: 'rrt_on'}
di = {r[0]: r[1:] for r in m.execute("select itemid, label, linksto, category, unitname from mimiciv_icu.d_items").fetchall()}
dl = {r[0]: r[1:] for r in m.execute("select itemid, label, fluid, category from mimiciv_hosp.d_labitems").fetchall()}
rows, bad = [], []
for tb, d in (('chartevents', CH), ('outputevents', OE), ('inputevents', IE), ('procedureevents', PE)):
    for it, v in d.items():
        if it not in di or di[it][1] != tb: bad.append((tb, it, di.get(it)))
        var, _, note = v.partition('|'); rows.append((tb, it, di.get(it, ('?',))[0], var, note, di.get(it, (None, None, None, None))[3] or ''))
for it, v in LB.items():
    if it not in dl: bad.append(('labevents', it, None))
    var, _, note = v.partition('|'); rows.append(('labevents', it, dl.get(it, ('?',))[0], var, note, (dl.get(it, (None, '', ''))[1] or '') + ' / ' + (dl.get(it, (None, '', ''))[2] or '')))
print('    itemids missing from the dictionary or linked to another table:', bad if bad else 'none')
dump('mimic_items.csv', ['table', 'itemid', 'label', 'variable', 'note', 'unit_or_fluid_category'], rows)

say('MIMIC: O2 delivery device values (226732) -> o2_support level')
O2M = {'None': 0, 'Nasal cannula': 1, 'Face tent': 1, 'Aerosol-cool': 1, 'Non-rebreather': 1, 'Venti mask': 1, 'Medium conc mask': 1, 'Oxymizer': 1, 'High flow neb': 1, 'Ultrasonic neb': 1, 'Vapomist': 1,
       'Trach mask': 1, 'T-piece': 1, 'Tracheostomy tube': 1, 'High flow nasal cannula': 2, 'Bipap mask': 2, 'CPAP mask': 2, 'Endotracheal tube': 3}
r = m.execute("select trim(value) v, count(*) n, count(distinct stay_id) ns from mimiciv_icu.chartevents where itemid=226732 and value is not null group by 1 order by 2 desc").fetchall()
rows = [(v, O2M.get(v), 'tracheostomy: level 3 only with an invasive ventilator mode at the same time' if v == 'Tracheostomy tube' else '', n, ns) for v, n, ns in r]
qa('O2 device', rows, 1, 3); dump('mimic_o2_device.csv', ['value_trimmed', 'o2_support_level', 'note', 'rows', 'stays'], rows, 4, (3, 4))

say('MIMIC: ventilator mode values (223849, 229314) -> class, using the two official whitelists')
INV_MODE = {'(S) CMV','APRV','APRV/Biphasic+ApnPress','APRV/Biphasic+ApnVol','APV (cmv)','Ambient','Apnea Ventilation','CMV','CMV/ASSIST','CMV/ASSIST/AutoFlow','CMV/AutoFlow','CPAP/PPS','CPAP/PSV','CPAP/PSV+Apn TCPL','CPAP/PSV+ApnPres','CPAP/PSV+ApnVol','MMV','MMV/AutoFlow','MMV/PSV','MMV/PSV/AutoFlow','P-CMV','PCV+','PCV+/PSV','PCV+Assist','PRES/AC','PRVC/AC','PRVC/SIMV','PSV/SBT','SIMV','SIMV/AutoFlow','SIMV/PRES','SIMV/PSV','SIMV/PSV/AutoFlow','SIMV/VOL','SYNCHRON MASTER','SYNCHRON SLAVE','VOL/AC'}
INV_HAM = {'APRV','APV (cmv)','Ambient','(S) CMV','P-CMV','SIMV','APV (simv)','P-SIMV','VS','ASV'}; NIV_HAM = {'DuoPaP', 'NIV', 'NIV-ST'}
r = m.execute("select itemid, value, count(*) n, count(distinct stay_id) ns from mimiciv_icu.chartevents where itemid in (223849,229314) and value is not null group by 1,2 order by 3 desc").fetchall()
rows = [(it, v, 'invasive' if (it == 223849 and v in INV_MODE) or (it == 229314 and v in INV_HAM) else 'noninvasive' if (it == 229314 and v in NIV_HAM) else 'unmapped', n, ns) for it, v, n, ns in r]
qa('vent mode', rows, 2, 3, label_i=1); dump('mimic_vent_mode.csv', ['itemid', 'value', 'class', 'rows', 'stays'], rows, 4, (3, 4))

say('MIMIC: items in the IV antibiotic category and in the fluid categories')
r = m.execute("""select i.itemid, d.label, d.category, count(*) n, count(distinct i.stay_id) ns from mimiciv_icu.inputevents i join mimiciv_icu.d_items d using(itemid) where i.ordercategoryname='08-Antibiotics (IV)' group by 1,2,3 order by 4 desc""").fetchall()
rows = [(it, lab, cat, 1 if cat == 'Antibiotics' else 0, n, ns) for it, lab, cat, n, ns in r]
print('    d_items categories inside 08-Antibiotics (IV):', sorted({(x[2], x[3]) for x in rows}))
dump('mimic_abx_items.csv', ['itemid', 'label', 'd_items_category', 'is_antibiotic', 'rows', 'stays'], rows, 5, (4, 5))
r = m.execute("""select i.itemid, d.label, i.ordercategoryname, lower(i.amountuom) u, count(*) n, count(distinct i.stay_id) ns from mimiciv_icu.inputevents i join mimiciv_icu.d_items d using(itemid)
   where i.ordercategoryname in ('02-Fluids (Crystalloids)','03-IV Fluid Bolus','04-Fluids (Colloids)') group by 1,2,3,4 order by 5 desc""").fetchall()
rows = [(it, lab, cat, u, 1 if (u == 'ml' and it not in (227528, 227529)) else 0, n, ns) for it, lab, cat, u, n, ns in r]
print('    amount units in the three fluid categories:', sorted({x[3] for x in rows}))
dump('mimic_fluid_items.csv', ['itemid', 'label', 'ordercategoryname', 'amountuom_lower', 'counts_as_fluid_volume', 'rows', 'stays'], rows, 6, (5, 6))

say('MIMIC: code status strings (chart items and provider orders) -> level')
def cs_level(v):
    s = v.strip().lower()
    if s == 'full code' or s.startswith('resuscitate (full code)') or s.startswith('full code'): return 0
    if 'comfort measures' in s: return 2
    if re.search(r'dnr|dni|dnar|do not resuscitate|do not intubate', s): return 1
    return None
r = m.execute("select 'chartevents ' || itemid src, value, count(*) n, count(distinct stay_id) ns from mimiciv_icu.chartevents where itemid in (223758,228687) and value is not null group by 1,2").fetchall()
r += m.execute("""select 'poe ' || o.transaction_type, d.field_value, count(*) n, count(distinct o.hadm_id) from mimiciv_hosp.poe o join mimiciv_hosp.poe_detail d on d.poe_id=o.poe_id and d.field_name='Code status'
   where o.order_type='General Care' and o.order_subtype='Code status' group by 1,2""").fetchall()
rows = sorted([(src, v, cs_level(v) if not src.endswith('D/C') else None, 'ignored (discontinue)' if src.endswith('D/C') else '', n, ns) for src, v, n, ns in r], key=lambda x: -x[4])
qa('code status', [x for x in rows if x[3] == ''], 2, 4, label_i=1); dump('mimic_code_status.csv', ['source', 'value', 'care_limit_level', 'note', 'rows', 'stays_or_admissions'], rows, 5, (4, 5))

say('MIMIC: location before / after the ICU stay (transfers) -> admit_source / icu_disch_to')
N = mimic_cohort(m, verbose=False)
def src_class(ev, cu):
    if ev is None or ev == 'discharge': return 'direct'
    if ev == 'ED' or (cu or '').startswith('Emergency Department'): return 'emergency'
    if cu in ('PACU', 'Discharge Lounge'): return 'operating_room'
    return 'ward_or_other_unit'
r = m.execute("""with pv as (select stay_id, cu, ev from (select c.stay_id, t.careunit cu, t.eventtype ev, row_number() over (partition by c.stay_id order by t.intime desc, (t.eventtype='discharge')::int, t.transfer_id desc) rn
        from coh c join mimiciv_hosp.transfers t on t.subject_id=c.subject_id and t.intime < c.intime and t.intime > c.intime - interval 14 day) where rn=1)
   select ev, cu, count(*) n from coh c left join pv using(stay_id) group by 1,2 order by 3 desc, 1, 2""").fetchall()
rows = [(ev or '(none)', cu or '', src_class(ev, cu), n) for ev, cu, n in r]
print('    admit_source distribution (%):', {k: round(100*sum(x[3] for x in rows if x[2] == k)/N, 1) for k in ('emergency', 'operating_room', 'ward_or_other_unit', 'direct')})
dump('mimic_prev_location.csv', ['previous_eventtype', 'previous_careunit', 'admit_source', 'stays'], rows, 3, (3,))
def dst_class(ev, cu, icu):
    if ev is None: return 'no_later_row'
    if ev == 'discharge': return 'left_hospital (death if icu_death = 1)'
    if icu: return 'other_icu'
    if re.search(r'Intermediate|Stepdown|Step', cu or ''): return 'stepdown'
    return 'ward_or_other_unit'
r = m.execute("""with nx as (select stay_id, cu, ev from (select c.stay_id, t.careunit cu, t.eventtype ev, row_number() over (partition by c.stay_id order by t.intime, t.transfer_id) rn
        from coh c join mimiciv_hosp.transfers t on t.hadm_id=c.hadm_id and t.intime >= c.outtime) where rn=1)
   select ev, cu, cu in (select u from icu_units) icu, count(*) n, sum(c.icu_death::int) deaths from coh c left join nx using(stay_id) group by 1,2,3 order by 4 desc, 1, 2""").fetchall()
rows = [(ev or '(none)', cu or '', dst_class(ev, cu, icu), n, d) for ev, cu, icu, n, d in r]
print('    icu_disch_to distribution (%):', {k: round(100*sum(x[3] for x in rows if x[2] == k)/N, 1) for k in sorted({x[2] for x in rows})}, '| ICU deaths by class:', {k: sum(x[4] for x in rows if x[2] == k) for k in sorted({x[2] for x in rows})})
dump('mimic_next_location.csv', ['next_eventtype', 'next_careunit', 'icu_disch_to', 'stays', 'icu_deaths'], rows, 3, (3, 4))

say('MIMIC: systemic steroid prescriptions (drug string, route) -> included or not')
ST = r'hydrocortisone|methylprednisolone|dexamethasone|prednisone|prednisolone'
SYS = {'IV', 'IV DRIP', 'IV BOLUS', 'IVPB', 'PO', 'PO/NG', 'NG', 'ORAL', 'IM'}
r = m.execute(f"select lower(drug) d, coalesce(route,'(null)') rt, count(*) n, count(distinct hadm_id) na from mimiciv_hosp.prescriptions where regexp_matches(lower(drug),'{ST}') group by 1,2 order by 3 desc").fetchall()
rows = [(d, rt, 1 if rt in SYS and not re.search(r'cream|ointment|oint|ophth|otic|topical|lotion|enema|supp|nasal|inhal|eye|ear|foam|gel|solution drops', d) else 0, n, na) for d, rt, n, na in r]
print('    routes and share of rows:', sorted(((rt, sum(x[3] for x in rows if x[1] == rt)) for rt in {x[1] for x in rows}), key=lambda t: -t[1])[:12])
print('    included rows %:', round(100*sum(x[3] for x in rows if x[2])/sum(x[3] for x in rows), 1))
dump('mimic_steroid_rx.csv', ['drug_lower', 'route', 'systemic_steroid', 'rows', 'admissions'], rows, 4, (3, 4))

e = connect('eicu_v2.duckdb')
say('eICU: infusiondrug names -> drug class, unit class, premix concentration')
DRUG = [('epidural(excluded)', r'epidural'), ('norepi', r'norepi|levophed|\blevo\b'), ('epi', r'^epi( |n)|epineph|adrenalin'), ('phenyl', r'phenyleph|neo[- ]?syn'), ('dopa', r'dopamine'),
        ('vasopressin', r'vasopressin|pitressin'), ('dobutamine', r'dobu'), ('milrinone', r'milr[io]none|primacor'),
        ('sedative', r'propofol|diprivan|midazolam|versed|lorazepam|ativan|dexmedetomidine|precedex|ketamine'), ('opioid', r'fentanyl|sublimaze|morphine|hydromorphone|dilaudid|remifentanil'),
        ('nmb', r'cisatracurium|nimbex|atracurium|vecuronium|rocuronium|zemuron|pancuronium'), ('insulin', r'insulin'), ('bicarb', r'bicarb'),
        ('antihtn', r'nicardipine|cardene|clevidipine|cleviprex|labetalol|esmolol|brevibloc|nitroprusside|nipride|nitroglycerin|tridil|\bntg\b'), ('diuretic', r'furosemide|lasix|bumetanide|bumex')]
UNIT = [('mcg/kg/min', r'mcg/kg/min'), ('mcg/kg/hr', r'mcg/kg/hr'), ('nanograms/kg/min', r'nanograms?/kg/min'), ('mg/kg/min', r'mg/kg/min'), ('mg/kg/hr', r'mg/kg/hr'), ('units/kg/hr', r'units/kg/hr'),
        ('mcg/min', r'mcg/min'), ('mcg/hr', r'mcg/hr'), ('mg/min', r'mg/min'), ('mg/hr', r'mg/hr'), ('units/min', r'units/min'), ('units/hr', r'units/hr'), ('ml/hr', r'ml/hr'), ('empty ()', r'\(\s*\)'), ('unknown', r'unknown')]
r = e.execute("""select i.drugname, count(*) n, count(distinct i.patientunitstayid) ns, count(distinct p.hospitalid) nh, round(100.0*avg((try_cast(i.drugrate as double) is not null)::int),1) numeric_pct,
      round(100.0*avg((coalesce(i.drugamount,0)>0 and coalesce(i.volumeoffluid,0)>0)::int),1) conc_pct from eicu.infusiondrug i join eicu.patient p using(patientunitstayid) group by 1""").fetchall()
rows = []
for name, n, ns, nh, npct, cpct in r:
    s = (name or '').lower(); cls = first(DRUG, s)
    if cls and re.search(r'/vaso|w/ levo', s) and cls == 'norepi': cls = 'combination(unmapped)'
    pm = re.search(r'(\d+(?:\.\d+)?)\s*(mg|mcg|units?)\b[^()]*?(\d+)\s*ml', s)
    rows.append((name, cls or 'other', first(UNIT, s) or 'none', pm.group(1) if pm else '', pm.group(2) if pm else '', pm.group(3) if pm else '', n, ns, nh, npct, cpct))
rows.sort(key=lambda x: -x[6])
print('    rows by class (%):', {k: round(100*sum(x[6] for x in rows if x[1] == k)/sum(x[6] for x in rows), 1) for k in sorted({x[1] for x in rows})})
print('    largest names left in "other":', [(x[0], x[6]) for x in rows if x[1] == 'other'][:25])
print('    names caught by the epidural exclusion:', [(x[0], x[6]) for x in rows if x[1].startswith('epidural')][:8])
for d in ('norepi', 'epi', 'phenyl', 'dopa', 'vasopressin'):
    tot = sum(x[6] for x in rows if x[1] == d)
    print(f'    {d:12s} unit classes (% of rows):', {u: round(100*sum(x[6] for x in rows if x[1] == d and x[2] == u)/tot, 1) for u in sorted({x[2] for x in rows if x[1] == d})}, '| ml/hr names with a premix strength in the name:', sum(1 for x in rows if x[1] == d and x[2] == 'ml/hr' and x[3]))
dump('eicu_infusion_names.csv', ['drugname', 'drug_class', 'unit_class', 'premix_amount', 'premix_unit', 'premix_ml', 'rows', 'stays', 'hospitals', 'numeric_rate_pct', 'has_concentration_pct'], [x for x in rows if x[1] != 'other'], 7, (6, 7, 8, 9, 10))

say('eICU: oxygen device values (nursecharting O2 Admin Device; respiratorycharting O2 Device / Oxygen Delivery Method) -> level')
O2E = [(3, r'^(ventilator|vent|vented|on vent|ett|mechanical ventilat\w*|simv|ac|prvc|trach ?/ ?vent|trach to vent|vent ?/ ?trach|ventilator/trach|trach vent)$'),
       (2, r'bi-?pap|cpap|\bniv\b|hfnc|high ?flow n|heated high|hi-? ?flow|hiflow|^highflow$|optiflow|vapotherm|airvo|^high flow$'),
       (0, r'^(ra|r/a|room air|roomair|none|none \(room air\)|rm air)$'),
       (1, r'cann?ula|^n/?c$|^nc |mask|venturi|venti|non-?rebreather|\bnrb\b|aerosol|trach collar|trach mask|^tc$|^tm$|^vm$|^cam$|misty|t-?piece|ox[yi]mizer|oxymask|face tent|blow-?by|simple|tent|^\d+(\.\d+)? ?l(pm)?$')]
r = e.execute("""select 'nursecharting|O2 Admin Device' src, lower(trim(n.nursingchartvalue)) v, count(*) n, count(distinct n.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.nursecharting n join eicu.patient p using(patientunitstayid) where n.nursingchartcelltypevallabel='O2 Admin Device' group by 1,2
   union all select 'respiratorycharting|' || r.respchartvaluelabel, lower(trim(r.respchartvalue)), count(*), count(distinct r.patientunitstayid), count(distinct p.hospitalid) from eicu.respiratorycharting r join eicu.patient p using(patientunitstayid) where r.respchartvaluelabel in ('O2 Device','Oxygen Delivery Method') group by 1,2""").fetchall()
rows = sorted([(src, v, first(O2E, v or ''), n, ns, nh) for src, v, n, ns, nh in r], key=lambda x: -x[3])
qa('O2 device', rows, 2, 3, top=14, label_i=1)
print('    rows by level (%):', {str(k): round(100*sum(x[3] for x in rows if x[2] == k)/sum(x[3] for x in rows), 1) for k in (0, 1, 2, 3, None)})
dump('eicu_o2_device.csv', ['source', 'value_lower_trimmed', 'o2_support_level', 'rows', 'stays', 'hospitals'], rows, 4, (3, 4, 5))

say('eICU: treatment strings -> ventilation / oxygen / RRT / transfusion evidence')
def trt_class(s):
    l = s.lower()
    if 'mechanical ventilation' in l and 'non-invasive' not in l: return 'vent_invasive'
    if 'non-invasive ventilation' in l: return 'niv'
    if 'oxygen therapy' in l: return 'oxygen'
    if re.search(r'insertion of venous catheter|arteriovenous shunt', l): return 'rrt_access(not counted)'
    if re.search(r'\|dialysis\|(hemodialysis|c v v h|peritoneal dialysis|ultrafiltration|sled)', l) or l.endswith('treatment of hyperkalemia|dialysis'): return 'rrt'
    if 'blood product administration' in l: return 'transfusion'
    return None
r = e.execute("""select t.treatmentstring, count(*) n, count(distinct t.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.treatment t join eicu.patient p using(patientunitstayid)
   where regexp_matches(lower(t.treatmentstring),'ventilation|oxygen therapy|dialysis|c v v h|ultrafiltration|blood product|transfus|intubat|cpap') group by 1 order by 2 desc""").fetchall()
rows = [(s, trt_class(s), n, ns, nh) for s, n, ns, nh in r]
qa('treatment strings', rows, 1, 2, top=10)
print('    stays-weighted rows by class:', {k: sum(x[2] for x in rows if x[1] == k) for k in sorted({str(x[1]) for x in rows})})
dump('eicu_treatment_strings.csv', ['treatmentstring', 'class', 'rows', 'stays', 'hospitals'], [x for x in rows if x[1]], 3, (2, 3, 4))

say('eICU: intake/output cell paths -> urine / dialysis / IV fluid / blood product')
sql = open(ROOT / 'eICU-2.0' / '文档' / '官方派生概念SQL_Postgres语法' / 'pivoted' / 'pivoted-uo.sql', encoding='utf-8').read()
UO_EXACT = {s for s in re.findall(r"'(flowsheet\|Flowsheet Cell Labels\|I&O\|Output \(ml\)\|[^'%]+)'", sql)}
PRE = 'flowsheet|Flowsheet Cell Labels|I&O|'
FL = r"^(ns|nss|normal saline|0\.9|sodium chloride|nacl|lr|lactated|ringer|d5|d10|dextrose|1/2 ?ns|0\.45|plasma-?lyte|normosol|isolyte|albumin|hespan|hetastarch|crystalloid|colloid|ivf|iv fluid|bolus|volume \(ml\)-(0\.9|0\.45|sodium chloride|lactated|dextrose|plasma|albumin))"
EX = r"total|flush|p\.o\.|oral|enteral|tube|tpn|ppn|lipid|blood|prbc|ffp|platelet|med|propofol|fentanyl|norepi|insulin|heparin|potassium|kcl"
def io_class(path, label):
    l = path.lower(); lab = (label or '').lower().strip()
    if path.startswith(PRE + 'Output (ml)|'):
        tail = path[len(PRE + 'Output (ml)|'):]
        if re.search(r'count|occurrence|7 ?am ?- ?7 ?pm|end shift', lab): return 'urine_count_or_shift_total(excluded)' if re.search(r'urin|void', lab) else None
        if path in UO_EXACT: return 'urine'
        tl = tail.lower()
        if tl.startswith('foley') and not re.search(r'pacu|or|ir', l): return 'urine'
        if re.search(r'^output.*(urinary catheter|urethral catheter|external urethral)', tl) or tl.startswith('urine output (ml)') or tl.startswith('urinary catheter output') or tl.startswith('voided amount'): return 'urine'
        if re.search(r'crrt|ultrafiltration|hemodialysis|dialysis', tl): return 'dialysis'
        if re.search(r'urin|foley|void', tl): return 'urine_like(unmapped)'
        return None
    if path.startswith(PRE + 'Dialysis (ml)|'): return 'dialysis'
    if path.startswith(PRE + 'Intake (ml)|'):
        if re.search(r'prbc|rbc|ffp|fresh frozen|platelet|cryo|transfus|^blood products$', lab) and 'ns for blood' not in lab: return 'blood'
        if re.search(FL, lab) and not re.search(EX, lab): return 'fluid'
    return None
r = e.execute("""select x.cellpath, x.celllabel, count(*) n, count(distinct x.patientunitstayid) ns, count(distinct p.hospitalid) nh, round(median(x.cellvaluenumeric)) med from eicu.intakeoutput x join eicu.patient p using(patientunitstayid) group by 1,2""").fetchall()
rows = sorted([(path, lab, io_class(path, lab), n, ns, nh, med) for path, lab, n, ns, nh, med in r], key=lambda x: -x[3])
for k in ('urine', 'urine_like(unmapped)', 'urine_count_or_shift_total(excluded)', 'dialysis', 'fluid', 'blood'):
    sel = [x for x in rows if x[2] == k]; print(f'    {k:38s} paths {len(sel):>5}; rows {sum(x[3] for x in sel):>9,}; top: ' + '; '.join(f'{x[1]} ({x[3]})' for x in sel[:4]))
print('    largest intake labels NOT classified:', [(x[1], x[3], x[5]) for x in rows if x[2] is None and x[0].startswith(PRE + 'Intake (ml)|')][:22])
dump('eicu_io_paths.csv', ['cellpath', 'celllabel', 'class', 'rows', 'stays', 'hospitals', 'median_ml'], [x for x in rows if x[2]], 4, (3, 4, 5, 6))

say('eICU: medication orders -> drug class by name and by HICL code; route classes')
MED = {'steroid': r'hydrocortisone|solu-?cortef|methylprednisolone|solu-?medrol|dexamethasone|decadron|prednisone|prednisolone',
       'loop_diuretic': r'furosemide|lasix|bumetanide|bumex|torsemide|demadex', 'potassium': r'potassium chl|potassium phos|\bkcl\b|k-dur|klor|k-?phos', 'magnesium': r'magnesium sulf|mag sulf', 'bicarbonate': r'sodium bicarb',
       'antibiotic': r'vancomycin|vancocin|piperacillin|zosyn|cefepime|maxipime|ceftriaxone|rocephin|meropenem|merrem|levofloxacin|levaquin|azithromycin|zithromax|metronidazole|flagyl|cefazolin|ancef|kefzol|ciprofloxacin|cipro\b|ampicillin|unasyn|clindamycin|cleocin|gentamicin|tobramycin|amikacin|linezolid|zyvox|ertapenem|invanz|imipenem|primaxin|aztreonam|azactam|ceftazidime|fortaz|doxycycline|sulfamethoxazole|bactrim|septra|nafcillin|oxacillin|penicillin|cefoxitin|cefuroxime|ceftaroline|daptomycin|cubicin|tigecycline|moxifloxacin|avelox|cefotaxime|cefotetan|erythromycin|rifampin|colistin|polymyxin b|micafungin|fluconazole|caspofungin|acyclovir'}
rows_n, rows_h = [], []
for cls, pat in MED.items():
    r = e.execute(f"select lower(drugname) d, count(*) n, count(distinct x.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.medication x join eicu.patient p using(patientunitstayid) where regexp_matches(lower(drugname),'{pat}') and x.drugordercancelled is distinct from true group by 1").fetchall()
    rows_n += [(cls, d, n, ns, nh) for d, n, ns, nh in r]
    h = e.execute(f"""select x.drughiclseqno, count(*) filter (where coalesce(drugname,'')<>'') named, round(avg(regexp_matches(lower(drugname),'{pat}')::int) filter (where coalesce(drugname,'')<>''),3) shr,
          count(*) filter (where coalesce(drugname,'')='') unnamed, mode(lower(drugname)) filter (where coalesce(drugname,'')<>'') example from eicu.medication x
        where x.drughiclseqno is not null and x.drughiclseqno>0 and x.drugordercancelled is distinct from true group by 1 having count(*) filter (where coalesce(drugname,'')<>'' and regexp_matches(lower(drugname),'{pat}')) >= 10""").fetchall()
    keep = [(cls, c, named, shr, unnamed, ex) for c, named, shr, unnamed, ex in h if shr >= 0.9]
    rows_h += keep
    print(f'    {cls:14s} distinct names {len(r):>5}; HICL codes kept {len(keep):>3} (share>=0.9), rejected {len(h)-len(keep)}; unnamed rows recovered through HICL {sum(k[4] for k in keep):,}')
dump('eicu_medication_names.csv', ['class', 'drugname_lower', 'rows', 'stays', 'hospitals'], sorted(rows_n, key=lambda x: (x[0], -x[2])), 3, (2, 3, 4))
dump('eicu_medication_hicl.csv', ['class', 'drughiclseqno', 'named_rows', 'share_of_named_rows_matching', 'unnamed_rows', 'most_common_name'], sorted(rows_h, key=lambda x: (x[0], -x[2])))
ROUTE = [('iv', r'^(iv|ivp|ivpb|inj|intraven|central iv|iv push|iv piggyback|iv drip|iv infusion|iv-|ivf|intra-?ven|periph|picc|cvc)|intraven|ivpb|iv push'), ('enteral', r'^(po|oral|ng|og|per tube|peg|g tube|gt|feeding|by mouth|j tube|dobhoff|enteral|pt|ngt|dht|ogt|per ng|per og|sl|subling|buccal)|oral|tube|mouth'),
         ('im', r'^(im|intramusc)'), ('subcutaneous', r'subq|subcut|^sc$|^sq|sub-q'), ('local', r'topical|^tp$|^top$|ophth|eye|otic|ear|nasal|inhal|^inh$|neb|rectal|^pr$|^re$|rect|vaginal|transderm|^td$|patch|throat|epidural|intrathec|irrig|swish')]
r = e.execute("select lower(trim(coalesce(routeadmin,''))) rt, count(*) n, count(distinct x.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.medication x join eicu.patient p using(patientunitstayid) where x.drugordercancelled is distinct from true group by 1").fetchall()
rows = sorted([(rt, first(ROUTE, rt) or 'unknown', n, ns, nh) for rt, n, ns, nh in r], key=lambda x: -x[2])
print('    route classes (% of orders):', {k: round(100*sum(x[2] for x in rows if x[1] == k)/sum(x[2] for x in rows), 1) for k in ('iv', 'enteral', 'im', 'subcutaneous', 'local', 'unknown')}, '| largest unknown:', [(x[0], x[2]) for x in rows if x[1] == 'unknown'][:8])
dump('eicu_routes.csv', ['routeadmin_lower_trimmed', 'route_class', 'orders', 'stays', 'hospitals'], rows, 3, (2, 3, 4))

say('eICU: past-history paths -> comorbidity')
PH = [('chronic_dialysis', r'renal failure - hemodialysis|renal failure - peritoneal dialysis'), ('ckd', r'/renal insufficiency/|/renal failure/'), ('diabetes', r'insulin dependent diabetes/|non-insulin dependent diabetes/'),
      ('hiv', r'/hiv \(only\)/|/aids/'), ('copd', r'/copd/'), ('chf', r'/congestive heart failure/'), ('cirrhosis', r'/cirrhosis/'), ('metastatic_cancer', r'/metastases/'),
      ('leukemia', r'leukemia'), ('lymphoma', r'lymphoma'), ('immunosupp', r'immunosuppression within past 6 months|recent steroid use|chemotherapy within past|radiation therapy within past 6')]
r = e.execute("select h.pasthistorypath, count(*) n, count(distinct h.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.pasthistory h join eicu.patient p using(patientunitstayid) group by 1").fetchall()
rows = []
for path, n, ns, nh in r:
    l = path.lower()
    for cls, pat in PH:
        if re.search(pat, l): rows.append((cls, path, n, ns, nh))
rows.sort(key=lambda x: (x[0], -x[3]))
print('    paths per class:', {k: len([x for x in rows if x[0] == k]) for k, _ in PH})
dump('eicu_pasthistory_paths.csv', ['comorbidity', 'pasthistorypath', 'rows', 'stays', 'hospitals'], rows, 3, (2, 3, 4))

say('eICU: GCS text values -> scores and flags (official pivoted-score.sql mapping plus leading-digit rule)')
r = e.execute("""select n.nursingchartcelltypevallabel lab, n.nursingchartcelltypevalname nam, n.nursingchartvalue v, count(*) n, count(distinct n.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.nursecharting n join eicu.patient p using(patientunitstayid)
   where n.nursingchartcelltypevallabel in ('Glasgow coma score','Score (Glasgow Coma Scale)','Best Eye Response','Best Verbal Response','Best Motor Response','Eye Opening','Verbal Response','Motor Response') group by 1,2,3""").fetchall()
TXT = {'flaccid': 1, 'abnormal extension': 2, 'abnormal flexion': 3, 'withdraws': 4, 'localizes to noxious stimuli': 5, 'obeys simple commands': 6, 'none': 1, 'clearly unresponsive': 1, 'incomprehensible sounds': 2,
       'inappropriate words': 3, 'confused': 4, 'oriented': 5, 'orientation/ability to communicate questionable': 5, 'clearly oriented/can indicate needs': 5}
def gcs_val(lab, nam, v):
    s = (v or '').strip(); l = s.lower()
    if l == 'unable to score due to medication': return 'flag:gcs_unable'
    if l == 'trached or intubated': return 'flag:gcs_verbal_untestable'
    mnum = re.match(r'^(\d{1,2})(?:\.0+)?$', s) or re.match(r'^(\d)-->', s)
    if mnum: return int(mnum.group(1))
    return TXT.get(l)
rows = sorted([(lab, nam, v, gcs_val(lab, nam, v), n, ns, nh) for lab, nam, v, n, ns, nh in r], key=lambda x: (x[0], x[1], -x[4]))
qa('GCS values', rows, 3, 4, top=12, label_i=2)
dump('eicu_gcs_values.csv', ['label', 'value_name', 'value', 'score_or_flag', 'rows', 'stays', 'hospitals'], rows, 5, (4, 5, 6))

say('eICU: master item table (monitor columns, nurse-charting pairs, respiratory-charting labels, lab names) -> variable')
VP = [('vitalperiodic', 'heartrate', '', 'hr', ''), ('vitalperiodic', 'respiration', '', 'rr', ''), ('vitalperiodic', 'sao2', '', 'spo2', ''), ('vitalperiodic', 'temperature', '', 'temp', 'celsius'),
      ('vitalperiodic', 'systemicsystolic', '', 'sbp', 'invasive'), ('vitalperiodic', 'systemicdiastolic', '', 'dbp', 'invasive'), ('vitalperiodic', 'systemicmean', '', 'map', 'invasive'),
      ('vitalaperiodic', 'noninvasivesystolic', '', 'sbp', 'noninvasive'), ('vitalaperiodic', 'noninvasivediastolic', '', 'dbp', 'noninvasive'), ('vitalaperiodic', 'noninvasivemean', '', 'map', 'noninvasive')]
NCI = [('Heart Rate', 'Heart Rate', 'hr', ''), ('Pulse', 'Value', 'hr', ''), ('Respiratory Rate', 'Respiratory Rate', 'rr', ''), ('O2 Saturation', 'O2 Saturation', 'spo2', ''), ('SpO2', 'Value', 'spo2', ''),
       ('Temperature', 'Temperature (C)', 'temp', 'celsius'),
       ('Non-Invasive BP', 'Non-Invasive BP Systolic', 'sbp', 'noninvasive'), ('Non-Invasive BP', 'Non-Invasive BP Diastolic', 'dbp', 'noninvasive'), ('Non-Invasive BP', 'Non-Invasive BP Mean', 'map', 'noninvasive'),
       ('Invasive BP', 'Invasive BP Systolic', 'sbp', 'invasive'), ('Invasive BP', 'Invasive BP Diastolic', 'dbp', 'invasive'), ('Invasive BP', 'Invasive BP Mean', 'map', 'invasive'),
       ('MAP (mmHg)', 'Value', 'map', 'invasive'), ('Arterial Line MAP (mmHg)', 'Value', 'map', 'invasive'),
       ('Glasgow coma score', 'GCS Total', 'gcs', 'value -> score or flag: eicu_gcs_values.csv'), ('Score (Glasgow Coma Scale)', 'Value', 'gcs', 'value -> score: eicu_gcs_values.csv'),
       ('Glasgow coma score', 'Eyes', 'gcs_eye', 'eicu_gcs_values.csv'), ('Best Eye Response', 'Value', 'gcs_eye', 'eicu_gcs_values.csv'), ('Eye Opening', 'Value', 'gcs_eye', 'eicu_gcs_values.csv'),
       ('Glasgow coma score', 'Verbal', 'gcs_verbal', 'eicu_gcs_values.csv'), ('Best Verbal Response', 'Value', 'gcs_verbal', 'eicu_gcs_values.csv'), ('Verbal Response', 'Value', 'gcs_verbal', 'eicu_gcs_values.csv'),
       ('Glasgow coma score', 'Motor', 'gcs_motor', 'eicu_gcs_values.csv'), ('Best Motor Response', 'Value', 'gcs_motor', 'eicu_gcs_values.csv'), ('Motor Response', 'Value', 'gcs_motor', 'eicu_gcs_values.csv'),
       ('Sedation Scale/Score/Goal', 'Sedation Score', 'rass', 'only when the Sedation Scale entry at the same offset is RASS'), ('Sedation Scale/Score/Goal', 'Sedation Scale', 'rass_scale_name', 'value rass (case-insensitive) qualifies the score at the same offset'),
       ('RASS', 'Value', 'rass', ''), ('Bedside Glucose', 'Bedside Glucose', 'glucose', 'fingerstick; source rank 3'), ('O2 L/%', 'O2 L/%', 'o2_flow', 'only values <= 15 (larger values are percentages)'),
       ('O2 Admin Device', 'O2 Admin Device', 'o2_device', 'value -> level: eicu_o2_device.csv')]
RCI = [('FiO2', 'fio2', ''), ('FIO2 (%)', 'fio2', ''), ('O2 Percentage', 'fio2', ''), ('Set Fraction of Inspired Oxygen (FIO2)', 'fio2', ''), ('PEEP', 'peep', ''), ('LPM O2', 'o2_flow', ''),
       *[(l, 'vent_setting', 'numeric value > 0 = invasive ventilation (level 3)') for l in ('Tidal Volume (set)', 'Vent Rate', 'Set Vt (Servo,LTV)', 'Set Vt (Drager)', 'Adult Con Setting Set Vt', 'Adult Con Setting Set RR')],
       ('RT Vent On/Off', 'vent_onoff', 'Start / Continued = level 3; Off / Suspended = not invasively ventilated'), ('O2 Device', 'o2_device', 'value -> level: eicu_o2_device.csv'), ('Oxygen Delivery Method', 'o2_device', 'value -> level: eicu_o2_device.csv')]
LBI = [('lactate', 'lactate', 'source rank 1'), ('creatinine', 'creat', 'source rank 1'), ('BUN', 'bun', 'source rank 1'), ('sodium', 'na', 'source rank 1'), ('potassium', 'k', 'source rank 1'), ('chloride', 'cl', 'source rank 1'),
       ('bicarbonate', 'hco3', 'source rank 1'), ('Total CO2', 'hco3', 'source rank 1; only in hospitals without any bicarbonate row'), ('HCO3', 'hco3', 'source rank 2 (blood gas)'),
       ('glucose', 'glucose', 'source rank 1'), ('bedside glucose', 'glucose', 'source rank 3 (fingerstick)'), ('Hgb', 'hgb', 'source rank 1'), ('WBC x 1000', 'wbc', 'source rank 1'), ('platelets x 1000', 'plt', 'source rank 1'),
       ('PT - INR', 'inr', 'source rank 1'), ('total bilirubin', 'bili', 'source rank 1'), ('albumin', 'alb', 'source rank 1'), ('magnesium', 'mg', 'source rank 1; x 1.215 when labmeasurenameinterface is meq/l'),
       ('phosphate', 'phos', 'source rank 1'), ('AST (SGOT)', 'ast', 'source rank 1'), ('ALT (SGPT)', 'alt', 'source rank 1'), ('pH', 'ph', 'source rank 2 (blood gas)'), ('paO2', 'pao2', 'source rank 2 (blood gas)'),
       ('paCO2', 'paco2', 'source rank 2 (blood gas)'), ('Base Excess', 'be', 'source rank 2 (blood gas); only in hospitals without any Base Deficit row'),
       ('Base Deficit', '(not extracted)', 'its presence in a hospital disables be for that hospital'), ('ionized calcium', 'ica', 'source rank 1; unit decided per hospital'), ('FiO2', 'fio2', 'supplement to respiratorycharting')]
nc = {(a, b): (n, ns, nh) for a, b, n, ns, nh in e.execute("""select n.nursingchartcelltypevallabel, n.nursingchartcelltypevalname, count(*), count(distinct n.patientunitstayid), count(distinct p.hospitalid) from eicu.nursecharting n join eicu.patient p using(patientunitstayid)
   where n.nursingchartcelltypevallabel in (%s) group by 1,2""" % ','.join("'" + x.replace("'", "''") + "'" for x in sorted({a for a, _, _, _ in NCI}))).fetchall()}
rc = {a: (n, ns, nh) for a, n, ns, nh in e.execute("""select r.respchartvaluelabel, count(*), count(distinct r.patientunitstayid), count(distinct p.hospitalid) from eicu.respiratorycharting r join eicu.patient p using(patientunitstayid)
   where r.respchartvaluelabel in (%s) group by 1""" % ','.join("'" + x.replace("'", "''") + "'" for x in sorted({a for a, _, _ in RCI}))).fetchall()}
lb = {a: (n, ns, nh) for a, n, ns, nh in e.execute("""select l.labname, count(*), count(distinct l.patientunitstayid), count(distinct p.hospitalid) from eicu.lab l join eicu.patient p using(patientunitstayid)
   where l.labname in (%s) group by 1""" % ','.join("'" + x.replace("'", "''") + "'" for x in sorted({a for a, _, _ in LBI}))).fetchall()}
cols = {(t, c) for t, c in e.execute("select table_name, column_name from information_schema.columns where table_schema='eicu' and table_name in ('vitalperiodic','vitalaperiodic')").fetchall()}
rows = [(t, c, v, var, note, '', '', '') for t, c, v, var, note in VP]
rows += [('nursecharting', a, b, var, note, *nc.get((a, b), (0, 0, 0))) for a, b, var, note in NCI]
rows += [('respiratorycharting', a, '', var, note, *rc.get(a, (0, 0, 0))) for a, var, note in RCI]
rows += [('lab', a, '', var, note, *lb.get(a, (0, 0, 0))) for a, var, note in LBI]
print('    listed items that do not exist in the database:', [(r[0], r[1], r[2]) for r in rows if (r[0].startswith('vital') and (r[0], r[1]) not in cols) or (not r[0].startswith('vital') and r[5] == 0)] or 'none')
dump('eicu_items.csv', ['table', 'label', 'value_name', 'variable', 'note', 'rows', 'stays', 'hospitals'], rows, 6, (5, 6, 7))

say('eICU: care-limitation values (careplangeneral, cplgroup = Care Limitation) -> level')
r = e.execute("""select g.cplitemvalue, count(*) n, count(distinct g.patientunitstayid) ns, count(distinct p.hospitalid) nh from eicu.careplangeneral g join eicu.patient p using(patientunitstayid) where g.cplgroup='Care Limitation' group by 1 order by 2 desc""").fetchall()
rows = [(v, 0 if v == 'Full therapy' else 2 if v == 'Comfort measures only' else None if v == 'Advance directives' else 1,
         'resets the running maximum' if v == 'Full therapy' else 'ignored (not a limitation by itself)' if v == 'Advance directives' else '', n, ns, nh) for v, n, ns, nh in r]
print('    values and levels:', [(x[0], x[1]) for x in rows])
dump('eicu_care_limitation.csv', ['cplitemvalue', 'care_limit_level', 'note', 'rows', 'stays', 'hospitals'], rows, 4, (3, 4, 5))

say('eICU: unit type, admit source, discharge location')
UT = {'MICU': 'medical', 'SICU': 'surgical', 'CCU-CTICU': 'cardiac', 'Cardiac ICU': 'cardiac', 'CSICU': 'cardiac', 'CTICU': 'cardiac', 'Neuro ICU': 'neuro', 'Med-Surg ICU': 'mixed'}
AS = {'Emergency Department': 'emergency', 'Chest Pain Center': 'emergency', 'Observation': 'emergency', 'Operating Room': 'operating_room', 'Recovery Room': 'operating_room', 'PACU': 'operating_room',
      'Floor': 'ward_or_other_unit', 'Acute Care/Floor': 'ward_or_other_unit', 'Step-Down Unit (SDU)': 'ward_or_other_unit', 'Other ICU': 'ward_or_other_unit', 'ICU': 'ward_or_other_unit', 'ICU to SDU': 'ward_or_other_unit',
      'Direct Admit': 'direct', 'Other Hospital': 'direct'}
DL = {'Death': 'death', 'Floor': 'ward_or_other_unit', 'Acute Care/Floor': 'ward_or_other_unit', 'Telemetry': 'ward_or_other_unit', 'Step-Down Unit (SDU)': 'stepdown', 'Other ICU': 'other_icu', 'ICU': 'other_icu', 'Other ICU (CABG)': 'other_icu',
      'Home': 'left_hospital', 'Other Hospital': 'left_hospital', 'Other External': 'left_hospital', 'Skilled Nursing Facility': 'left_hospital', 'Rehabilitation': 'left_hospital', 'Nursing Home': 'left_hospital'}
rows = []
for col, mp in (('unittype', UT), ('unitadmitsource', AS), ('unitdischargelocation', DL)):
    for v, n, nh in e.execute(f"select {col}, count(*), count(distinct hospitalid) from eicu.patient group by 1 order by 2 desc").fetchall():
        rows.append((col, v, mp.get(v), n, nh))
print('    values without a class:', [(x[0], x[1], x[3]) for x in rows if x[2] is None])
dump('eicu_unit_maps.csv', ['column', 'value', 'class', 'unit_stays', 'hospitals'], rows, 3, (3, 4))
say('done; files are in ' + str(OUT))
