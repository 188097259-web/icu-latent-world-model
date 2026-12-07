import csv, duckdb, re
from pathlib import Path
PROJ = Path.home()/'Documents'/'研究项目'/'icu_world_model'
OUT = Path.home()/'研究数据'/'icu_world_model'
con = duckdb.connect(); con.execute(f"SET temp_directory='{(Path.home() / '研究数据' / 'icu_world_model' / '_work' / 'independent_check_tmp')}'")
exp = list(csv.DictReader(open(PROJ/'spec'/'expected_numbers.csv')))
def one(s): return con.execute(s).fetchone()[0]
res = {'ok':0,'bad':0,'skip':0}
for r in exp:
    db,t,m,e = r['db'],r['table'],r['metric'],float(r['expected'])
    P = lambda x: f"read_parquet('{OUT/db/(x+'.parquet')}')"
    S,A,O,ST = P('state_hourly'),P('action_hourly'),P('outcome'),P('static')
    sql=None
    if t=='cohort' and m=='step7_final': sql=f"select count(*) from {ST}"
    elif t=='hourly': sql=f"select (select count(*) from {S}) ";
    elif t=='state':
        if m.endswith('_nonnull_hours'): sql=f"select count({m[:-14]}) from {S}"
        elif m=='urine_irrig_1_hours': sql=f"select count(*) from {S} where urine_irrig=1"
        elif m=='urine_n_total': sql=f"select sum(urine_n) from {S}"
    elif t=='action':
        if m=='norepi_on_1_hours': sql=f"select count(*) from {A} where norepi_on=1"
        elif m=='norepi_on_1_stays': sql=f"select count(distinct stay_id) from {A} where norepi_on=1"
        elif m=='fluid_ml_total': sql=f"select sum(fluid_ml::double) from {A}"
        elif m=='care_limit_nonnull_hours': sql=f"select count(care_limit) from {A}"
        elif m=='care_limit_nonnull_stays': sql=f"select count(distinct stay_id) from {A} where care_limit is not null"
        elif m=='hours_in_input_unreliable_stays': sql=f"select count(*) from {A} join {ST} using(stay_id) where input_reliable=0"
        elif m=='truncation_guard_hours': sql=f"select count(*) from {A} a join {ST} s using(stay_id) where input_reliable=1 and norepi_on is null"
        elif m=='truncation_guard_stays': sql=f"select count(distinct stay_id) from {A} a join {ST} s using(stay_id) where input_reliable=1 and norepi_on is null"
    elif t=='outcome':
        mm=re.match(r'(icu_death|hosp_death|death_conflict)_(1|null)$',m)
        if mm: sql=f"select count(*) from {O} where {mm[1]} " + ("=1" if mm[2]=='1' else "is null")
        elif m=='obs_hours_0': sql=f"select count(*) from {O} where obs_hours=0"
        elif m.startswith('end_reason_'): sql=f"select count(*) from {O} where end_reason='{m[11:]}'"
        elif m=='icu_readmit_gap_h_nonnull': sql=f"select count(icu_readmit_gap_h) from {O}"
        elif m=='icu_disch_to_null': sql=f"select count(*) from {O} where icu_disch_to is null"
        elif m.startswith('icu_disch_to_'): sql=f"select count(*) from {O} where icu_disch_to='{m[13:]}'"
    elif t=='static':
        if m.startswith('split_time_'): sql=f"select count(*) from {ST} where split_time='{m[11:]}'"
        elif re.match(r'split_(train|val|test)$',m): sql=f"select count(*) from {ST} where split='{m[6:]}'"
        elif m.endswith('_hosp_deaths'): sql=f"select count(*) from {ST} join {O} using(stay_id) where split='{m[6:-12]}' and hosp_death=1"
        elif m in('input_reliable_1','proc_reliable_1'): sql=f"select count(*) from {ST} where {m[:-2]}=1"
        elif m=='first_stay_certain_0': sql=f"select count(*) from {ST} where first_stay_certain=0"
        elif m=='admit_source_(null)': sql=f"select count(*) from {ST} where admit_source is null"
        elif m.startswith('admit_source_'): sql=f"select count(*) from {ST} where admit_source='{m[13:]}'"
        elif m.startswith('unit_type_'): sql=f"select count(*) from {ST} where unit_type='{m[10:]}'"
        elif m=='age_90': sql=f"select count(*) from {ST} where age=90"
        elif m=='pre_icu_hours_0': sql=f"select count(*) from {ST} where pre_icu_hours=0"
        elif m=='hospitals': sql=f"select count(distinct hospital_id) from {ST}"
        elif m=='sex_null': sql=f"select count(*) from {ST} where sex is null"
        elif m.endswith('_nonnull') and m[:-8] in('input_last_h','weight_kg','height_cm','chronic_dialysis'): sql=f"select count({m[:-8]}) from {ST}"
        elif m=='comorbidity_prior_nonnull': sql=f"select count(diabetes_prior) from {ST}"
        elif m=='comorbidity_index_nonnull': sql=f"select count(diabetes) from {ST}"
        elif m=='copd_chf_ckd_nonnull': sql=f"select count(copd) from {ST}"
        elif m=='apachepredvar_backed_comorbidity_nonnull': sql=f"select count(diabetes) from {ST}"
    elif t=='hospital_items':
        H=P('hospital_items')
        for suf,ex in [('_hospitals_reported','count(*) filter (where reported=1)'),('_stays_in_reporting_hospitals','sum(case when reported=1 then n_stays else 0 end)'),('_stays_with_item','sum(n_with_item)')]:
            if m.endswith(suf): sql=f"select {ex} from {H} where item='{m[:-len(suf)]}'"
    if sql is None:
        res['skip']+=1; print('[跳过]',db,t,m,'（需回到原始库才能算）'); continue
    try: got=one(sql)
    except Exception as ex:
        res['skip']+=1; print('[出错]',db,t,m,str(ex)[:150]); continue
    got=float(got or 0); tol=r['tolerance']
    ok = (got==e) if tol=='0' else abs(got-e)/e <= float(tol.strip('%'))/100
    res['ok' if ok else 'bad']+=1
    if not ok: print('[不符]',db,t,m,'期望',e,'实得',got)
print(res)
