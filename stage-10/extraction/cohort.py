import ast
import re

from configuration import SECONDS_PER_HOUR
from runtime import qi, qs


def _create(con, reporter, name, sql, inputs=(), stay_col='stay_id', hospital_col=None):
    for relation in inputs:
        reporter.table(con, relation, name + ' 连接前 ' + relation,
                       stay_col=stay_col, hospital_col=hospital_col)
    con.execute('CREATE OR REPLACE TABLE ' + qi(name) + ' AS ' + sql)
    reporter.table(con, qi(name), name + ' 生成后', stay_col=stay_col,
                   hospital_col=hospital_col)


def _unique(con, table, key):
    total, unique, missing = con.execute(
        'SELECT count(*), count(DISTINCT ' + qi(key) + '), count(*)-count(' +
        qi(key) + ') FROM ' + table).fetchone()
    if total != unique or missing:
        raise ValueError('Stage 2 nonunique or missing key: ' + table + '.' + key)


def _icu_units(specs):
    source = specs.project_root / 'stage-10/audit/common.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'ICU_UNITS' for t in node.targets):
            values = ast.literal_eval(node.value)
            if not values or len(values) != len(set(values)):
                raise ValueError('Approved ICU list is empty or duplicated')
            return values
    raise ValueError('Approved ICU list was not found')


def _comorbidities(specs):
    return [c.name[:-6] for c in specs.columns('static') if c.name.endswith('_prior')]


def _icd_prefixes(specs):
    variables = _comorbidities(specs)
    source = (specs.spec_dir / 'data_spec.md').read_text(encoding='utf-8')
    result = []
    seen = set()
    for line in source.splitlines():
        parts = [x.strip() for x in line.split('|')]
        if len(parts) < 4 or parts[1] not in variables:
            continue
        name = parts[1]
        sides = parts[2].split(' / ')
        if len(sides) != 2 or name in seen:
            raise ValueError('Ambiguous approved ICD specification table')
        seen.add(name)
        for version, side in zip((9, 10), sides):
            for token in side.split('、'):
                token = token.strip()
                match = re.fullmatch(r'([A-Z]*)(\d+)[–-]([A-Z]*)(\d+)', token)
                if match:
                    prefix, first, prefix2, last = match.groups()
                    if prefix != prefix2 or len(first) != len(last) or int(first) > int(last):
                        raise ValueError('Unrecognised approved ICD range')
                    codes = [prefix + str(i).zfill(len(first))
                             for i in range(int(first), int(last) + 1)]
                elif re.fullmatch(r'[A-Z]*\d+', token):
                    codes = [token]
                else:
                    raise ValueError('Unrecognised approved ICD prefix')
                result.extend((name, version, code) for code in codes)
    if seen != set(variables):
        raise ValueError('Approved ICD specification is incomplete')
    return result


def _mimic(con, specs, reporter):
    stages = {}
    _create(con, reporter, '_c_m0', '''
        SELECT i.*, p.gender, p.anchor_year, p.anchor_year_group,
               p.anchor_age, p.anchor_age + year(i.intime) - p.anchor_year AS age_y
        FROM src.mimiciv_icu.icustays i
        JOIN src.mimiciv_hosp.patients p ON p.subject_id=i.subject_id
    ''', ('src.mimiciv_icu.icustays',), hospital_col='hadm_id')
    _unique(con, '_c_m0', 'stay_id')
    stages['step1_all_icustays'] = '_c_m0'
    units = ','.join(qs(value) for value in _icu_units(specs))
    _create(con, reporter, '_c_m1', 'SELECT * FROM _c_m0 WHERE first_careunit IN (' + units + ')')
    stages['step2_true_icu'] = '_c_m1'
    _create(con, reporter, '_c_m2', 'SELECT * FROM _c_m1 WHERE age_y >= 18')
    stages['step3_adult'] = '_c_m2'
    _create(con, reporter, '_c_m3', '''
        SELECT * EXCLUDE(rn) FROM (
          SELECT *, row_number() OVER(PARTITION BY subject_id
            ORDER BY intime, outtime NULLS LAST, stay_id) rn FROM _c_m2)
        WHERE rn=1
    ''')
    stages['step4_first_stay'] = '_c_m3'
    _create(con, reporter, '_c_m4', 'SELECT * FROM _c_m3 WHERE outtime IS NOT NULL AND outtime>intime')
    stages['step5_valid_outtime'] = '_c_m4'
    _create(con, reporter, '_c_m5', '''
        SELECT c.*, a.admittime, a.dischtime, a.deathtime,
               a.hospital_expire_flag, a.admission_type, a.race
        FROM _c_m4 c JOIN src.mimiciv_hosp.admissions a
          ON a.hadm_id=c.hadm_id AND a.subject_id=c.subject_id
        WHERE a.deathtime IS NULL OR a.deathtime>=c.intime
    ''', ('_c_m4',), hospital_col='hadm_id')
    stages['step6_death_not_before_icu'] = '_c_m5'
    _create(con, reporter, '_c_m_eligible', '''
        SELECT c.stay_id, bool_or(m.variable='hr') AS has_hr,
               bool_or(m.variable IN ('sbp','dbp','map')) AS has_bp
        FROM _c_m5 c JOIN src.mimiciv_icu.chartevents x ON x.stay_id=c.stay_id
        JOIN map_mimic_items m ON m."table"='chartevents' AND cast(m.itemid AS INTEGER)=x.itemid
        WHERE m.variable IN ('hr','sbp','dbp','map') AND x.valuenum IS NOT NULL
          AND x.charttime>=c.intime AND x.charttime<least(c.outtime,c.intime+INTERVAL 24 HOUR)
        GROUP BY c.stay_id
    ''', ('_c_m5',))
    _create(con, reporter, '_c_m6', '''
        SELECT c.* FROM _c_m5 c JOIN _c_m_eligible e USING(stay_id)
        WHERE e.has_hr AND e.has_bp
    ''', ('_c_m5', '_c_m_eligible'), hospital_col='hadm_id')
    stages['step7_final'] = '_c_m6'
    _unique(con, '_c_m6', 'subject_id')
    _create(con, reporter, 'coh', '''
      WITH base AS (
        SELECT *, subject_id::VARCHAR AS patient_id,
          cast(substr(anchor_year_group,1,4) AS INTEGER)+year(intime)-anchor_year AS stay_year_lo,
          cast(substr(anchor_year_group,8,4) AS INTEGER)+year(intime)-anchor_year AS stay_year_hi,
          coalesce(deathtime, CASE WHEN hospital_expire_flag=1 THEN dischtime END) AS death_time,
          date_diff('second',intime,outtime) AS out_s
        FROM _c_m6), mortality AS (
        SELECT *, (death_time IS NOT NULL AND death_time>=intime
                    AND death_time<=outtime+INTERVAL 1 HOUR)::TINYINT AS icu_death,
          hospital_expire_flag::TINYINT AS hosp_death,
          date_diff('second',intime,death_time) AS death_s
        FROM base), windowed AS (
        SELECT *, least(out_s,CASE WHEN icu_death=1 THEN death_s ELSE out_s END,604800)::BIGINT AS end_s,
          least(out_s,CASE WHEN icu_death=1 THEN death_s ELSE out_s END)>604800 AS is_truncated
        FROM mortality)
      SELECT *, end_s::BIGINT AS end_seconds, end_s/60.0 AS end_min,
        ((end_s+3599)//3600)::INTEGER AS obs_hours
      FROM windowed
    ''')
    _mimic_static(con, specs, reporter)
    _mimic_outcome(con, specs, reporter)
    return stages


def _mimic_static_measurements(con, specs, reporter):
    weight_range = specs.column('static','weight_kg').range_sql('v')
    height_range = specs.column('static','height_cm').range_sql('v')
    timing = specs.column('static','weight_h')
    window_start_s = int(timing.lo * SECONDS_PER_HOUR)
    window_end_s = int(timing.hi * SECONDS_PER_HOUR)
    _create(con, reporter, '_c_m_chart_static', f'''
      SELECT c.stay_id, x.charttime, x.valuenum, m.variable, m.note,
        date_diff('second',c.intime,x.charttime) AS offset_s
      FROM coh c JOIN src.mimiciv_icu.chartevents x ON x.stay_id=c.stay_id
      JOIN map_mimic_items m ON m."table"='chartevents' AND cast(m.itemid AS INTEGER)=x.itemid
      WHERE m.variable IN ('hr','weight_kg','height_cm') AND x.valuenum IS NOT NULL
        AND ((m.variable='hr' AND x.charttime>=c.intime)
          OR (m.variable IN ('weight_kg','height_cm')
            AND date_diff('second',c.intime,x.charttime)>={window_start_s}
            AND date_diff('second',c.intime,x.charttime)<{window_end_s}))
    ''', ('coh',))
    _create(con, reporter, '_c_m_hr', '''
      SELECT stay_id,min(offset_s)/60.0 AS first_hr_min
      FROM _c_m_chart_static WHERE variable='hr' GROUP BY stay_id
    ''')
    _create(con, reporter, '_c_m_weight', '''
      WITH converted AS (
        SELECT *, CASE note WHEN 'lbs' THEN valuenum*0.453592 ELSE valuenum END v,
          CASE note WHEN 'kg' THEN 1 WHEN 'lbs' THEN 2 WHEN 'kg daily' THEN 3 END priority
        FROM _c_m_chart_static WHERE variable='weight_kg'), grouped AS (
        SELECT stay_id,priority,offset_s,median(v) AS weight_kg FROM converted
        WHERE ''' + weight_range + ''' GROUP BY stay_id,priority,offset_s)
      SELECT stay_id,weight_kg,offset_s/3600.0 AS weight_h FROM grouped
      QUALIFY row_number() OVER(PARTITION BY stay_id ORDER BY priority,offset_s)=1
    ''')
    _create(con, reporter, '_c_m_height', '''
      WITH valid AS (SELECT stay_id,offset_s,valuenum v FROM _c_m_chart_static WHERE variable='height_cm'),
      grouped AS (SELECT stay_id,offset_s,median(v) AS height_cm FROM valid
        WHERE ''' + height_range + ''' GROUP BY stay_id,offset_s)
      SELECT stay_id,height_cm FROM grouped
      QUALIFY row_number() OVER(PARTITION BY stay_id ORDER BY offset_s)=1
    ''')


def _mimic_static(con, specs, reporter):
    _mimic_static_measurements(con, specs, reporter)
    _create(con, reporter, '_c_m_input', '''
      SELECT c.stay_id,count(*) AS input_rows,max(date_diff('second',c.intime,x.endtime))/3600.0 AS input_last_h
      FROM coh c JOIN src.mimiciv_icu.inputevents x ON x.stay_id=c.stay_id GROUP BY c.stay_id
    ''', ('coh',))
    _create(con, reporter, '_c_m_proc', '''
      SELECT c.stay_id,count(*) AS proc_rows FROM coh c
      JOIN src.mimiciv_icu.procedureevents x ON x.stay_id=c.stay_id GROUP BY c.stay_id
    ''', ('coh',))
    _create(con, reporter, '_c_m_service', '''
      SELECT c.stay_id,s.transfertime,min(s.curr_service) AS service_at_admit,
             count(DISTINCT s.curr_service) AS n_values
      FROM coh c JOIN src.mimiciv_hosp.services s ON s.hadm_id=c.hadm_id AND s.transfertime<=c.intime
      GROUP BY c.stay_id,s.transfertime
      QUALIFY row_number() OVER(PARTITION BY c.stay_id ORDER BY s.transfertime DESC)=1
    ''', ('coh',))
    if con.execute('SELECT count(*) FROM _c_m_service WHERE n_values>1').fetchone()[0]:
        raise ValueError('Conflicting service values at the latest eligible time require a specified tie rule')
    _create(con, reporter, '_c_m_prev', '''
      SELECT c.stay_id,t.eventtype,t.careunit FROM coh c JOIN src.mimiciv_hosp.transfers t
        ON t.subject_id=c.subject_id AND t.intime<c.intime AND t.intime>c.intime-INTERVAL 14 DAY
      QUALIFY row_number() OVER(PARTITION BY c.stay_id
        ORDER BY t.intime DESC,(t.eventtype='discharge')::INTEGER,t.transfer_id DESC)=1
    ''', ('coh',))
    _create(con, reporter, '_c_m_location', '''
      SELECT c.stay_id,m.admit_source FROM coh c LEFT JOIN _c_m_prev p USING(stay_id)
      LEFT JOIN map_mimic_prev_location m
        ON m.previous_eventtype=coalesce(p.eventtype,'(none)')
       AND m.previous_careunit=coalesce(p.careunit,'')
    ''', ('coh','_c_m_prev'))
    _mimic_comorbidities(con,specs,reporter)
    _create(con, reporter, '_c_m_split', '''
      WITH ranked AS (SELECT stay_id,row_number() OVER(PARTITION BY hosp_death
         ORDER BY md5('20261109-'||subject_id::VARCHAR),subject_id) rn,
         count(*) OVER(PARTITION BY hosp_death) n FROM coh)
      SELECT stay_id,CASE WHEN rn<=(70*n)//100 THEN 'train'
        WHEN rn<=(70*n)//100+(15*n)//100 THEN 'val' ELSE 'test' END AS split FROM ranked
    ''')
    comorbs = _comorbidities(specs)
    extra = ','.join('d.'+qi(v)+' AS '+qi(v)+',p.'+qi(v)+' AS '+qi(v+'_prior') for v in comorbs)
    _create(con, reporter, 'static', '''
      SELECT c.stay_id,c.patient_id,'mimic' AS db,
        NULL::INTEGER AS hospital_id,NULL::VARCHAR AS region,NULL::TINYINT AS teaching,NULL::VARCHAR AS bed_size,
        c.stay_year_lo,c.stay_year_hi,1::TINYINT AS first_stay_certain,h.first_hr_min,
        (i.stay_id IS NOT NULL OR c.stay_year_lo<=2017)::TINYINT AS input_reliable,
        (r.stay_id IS NOT NULL OR c.stay_year_lo<=2017)::TINYINT AS proc_reliable,i.input_last_h,
        sp.split,CASE WHEN c.stay_year_hi<=2016 THEN 'train' WHEN c.stay_year_lo>=2017 THEN 'test' ELSE 'straddle' END AS split_time,
        nullif(c.race,'') AS race,se.service_at_admit,NULL::VARCHAR AS admit_dx_raw,
        least(c.age_y,90) AS age,CASE WHEN c.gender IN ('M','F') THEN c.gender END AS sex,
        w.weight_kg,w.weight_h,ht.height_cm,
        CASE WHEN contains(c.first_careunit,'(MICU)') THEN 'medical'
          WHEN contains(c.first_careunit,'(SICU)') OR contains(c.first_careunit,'(TSICU)') THEN 'surgical'
          WHEN contains(c.first_careunit,'(CVICU)') OR contains(c.first_careunit,'(CCU)') THEN 'cardiac'
          WHEN contains(c.first_careunit,'(Neuro SICU)') THEN 'neuro' ELSE 'mixed' END AS unit_type,
        l.admit_source,(l.admit_source='operating_room')::TINYINT AS surgical,
        coalesce(l.admit_source='operating_room' AND c.admission_type IN ('ELECTIVE','SURGICAL SAME DAY ADMISSION'),false)::TINYINT AS elective_surgery,
        greatest(date_diff('second',c.admittime,c.intime)/3600.0,0) AS pre_icu_hours,
        hour(c.intime) AS admit_clock_hour,''' + extra + '''
      FROM coh c LEFT JOIN _c_m_hr h USING(stay_id) LEFT JOIN _c_m_input i USING(stay_id)
      LEFT JOIN _c_m_proc r USING(stay_id) LEFT JOIN _c_m_service se USING(stay_id)
      LEFT JOIN _c_m_weight w USING(stay_id) LEFT JOIN _c_m_height ht USING(stay_id)
      LEFT JOIN _c_m_location l USING(stay_id) LEFT JOIN _c_m_split sp USING(stay_id)
      LEFT JOIN _c_m_dx_index d USING(stay_id) LEFT JOIN _c_m_dx_prior p USING(stay_id)
    ''', ('coh','_c_m_hr','_c_m_input','_c_m_proc','_c_m_service','_c_m_weight',
          '_c_m_height','_c_m_location','_c_m_split','_c_m_dx_index','_c_m_dx_prior'))


def _mimic_comorbidities(con,specs,reporter):
    rows = _icd_prefixes(specs)
    variables = _comorbidities(specs)
    expressions = []
    for variable in variables:
        parts = ['(icd_version='+str(version)+' AND starts_with(icd_code,'+qs(prefix)+'))'
                 for name,version,prefix in rows if name==variable]
        expressions.append('max(CASE WHEN ('+' OR '.join(parts)+') THEN 1 ELSE 0 END) AS '+qi(variable))
    _create(con,reporter,'_c_m_diagnoses','''
      SELECT hadm_id,count(*) AS diagnosis_rows,'''+','.join(expressions)+'''
      FROM src.mimiciv_hosp.diagnoses_icd GROUP BY hadm_id
    ''')
    selects = ','.join('d.'+qi(v) for v in variables)
    _create(con,reporter,'_c_m_dx_index','''
      SELECT c.stay_id,'''+selects+''' FROM coh c
      JOIN _c_m_diagnoses d ON d.hadm_id=c.hadm_id
    ''',('coh','_c_m_diagnoses'))
    selects = ','.join('max(d.'+qi(v)+') AS '+qi(v) for v in variables)
    _create(con,reporter,'_c_m_dx_prior','''
      SELECT c.stay_id,'''+selects+''' FROM coh c
      JOIN src.mimiciv_hosp.admissions a ON a.subject_id=c.subject_id AND a.dischtime<c.intime
      JOIN _c_m_diagnoses d ON d.hadm_id=a.hadm_id GROUP BY c.stay_id
    ''',('coh','_c_m_diagnoses'))


def _mimic_outcome(con,specs,reporter):
    _create(con,reporter,'_c_m_nextloc','''
      SELECT c.stay_id,t.eventtype,t.careunit FROM coh c
      JOIN src.mimiciv_hosp.transfers t ON t.hadm_id=c.hadm_id AND t.intime>=c.outtime
      QUALIFY row_number() OVER(PARTITION BY c.stay_id ORDER BY t.intime,t.transfer_id)=1
    ''',('coh',))
    _create(con,reporter,'_c_m_readmit','''
      SELECT c.stay_id,min(date_diff('second',c.outtime,i.intime))/3600.0 AS icu_readmit_gap_h
      FROM coh c JOIN src.mimiciv_icu.icustays i
        ON i.hadm_id=c.hadm_id AND i.stay_id<>c.stay_id AND i.intime>=c.outtime
      GROUP BY c.stay_id
    ''',('coh',))
    _create(con,reporter,'outcome','''
      SELECT c.stay_id,c.icu_death,c.hosp_death,c.out_s/3600.0 AS icu_los_h,
        CASE WHEN c.icu_death=1 THEN c.death_s/3600.0 END AS death_hour,
        CASE WHEN c.hosp_death=1 THEN c.death_s/3600.0 END AS hosp_death_hour,
        c.end_s/3600.0 AS obs_end_h,c.obs_hours,
        CASE WHEN c.is_truncated THEN 'truncated_168h' WHEN c.icu_death=1 THEN 'death' ELSE 'discharge' END AS end_reason,
        CASE WHEN c.icu_death=1 THEN 'death'
          WHEN starts_with(m.icu_disch_to,'left_hospital') THEN 'left_hospital'
          ELSE nullif(m.icu_disch_to,'') END AS icu_disch_to,
        r.icu_readmit_gap_h,NULL::TINYINT AS death_conflict,NULL::TINYINT AS vent_sparse_only
      FROM coh c LEFT JOIN _c_m_nextloc n USING(stay_id)
      LEFT JOIN map_mimic_next_location m ON m.next_eventtype=n.eventtype AND m.next_careunit=coalesce(n.careunit,'')
      LEFT JOIN _c_m_readmit r USING(stay_id)
    ''',('coh','_c_m_nextloc','_c_m_readmit'))


def _eicu(con,specs,reporter):
    stages = {}
    _create(con,reporter,'_c_e0','''
      SELECT *, CASE WHEN age='> 89' THEN 90 ELSE try_cast(nullif(trim(age),'') AS INTEGER) END AS age_y
      FROM src.eicu.patient
    ''',stay_col='patientunitstayid',hospital_col='patienthealthsystemstayid')
    stages['step1_all_unit_stays']='_c_e0'
    _unique(con,'_c_e0','patientunitstayid')
    _create(con,reporter,'_c_e1','''
      SELECT * EXCLUDE(rn,n_tie) FROM (
        SELECT *,row_number() OVER(PARTITION BY patienthealthsystemstayid
          ORDER BY unitvisitnumber,hospitaladmitoffset DESC,patientunitstayid) rn,
          count(*) OVER(PARTITION BY patienthealthsystemstayid,unitvisitnumber,hospitaladmitoffset) n_tie
        FROM _c_e0) WHERE rn=1 AND n_tie=1
    ''',stay_col='patientunitstayid',hospital_col='patienthealthsystemstayid')
    stages['step2_first_segment']='_c_e1'
    order="hospitaldischargeyear,(hospitaldischargestatus='Expired')::INTEGER,age_y NULLS LAST,md5('20261109-'||patienthealthsystemstayid::VARCHAR),patienthealthsystemstayid"
    key="(hospitaldischargestatus='Expired')::INTEGER*1000+coalesce(age_y,999)"
    _create(con,reporter,'_c_e2','''
      SELECT * EXCLUDE(rn,k1,k2,y2),
        (k2 IS NULL OR y2>hospitaldischargeyear OR k2>k1)::TINYINT AS first_stay_certain
      FROM (SELECT *,'''+key+''' k1,
        lead('''+key+''') OVER(PARTITION BY uniquepid ORDER BY '''+order+''') k2,
        lead(hospitaldischargeyear) OVER(PARTITION BY uniquepid ORDER BY '''+order+''') y2,
        row_number() OVER(PARTITION BY uniquepid ORDER BY '''+order+''') rn
        FROM _c_e1) WHERE rn=1
    ''',stay_col='patientunitstayid',hospital_col='patienthealthsystemstayid')
    stages['step3_one_hospital_stay']='_c_e2'
    _create(con,reporter,'_c_e3',"SELECT * FROM _c_e2 WHERE unitstaytype='admit'",stay_col='patientunitstayid')
    stages['step4_admit_type']='_c_e3'
    _create(con,reporter,'_c_e4','SELECT * FROM _c_e3 WHERE age_y>=18',stay_col='patientunitstayid')
    stages['step5_adult']='_c_e4'
    _create(con,reporter,'_c_e5','SELECT * FROM _c_e4 WHERE unitdischargeoffset>0',stay_col='patientunitstayid')
    stages['step6_positive_discharge_offset']='_c_e5'
    _create(con,reporter,'_c_e_eligible','''
      WITH signals AS (
        SELECT c.patientunitstayid,x.heartrate IS NOT NULL AS hr,
          coalesce(x.systemicmean,x.systemicsystolic) IS NOT NULL AS bp
        FROM _c_e5 c JOIN src.eicu.vitalperiodic x ON x.patientunitstayid=c.patientunitstayid
          AND x.observationoffset>=0 AND x.observationoffset<least(c.unitdischargeoffset,1440)
        UNION ALL
        SELECT c.patientunitstayid,false,coalesce(x.noninvasivemean,x.noninvasivesystolic) IS NOT NULL
        FROM _c_e5 c JOIN src.eicu.vitalaperiodic x ON x.patientunitstayid=c.patientunitstayid
          AND x.observationoffset>=0 AND x.observationoffset<least(c.unitdischargeoffset,1440)
        UNION ALL
        SELECT c.patientunitstayid,x.nursingchartcelltypevallabel='Heart Rate',
          x.nursingchartcelltypevallabel IN ('Non-Invasive BP','Invasive BP')
        FROM _c_e5 c JOIN src.eicu.nursecharting x ON x.patientunitstayid=c.patientunitstayid
          AND x.nursingchartoffset>=0 AND x.nursingchartoffset<least(c.unitdischargeoffset,1440)
        WHERE x.nursingchartcelltypevallabel IN ('Heart Rate','Non-Invasive BP','Invasive BP'))
      SELECT patientunitstayid,bool_or(hr) AS has_hr,bool_or(bp) AS has_bp
      FROM signals GROUP BY patientunitstayid
    ''',('_c_e5',),stay_col='patientunitstayid')
    _create(con,reporter,'_c_e6','''
      SELECT c.* FROM _c_e5 c JOIN _c_e_eligible x USING(patientunitstayid)
      WHERE x.has_hr AND x.has_bp
    ''',('_c_e5','_c_e_eligible'),stay_col='patientunitstayid',hospital_col='patienthealthsystemstayid')
    stages['step7_final']='_c_e6'
    _unique(con,'_c_e6','uniquepid')
    _create(con,reporter,'coh','''
      SELECT *,patientunitstayid::BIGINT AS stay_id,uniquepid::VARCHAR AS patient_id,
        patienthealthsystemstayid AS hadm_id,least(unitdischargeoffset,10080)::BIGINT AS end_m,
        least(unitdischargeoffset,10080)::DOUBLE AS end_min,
        (least(unitdischargeoffset,10080)::BIGINT*60) AS end_seconds,
        ((least(unitdischargeoffset,10080)+59)//60)::INTEGER AS obs_hours,
        CASE unitdischargestatus WHEN 'Expired' THEN 1 WHEN 'Alive' THEN 0 END::TINYINT AS icu_death,
        CASE hospitaldischargestatus WHEN 'Expired' THEN 1 WHEN 'Alive' THEN 0 END::TINYINT AS hosp_death
      FROM _c_e6
    ''')
    _eicu_static(con,specs,reporter)
    _eicu_outcome(con,specs,reporter)
    return stages


def _eicu_static(con,specs,reporter):
    _create(con,reporter,'_c_e_hr','''
      WITH readings AS (
        SELECT c.stay_id,v.observationoffset AS o FROM coh c
        JOIN src.eicu.vitalperiodic v ON v.patientunitstayid=c.stay_id
        WHERE v.heartrate IS NOT NULL AND v.observationoffset>=0
        UNION ALL
        SELECT c.stay_id,n.nursingchartoffset FROM coh c
        JOIN src.eicu.nursecharting n ON n.patientunitstayid=c.stay_id
        WHERE n.nursingchartcelltypevallabel='Heart Rate' AND n.nursingchartoffset>=0)
      SELECT stay_id,min(o)::DOUBLE AS first_hr_min FROM readings GROUP BY stay_id
    ''',('coh',))
    _create(con,reporter,'_c_e_ap','''
      SELECT a.* FROM src.eicu.apachepredvar a JOIN coh c ON c.stay_id=a.patientunitstayid
    ''',('coh',),stay_col='patientunitstayid')
    _create(con,reporter,'_c_e_aps','''
      SELECT a.* FROM src.eicu.apacheapsvar a JOIN coh c ON c.stay_id=a.patientunitstayid
    ''',('coh',),stay_col='patientunitstayid')
    _unique(con,'_c_e_ap','patientunitstayid')
    _unique(con,'_c_e_aps','patientunitstayid')
    variables = _comorbidities(specs)
    select = ','.join("max(CASE WHEN m.comorbidity="+qs(v)+" THEN 1 ELSE 0 END) AS "+qi(v) for v in variables)
    _create(con,reporter,'_c_e_history','''
      SELECT c.stay_id,'''+select+''' FROM coh c
      JOIN src.eicu.pasthistory h ON h.patientunitstayid=c.stay_id AND h.pasthistoryenteredoffset<=1440
      LEFT JOIN map_eicu_pasthistory_paths m ON m.pasthistorypath=h.pasthistorypath
      GROUP BY c.stay_id
    ''',('coh',))
    _unique(con,'src.eicu.hospital','hospitalid')
    ap_columns = {'diabetes':'diabetes','hiv':'aids','cirrhosis':'cirrhosis',
                  'metastatic_cancer':'metastaticcancer','lymphoma':'lymphoma',
                  'leukemia':'leukemia','immunosupp':'immunosuppression'}
    flags=[]
    for variable in variables:
        if variable in ap_columns:
            positive='a.'+qi(ap_columns[variable])+'=1'
            available='a.patientunitstayid IS NOT NULL'
        elif variable=='chronic_dialysis':
            positive='aps.dialysis=1'; available='aps.patientunitstayid IS NOT NULL'
        else:
            positive='false'; available='false'
        flags.append('CASE WHEN h.'+qi(variable)+'=1 OR '+positive+' THEN 1 WHEN h.stay_id IS NOT NULL OR '+available+' THEN 0 END AS '+qi(variable))
        flags.append('NULL::TINYINT AS '+qi(variable+'_prior'))
    weight = specs.column('static','weight_kg').range_sql('c.admissionweight')
    height = specs.column('static','height_cm').range_sql('c.admissionheight')
    _create(con,reporter,'_c_e_static_base','''
      SELECT c.stay_id,c.patient_id,'eicu' AS db,c.hospitalid AS hospital_id,
        nullif(ho.region,'') AS region,
        CASE WHEN ho.teachingstatus THEN 1 WHEN NOT ho.teachingstatus THEN 0 END AS teaching,
        nullif(ho.numbedscategory,'') AS bed_size,
        c.hospitaldischargeyear AS stay_year_lo,c.hospitaldischargeyear AS stay_year_hi,
        c.first_stay_certain,hr.first_hr_min,NULL::TINYINT AS input_reliable,NULL::TINYINT AS proc_reliable,
        NULL::DOUBLE AS input_last_h,'external' AS split,NULL::VARCHAR AS split_time,
        nullif(c.ethnicity,'') AS race,NULL::VARCHAR AS service_at_admit,nullif(c.apacheadmissiondx,'') AS admit_dx_raw,
        least(c.age_y,90) AS age,CASE c.gender WHEN 'Male' THEN 'M' WHEN 'Female' THEN 'F' END AS sex,
        CASE WHEN '''+weight+''' THEN c.admissionweight END AS weight_kg,NULL::DOUBLE AS weight_h,
        CASE WHEN '''+height+''' THEN c.admissionheight END AS height_cm,
        nullif(u.class,'') AS unit_type,nullif(s.class,'') AS admit_source,
        CASE WHEN s.class='operating_room' OR a.electivesurgery IS NOT NULL THEN 1
             WHEN nullif(s.class,'') IS NOT NULL THEN 0 END AS surgical,
        a.electivesurgery,
        greatest(-c.hospitaladmitoffset/60.0,0) AS pre_icu_hours,
        try_cast(substr(c.unitadmittime24::VARCHAR,1,2) AS INTEGER) AS admit_clock_hour,
        '''+','.join(flags)+'''
      FROM coh c LEFT JOIN src.eicu.hospital ho ON ho.hospitalid=c.hospitalid
      LEFT JOIN _c_e_hr hr USING(stay_id) LEFT JOIN _c_e_history h USING(stay_id)
      LEFT JOIN _c_e_ap a ON a.patientunitstayid=c.stay_id
      LEFT JOIN _c_e_aps aps ON aps.patientunitstayid=c.stay_id
      LEFT JOIN map_eicu_unit_maps u ON u."column"='unittype' AND u.value=coalesce(c.unittype,'')
      LEFT JOIN map_eicu_unit_maps s ON s."column"='unitadmitsource' AND s.value=coalesce(c.unitadmitsource,'')
    ''',('coh','_c_e_hr','_c_e_history','_c_e_ap','_c_e_aps'))
    _create(con,reporter,'static','''
      SELECT * EXCLUDE(electivesurgery),
        CASE WHEN electivesurgery=1 THEN 1
          WHEN surgical=1 AND electivesurgery IS NULL THEN NULL
          WHEN surgical IS NULL THEN NULL ELSE 0 END AS elective_surgery
      FROM _c_e_static_base
    ''')


def _eicu_outcome(con,specs,reporter):
    _create(con,reporter,'_c_e_next','''
      SELECT c.stay_id,p.unitstaytype AS next_type,
        (c.hospitaladmitoffset-p.hospitaladmitoffset)-c.unitdischargeoffset AS next_gap_m
      FROM coh c JOIN src.eicu.patient p
        ON p.patienthealthsystemstayid=c.patienthealthsystemstayid AND p.unitvisitnumber>c.unitvisitnumber
      QUALIFY row_number() OVER(PARTITION BY c.stay_id
        ORDER BY p.unitvisitnumber,p.hospitaladmitoffset DESC,p.patientunitstayid)=1
    ''',('coh',))
    _create(con,reporter,'_c_e_sparse','''
      SELECT DISTINCT stay_id FROM (
        SELECT c.stay_id FROM coh c JOIN src.eicu.treatment t ON t.patientunitstayid=c.stay_id
        JOIN map_eicu_treatment_strings m ON m.treatmentstring=t.treatmentstring
        WHERE m.class='vent_invasive' AND t.treatmentoffset>=0 AND t.treatmentoffset<c.end_m
        UNION ALL
        SELECT c.stay_id FROM coh c JOIN src.eicu.careplangeneral cp ON cp.patientunitstayid=c.stay_id
        WHERE cp.cplgroup='Ventilation' AND starts_with(cp.cplitemvalue,'Ventilated -')
          AND cp.cplitemoffset>=0 AND cp.cplitemoffset<c.end_m)
    ''',('coh',))
    _create(con,reporter,'_c_e_dense','''
      SELECT DISTINCT stay_id FROM (
        SELECT c.stay_id FROM coh c JOIN src.eicu.respiratorycharting r ON r.patientunitstayid=c.stay_id
        JOIN map_eicu_items m ON m."table"='respiratorycharting' AND m.label=r.respchartvaluelabel
        LEFT JOIN map_eicu_o2_device d ON d.source='respiratorycharting|'||r.respchartvaluelabel
          AND d.value_lower_trimmed=lower(trim(r.respchartvalue)) AND m.variable='o2_device'
        WHERE r.respchartoffset>=0 AND r.respchartoffset<c.end_m
          AND ((m.variable='vent_setting' AND try_cast(r.respchartvalue AS DOUBLE)>0)
             OR (m.variable='vent_onoff' AND r.respchartvalue IN ('Start','Continued'))
             OR (m.variable='o2_device' AND try_cast(d.o2_support_level AS INTEGER)=3))
        UNION ALL
        SELECT c.stay_id FROM coh c JOIN src.eicu.nursecharting n ON n.patientunitstayid=c.stay_id
        JOIN map_eicu_items m ON m."table"='nursecharting' AND m.label=n.nursingchartcelltypevallabel
          AND m.value_name=n.nursingchartcelltypevalname AND m.variable='o2_device'
        JOIN map_eicu_o2_device d ON d.source='nursecharting|'||n.nursingchartcelltypevallabel
          AND d.value_lower_trimmed=lower(trim(n.nursingchartvalue))
        WHERE n.nursingchartoffset>=0 AND n.nursingchartoffset<c.end_m
          AND try_cast(d.o2_support_level AS INTEGER)=3)
    ''',('coh',))
    _create(con,reporter,'outcome','''
      SELECT c.stay_id,c.icu_death,c.hosp_death,c.unitdischargeoffset/60.0 AS icu_los_h,
        CASE WHEN c.icu_death=1 THEN c.unitdischargeoffset/60.0 END AS death_hour,
        CASE WHEN c.hosp_death=1 AND c.hospitaldischargeoffset>=c.unitdischargeoffset
             THEN c.hospitaldischargeoffset/60.0 END AS hosp_death_hour,
        c.end_m/60.0 AS obs_end_h,c.obs_hours,
        CASE WHEN c.unitdischargeoffset>10080 THEN 'truncated_168h'
          WHEN c.icu_death=1 THEN 'death'
          WHEN d.class='other_icu' OR (n.next_type='transfer' AND n.next_gap_m<360) THEN 'transfer_icu'
          ELSE 'discharge' END AS end_reason,
        CASE WHEN c.icu_death=1 THEN 'death' ELSE nullif(d.class,'') END AS icu_disch_to,
        n.next_gap_m/60.0 AS icu_readmit_gap_h,
        coalesce(c.icu_death=1 AND c.hosp_death=0,false)::TINYINT AS death_conflict,
        (sp.stay_id IS NOT NULL AND dn.stay_id IS NULL)::TINYINT AS vent_sparse_only
      FROM coh c LEFT JOIN _c_e_next n USING(stay_id)
      LEFT JOIN map_eicu_unit_maps d ON d."column"='unitdischargelocation' AND d.value=coalesce(c.unitdischargelocation,'')
      LEFT JOIN _c_e_sparse sp USING(stay_id) LEFT JOIN _c_e_dense dn USING(stay_id)
    ''',('coh','_c_e_next','_c_e_sparse','_c_e_dense'))


def _metric_sql(table,metric,stages):
    if table=='cohort':
        return 'SELECT count(*) FROM '+qi(stages[metric])
    if table=='hourly':
        return 'SELECT count(*) FROM grid'
    if table=='static':
        if metric=='hospitals': return 'SELECT count(DISTINCT hospital_id) FROM static'
        if metric.endswith('_hosp_deaths') and metric.startswith('split_'):
            category=metric[len('split_'):-len('_hosp_deaths')]
            return 'SELECT count(*) FROM static s JOIN outcome o USING(stay_id) WHERE s.split='+qs(category)+' AND o.hosp_death=1'
        for prefix,column in [('split_time_','split_time'),('split_','split'),('unit_type_','unit_type'),('admit_source_','admit_source')]:
            if metric.startswith(prefix):
                value=metric[len(prefix):]
                predicate=qi(column)+' IS NULL' if value=='(null)' else qi(column)+'='+qs(value)
                return 'SELECT count(*) FROM static WHERE '+predicate
        if metric=='comorbidity_prior_nonnull': return 'SELECT count(diabetes_prior) FROM static'
        if metric=='comorbidity_index_nonnull': return 'SELECT count(diabetes) FROM static'
        if metric=='copd_chf_ckd_nonnull': return 'SELECT count(copd) FROM static'
        if metric=='apachepredvar_backed_comorbidity_nonnull': return 'SELECT count(diabetes) FROM static'
    if table=='outcome':
        for prefix,column in [('end_reason_','end_reason'),('icu_disch_to_','icu_disch_to')]:
            if metric.startswith(prefix):
                value=metric[len(prefix):]
                predicate=qi(column)+' IS NULL' if value=='null' else qi(column)+'='+qs(value)
                return 'SELECT count(*) FROM outcome WHERE '+predicate
    for suffix,operation in [('_nonnull',' IS NOT NULL'),('_null',' IS NULL'),('_90','=90'),('_1','=1'),('_0','=0')]:
        if metric.endswith(suffix):
            column=metric[:-len(suffix)]
            return 'SELECT count(*) FROM '+qi(table)+' WHERE '+qi(column)+operation
    raise ValueError('Unimplemented stage 2 aggregate metric: '+table+'.'+metric)


def _audit_stats(con,db,specs):
    con.execute('''CREATE OR REPLACE TABLE cohort_mapping_stats(
      db VARCHAR,stage INTEGER,mapping VARCHAR,total_records BIGINT,matched_records BIGINT)''')
    con.execute('''CREATE OR REPLACE TABLE cohort_range_stats(
      db VARCHAR,stage INTEGER,variable VARCHAR,total_numeric BIGINT,
      kept_records BIGINT,dropped_records BIGINT)''')

    def mapping(name,sql):
        con.execute('INSERT INTO cohort_mapping_stats SELECT '+qs(db)+',2,'+qs(name)+',a.* FROM ('+sql+') a')

    def numeric(variable,sql):
        limits=specs.column('static',variable).range_sql('v')
        con.execute('INSERT INTO cohort_range_stats SELECT '+qs(db)+',2,'+qs(variable)+
                    ',count(*),count(*) FILTER(WHERE '+limits+'),count(*) FILTER(WHERE NOT coalesce('+limits+',false))'+
                    ' FROM ('+sql+') WHERE v IS NOT NULL')

    if db=='mimic':
        mapping('mimic_prev_location','''SELECT count(*),count(m.previous_eventtype)
          FROM coh c LEFT JOIN _c_m_prev p USING(stay_id)
          LEFT JOIN map_mimic_prev_location m ON m.previous_eventtype=coalesce(p.eventtype,'(none)')
            AND m.previous_careunit=coalesce(p.careunit,'')''')
        mapping('mimic_next_location','''SELECT count(*),count(m.next_eventtype)
          FROM _c_m_nextloc n LEFT JOIN map_mimic_next_location m
            ON m.next_eventtype=n.eventtype AND m.next_careunit=coalesce(n.careunit,'')''')
        mapping('mimic_items','SELECT count(*),count(*) FROM _c_m_chart_static')
        numeric('weight_kg',"SELECT CASE note WHEN 'lbs' THEN valuenum*0.453592 ELSE valuenum END AS v FROM _c_m_chart_static WHERE variable='weight_kg'")
        numeric('height_cm',"SELECT valuenum AS v FROM _c_m_chart_static WHERE variable='height_cm'")
    else:
        mapping('eicu_unit_maps','''
          SELECT count(*),count(m."column") FROM (
            SELECT 'unittype' col,coalesce(unittype,'') val FROM coh
            UNION ALL SELECT 'unitadmitsource',coalesce(unitadmitsource,'') FROM coh
            UNION ALL SELECT 'unitdischargelocation',coalesce(unitdischargelocation,'') FROM coh) c
          LEFT JOIN map_eicu_unit_maps m ON m."column"=c.col AND m.value=c.val''')
        mapping('eicu_pasthistory_paths','''
          SELECT count(*),count(m.pasthistorypath) FROM coh c
          JOIN src.eicu.pasthistory h ON h.patientunitstayid=c.stay_id AND h.pasthistoryenteredoffset<=1440
          LEFT JOIN (SELECT DISTINCT pasthistorypath FROM map_eicu_pasthistory_paths) m
            ON m.pasthistorypath=h.pasthistorypath''')
        mapping('eicu_treatment_strings','''
          SELECT count(*),count(*) FROM coh c
          JOIN src.eicu.treatment t ON t.patientunitstayid=c.stay_id
          JOIN map_eicu_treatment_strings m ON m.treatmentstring=t.treatmentstring
          WHERE m.class='vent_invasive' AND t.treatmentoffset>=0 AND t.treatmentoffset<c.end_m''')
        con.execute('''CREATE OR REPLACE TEMP TABLE _c_e_o2_candidates AS
          SELECT 'respiratorycharting|'||r.respchartvaluelabel AS source,lower(trim(r.respchartvalue)) AS val
          FROM coh c JOIN src.eicu.respiratorycharting r ON r.patientunitstayid=c.stay_id
          JOIN map_eicu_items m ON m."table"='respiratorycharting' AND m.label=r.respchartvaluelabel
          WHERE m.variable='o2_device' AND r.respchartoffset>=0 AND r.respchartoffset<c.end_m
          UNION ALL
          SELECT 'nursecharting|'||n.nursingchartcelltypevallabel,lower(trim(n.nursingchartvalue))
          FROM coh c JOIN src.eicu.nursecharting n ON n.patientunitstayid=c.stay_id
          JOIN map_eicu_items m ON m."table"='nursecharting' AND m.label=n.nursingchartcelltypevallabel
            AND m.value_name=n.nursingchartcelltypevalname
          WHERE m.variable='o2_device' AND n.nursingchartoffset>=0 AND n.nursingchartoffset<c.end_m''')
        mapping('eicu_items','SELECT count(*),count(*) FROM _c_e_o2_candidates')
        mapping('eicu_o2_device','''SELECT count(*),count(d.source) FROM _c_e_o2_candidates c
          LEFT JOIN map_eicu_o2_device d ON d.source=c.source AND d.value_lower_trimmed=c.val''')
        numeric('weight_kg','SELECT admissionweight AS v FROM coh')
        numeric('height_cm','SELECT admissionheight AS v FROM coh')


def build(con,db,specs,reporter):
    if db not in ('mimic','eicu'):
        raise ValueError('Unsupported stage 2 database')
    stages = _mimic(con,specs,reporter) if db=='mimic' else _eicu(con,specs,reporter)
    _unique(con,'coh','stay_id'); _unique(con,'static','stay_id'); _unique(con,'outcome','stay_id')
    _unique(con,'static','patient_id')
    _create(con,reporter,'grid','''
      SELECT c.stay_id,h::SMALLINT AS hour,h*60.0 AS start_min,
        least((h+1)*60.0,c.end_min) AS end_min,h*3600::BIGINT AS start_s,
        least((h+1)*3600::BIGINT,c.end_seconds) AS end_s
      FROM coh c CROSS JOIN LATERAL range(0,c.obs_hours) t(h)
    ''',('coh',))
    _audit_stats(con,db,specs)
    expected=[row for row in specs.expected_numbers if row['db']==db and
              row['table'] in ('cohort','static','outcome','hourly')]
    results={}
    for row in expected:
        table,metric=row['table'],row['metric']
        actual=con.execute(_metric_sql(table,metric,stages)).fetchone()[0]
        results[table+'.'+metric]=actual
        reporter.metric(db,table,metric,actual)
    return {'db':db,'reference_checks':len(results),'tables':('coh','grid','static','outcome')}
