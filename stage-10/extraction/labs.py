from configuration import ICA_MIN_RESULTS, LAB_LOOKBACK_MIN
from runtime import qi, qs


def _make(con, reporter, name, query):
    con.execute('CREATE OR REPLACE TABLE ' + qi(name) + ' AS ' + query)
    reporter.table(con, qi(name), name)


def build(con, db, specs, reporter, cohort='coh', grid='grid', prefix='', frozen_rules=False):
    names = [c.name for c in specs.columns('lab_hourly_avail') if c.kind == 'value']
    variables = ','.join(qs(v) for v in names)
    raw, candidates = prefix + 'lab_raw', prefix + 'lab_candidates'
    reporter.table(con, cohort, '化验连接前人群')
    if db == 'mimic':
        _make(con, reporter, prefix + 'lab_specimens', """
          SELECT specimen_id, max(value) AS specimen, count(DISTINCT value) AS n_values
          FROM src.mimiciv_hosp.labevents
          WHERE itemid IN (SELECT CAST(itemid AS INTEGER) FROM map_mimic_items
                           WHERE "table"='labevents' AND variable='specimen type')
            AND value IS NOT NULL GROUP BY specimen_id""")
        conflict = con.execute('SELECT count(*) FROM ' + qi(prefix + 'lab_specimens') + ' WHERE n_values>1').fetchone()[0]
        if conflict:
            raise ValueError('Conflicting specimen types require review')
        _make(con, reporter, raw, f"""
          SELECT c.stay_id, NULL::INTEGER hospital_id, m.variable,
                 CAST(x.itemid AS VARCHAR) AS source,
                 CASE WHEN ends_with(m.unit_or_fluid_category,'Blood Gas') THEN 2 ELSE 1 END source_rank,
                 date_diff('second',c.intime,x.charttime)/60.0 draw_min,
                 CASE WHEN x.storetime>=x.charttime THEN date_diff('second',c.intime,x.storetime)/60.0 END avail_min,
                 x.valuenum::DOUBLE raw_value, x.valuenum::DOUBLE AS value,
                 CASE WHEN ends_with(m.unit_or_fluid_category,'Blood Gas') AND s.specimen IS NOT NULL
                      THEN CASE WHEN s.specimen='ART.' THEN 1 ELSE 0 END END::TINYINT arterial,
                 TRUE rule_allowed,'labevents' mapping_source,m.itemid IS NOT NULL key_matched
          FROM {cohort} c JOIN src.mimiciv_hosp.labevents x ON x.subject_id=c.subject_id
          LEFT JOIN map_mimic_items m ON m."table"='labevents' AND CAST(m.itemid AS INTEGER)=x.itemid
            AND m.variable IN ({variables})
          LEFT JOIN {qi(prefix+'lab_specimens')} s ON s.specimen_id=x.specimen_id
          WHERE x.valuenum IS NOT NULL
            AND date_diff('second',c.intime,x.charttime)>=-{LAB_LOOKBACK_MIN*60}
            AND date_diff('second',c.intime,x.charttime)<c.end_s
          UNION ALL
          SELECT c.stay_id, NULL::INTEGER, m.variable, 'chart:'||CAST(x.itemid AS VARCHAR),3,
                 date_diff('second',c.intime,x.charttime)/60.0,
                 CASE WHEN x.storetime>=x.charttime THEN date_diff('second',c.intime,x.storetime)/60.0 END,
                 x.valuenum::DOUBLE,x.valuenum::DOUBLE,NULL::TINYINT,TRUE,'chartevents',m.itemid IS NOT NULL
          FROM {cohort} c JOIN src.mimiciv_icu.chartevents x ON x.stay_id=c.stay_id
          LEFT JOIN map_mimic_items m ON m."table"='chartevents' AND CAST(m.itemid AS INTEGER)=x.itemid AND m.variable='glucose'
          WHERE x.itemid IN (SELECT CAST(itemid AS INTEGER) FROM map_mimic_items WHERE "table"='chartevents' AND variable='glucose')
            AND x.valuenum IS NOT NULL
            AND date_diff('second',c.intime,x.charttime)>=-{LAB_LOOKBACK_MIN*60}
            AND date_diff('second',c.intime,x.charttime)<c.end_s""")
    else:
        if not frozen_rules:
            _make(con, reporter, 'hospital_lab_names', f"""
              SELECT c.hospitalid hospital_id,
                     bool_or(l.labname='Base Excess') has_be,
                     bool_or(l.labname='Base Deficit') has_bd,
                     bool_or(l.labname='bicarbonate') has_bicarbonate,
                     bool_or(l.labname='Total CO2') has_total_co2
              FROM {cohort} c JOIN src.eicu.lab l ON l.patientunitstayid=c.stay_id
              GROUP BY c.hospitalid""")
            _make(con, reporter, 'hospital_ica_units', f"""
              SELECT hospital_id,n_results,raw_median,
                     CASE WHEN n_results<{ICA_MIN_RESULTS} THEN 'null_too_few'
                          WHEN raw_median<2 THEN 'mmol'
                          WHEN raw_median>=3 THEN 'mgdl_divide_4.008' ELSE 'null_ambiguous' END unit_rule
              FROM (SELECT c.hospitalid hospital_id,count(*) n_results,median(l.labresult) raw_median
                    FROM {cohort} c JOIN src.eicu.lab l ON l.patientunitstayid=c.stay_id
                    JOIN map_eicu_items m ON m."table"='lab' AND m.label=l.labname AND m.variable='ica'
                    WHERE l.labresult IS NOT NULL AND l.labresultoffset>=-{LAB_LOOKBACK_MIN}
                      AND l.labresultoffset<c.end_m GROUP BY c.hospitalid)""")
            reporter.metric(db,'hospital_rules','be_usable_hospitals',con.execute('SELECT count(*) FROM hospital_lab_names WHERE has_be AND NOT has_bd').fetchone()[0])
            reporter.metric(db,'hospital_rules','total_co2_as_hco3_hospitals',con.execute('SELECT count(*) FROM hospital_lab_names WHERE has_total_co2 AND NOT has_bicarbonate').fetchone()[0])
            for rule in ('mmol','mgdl_divide_4.008','null_too_few'):
                reporter.metric(db,'hospital_rules','ica_hospitals_'+rule,
                                con.execute('SELECT count(*) FROM hospital_ica_units WHERE unit_rule=?',[rule]).fetchone()[0])
        _make(con, reporter, raw, f"""
          SELECT c.stay_id,c.hospitalid hospital_id,m.variable,l.labname AS source,
                 CAST(regexp_extract(m.note,'source rank ([123])',1) AS INTEGER) source_rank,
                 l.labresultoffset::DOUBLE draw_min,
                 CASE WHEN l.labresultrevisedoffset>=l.labresultoffset THEN l.labresultrevisedoffset::DOUBLE END avail_min,
                 l.labresult::DOUBLE raw_value,
                 CASE WHEN m.variable='mg' AND lower(trim(l.labmeasurenameinterface))='meq/l' THEN l.labresult*1.215
                      WHEN m.variable='ica' AND u.unit_rule='mgdl_divide_4.008' THEN l.labresult/4.008
                      ELSE l.labresult END::DOUBLE AS value,
                 NULL::TINYINT arterial,
                 CASE WHEN m.variable='ica' THEN u.unit_rule IN ('mmol','mgdl_divide_4.008')
                      WHEN m.variable='be' THEN NOT h.has_bd
                      WHEN l.labname='Total CO2' THEN NOT h.has_bicarbonate ELSE TRUE END rule_allowed,
                 'lab' mapping_source,m.label IS NOT NULL key_matched
          FROM {cohort} c JOIN src.eicu.lab l ON l.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_items m ON m."table"='lab' AND m.label=l.labname AND m.variable IN ({variables})
          LEFT JOIN hospital_lab_names h ON h.hospital_id=c.hospitalid
          LEFT JOIN hospital_ica_units u ON u.hospital_id=c.hospitalid
          WHERE l.labresult IS NOT NULL
            AND l.labresultoffset>=-{LAB_LOOKBACK_MIN} AND l.labresultoffset<c.end_m
            AND NOT regexp_matches(coalesce(l.labresulttext,''),'[<>]')
          UNION ALL
          SELECT c.stay_id,c.hospitalid,m.variable,'nurse:Bedside Glucose',3,
                 n.nursingchartoffset::DOUBLE,
                 CASE WHEN n.nursingchartentryoffset>=n.nursingchartoffset THEN n.nursingchartentryoffset::DOUBLE END,
                 try_cast(n.nursingchartvalue AS DOUBLE),try_cast(n.nursingchartvalue AS DOUBLE),NULL::TINYINT,TRUE,
                 'nursecharting',m.label IS NOT NULL
          FROM {cohort} c JOIN src.eicu.nursecharting n ON n.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_items m ON m."table"='nursecharting'
            AND m.label=n.nursingchartcelltypevallabel AND m.value_name=n.nursingchartcelltypevalname AND m.variable='glucose'
          WHERE n.nursingchartcelltypevallabel IN (SELECT label FROM map_eicu_items WHERE "table"='nursecharting' AND variable='glucose')
            AND try_cast(n.nursingchartvalue AS DOUBLE) IS NOT NULL
            AND n.nursingchartoffset>=-{LAB_LOOKBACK_MIN} AND n.nursingchartoffset<c.end_m""")
    predicate = ' OR '.join('(variable='+qs(v)+' AND '+specs.column('state_hourly',v).range_sql('value')+')' for v in names)
    source_scopes = ([('labevents','all numeric laboratory records'),
                      ('chartevents','numeric records in approved bedside-glucose item set')]
                     if db == 'mimic' else
                     [('lab','all numeric laboratory records without comparator text'),
                      ('nursecharting','numeric records with approved bedside-glucose labels; full label/value-name key checked')])
    stats_sql = []
    for source, scope in source_scopes:
        stats_sql.append(f'''SELECT {qs(db)} db,4 stage,{qs(db+'_items')} AS mapping,
          {qs(source)} AS source,{qs('0 <= draw_min < E; '+scope)} candidate_scope,
          count(*) total_records,count(*) FILTER(WHERE key_matched) matched_records,
          count(*) FILTER(WHERE NOT key_matched) unmatched_records
          FROM {qi(raw)} WHERE mapping_source={qs(source)} AND draw_min>=0''')
    _make(con, reporter, prefix+'lab_mapping_stats', ' UNION ALL '.join(stats_sql))
    _make(con, reporter, prefix+'lab_range_stats', f"""
       SELECT {qs(db)} db,4 stage,source,variable,count(*) total_records,
              count(*) FILTER(WHERE rule_allowed AND ({predicate})) valid_records,
              count(*) FILTER(WHERE NOT coalesce(rule_allowed,FALSE)) hospital_rule_excluded
       FROM {qi(raw)} WHERE variable IN ({variables}) GROUP BY source,variable""")
    _make(con, reporter, candidates, f'SELECT stay_id,variable,source,source_rank,draw_min,avail_min,value,arterial FROM {qi(raw)} WHERE rule_allowed AND ({predicate})')
    _make(con, reporter, prefix+'lab_events', 'SELECT stay_id,variable,source,draw_min,avail_min,value,arterial FROM '+qi(candidates))
    from algorithms import lab_dedup_sql, lab_hourly_sql
    dedup = prefix+'lab_dedup'
    _make(con, reporter, dedup, lab_dedup_sql(candidates))
    for clock, name in [('draw',prefix+'lab_selected_draw'),('avail',prefix+'lab_selected_avail')]:
        _make(con, reporter, name, lab_hourly_sql(dedup,grid,clock=clock))
    pivots = ','.join('max(value) FILTER(WHERE variable='+qs(v)+') AS '+qi(v) for v in names)
    _make(con, reporter, prefix+'lab_draw_wide', f"""
      SELECT stay_id,hour,{pivots},
        CASE WHEN count(*) FILTER(WHERE variable IN ('ph','pao2','paco2','be'))=0 THEN NULL
             WHEN count(*) FILTER(WHERE variable IN ('ph','pao2','paco2','be') AND arterial IS NULL)>0 THEN 1 ELSE 0 END::TINYINT bg_specimen_unknown
      FROM {qi(prefix+'lab_selected_draw')} GROUP BY stay_id,hour""")
    state = prefix+'state_hourly'
    replacements = set(names+['bg_specimen_unknown'])
    selected = ','.join(('l.' if c.name in replacements else 's.')+qi(c.name)+' AS '+qi(c.name) for c in specs.columns('state_hourly'))
    _make(con, reporter, prefix+'state_with_labs',f'SELECT {selected} FROM {qi(state)} s LEFT JOIN {qi(prefix+"lab_draw_wide")} l USING(stay_id,hour)')
    con.execute('CREATE OR REPLACE TABLE '+qi(state)+' AS SELECT * FROM '+qi(prefix+'state_with_labs'))
    _make(con, reporter, prefix+'lab_avail_wide', f'SELECT stay_id,hour,{pivots} FROM {qi(prefix+"lab_selected_avail")} GROUP BY stay_id,hour')
    _make(con, reporter, prefix+'lab_hourly_avail', f'SELECT g.stay_id,g.hour,'+','.join('l.'+qi(v) for v in names)+f' FROM {grid} g LEFT JOIN {qi(prefix+"lab_avail_wide")} l USING(stay_id,hour)')
    if not prefix:
        for var in (('creat','lactate','ph') if db=='mimic' else ('creat',)):
            reporter.metric(db,'state',var+'_nonnull_hours',con.execute('SELECT count('+qi(var)+') FROM '+qi(state)).fetchone()[0])
    return {'state_hourly': state, 'lab_events': prefix+'lab_events', 'lab_hourly_avail':prefix+'lab_hourly_avail'}
