from algorithms import (interval_overlap_sql, fluid_hourly_sql, carry_level_sql,
                        evidence_carry_sql, care_limit_sql)
from configuration import CARRY_O2_MIN, INPUT_TRUNCATION_GAP_HOURS, RATE_CAPS
from runtime import qi, qs


def build(con, db, specs, reporter, cohort='coh', grid='grid', prefix=''):
    if db!='mimic': raise ValueError('MIMIC module only')
    def make(name,sql):
        name=prefix+name
        con.execute('CREATE OR REPLACE TABLE '+qi(name)+' AS '+sql)
        reporter.table(con,qi(name),name)
        return name
    def n(name): return qi(prefix+name)
    mapping_queries=[]
    def mapping_stat(mapping,source,scope,relation,matched,where='TRUE'):
        mapping_queries.append(f'''SELECT 'mimic' db,5 stage,{qs(mapping)} AS mapping,
          {qs(source)} AS source,{qs(scope)} candidate_scope,count(*) total_records,
          count(*) FILTER(WHERE {matched}) matched_records,
          count(*) FILTER(WHERE NOT coalesce(({matched}),FALSE)) unmatched_records
          FROM {relation} WHERE {where}''')
    reporter.table(con,cohort,'MIMIC动作连接前人群')
    make('action_base',f'''SELECT g.*,s.input_reliable,s.proc_reliable,
      (s.stay_year_lo>=2018 AND s.input_last_h IS NOT NULL
        AND g.hour>=s.input_last_h+{INPUT_TRUNCATION_GAP_HOURS}) AS guard,
      (s.input_reliable=1 AND NOT coalesce(s.stay_year_lo>=2018 AND s.input_last_h IS NOT NULL
        AND g.hour>=s.input_last_h+{INPUT_TRUNCATION_GAP_HOURS},false)) AS input_known
      FROM {grid} g JOIN static s USING(stay_id)''')
    make('input_raw',f'''SELECT c.stay_id,x.itemid,x.ordercategoryname,x.ordercategorydescription,
      x.amount,x.amountuom,x.rate,x.rateuom,x.patientweight,
      date_diff('second',c.intime,x.starttime)/60.0 start_min,
      date_diff('second',c.intime,x.endtime)/60.0 end_min
      FROM {cohort} c JOIN src.mimiciv_icu.inputevents x ON x.stay_id=c.stay_id
      WHERE date_diff('second',c.intime,x.starttime)<c.end_s
        AND ((x.endtime>x.starttime AND x.endtime>c.intime)
          OR ((x.endtime<=x.starttime OR x.endtime IS NULL) AND x.starttime>=c.intime))''')
    classes=sorted({r['variable'] for r in specs.mapping('mimic_items')
                    if r['table']=='inputevents' and r['variable']+'_on' in specs.column_names('action_hourly')})
    cls_sql=','.join(qs(v) for v in classes)
    mapping_stat('mimic_items','inputevents',
      'input records starting in [0,E), before clinical class/continuous-med filtering; unmatched may be unselected drugs',
      n('input_raw')+' i LEFT JOIN map_mimic_items m ON m."table"=\'inputevents\' AND CAST(m.itemid AS INTEGER)=i.itemid',
      'm.itemid IS NOT NULL','i.start_min>=0')
    make('input_drugs_raw',f'''SELECT i.*,m.variable AS drug_class,
      CASE WHEN m.variable='norepi' AND i.rateuom='mg/kg/min'
             THEN CASE WHEN i.patientweight=1 THEN i.rate ELSE i.rate*1000 END
           WHEN m.variable IN ('norepi','epi','phenyl','dopa') AND i.rateuom='mcg/kg/min' THEN i.rate
           WHEN m.variable='phenyl' AND i.rateuom='mcg/min' AND i.patientweight>0 THEN i.rate/i.patientweight
           WHEN m.variable='vasopressin' AND i.rateuom='units/hour' THEN i.rate/60
           WHEN m.variable='vasopressin' AND i.rateuom='units/min' THEN i.rate END raw_dose
      FROM {n('input_raw')} i JOIN map_mimic_items m ON m."table"='inputevents' AND CAST(m.itemid AS INTEGER)=i.itemid
      WHERE m.variable IN ({cls_sql}) AND (m.note='any row' OR i.ordercategorydescription='Continuous Med')''')
    dose_valid=' OR '.join('(drug_class='+qs(v)+' AND '+specs.column('action_hourly',v+'_rate').range_sql('raw_dose')+')'
                           for v in RATE_CAPS)
    make('input_drugs',f'''SELECT * EXCLUDE(raw_dose),
      CASE WHEN {dose_valid} THEN raw_dose END dose FROM {n('input_drugs_raw')}''')
    make('input_drug_overlap',interval_overlap_sql(prefix+'input_drugs',grid))
    dose_cap='CASE drug_class '+' '.join('WHEN '+qs(v)+' THEN '+repr(cap) for v,cap in RATE_CAPS.items())+' END'
    make('input_drug_hour',f'''SELECT stay_id,hour,drug_class,1 AS on_flag,
      CASE WHEN bool_or(dose IS NULL OR NOT isfinite(dose) OR dose>{dose_cap}) THEN NULL
           ELSE sum(dose*overlap_min ORDER BY itemid,hour_start_min,overlap_min,dose)/max(hour_minutes) END AS rate
      FROM {n('input_drug_overlap')} GROUP BY stay_id,hour,drug_class''')
    drug_pivot=[]
    for cls in classes:
        drug_pivot.append('max(on_flag) FILTER(WHERE drug_class='+qs(cls)+') AS '+qi(cls+'_on'))
        if cls in RATE_CAPS: drug_pivot.append('max(rate) FILTER(WHERE drug_class='+qs(cls)+') AS '+qi(cls+'_rate'))
    make('input_drug_wide','SELECT stay_id,hour,'+','.join(drug_pivot)+f' FROM {n("input_drug_hour")} GROUP BY stay_id,hour')
    make('fluid_intervals',f'''SELECT i.stay_id,i.start_min,i.end_min,i.amount
      FROM {n('input_raw')} i JOIN map_mimic_fluid_items m
      ON CAST(m.itemid AS INTEGER)=i.itemid AND m.ordercategoryname=i.ordercategoryname
         AND m.amountuom_lower=lower(i.amountuom)
      WHERE m.counts_as_fluid_volume='1' AND i.amount>0''')
    make('fluid_hours',fluid_hourly_sql(prefix+'fluid_intervals',grid))
    mapping_stat('mimic_fluid_items','inputevents',
      'positive amounts starting in [0,E), in fluid-mapping order categories; full item/category/unit key checked',
      n('input_raw')+''' i LEFT JOIN map_mimic_fluid_items m ON CAST(m.itemid AS INTEGER)=i.itemid
        AND m.ordercategoryname=i.ordercategoryname AND m.amountuom_lower=lower(i.amountuom)''',
      'm.itemid IS NOT NULL',
      'i.start_min>=0 AND i.amount>0 AND i.ordercategoryname IN (SELECT DISTINCT ordercategoryname FROM map_mimic_fluid_items)')
    make('abx_events',f'''SELECT i.stay_id,i.itemid,min(i.start_min) start_min
      FROM {n('input_raw')} i JOIN map_mimic_abx_items m ON CAST(m.itemid AS INTEGER)=i.itemid
      WHERE i.ordercategoryname='08-Antibiotics (IV)' AND m.is_antibiotic='1' AND i.start_min>=0
      GROUP BY i.stay_id,i.itemid''')
    make('abx_hours',f'''SELECT DISTINCT e.stay_id,g.hour,1 abx_start FROM {n('abx_events')} e
      JOIN {grid} g ON g.stay_id=e.stay_id AND e.start_min>=g.start_min AND e.start_min<g.end_min''')
    mapping_stat('mimic_abx_items','inputevents',
      'all IV-antibiotic category rows starting in [0,E), before antibiotic-class filtering',
      n('input_raw')+' i LEFT JOIN map_mimic_abx_items m ON CAST(m.itemid AS INTEGER)=i.itemid',
      'm.itemid IS NOT NULL',"i.start_min>=0 AND i.ordercategoryname='08-Antibiotics (IV)'")
    make('steroid_candidates',f'''SELECT c.stay_id,date_diff('second',c.intime,x.starttime)/60.0 start_min,
       date_diff('second',c.intime,x.stoptime)/60.0 end_min,
       m.drug_lower IS NOT NULL key_matched,m.systemic_steroid
      FROM {cohort} c JOIN src.mimiciv_hosp.prescriptions x ON x.hadm_id=c.hadm_id
      LEFT JOIN map_mimic_steroid_rx m ON m.drug_lower=lower(x.drug) AND m.route=coalesce(x.route,'(null)')
      WHERE lower(x.drug) IN (SELECT DISTINCT drug_lower FROM map_mimic_steroid_rx) AND x.starttime IS NOT NULL
        AND date_diff('second',c.intime,x.starttime)<c.end_s''')
    mapping_stat('mimic_steroid_rx','prescriptions',
      'approved steroid drug names starting in [0,E), before route/systemic filtering; full drug/route key checked',
      n('steroid_candidates'),'key_matched','start_min>=0')
    make('steroid_intervals',f'''SELECT stay_id,start_min,end_min FROM {n('steroid_candidates')}
      WHERE systemic_steroid='1' ''')
    make('steroid_overlap',interval_overlap_sql(prefix+'steroid_intervals',grid))
    make('steroid_hours',f'SELECT DISTINCT stay_id,hour,1 steroid_on FROM {n("steroid_overlap")}')
    make('action_chart',f'''SELECT c.stay_id,m.variable,m.note,x.itemid,x.value,x.valuenum,
       date_diff('second',c.intime,x.charttime)/60.0 event_min
      FROM {cohort} c JOIN src.mimiciv_icu.chartevents x ON x.stay_id=c.stay_id
      JOIN map_mimic_items m ON m."table"='chartevents' AND CAST(m.itemid AS INTEGER)=x.itemid
      WHERE m.variable IN ('o2_device','vent_mode','fio2','peep','o2_flow','rrt_on')
        AND date_diff('second',c.intime,x.charttime)>=-{CARRY_O2_MIN*60}
        AND date_diff('second',c.intime,x.charttime)<c.end_s''')
    mapping_stat('mimic_items','chartevents',
      'approved action item set in [0,E); this item dictionary defines the selection universe',
      n('action_chart'),'TRUE','event_min>=0')
    mapping_stat('mimic_o2_device','chartevents',
      'all nonnull values of approved oxygen-device items in [0,E), before level filtering',
      n('action_chart')+' x LEFT JOIN map_mimic_o2_device m ON m.value_trimmed=trim(x.value)',
      'm.value_trimmed IS NOT NULL',"x.variable='o2_device' AND x.value IS NOT NULL AND x.event_min>=0")
    mapping_stat('mimic_vent_mode','chartevents',
      'all nonnull values of approved ventilation-mode items in [0,E), before class filtering',
      n('action_chart')+' x LEFT JOIN map_mimic_vent_mode m ON CAST(m.itemid AS INTEGER)=x.itemid AND m.value=x.value',
      'm.itemid IS NOT NULL',"x.variable='vent_mode' AND x.value IS NOT NULL AND x.event_min>=0")
    make('o2_events',f'''SELECT stay_id,event_min,try_cast(d.o2_support_level AS INTEGER) AS level,FALSE stopped
      FROM {n('action_chart')} x JOIN map_mimic_o2_device d ON d.value_trimmed=trim(x.value)
      WHERE x.variable='o2_device' AND d.o2_support_level<>''
      UNION ALL SELECT stay_id,event_min,CASE m.class WHEN 'invasive' THEN 3 WHEN 'noninvasive' THEN 2 END,FALSE
      FROM {n('action_chart')} x JOIN map_mimic_vent_mode m ON CAST(m.itemid AS INTEGER)=x.itemid AND m.value=x.value
      WHERE x.variable='vent_mode' AND m.class IN ('invasive','noninvasive')''')
    make('o2_hours',carry_level_sql(prefix+'o2_events',grid))
    make('procedure_intervals',f'''SELECT c.stay_id,m.variable,
      date_diff('second',c.intime,x.starttime)/60.0 start_min,
      date_diff('second',c.intime,x.endtime)/60.0 end_min
      FROM {cohort} c JOIN static s ON s.stay_id=c.stay_id
      JOIN src.mimiciv_icu.procedureevents x ON x.stay_id=c.stay_id
      JOIN map_mimic_items m ON m."table"='procedureevents' AND CAST(m.itemid AS INTEGER)=x.itemid
      WHERE s.proc_reliable=1 AND date_diff('second',c.intime,x.starttime)<c.end_s''')
    make('procedure_overlap',interval_overlap_sql(prefix+'procedure_intervals',grid))
    make('procedure_hours',f'''SELECT stay_id,hour,
       max(1) FILTER(WHERE variable='vent_on') vent_on,max(1) FILTER(WHERE variable='rrt_on') rrt_on
       FROM {n('procedure_overlap')} GROUP BY stay_id,hour''')
    make('rrt_events',f'''SELECT stay_id,event_min FROM {n('action_chart')}
       WHERE variable='rrt_on' AND event_min>=0 AND value IS NOT NULL
         AND (note<>concat('value ',chr(39),'In use',chr(39)) OR value='In use')''')
    make('rrt_hours',evidence_carry_sql(prefix+'rrt_events',grid))
    make('action_numeric',f'''SELECT stay_id,event_min,variable,
       CASE WHEN variable='fio2' THEN CASE WHEN valuenum BETWEEN 0.2 AND 1 THEN valuenum*100
            WHEN valuenum BETWEEN 21 AND 100 THEN valuenum END ELSE valuenum END AS v,1 source_rank
       FROM {n('action_chart')} WHERE variable IN ('fio2','peep','o2_flow') AND event_min>=0
       UNION ALL SELECT c.stay_id,date_diff('second',c.intime,x.charttime)/60.0,m.variable,
       CASE WHEN x.valuenum BETWEEN 0.2 AND 1 THEN x.valuenum*100 WHEN x.valuenum BETWEEN 21 AND 100 THEN x.valuenum END,2
       FROM {cohort} c JOIN src.mimiciv_hosp.labevents x ON x.subject_id=c.subject_id
       JOIN map_mimic_items m ON m."table"='labevents' AND CAST(m.itemid AS INTEGER)=x.itemid
       WHERE m.variable='fio2' AND x.charttime>=c.intime AND date_diff('second',c.intime,x.charttime)<c.end_s''')
    valid=' OR '.join('(variable='+qs(v)+' AND '+specs.column('action_hourly',v).range_sql('v')+')' for v in ('fio2','peep','o2_flow'))
    make('action_range_stats',f'''SELECT 'mimic' db,5 stage,'respiratory_settings' AS source,variable,
      count(*) total_records,count(*) FILTER(WHERE {valid}) valid_records FROM {n('action_numeric')} GROUP BY variable
      UNION ALL SELECT 'mimic',5,'inputevents',drug_class||'_rate',count(*),
        count(*) FILTER(WHERE {dose_valid}) FROM {n('input_drugs_raw')}
        WHERE drug_class IN ({','.join(qs(v) for v in RATE_CAPS)}) GROUP BY drug_class''')
    make('action_numeric_hours',f'''WITH med AS (SELECT x.stay_id,g.hour,x.variable,x.source_rank,median(v) v
      FROM {n('action_numeric')} x JOIN {grid} g ON g.stay_id=x.stay_id AND x.event_min>=g.start_min AND x.event_min<g.end_min
      WHERE {valid} GROUP BY x.stay_id,g.hour,x.variable,x.source_rank), chosen AS (
      SELECT * FROM med QUALIFY row_number() OVER(PARTITION BY stay_id,hour,variable ORDER BY source_rank)=1)
      SELECT stay_id,hour,max(v) FILTER(WHERE variable='fio2') fio2,max(v) FILTER(WHERE variable='peep') peep,
      max(v) FILTER(WHERE variable='o2_flow') o2_flow FROM chosen GROUP BY stay_id,hour''')
    make('care_candidates',f'''SELECT c.stay_id,date_diff('second',c.intime,x.charttime)/60.0 event_min,
       try_cast(m.care_limit_level AS INTEGER) AS level,m.source IS NOT NULL key_matched,'chartevents' AS source
      FROM {cohort} c JOIN src.mimiciv_icu.chartevents x ON x.hadm_id=c.hadm_id
      LEFT JOIN map_mimic_code_status m ON m.source='chartevents '||CAST(x.itemid AS VARCHAR) AND m.value=x.value
      WHERE 'chartevents '||CAST(x.itemid AS VARCHAR) IN (SELECT DISTINCT source FROM map_mimic_code_status)
        AND date_diff('second',c.intime,x.charttime)<c.end_s
      UNION ALL SELECT c.stay_id,date_diff('second',c.intime,p.ordertime)/60.0,
        try_cast(m.care_limit_level AS INTEGER),m.source IS NOT NULL,'poe'
      FROM {cohort} c JOIN src.mimiciv_hosp.poe p ON p.hadm_id=c.hadm_id
      JOIN src.mimiciv_hosp.poe_detail d ON d.poe_id=p.poe_id AND d.field_name='Code status'
      LEFT JOIN map_mimic_code_status m ON m.source='poe '||p.transaction_type AND m.value=d.field_value
      WHERE p.order_type='General Care' AND p.order_subtype='Code status' AND p.transaction_type IN ('New','Change')
        AND date_diff('second',c.intime,p.ordertime)<c.end_s''')
    for source in ('chartevents','poe'):
        mapping_stat('mimic_code_status',source,
          'all approved code-status source records in [0,E), before value/level filtering',
          n('care_candidates'),'key_matched','event_min>=0 AND source='+qs(source))
    make('care_events',f'SELECT stay_id,event_min,level FROM {n("care_candidates")} WHERE level IS NOT NULL')
    make('care_hours',care_limit_sql(prefix+'care_events',grid))
    make('action_mapping_stats',' UNION ALL '.join(mapping_queries))
    expr={'stay_id':'b.stay_id','hour':'b.hour'}
    for cls in classes:
        expr[cls+'_on']='CASE WHEN b.input_known THEN coalesce(d.'+qi(cls+'_on')+',0) END'
        if cls in RATE_CAPS:
            expr[cls+'_rate']='CASE WHEN b.input_known THEN CASE WHEN d.'+qi(cls+'_on')+'=1 THEN d.'+qi(cls+'_rate')+' ELSE 0 END END'
    expr.update(vent_on='CASE WHEN o.level=3 OR p.vent_on=1 THEN 1 WHEN o.level IS NOT NULL THEN 0 END',
                o2_support='o.level',fio2='num.fio2',peep='num.peep',o2_flow='num.o2_flow',
                rrt_on='CASE WHEN p.rrt_on=1 OR r.evidence_on=1 THEN 1 WHEN b.proc_reliable=1 THEN 0 END',
                fluid_ml='CASE WHEN b.input_known THEN f.fluid_ml END',
                fluid_known='CAST(b.input_known AS TINYINT)',steroid_on='coalesce(st.steroid_on,0)',
                abx_start='CASE WHEN b.input_known THEN coalesce(ab.abx_start,0) END',care_limit='cl.care_limit')
    from vent_settings import build as build_vent_settings
    settings=build_vent_settings(con,db,specs,reporter,cohort=cohort,grid=grid,prefix=prefix)
    for row in specs.mapping('vent_settings'):
        if row['db']==db:expr[row['variable']]='vs.'+qi(row['variable'])
    select=','.join('CAST('+expr[c.name]+' AS '+c.sql_type+') AS '+qi(c.name) for c in specs.columns('action_hourly'))
    make('action_hourly',f'''SELECT {select} FROM {n('action_base')} b
      LEFT JOIN {n('input_drug_wide')} d USING(stay_id,hour)
      LEFT JOIN {n('fluid_hours')} f USING(stay_id,hour)
      LEFT JOIN {n('abx_hours')} ab USING(stay_id,hour)
      LEFT JOIN {n('steroid_hours')} st USING(stay_id,hour)
      LEFT JOIN {n('o2_hours')} o USING(stay_id,hour)
      LEFT JOIN {n('procedure_hours')} p USING(stay_id,hour)
      LEFT JOIN {n('rrt_hours')} r USING(stay_id,hour)
      LEFT JOIN {n('action_numeric_hours')} num USING(stay_id,hour)
      LEFT JOIN {n('care_hours')} cl USING(stay_id,hour)
      LEFT JOIN {qi(settings)} vs USING(stay_id,hour)''')
    if not prefix:
        for metric,sql in {
          'truncation_guard_stays':"SELECT count(distinct stay_id) FROM action_base WHERE guard",
          'truncation_guard_hours':"SELECT count(*) FROM action_base WHERE guard",
          'hours_in_input_unreliable_stays':"SELECT count(*) FROM action_base WHERE input_reliable=0",
          'norepi_on_1_hours':"SELECT count(*) FROM action_hourly WHERE norepi_on=1",
          'norepi_on_1_stays':"SELECT count(distinct stay_id) FROM action_hourly WHERE norepi_on=1",
          'fluid_ml_total':"SELECT round(sum(fluid_ml::DOUBLE)) FROM action_hourly"
        }.items(): reporter.metric(db,'action',metric,con.execute(sql).fetchone()[0])
    return {'action_hourly':prefix+'action_hourly'}
