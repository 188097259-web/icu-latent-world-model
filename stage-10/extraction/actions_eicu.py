import re

from algorithms import (carry_level_sql, care_limit_sql, evidence_carry_sql,
                        eicu_pump_segments_sql, pump_hourly_sql,
                        interval_overlap_sql)
from configuration import (CARRY_O2_MIN, CARRY_INFUSION_MIN,
                           HOSPITAL_REPORTING_MIN_STAYS, FLUID_RECORD_MAX,
                           RATE_CAPS, MINUTES_PER_HOUR)
from runtime import qi, qs


class ActionInvariantError(RuntimeError):
    pass


class _Builder:
    def __init__(self, con, db, specs, reporter, cohort, grid, prefix, frozen_rules):
        if db != 'eicu':
            raise ValueError('EicuActionDatabaseRequired')
        for value in (cohort, grid, prefix or '_'):
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
                raise ValueError('InvalidEicuActionRelation')
        self.con, self.specs, self.reporter = con, specs, reporter
        self.cohort, self.grid, self.prefix = cohort, grid, prefix
        self.frozen_rules = frozen_rules
        self.parts = []
        self.range_stats = self.name('action_range_stats')
        self.mapping_stats = self.name('action_mapping_stats')
        con.execute(f'''CREATE OR REPLACE TABLE {qi(self.range_stats)}
          (db VARCHAR,stage INTEGER,source VARCHAR,variable VARCHAR,
           total_records BIGINT,valid_records BIGINT)''')
        con.execute(f'''CREATE OR REPLACE TABLE {qi(self.mapping_stats)}
          (db VARCHAR,stage INTEGER,mapping VARCHAR,total_records BIGINT,matched_records BIGINT)''')

    def name(self, stem):
        return self.prefix + stem

    def create(self, stem, sql, inputs=(), temporary=True):
        name = self.name(stem)
        for source in inputs:
            self.report(source, '连接前 ' + source)
        self.con.execute('CREATE OR REPLACE ' + ('TEMP ' if temporary else '') +
                         'TABLE ' + qi(name) + ' AS ' + sql)
        self.report(name, '生成后 ' + stem)
        return name

    def report(self, table, label):
        return self.reporter.table(self.con, qi(table), 'eICU action: ' + label)

    def mapping(self, raw, mapping, matched, eligible='TRUE'):
        self.con.execute(f'''INSERT INTO {qi(self.mapping_stats)}
          SELECT 'eicu',6,{qs(mapping)},count(*) FILTER(WHERE {eligible}),
             count(*) FILTER(WHERE ({eligible}) AND ({matched})) FROM {qi(raw)}''')

    def ranges(self, raw, source, variable, value, eligible='TRUE', extra='TRUE'):
        valid = self.specs.column('action_hourly', variable).range_sql(value)
        self.con.execute(f'''INSERT INTO {qi(self.range_stats)}
          SELECT 'eicu',6,{qs(source)},{qs(variable)},
             count(*) FILTER(WHERE ({eligible}) AND {value} IS NOT NULL),
             count(*) FILTER(WHERE ({eligible}) AND ({valid}) AND ({extra}))
          FROM {qi(raw)}''')

    def source_tables(self):
        c = qi(self.cohort)
        self.inf = self.create('_ea_inf_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,c.admissionweight,
            x.infusiondrugid AS record_id,x.infusionoffset::DOUBLE AS event_min,
            x.drugname,x.drugrate,try_cast(x.drugrate AS DOUBLE) AS raw_rate,
            try_cast(x.patientweight AS DOUBLE) AS infusion_weight,
            m.drug_class,m.unit_class,m.drugname IS NOT NULL AS mapped
          FROM {c} c JOIN src.eicu.infusiondrug x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_infusion_names m ON m.drugname=x.drugname
        ''', (self.cohort, 'map_eicu_infusion_names'))
        self.mapping(self.inf, 'eicu_infusion_names.csv', 'mapped',
                     'event_min>=0 AND event_min<end_min')

        self.io = self.create('_ea_io_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.intakeoutputid AS record_id,
            x.intakeoutputoffset::DOUBLE AS event_min,x.cellvaluenumeric::DOUBLE AS value,
            m.class,m.cellpath IS NOT NULL AS mapped
          FROM {c} c JOIN src.eicu.intakeoutput x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_io_paths m ON m.cellpath=x.cellpath
        ''', (self.cohort, 'map_eicu_io_paths'))
        self.mapping(self.io, 'eicu_io_paths.csv', 'mapped', 'event_min>=0 AND event_min<end_min')

        self.trt = self.create('_ea_trt_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.treatmentid AS record_id,
            x.treatmentoffset::DOUBLE AS event_min,m.class,
            m.treatmentstring IS NOT NULL AS mapped
          FROM {c} c JOIN src.eicu.treatment x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_treatment_strings m ON m.treatmentstring=x.treatmentstring
        ''', (self.cohort, 'map_eicu_treatment_strings'))
        self.mapping(self.trt, 'eicu_treatment_strings.csv', 'mapped', 'event_min>=0 AND event_min<end_min')

        self.med_raw = self.create('_ea_med_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.medicationid AS record_id,
            nullif(x.drugstartoffset,0)::DOUBLE AS start_min,
            nullif(x.drugstopoffset,0)::DOUBLE AS end_med_min,
            x.drugordercancelled,x.prn,x.drughiclseqno,x.drugname,
            n.class AS name_class,h.class AS hicl_class,r.route_class,
            n.drugname_lower IS NOT NULL AS name_mapped,
            h.drughiclseqno IS NOT NULL AS hicl_mapped,
            r.routeadmin_lower_trimmed IS NOT NULL AS route_mapped
          FROM {c} c JOIN src.eicu.medication x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_medication_names n ON n.drugname_lower=lower(x.drugname)
          LEFT JOIN map_eicu_medication_hicl h ON try_cast(h.drughiclseqno AS BIGINT)=x.drughiclseqno
          LEFT JOIN map_eicu_routes r ON r.routeadmin_lower_trimmed=lower(trim(coalesce(x.routeadmin,'')))
        ''', (self.cohort, 'map_eicu_medication_names', 'map_eicu_medication_hicl', 'map_eicu_routes'))
        eligible = 'start_min>=0 AND start_min<end_min'
        self.mapping(self.med_raw, 'eicu_medication_names.csv', 'name_mapped', eligible)
        self.mapping(self.med_raw, 'eicu_medication_hicl.csv', 'hicl_mapped', eligible)
        self.mapping(self.med_raw, 'eicu_routes.csv', 'route_mapped',
                     '(' + eligible + ') AND (name_mapped OR hicl_mapped)')
        self.med = self.create('_ea_med_class', f'''
          SELECT * EXCLUDE(name_class,hicl_class),name_class AS class
            FROM {qi(self.med_raw)} WHERE name_class IS NOT NULL
          UNION
          SELECT * EXCLUDE(name_class,hicl_class),hicl_class AS class
            FROM {qi(self.med_raw)} WHERE hicl_class IS NOT NULL
        ''', (self.med_raw,))

        variables = "('vent_setting','vent_onoff','o2_device','fio2','peep','o2_flow')"
        self.rc = self.create('_ea_rc_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.respchartid AS record_id,
            x.respchartoffset::DOUBLE AS event_min,x.respchartvaluelabel AS label,
            x.respchartvalue AS raw_text,m.variable,
            try_cast(CASE WHEN m.variable='fio2' THEN replace(x.respchartvalue,'%','')
                          ELSE x.respchartvalue END AS DOUBLE) AS raw_value
          FROM {c} c JOIN src.eicu.respiratorycharting x ON x.patientunitstayid=c.stay_id
          JOIN map_eicu_items m ON m."table"='respiratorycharting'
            AND m.label=x.respchartvaluelabel AND m.variable IN {variables}
        ''', (self.cohort, 'map_eicu_items'))
        self.nc = self.create('_ea_nc_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.nursingchartid AS record_id,
            x.nursingchartoffset::DOUBLE AS event_min,x.nursingchartcelltypevallabel AS label,
            x.nursingchartvalue AS raw_text,m.variable,
            try_cast(x.nursingchartvalue AS DOUBLE) AS raw_value,
            m.variable IS NOT NULL AS mapped
          FROM {c} c JOIN src.eicu.nursecharting x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_items m ON m."table"='nursecharting'
            AND m.label=x.nursingchartcelltypevallabel AND m.value_name=x.nursingchartcelltypevalname
            AND m.variable IN ('o2_device','o2_flow')
          WHERE x.nursingchartcelltypevallabel IN (
            SELECT label FROM map_eicu_items WHERE "table"='nursecharting'
              AND variable IN ('o2_device','o2_flow'))
        ''', (self.cohort, 'map_eicu_items'))
        self.mapping(self.rc, 'eicu_items.csv', 'TRUE', 'event_min>=0 AND event_min<end_min')
        self.mapping(self.nc, 'eicu_items.csv', 'mapped', 'event_min>=0 AND event_min<end_min')

        self.care = self.create('_ea_care_raw', f'''
          SELECT c.stay_id,c.hospitalid,c.end_min,x.cplgeneralid AS record_id,
            x.cplitemoffset::DOUBLE AS event_min,try_cast(m.care_limit_level AS TINYINT) AS level,
            m.cplitemvalue IS NOT NULL AS mapped
          FROM {c} c JOIN src.eicu.careplangeneral x ON x.patientunitstayid=c.stay_id
          LEFT JOIN map_eicu_care_limitation m ON m.cplitemvalue=x.cplitemvalue
          WHERE x.cplgroup='Care Limitation'
        ''', (self.cohort, 'map_eicu_care_limitation'))
        self.mapping(self.care, 'eicu_care_limitation.csv', 'mapped', 'event_min<end_min')

    def hospital_items(self):
        if self.frozen_rules:
            self.hospital_table = 'hospital_items'
        else:
            q = {
                'vent_settings': f"SELECT stay_id FROM {qi(self.rc)} WHERE variable='vent_setting'",
                'o2_device': f"SELECT stay_id FROM {qi(self.rc)} WHERE variable='o2_device' UNION SELECT stay_id FROM {qi(self.nc)} WHERE variable='o2_device'",
                'fio2': f"SELECT stay_id FROM {qi(self.rc)} WHERE variable='fio2'",
                'o2_flow': f"SELECT stay_id FROM {qi(self.rc)} WHERE variable='o2_flow' UNION SELECT stay_id FROM {qi(self.nc)} WHERE variable='o2_flow'",
                'inf_vasoactive': f"SELECT stay_id FROM {qi(self.inf)} WHERE drug_class IN ('norepi','epi','phenyl','dopa','vasopressin','dobutamine','milrinone')",
                'inf_sedative_opioid': f"SELECT stay_id FROM {qi(self.inf)} WHERE drug_class IN ('sedative','opioid')",
                'inf_insulin': f"SELECT stay_id FROM {qi(self.inf)} WHERE drug_class='insulin'",
                'inf_any': f"SELECT stay_id FROM {qi(self.inf)} WHERE drug_class IS NOT NULL AND NOT contains(drug_class,'(')",
                'care_limit': f'SELECT stay_id FROM {qi(self.care)}',
            }
            for cls in ('urine','fluid','blood','dialysis'):
                q['io_'+cls] = f'SELECT stay_id FROM {qi(self.io)} WHERE class={qs(cls)}'
            for item,cls in (('trt_blood','transfusion'),('trt_dialysis','rrt')):
                q[item] = f'SELECT stay_id FROM {qi(self.trt)} WHERE class={qs(cls)}'
            for cls in ('steroid','antibiotic','potassium','magnesium','loop_diuretic','bicarbonate'):
                q['med_'+cls] = f'''SELECT stay_id FROM {qi(self.med)}
                  WHERE class={qs(cls)} AND drugordercancelled IS DISTINCT FROM TRUE'''
            approved = {r['metric'][:-len('_hospitals_reported')]
                for r in self.specs.expected_numbers if r['db']=='eicu' and r['table']=='hospital_items'
                and r['metric'].endswith('_hospitals_reported')}
            if set(q) != approved:
                raise ActionInvariantError('HospitalItemRuleSetDiffersFromApprovedReferences')
            evidence_sql = ' UNION ALL '.join(
                f'SELECT DISTINCT stay_id,{qs(item)} AS item FROM ({query})'
                for item,query in sorted(q.items()))
            evidence = self.create('_ea_hospital_evidence', evidence_sql)
            names = ' UNION ALL '.join('SELECT '+qs(item)+' AS item' for item in sorted(q))
            self.hospital_table = self.create('hospital_items', f'''
              WITH hospitals AS (
                SELECT hospitalid AS hospital_id,count(*)::BIGINT AS n_stays
                FROM {qi(self.cohort)} GROUP BY 1
              ), items AS ({names}), found AS (
                SELECT c.hospitalid AS hospital_id,e.item,count(DISTINCT e.stay_id)::BIGINT AS n_with_item
                FROM {qi(evidence)} e JOIN {qi(self.cohort)} c USING(stay_id) GROUP BY 1,2
              ) SELECT h.hospital_id,i.item,h.n_stays,coalesce(f.n_with_item,0)::BIGINT AS n_with_item,
                  CAST(coalesce(f.n_with_item,0)>={HOSPITAL_REPORTING_MIN_STAYS} AS TINYINT) AS reported
                FROM hospitals h CROSS JOIN items i LEFT JOIN found f USING(hospital_id,item)
            ''', (self.cohort,evidence), temporary=False)
            if not self.prefix:
                for item in sorted(q):
                    values = self.con.execute(f'''SELECT
                       count(*) FILTER(WHERE reported=1),
                       coalesce(sum(n_stays) FILTER(WHERE reported=1),0),sum(n_with_item)
                       FROM {qi(self.hospital_table)} WHERE item={qs(item)}''').fetchone()
                    for suffix,value in zip(('_hospitals_reported','_stays_in_reporting_hospitals','_stays_with_item'),values):
                        self.reporter.metric('eicu','hospital_items',item+suffix,value)

        items = sorted({r['metric'][:-len('_hospitals_reported')]
            for r in self.specs.expected_numbers if r['db']=='eicu' and r['table']=='hospital_items'
            and r['metric'].endswith('_hospitals_reported')})
        pivot = ','.join('max(h.reported) FILTER(WHERE h.item='+qs(item)+') AS '+qi(item) for item in items)
        self.reporting = self.create('_ea_reporting', f'''
          SELECT c.stay_id,{pivot}
          FROM {qi(self.cohort)} c JOIN {qi(self.hospital_table)} h ON h.hospital_id=c.hospitalid
          GROUP BY c.stay_id
        ''', (self.cohort,self.hospital_table))
        count = self.con.execute(f'SELECT count(*) FROM {qi(self.reporting)}').fetchone()[0]
        total = self.con.execute(f'SELECT count(*) FROM {qi(self.cohort)}').fetchone()[0]
        if count != total:
            raise ActionInvariantError('HospitalReportingJoinLostCohortStays')

    @staticmethod
    def pump_report_item(drug):
        if drug in ('norepi','epi','phenyl','dopa','vasopressin','dobutamine','milrinone','antihtn'):
            return 'inf_vasoactive'
        if drug in ('sedative','opioid','nmb'):
            return 'inf_sedative_opioid'
        if drug == 'insulin':
            return 'inf_insulin'
        if drug in ('diuretic','bicarb'):
            return 'inf_any'
        raise ActionInvariantError('UnspecifiedPumpReportingCategory')

    def pumps(self):
        classes = sorted({r['drug_class'] for r in self.specs.mapping('eicu_infusion_names')
                          if '(' not in r['drug_class']})
        weight = self.specs.column('static','weight_kg').range_sql('infusion_weight')
        fallback = self.specs.column('static','weight_kg').range_sql('admissionweight')
        self.pump_raw = self.create('_ea_pump_raw', f'''
          SELECT *,CASE WHEN {weight} THEN infusion_weight
                        WHEN {fallback} THEN admissionweight END AS weight_kg,
            CASE WHEN isfinite(raw_rate) AND raw_rate>0 THEN 1
                 WHEN raw_rate=0 OR lower(trim(drugrate))='off' THEN 0 END::TINYINT AS on_state
          FROM {qi(self.inf)} WHERE drug_class IS NOT NULL AND NOT contains(drug_class,'(')
            AND event_min>=-{CARRY_INFUSION_MIN} AND event_min<end_min
        ''', (self.inf,))
        self.create('action_infusion_unit_stats', f'''
          SELECT 'eicu' AS db,drug_class,unit_class,count(*)::BIGINT AS positive_records,
            count(DISTINCT stay_id)::BIGINT AS stays
          FROM {qi(self.pump_raw)} WHERE on_state=1 GROUP BY drug_class,unit_class
        ''', temporary=False)
        timeout_stats = self.name('action_infusion_timeout_stats')
        self.con.execute(f'''CREATE OR REPLACE TABLE {qi(timeout_stats)}
          (db VARCHAR,drug_class VARCHAR,total_hours BIGINT,any_timeout_hours BIGINT,
           on_null_due_timeout_hours BIGINT,rate_null_due_timeout_hours BIGINT)''')
        self.pump_results = {}
        for drug in classes:
            if drug+'_on' not in self.specs.column_names('action_hourly'):
                raise ActionInvariantError('MappedPumpClassHasNoApprovedOutputColumn')
            if drug == 'vasopressin':
                converted = "CASE WHEN unit_class='units/min' THEN raw_rate WHEN unit_class='units/hr' THEN raw_rate/60.0 END"
            elif drug in RATE_CAPS:
                converted = "CASE WHEN unit_class='mcg/kg/min' THEN raw_rate WHEN unit_class='mcg/min' THEN raw_rate/weight_kg END"
            else:
                converted = 'NULL::DOUBLE'
            events = self.create('_ea_pump_events_'+drug, f'''
              SELECT stay_id,event_min,on_state,{converted} AS rate
              FROM {qi(self.pump_raw)} WHERE drug_class={qs(drug)} AND on_state IS NOT NULL
            ''')
            if drug in RATE_CAPS:
                self.ranges(events,'infusiondrug',drug+'_rate','rate','on_state=1')
            pump_cohort = self.create('_ea_pump_coh_'+drug, f'''
              SELECT c.stay_id,c.end_min,r.{qi(self.pump_report_item(drug))} AS reported
              FROM {qi(self.cohort)} c JOIN {qi(self.reporting)} r USING(stay_id)
            ''', (self.cohort,self.reporting))
            segments = self.create('_ea_pump_segments_'+drug,
                eicu_pump_segments_sql(events,pump_cohort,drug if drug in RATE_CAPS else None),
                (events,pump_cohort))
            hourly = self.create('_ea_pump_hourly_'+drug,
                pump_hourly_sql(segments,self.grid,drug if drug in RATE_CAPS else None),
                (segments,self.grid))
            result = self.create('_ea_pump_result_'+drug,
                f'SELECT stay_id,hour,on_state AS {qi(drug+"_on")}' +
                (f',rate AS {qi(drug+"_rate")}' if drug in RATE_CAPS else '')+
                ' FROM '+qi(hourly))
            self.pump_results[drug] = result
            self.con.execute(f'''INSERT INTO {qi(timeout_stats)}
              WITH firsts AS (SELECT stay_id,min(event_min) AS first_min FROM {qi(events)} GROUP BY 1),
              timed_out AS (
                SELECT DISTINCT g.stay_id,g.hour
                FROM {qi(segments)} s JOIN firsts f USING(stay_id)
                JOIN {qi(self.grid)} g ON g.stay_id=s.stay_id
                  AND s.start_min<g.end_min AND s.end_min>g.start_min
                WHERE s.on_state IS NULL AND s.start_min>=greatest(f.first_min,0)
              ) SELECT 'eicu',{qs(drug)},count(*),count(t.stay_id),
                count(*) FILTER(WHERE t.stay_id IS NOT NULL AND h.on_state IS NULL),
                {'count(*) FILTER(WHERE t.stay_id IS NOT NULL AND h.rate IS NULL)' if drug in RATE_CAPS else 'NULL::BIGINT'}
                FROM {qi(hourly)} h LEFT JOIN timed_out t USING(stay_id,hour)''')
            for table in (events,pump_cohort,segments,hourly):
                self.con.execute('DROP TABLE '+qi(table))

    def orders(self):
        intervals = self.create('_ea_order_intervals', f'''
          SELECT stay_id,start_min,
            CASE WHEN class='loop_diuretic' THEN start_min ELSE end_med_min END AS end_min,
            CASE class WHEN 'steroid' THEN 'steroid_on' WHEN 'potassium' THEN 'k_repl_on'
              WHEN 'magnesium' THEN 'mg_repl_on' WHEN 'bicarbonate' THEN 'bicarb_on'
              WHEN 'loop_diuretic' THEN 'diuretic_on' END AS variable
          FROM {qi(self.med)}
          WHERE drugordercancelled IS DISTINCT FROM TRUE AND prn IS DISTINCT FROM TRUE
            AND start_min IS NOT NULL
            AND ((class='steroid' AND route_class IN ('iv','enteral','im'))
              OR (class IN ('potassium','magnesium','bicarbonate','loop_diuretic') AND route_class='iv'))
        ''', (self.med,))
        hits = self.create('_ea_order_hits', interval_overlap_sql(intervals,self.grid),
                           (intervals,self.grid))
        first_abx = self.create('_ea_abx_first', f'''
          SELECT stay_id,
            CASE WHEN drughiclseqno>0 THEN 'hicl:'||drughiclseqno::VARCHAR
                 ELSE 'name:'||lower(trim(drugname)) END AS drug_key,
            min(start_min) AS event_min
          FROM {qi(self.med)} WHERE class='antibiotic' AND route_class='iv'
            AND drugordercancelled IS DISTINCT FROM TRUE AND prn IS DISTINCT FROM TRUE
            AND start_min IS NOT NULL GROUP BY 1,2
        ''')
        abx_hits = self.create('_ea_abx_hits', f'''
          SELECT DISTINCT e.stay_id,g.hour,'abx_start' AS variable
          FROM {qi(first_abx)} e JOIN {qi(self.grid)} g ON e.stay_id=g.stay_id
            AND floor(e.event_min/{MINUTES_PER_HOUR}.0)=g.hour
            AND e.event_min>=g.start_min AND e.event_min<g.end_min
        ''', (first_abx,self.grid))
        cols = ('steroid_on','k_repl_on','mg_repl_on','bicarb_on','diuretic_on','abx_start')
        pivot = ','.join('max(CASE WHEN variable='+qs(col)+' THEN 1 END)::TINYINT AS '+qi(col) for col in cols)
        self.med_hours = self.create('_ea_order_hours', f'''
          WITH evidence AS (SELECT DISTINCT stay_id,hour,variable FROM {qi(hits)}
            UNION SELECT stay_id,hour,variable FROM {qi(abx_hits)})
          SELECT stay_id,hour,{pivot} FROM evidence GROUP BY 1,2
        ''')

    def respiratory(self):
        device_raw = self.create('_ea_device_raw', f'''
          SELECT x.*,try_cast(m.o2_support_level AS TINYINT) AS level,
            m.source IS NOT NULL AS mapped
          FROM (
            SELECT stay_id,end_min,event_min,'respiratorycharting|'||label AS source,raw_text
            FROM {qi(self.rc)} WHERE variable='o2_device'
            UNION ALL
            SELECT stay_id,end_min,event_min,'nursecharting|'||label AS source,raw_text
            FROM {qi(self.nc)} WHERE variable='o2_device'
          ) x LEFT JOIN map_eicu_o2_device m ON m.source=x.source
            AND m.value_lower_trimmed=lower(trim(x.raw_text))
          WHERE x.event_min>=-{CARRY_O2_MIN} AND x.event_min<x.end_min
        ''', (self.rc,self.nc,'map_eicu_o2_device'))
        self.mapping(device_raw,'eicu_o2_device.csv','mapped','event_min>=0')
        events = self.create('_ea_oxygen_events', f'''
          SELECT stay_id,event_min,level,FALSE AS stopped FROM {qi(device_raw)} WHERE level IS NOT NULL
          UNION ALL
          SELECT stay_id,event_min,3::TINYINT,FALSE FROM {qi(self.rc)}
          WHERE event_min>=-{CARRY_O2_MIN} AND event_min<end_min
            AND ((variable='vent_setting' AND isfinite(raw_value) AND raw_value>0)
              OR (variable='vent_onoff' AND lower(trim(raw_text)) IN ('start','continued')))
          UNION ALL
          SELECT stay_id,event_min,NULL::TINYINT,TRUE FROM {qi(self.rc)}
          WHERE event_min>=-{CARRY_O2_MIN} AND event_min<end_min
            AND variable='vent_onoff' AND lower(trim(raw_text)) IN ('off','suspended')
        ''')
        carry = self.create('_ea_oxygen_carry',carry_level_sql(events,self.grid),(events,self.grid))
        self.oxygen = self.create('_ea_oxygen_hours', f'''
          SELECT o.stay_id,o.hour,o.level::TINYINT AS o2_support,
            CASE WHEN o.level=3 THEN 1 WHEN o.level IS NOT NULL OR o.stopped THEN 0
                 WHEN r.vent_settings=1 THEN 0 END::TINYINT AS vent_on
          FROM {qi(carry)} o JOIN {qi(self.reporting)} r USING(stay_id)
        ''', (carry,self.reporting))
        lab = self.create('_ea_fio2_lab', f'''
          SELECT c.stay_id,c.end_min,x.labresultoffset::DOUBLE AS event_min,
            x.labresult::DOUBLE AS raw_value
          FROM {qi(self.cohort)} c JOIN src.eicu.lab x ON x.patientunitstayid=c.stay_id
          JOIN map_eicu_items m ON m."table"='lab' AND m.label=x.labname AND m.variable='fio2'
          WHERE x.labresultoffset>=0 AND x.labresultoffset<c.end_min
        ''', (self.cohort,'map_eicu_items'))
        self.mapping(lab,'eicu_items.csv','TRUE')
        numeric = self.create('_ea_resp_numeric',f'''
          SELECT stay_id,event_min,'respiratorycharting' AS source,variable,1 AS source_rank,
            CASE WHEN variable='fio2' AND raw_value<=1 THEN raw_value*100 ELSE raw_value END AS value,
            TRUE AS source_allowed
          FROM {qi(self.rc)} WHERE variable IN ('fio2','peep','o2_flow')
            AND event_min>=0 AND event_min<end_min
          UNION ALL
          SELECT stay_id,event_min,'nursecharting',variable,1,raw_value,
            raw_value<=15 AS source_allowed
          FROM {qi(self.nc)} WHERE variable='o2_flow' AND event_min>=0 AND event_min<end_min
          UNION ALL
          SELECT stay_id,event_min,'lab','fio2',2,
            CASE WHEN raw_value<=1 THEN raw_value*100 ELSE raw_value END,TRUE FROM {qi(lab)}
        ''')
        parts = []
        for var in ('fio2','peep','o2_flow'):
            bound = self.specs.column('action_hourly',var).range_sql('value')
            self.con.execute(f'''INSERT INTO {qi(self.range_stats)}
              SELECT 'eicu',6,source,{qs(var)},count(*) FILTER(WHERE value IS NOT NULL),
                count(*) FILTER(WHERE source_allowed AND {bound})
              FROM {qi(numeric)} WHERE variable={qs(var)} GROUP BY source''')
            parts.append(f'(variable={qs(var)} AND ({bound}))')
        selected = self.create('_ea_resp_selected',f'''
          SELECT n.stay_id,g.hour,n.variable,n.value,n.source_rank
          FROM {qi(numeric)} n JOIN {qi(self.grid)} g ON n.stay_id=g.stay_id
            AND floor(n.event_min/{MINUTES_PER_HOUR}.0)=g.hour
            AND n.event_min>=g.start_min AND n.event_min<g.end_min
          WHERE n.source_allowed AND ({' OR '.join(parts)})
          QUALIFY source_rank=min(source_rank) OVER(PARTITION BY n.stay_id,g.hour,n.variable)
        ''', (numeric,self.grid))
        self.resp_values = self.create('_ea_resp_values',f'''
          SELECT stay_id,hour,
            median(value) FILTER(WHERE variable='fio2') AS fio2,
            median(value) FILTER(WHERE variable='peep') AS peep,
            median(value) FILTER(WHERE variable='o2_flow') AS o2_flow
          FROM {qi(selected)} GROUP BY 1,2
        ''')

    def renal_fluids_care(self):
        rrt_events = self.create('_ea_rrt_events',f'''
          SELECT stay_id,event_min FROM {qi(self.io)}
            WHERE class='dialysis' AND event_min>=0 AND event_min<end_min
          UNION ALL
          SELECT stay_id,event_min FROM {qi(self.trt)}
            WHERE class='rrt' AND event_min>=0 AND event_min<end_min
        ''')
        rrt_evidence = self.create('_ea_rrt_evidence',evidence_carry_sql(rrt_events,self.grid),
                                   (rrt_events,self.grid))
        self.rrt = self.create('_ea_rrt_hours',f'''
          SELECT e.stay_id,e.hour,
            CASE WHEN e.evidence_on=1 THEN 1 WHEN r.io_dialysis=1 OR r.trt_dialysis=1 THEN 0 END::TINYINT AS rrt_on
          FROM {qi(rrt_evidence)} e JOIN {qi(self.reporting)} r USING(stay_id)
        ''', (rrt_evidence,self.reporting))
        self.con.execute(f'''INSERT INTO {qi(self.range_stats)}
          SELECT 'eicu',6,'intakeoutput','fluid_ml',count(*) FILTER(WHERE value IS NOT NULL),
            count(*) FILTER(WHERE isfinite(value) AND value BETWEEN 0 AND {FLUID_RECORD_MAX})
          FROM {qi(self.io)} WHERE class='fluid' AND event_min>=0 AND event_min<end_min''')
        self.fluid = self.create('_ea_fluid_hours',f'''
          SELECT x.stay_id,g.hour,sum(x.value ORDER BY x.event_min,x.record_id) AS fluid_ml
          FROM {qi(self.io)} x JOIN {qi(self.grid)} g ON x.stay_id=g.stay_id
            AND floor(x.event_min/{MINUTES_PER_HOUR}.0)=g.hour
            AND x.event_min>=g.start_min AND x.event_min<g.end_min
          WHERE x.class='fluid' AND isfinite(x.value) AND x.value BETWEEN 0 AND {FLUID_RECORD_MAX}
          GROUP BY 1,2
        ''', (self.io,self.grid))
        blood_events = self.create('_ea_blood_events',f'''
          SELECT stay_id,event_min FROM {qi(self.io)}
            WHERE class='blood' AND value>0 AND event_min>=0 AND event_min<end_min
          UNION ALL
          SELECT stay_id,event_min FROM {qi(self.trt)}
            WHERE class='transfusion' AND event_min>=0 AND event_min<end_min
        ''')
        self.blood = self.create('_ea_blood_hours',f'''
          SELECT DISTINCT e.stay_id,g.hour,1::TINYINT AS blood_evidence
          FROM {qi(blood_events)} e JOIN {qi(self.grid)} g ON e.stay_id=g.stay_id
            AND floor(e.event_min/{MINUTES_PER_HOUR}.0)=g.hour
            AND e.event_min>=g.start_min AND e.event_min<g.end_min
        ''', (blood_events,self.grid))
        care_events = self.create('_ea_care_events',f'''
          SELECT stay_id,event_min,level FROM {qi(self.care)}
          WHERE level IS NOT NULL AND event_min<end_min
        ''')
        self.care_hours = self.create('_ea_care_hours',care_limit_sql(care_events,self.grid,cumulative=True),
                                      (care_events,self.grid))

    def assemble(self):
        total = self.con.execute('SELECT count(*) FROM '+qi(self.grid)).fetchone()[0]
        current = self.create('_ea_merge_0','SELECT stay_id,hour FROM '+qi(self.grid))
        parts = [self.pump_results[k] for k in sorted(self.pump_results)]
        from vent_settings import build as build_vent_settings
        settings=build_vent_settings(self.con,'eicu',self.specs,self.reporter,
                                    cohort=self.cohort,grid=self.grid,prefix=self.prefix)
        parts += [self.oxygen,self.resp_values,self.rrt,self.fluid,self.blood,self.care_hours,settings]
        for index,part in enumerate(parts,1):
            columns = [r[0] for r in self.con.execute('DESCRIBE '+qi(part)).fetchall()
                       if r[0] not in ('stay_id','hour')]
            count,keys = self.con.execute(f'''SELECT count(*),count(DISTINCT (stay_id,hour))
                                               FROM {qi(part)}''').fetchone()
            if count != keys:
                raise ActionInvariantError('ActionPartHourlyKeyNotUnique')
            nxt = self.create('_ea_merge_'+str(index),'SELECT l.*,'+
                ','.join('r.'+qi(col)+' AS '+qi(col) for col in columns)+
                f' FROM {qi(current)} l LEFT JOIN {qi(part)} r USING(stay_id,hour)',(current,part))
            n = self.con.execute('SELECT count(*) FROM '+qi(nxt)).fetchone()[0]
            if n != total:
                raise ActionInvariantError('ActionHourlyJoinChangedGridSize')
            self.con.execute('DROP TABLE '+qi(current))
            self.con.execute('DROP TABLE '+qi(part))
            current = nxt

        med_simple = {'steroid_on':'med_steroid','k_repl_on':'med_potassium',
                      'mg_repl_on':'med_magnesium','abx_start':'med_antibiotic'}
        selections = []
        for col in self.specs.columns('action_hourly'):
            name = col.name
            if name in med_simple:
                expr = f'CASE WHEN m.{qi(name)}=1 THEN 1 WHEN r.{qi(med_simple[name])}=1 THEN 0 END'
            elif name in ('diuretic_on','bicarb_on'):
                report_col = 'med_loop_diuretic' if name=='diuretic_on' else 'med_bicarbonate'
                expr = f'''CASE WHEN m.{qi(name)}=1 OR a.{qi(name)}=1 THEN 1
                    WHEN a.{qi(name)} IS NULL THEN NULL
                    WHEN r.inf_any=1 AND r.{qi(report_col)}=1 THEN 0 END'''
            elif name == 'blood_on':
                expr = 'CASE WHEN a.blood_evidence=1 THEN 1 WHEN r.io_blood=1 OR r.trt_blood=1 THEN 0 END'
            elif name == 'fluid_known':
                expr = '(a.fluid_ml IS NOT NULL)'
            else:
                expr = 'a.'+qi(name)
            selections.append('CAST('+expr+' AS '+col.sql_type+') AS '+qi(name))
        out = self.create('action_hourly','SELECT '+','.join(selections)+
            f' FROM {qi(current)} a JOIN {qi(self.reporting)} r USING(stay_id)'+
            f' LEFT JOIN {qi(self.med_hours)} m USING(stay_id,hour)',
            (current,self.reporting,self.med_hours),temporary=False)
        self.con.execute('DROP TABLE '+qi(current))
        n = self.con.execute('SELECT count(*) FROM '+qi(out)).fetchone()[0]
        if n != total:
            raise ActionInvariantError('FinalActionRowCountDiffersFromGrid')
        self.con.execute(f'''CREATE OR REPLACE TABLE {qi(self.mapping_stats)} AS
          SELECT db,stage,mapping,sum(total_records)::BIGINT AS total_records,
            sum(matched_records)::BIGINT AS matched_records
          FROM {qi(self.mapping_stats)} GROUP BY db,stage,mapping''')
        if not self.prefix:
            values = self.con.execute(f'''SELECT count(*) FILTER(WHERE care_limit IS NOT NULL),
                 count(DISTINCT stay_id) FILTER(WHERE care_limit IS NOT NULL) FROM {qi(out)}''').fetchone()
            self.reporter.metric('eicu','action','care_limit_nonnull_hours',values[0])
            self.reporter.metric('eicu','action','care_limit_nonnull_stays',values[1])
        return {'action_hourly':out,'hospital_items':self.hospital_table}

    def run(self):
        self.source_tables()
        self.hospital_items()
        self.pumps()
        self.orders()
        self.respiratory()
        self.renal_fluids_care()
        return self.assemble()


def build(con, db, specs, reporter, cohort='coh', grid='grid', prefix='', frozen_rules=False):
    return _Builder(con,db,specs,reporter,cohort,grid,prefix,frozen_rules).run()
