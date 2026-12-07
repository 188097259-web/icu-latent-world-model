import re

from algorithms import gcs_hourly_sql, urine_hourly_sql
from configuration import MINUTES_PER_HOUR, URINE_RECORD_MAX
from runtime import qi, qs, safe_count


class StateInvariantError(RuntimeError):
    pass


def _name(value):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
        raise ValueError('InvalidInternalRelation')
    return qi(value)


class _Builder:
    def __init__(self, con, db, specs, reporter, cohort, grid, prefix):
        if db not in ('mimic', 'eicu') or (prefix and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', prefix)):
            raise ValueError('InvalidStateScope')
        self.con, self.db, self.specs, self.reporter = con, db, specs, reporter
        self.cohort, self.grid, self.prefix = _name(cohort), _name(grid), prefix
        self.vitals = [c.name for c in specs.columns('state_hourly')
                       if c.rule_section == '4.1' and c.kind == 'value']
        self.gcs_variables = [c.name for c in specs.columns('state_hourly')
                              if c.rule_section == '4.2' and c.name.startswith('gcs')
                              and c.kind == 'value']
        self.range_stats = self.relation('state_range_stats')
        self.mapping_stats = self.relation('state_mapping_stats')
        con.execute(f'''CREATE OR REPLACE TABLE {self.range_stats}
          (db VARCHAR,stage INTEGER,source VARCHAR,variable VARCHAR,
           total_records BIGINT,valid_records BIGINT)''')
        con.execute(f'''CREATE OR REPLACE TABLE {self.mapping_stats}
          (db VARCHAR,stage INTEGER,mapping VARCHAR,total_records BIGINT,matched_records BIGINT)''')

    def relation(self, stem):
        return _name(self.prefix + stem)

    def create(self, stem, sql, temporary=True):
        name = self.relation(stem)
        self.con.execute('CREATE OR REPLACE ' + ('TEMP ' if temporary else '') +
                         'TABLE ' + name + ' AS ' + sql)
        return name

    def report(self, name, label):
        return self.reporter.table(self.con, name, self.db + ' state: ' + label)

    def before_events(self, mapping):
        self.report(self.cohort, '事件连接前的人群')
        self.report(_name('map_' + mapping), '字典连接前 ' + mapping)

    def range(self, raw, variable, valid, eligible='TRUE'):
        self.con.execute(f'''INSERT INTO {self.range_stats}
          SELECT {qs(self.db)},3,source,{qs(variable)},
            count(*) FILTER (WHERE {eligible}),
            count(*) FILTER (WHERE ({eligible}) AND ({valid}))
          FROM {raw} GROUP BY source''')

    def mapping(self, raw, mapping, matched='TRUE'):
        self.con.execute(f'''INSERT INTO {self.mapping_stats}
          SELECT {qs(self.db)},3,{qs(mapping)},count(*),
            count(*) FILTER(WHERE {matched}) FROM {raw}''')

    def mimic_numeric_sql(self, variable, table='chartevents'):
        numeric = 'x.value' if table == 'outputevents' else 'x.valuenum'
        return f'''SELECT c.stay_id,
           date_diff('second',c.intime,x.charttime)/60.0 AS event_min,
           {qs(table)} AS source,d.variable,d.note,CAST({numeric} AS DOUBLE) AS raw_value,
           CAST(x.value AS VARCHAR) AS raw_text
         FROM src.mimiciv_icu.{_name(table)} x
         JOIN map_mimic_items d ON try_cast(d.itemid AS BIGINT)=x.itemid
           AND d."table"={qs(table)} AND d.variable={qs(variable)}
         JOIN {self.cohort} c ON c.stay_id=x.stay_id
         WHERE x.charttime>=c.intime
           AND date_diff('second',c.intime,x.charttime)<c.end_s'''

    def eicu_numeric_sql(self, variable):
        parts = []
        mappings = [r for r in self.specs.mapping('eicu_items') if r['variable'] == variable
                    and r['table'] in ('vitalperiodic', 'vitalaperiodic', 'nursecharting')]
        for row in mappings:
            table = row['table']
            if table == 'nursecharting':
                continue
            field = qi(row['label'])
            parts.append(f'''SELECT c.stay_id,x.observationoffset::DOUBLE AS event_min,
               {qs(table)} AS source,d.variable,d.note,CAST(x.{field} AS DOUBLE) AS raw_value,
               NULL::VARCHAR AS raw_text
             FROM src.eicu.{_name(table)} x
             JOIN map_eicu_items d ON d."table"={qs(table)}
                AND d.label={qs(row['label'])} AND d.value_name=''
                AND d.variable={qs(variable)}
             JOIN {self.cohort} c ON c.patientunitstayid=x.patientunitstayid
             WHERE x.observationoffset>=0 AND x.observationoffset<c.end_m
               AND x.{field} IS NOT NULL''')
        if any(r['table'] == 'nursecharting' for r in mappings):
            parts.append(f'''SELECT c.stay_id,x.nursingchartoffset::DOUBLE AS event_min,
               'nursecharting' AS source,d.variable,d.note,
               try_cast(x.nursingchartvalue AS DOUBLE) AS raw_value,
               x.nursingchartvalue AS raw_text
             FROM src.eicu.nursecharting x
             JOIN map_eicu_items d ON d."table"='nursecharting'
               AND d.label=x.nursingchartcelltypevallabel
               AND d.value_name=x.nursingchartcelltypevalname
               AND d.variable={qs(variable)}
             JOIN {self.cohort} c ON c.patientunitstayid=x.patientunitstayid
             WHERE x.nursingchartoffset>=0 AND x.nursingchartoffset<c.end_m''')
        if not parts:
            raise StateInvariantError('MissingVitalSource')
        return ' UNION ALL '.join(parts)

    def build_vitals(self):
        hourly = self.create('state_vitals_long', '''SELECT NULL::BIGINT AS stay_id,NULL::SMALLINT AS hour,
          NULL::VARCHAR AS variable,NULL::DOUBLE AS value,NULL::TINYINT AS invasive WHERE FALSE''')
        mapping = self.db + '_items'
        for variable in self.vitals:
            self.before_events(mapping)
            source_sql = (self.mimic_numeric_sql(variable) if self.db == 'mimic'
                          else self.eicu_numeric_sql(variable))
            converted = 'raw_value'
            if variable == 'temp':
                converted = '''CASE WHEN note='fahrenheit'
                  THEN CASE WHEN raw_value BETWEEN 25 AND 45 THEN raw_value ELSE (raw_value-32)/1.8 END
                  ELSE CASE WHEN raw_value BETWEEN 80 AND 115 THEN (raw_value-32)/1.8 ELSE raw_value END END'''
            raw = self.create('state_vital_raw', f'''SELECT *,{converted} AS value,
                floor(event_min/{MINUTES_PER_HOUR})::SMALLINT AS hour
                FROM ({source_sql})''')
            self.report(raw, variable + ' 人群/字典连接后、范围过滤前')
            self.mapping(raw, mapping)
            valid = self.specs.column('state_hourly', variable).range_sql('value')
            self.range(raw, variable, valid)
            self.con.execute(f'''INSERT INTO {hourly}
              SELECT stay_id,hour,{qs(variable)},
                coalesce(median(value) FILTER(WHERE note='invasive'),median(value)),
                CASE WHEN count(*) FILTER(WHERE note='invasive')>0 THEN 1 ELSE 0 END
              FROM {raw} WHERE {valid} GROUP BY stay_id,hour''')
            self.con.execute('DROP TABLE ' + raw)
        cols = [f'max(value) FILTER(WHERE variable={qs(v)}) AS {qi(v)}' for v in self.vitals]
        cols.append("max(invasive) FILTER(WHERE variable='map') AS bp_invasive")
        result = self.create('state_vitals', 'SELECT stay_id,hour,' + ','.join(cols) +
                             f' FROM {hourly} GROUP BY stay_id,hour')
        self.report(result, '生命体征聚合后')
        self.con.execute('DROP TABLE ' + hourly)
        return result

    def build_gcs(self):
        mapping = self.db + '_items'
        self.before_events(mapping)
        variable_list = ','.join(qs(v) for v in self.gcs_variables)
        if self.db == 'mimic':
            raw = self.create('state_gcs_raw', f'''SELECT c.stay_id,
               date_diff('second',c.intime,x.charttime)/60.0 AS event_min,
               'chartevents' AS source,d.variable,x.valuenum::DOUBLE AS raw_value,
               coalesce(d.variable='gcs_verbal' AND x.value='No Response-ETT',false) AS verbal_untestable,
               false AS unable,true AS mapped,false AS flag_record
             FROM src.mimiciv_icu.chartevents x
             JOIN map_mimic_items d ON d."table"='chartevents'
               AND try_cast(d.itemid AS BIGINT)=x.itemid AND d.variable IN ({variable_list})
             JOIN {self.cohort} c ON c.stay_id=x.stay_id
             WHERE x.charttime>=c.intime AND date_diff('second',c.intime,x.charttime)<c.end_s''')
        else:
            self.report('map_eicu_gcs_values', 'GCS取值字典连接前')
            raw = self.create('state_gcs_raw', f'''SELECT c.stay_id,
               x.nursingchartoffset::DOUBLE AS event_min,'nursecharting' AS source,d.variable,
               try_cast(v.score_or_flag AS DOUBLE) AS raw_value,
               coalesce(v.score_or_flag='flag:gcs_verbal_untestable',false) AS verbal_untestable,
               coalesce(v.score_or_flag='flag:gcs_unable',false) AS unable,
               v.label IS NOT NULL AS mapped,
               coalesce(starts_with(v.score_or_flag,'flag:'),false) AS flag_record
             FROM src.eicu.nursecharting x
             JOIN map_eicu_items d ON d."table"='nursecharting'
               AND d.label=x.nursingchartcelltypevallabel AND d.value_name=x.nursingchartcelltypevalname
               AND d.variable IN ({variable_list})
             JOIN {self.cohort} c ON c.patientunitstayid=x.patientunitstayid
             LEFT JOIN map_eicu_gcs_values v ON v.label=x.nursingchartcelltypevallabel
               AND v.value_name=x.nursingchartcelltypevalname AND v.value=x.nursingchartvalue
             WHERE x.nursingchartoffset>=0 AND x.nursingchartoffset<c.end_m''')
            self.mapping(raw, 'eicu_gcs_values', 'mapped')
        self.mapping(raw, mapping)
        self.report(raw, 'GCS连接后、按次评分前')
        clauses = []
        for variable in self.gcs_variables:
            valid = self.specs.column('state_hourly', variable).range_sql('raw_value')
            self.range(raw, variable, valid, 'variable=' + qs(variable) + ' AND NOT flag_record')
            clauses.append(f'WHEN variable={qs(variable)} AND {valid} THEN raw_value')
        events = self.create('state_gcs_events', f'''SELECT stay_id,event_min,variable,
            CASE {' '.join(clauses)} END AS value,verbal_untestable,unable FROM {raw}''')
        self.report(self.grid, 'GCS连接小时网格前')
        result = self.create('state_gcs', gcs_hourly_sql(events.strip('"'), self.grid.strip('"'), db=self.db))
        self.report(result, 'GCS小时汇总后')
        integer_columns = self.gcs_variables
        noninteger = ' OR '.join(f'({qi(v)} IS NOT NULL AND {qi(v)}<>trunc({qi(v)}))'
                                 for v in integer_columns)
        bad = self.con.execute(f'SELECT count(*) FROM {result} WHERE {noninteger}').fetchone()[0]
        if bad:
            print('[汇总] GCS非整数评分小时数 ' + str(safe_count(bad)), flush=True)
            raise StateInvariantError('NonIntegralGCSRequiresResearcherDecision')
        self.con.execute('DROP TABLE ' + events)
        self.con.execute('DROP TABLE ' + raw)
        return result

    def build_rass(self):
        self.before_events(self.db + '_items')
        if self.db == 'mimic':
            raw = self.create('state_rass_raw', self.mimic_numeric_sql('rass'))
            self.mapping(raw, 'mimic_items')
        else:
            records = self.create('state_rass_records', f'''SELECT c.stay_id,
                x.nursingchartoffset::DOUBLE AS event_min,'nursecharting' AS source,
                d.variable,d.note,x.nursingchartvalue AS raw_text,
                try_cast(x.nursingchartvalue AS DOUBLE) AS raw_value
              FROM src.eicu.nursecharting x
              JOIN map_eicu_items d ON d."table"='nursecharting'
                AND d.label=x.nursingchartcelltypevallabel AND d.value_name=x.nursingchartcelltypevalname
                AND d.variable IN ('rass','rass_scale_name')
              JOIN {self.cohort} c ON c.patientunitstayid=x.patientunitstayid
              WHERE x.nursingchartoffset>=0 AND x.nursingchartoffset<c.end_m''')
            self.mapping(records, 'eicu_items')
            self.report(records, 'RASS及量表名称记录连接后')
            scales = self.create('state_rass_scales', f'''SELECT stay_id,event_min,
                bool_or(lower(trim(raw_text))='rass') AS is_rass
                FROM {records} WHERE variable='rass_scale_name' GROUP BY stay_id,event_min''')
            self.report(scales, 'RASS量表名称按时刻聚合后、连接前')
            raw = self.create('state_rass_raw', f'''SELECT r.* FROM {records} r
                LEFT JOIN {scales} s USING(stay_id,event_min)
                WHERE r.variable='rass' AND (r.note='' OR coalesce(s.is_rass,false))''')
            self.con.execute('DROP TABLE ' + records)
            self.con.execute('DROP TABLE ' + scales)
        self.report(raw, 'RASS范围过滤前')
        valid = self.specs.column('state_hourly', 'rass').range_sql('raw_value')
        self.range(raw, 'rass', valid)
        result = self.create('state_rass', f'''WITH points AS (
           SELECT stay_id,event_min,floor(event_min/{MINUTES_PER_HOUR})::SMALLINT AS hour,
             min(raw_value) AS rass FROM {raw} WHERE {valid} GROUP BY stay_id,event_min
           ) SELECT stay_id,hour,rass FROM points
             QUALIFY row_number() OVER(PARTITION BY stay_id,hour ORDER BY event_min DESC)=1''')
        bad = self.con.execute(f'SELECT count(*) FROM {result} WHERE rass<>trunc(rass)').fetchone()[0]
        if bad:
            print('[汇总] RASS非整数评分小时数 ' + str(safe_count(bad)), flush=True)
            raise StateInvariantError('NonIntegralRASSRequiresResearcherDecision')
        self.report(result, 'RASS小时汇总后')
        self.con.execute('DROP TABLE ' + raw)
        return result

    def build_urine(self):
        if self.db == 'mimic':
            self.before_events('mimic_items')
            raw = self.create('state_urine_raw', self.mimic_numeric_sql('urine', 'outputevents') +
                              ' UNION ALL ' + self.mimic_numeric_sql('urine_irrig', 'outputevents'))
            self.mapping(raw, 'mimic_items')
        else:
            self.before_events('eicu_io_paths')
            raw = self.create('state_urine_raw', f'''SELECT c.stay_id,
                x.intakeoutputoffset::DOUBLE AS event_min,'intakeoutput' AS source,
                'urine' AS variable,''::VARCHAR AS note,x.cellvaluenumeric::DOUBLE AS raw_value,
                NULL::VARCHAR AS raw_text
              FROM src.eicu.intakeoutput x JOIN map_eicu_io_paths d
                ON d.cellpath=x.cellpath AND d."class"='urine'
              JOIN {self.cohort} c ON c.patientunitstayid=x.patientunitstayid
              WHERE x.intakeoutputoffset>=0 AND x.intakeoutputoffset<c.end_m''')
            self.mapping(raw, 'eicu_io_paths')
        self.report(raw, '尿量连接后、单条范围过滤前')
        valid = self.specs.column('state_hourly', 'urine').range_sql('raw_value') + f' AND raw_value<={URINE_RECORD_MAX}'
        self.range(raw, 'urine', valid, "variable='urine'")
        events = self.create('state_urine_events', f'''SELECT stay_id,event_min,
           CASE WHEN variable='urine' AND {valid} THEN raw_value END AS value,
           variable='urine_irrig' AS irrigation FROM {raw}''')
        self.report(self.grid, '尿量连接小时网格前')
        sql = urine_hourly_sql(events.strip('"'), self.grid.strip('"'))
        if self.db == 'eicu':
            sql = f'SELECT * REPLACE(NULL::TINYINT AS urine_irrig) FROM ({sql})'
        result = self.create('state_urine', sql)
        self.report(result, '尿量小时汇总后')
        self.con.execute('DROP TABLE ' + raw)
        self.con.execute('DROP TABLE ' + events)
        return result

    def build(self):
        parts = [self.build_vitals(), self.build_gcs(), self.build_rass(), self.build_urine()]
        current = self.create('state_merged_0', f'SELECT stay_id,hour FROM {self.grid}')
        n_grid = self.report(current, '合并前完整小时网格')
        for index, part in enumerate(parts, 1):
            self.report(current, '小时合并前左表')
            self.report(part, '小时合并前右表')
            cols = [r[0] for r in self.con.execute('DESCRIBE ' + part).fetchall()
                    if r[0] not in ('stay_id', 'hour')]
            nxt = self.create('state_merged_' + str(index), 'SELECT l.*,' +
                              ','.join('r.' + qi(c) for c in cols) +
                              f' FROM {current} l LEFT JOIN {part} r USING(stay_id,hour)')
            n = self.report(nxt, '小时合并后')
            if n != n_grid:
                raise StateInvariantError('StateJoinMultipliedHourlyRows')
            self.con.execute('DROP TABLE ' + current)
            self.con.execute('DROP TABLE ' + part)
            current = nxt
        available = {r[0] for r in self.con.execute('DESCRIBE ' + current).fetchall()}
        selections = []
        for col in self.specs.columns('state_hourly'):
            expression = qi(col.name) if col.name in available and col.availability(self.db) != 'null' else 'NULL'
            selections.append(f'CAST({expression} AS {col.sql_type}) AS {qi(col.name)}')
        result = self.create('state_hourly', 'SELECT ' + ','.join(selections) + f' FROM {current}', temporary=False)
        self.con.execute('DROP TABLE ' + current)
        self.report(result, '状态表44列完成；化验等待阶段4')
        self.con.execute(f'''CREATE OR REPLACE TABLE {self.mapping_stats} AS
           SELECT db,stage,mapping,sum(total_records)::BIGINT AS total_records,
             sum(matched_records)::BIGINT AS matched_records
           FROM {self.mapping_stats} GROUP BY db,stage,mapping''')
        return result.strip('"')


def build(con, db, specs, reporter, cohort='coh', grid='grid', prefix=''):
    return _Builder(con, db, specs, reporter, cohort, grid, prefix).build()


def check_references(con, db, reporter, prefix=''):
    from specs import load_specs
    specs = load_specs()
    eligible = {c.name for c in specs.columns('state_hourly') if c.rule_section in ('4.1', '4.2', '4.3')}
    relation = _name(prefix + 'state_hourly')
    for (rdb, table, metric), row in reporter.expected.items():
        if rdb != db or table != 'state':
            continue
        if metric.endswith('_nonnull_hours') and metric[:-14] in eligible:
            column = metric[:-14]
            expression = 'count(' + qi(column) + ')'
        elif metric == 'urine_irrig_1_hours':
            expression = 'count(*) FILTER(WHERE urine_irrig=1)'
        elif metric == 'urine_n_total':
            expression = 'coalesce(sum(urine_n),0)'
        else:
            continue
        value = con.execute('SELECT ' + expression + ' FROM ' + relation).fetchone()[0]
        reporter.metric(db, table, metric, value)
