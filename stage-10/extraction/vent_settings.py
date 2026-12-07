import re

from configuration import MINUTES_PER_HOUR, SECONDS_PER_HOUR
from runtime import qi, qs


class VentSettingsInvariantError(RuntimeError):
    pass


def build(con, db, specs, reporter, cohort='coh', grid='grid', prefix=''):
    if db not in ('mimic', 'eicu'):
        raise ValueError('UnsupportedVentSettingsDatabase')
    for value in (cohort, grid, prefix or '_'):
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
            raise ValueError('InvalidVentSettingsRelation')
    source = 'chartevents' if db == 'mimic' else 'respiratorycharting'
    mapping = [r for r in specs.mapping('vent_settings')
               if r['db'] == db and r['table'] == source]
    variables = tuple(c.name for c in specs.columns('action_hourly')
                      if c.name in {r['variable'] for r in mapping})
    if set(variables) != {'vt_set', 'rr_set'}:
        raise VentSettingsInvariantError('VentSettingsMappingVariableSetMismatch')

    def name(stem):
        return prefix + stem

    def report(table, label):
        reporter.table(con, qi(table), 'v0.7 vent settings: ' + label)

    def create(stem, sql, temporary=False):
        target = name(stem)
        con.execute('CREATE OR REPLACE ' + ('TEMP ' if temporary else '') +
                    'TABLE ' + qi(target) + ' AS ' + sql)
        report(target, stem)
        return target

    report(cohort, '连接前人群')
    report('map_vent_settings', '连接前项目对照表')
    if db == 'mimic':
        raw_sql = f'''
          SELECT c.stay_id,m.variable,
            date_diff('second',c.intime,x.charttime)/
              {SECONDS_PER_HOUR / MINUTES_PER_HOUR!r} AS event_min,
            x.valuenum::DOUBLE AS raw_value
          FROM {qi(cohort)} c
          JOIN src.mimiciv_icu.chartevents x ON x.stay_id=c.stay_id
          JOIN map_vent_settings m ON m.db='mimic' AND m."table"='chartevents'
            AND try_cast(m.itemid AS BIGINT)=x.itemid
          WHERE date_diff('second',c.intime,x.charttime)>=0
            AND date_diff('second',c.intime,x.charttime)<c.end_s
        '''
    else:
        raw_sql = f'''
          SELECT c.stay_id,m.variable,x.respchartoffset::DOUBLE AS event_min,
            try_cast(x.respchartvalue AS DOUBLE) AS raw_value
          FROM {qi(cohort)} c
          JOIN src.eicu.respiratorycharting x ON x.patientunitstayid=c.stay_id
          JOIN map_vent_settings m ON m.db='eicu' AND m."table"='respiratorycharting'
            AND m.label=x.respchartvaluelabel
          WHERE x.respchartoffset>=0 AND x.respchartoffset<c.end_min
        '''
    raw = create('_v07_vent_raw', raw_sql, temporary=True)
    convert = ("variable='vt_set' AND raw_value>0 AND raw_value<5"
               if db == 'eicu' else 'FALSE')
    numeric = create('_v07_vent_numeric', f'''
      SELECT *,coalesce(({convert}),FALSE) AS converted,
        CASE WHEN {convert} THEN raw_value*1000 ELSE raw_value END AS value
      FROM {qi(raw)}''', temporary=True)
    validity = ' OR '.join(
        '(variable=' + qs(var) + ' AND ' +
        specs.column('action_hourly', var).range_sql('value') + ')'
        for var in variables)
    records = create('_v07_vent_records', f'''
      SELECT *,coalesce(({validity}),FALSE) AS valid
      FROM {qi(numeric)}''', temporary=True)
    variable_sql = ' UNION ALL '.join('SELECT ' + qs(var) + ' AS variable'
                                      for var in variables)
    create('v07_vent_range_stats', f'''
      WITH variables AS ({variable_sql}), counts AS (
        SELECT variable,count(*)::BIGINT AS raw_records,
          count(raw_value)::BIGINT AS numeric_records,
          count(*) FILTER(WHERE converted)::BIGINT AS converted_records,
          count(*) FILTER(WHERE valid)::BIGINT AS valid_records,
          count(*) FILTER(WHERE raw_value IS NOT NULL AND NOT valid)::BIGINT
            AS range_discarded_records,
          count(*) FILTER(WHERE raw_value IS NULL)::BIGINT AS nonnumeric_records
        FROM {qi(records)} GROUP BY variable
      ) SELECT {qs(db)} AS db,{qs(source)} AS source,v.variable,
          coalesce(c.raw_records,0)::BIGINT AS raw_records,
          coalesce(c.numeric_records,0)::BIGINT AS numeric_records,
          coalesce(c.converted_records,0)::BIGINT AS converted_records,
          coalesce(c.valid_records,0)::BIGINT AS valid_records,
          coalesce(c.range_discarded_records,0)::BIGINT AS range_discarded_records,
          coalesce(c.nonnumeric_records,0)::BIGINT AS nonnumeric_records
        FROM variables v LEFT JOIN counts c USING(variable)
    ''')
    create('v07_vent_mapping_stats', f'''
      SELECT {qs(db)} AS db,'vent_settings.csv' AS mapping,{qs(source)} AS source,
        'approved source items in [0,E); exact mapping defines selection universe'
          AS candidate_scope,
        count(*)::BIGINT AS total_records,count(*)::BIGINT AS matched_records,
        0::BIGINT AS unmatched_records FROM {qi(raw)}
    ''')

    report(records, '小时聚合前有效范围判定记录')
    hourly = create('_v07_vent_hourly_values', f'''
      SELECT stay_id,floor(event_min/{MINUTES_PER_HOUR!r})::SMALLINT AS hour,
        {','.join('median(value) FILTER(WHERE variable='+qs(var)+') AS '+qi(var)
                  for var in variables)}
      FROM {qi(records)} WHERE valid GROUP BY stay_id,hour
    ''', temporary=True)
    report(grid, '连接前完整时间网格')
    report(hourly, '连接前每小时设定值')
    selections = [
        'CAST(g.stay_id AS ' + specs.column('action_hourly', 'stay_id').sql_type + ') AS stay_id',
        'CAST(g.hour AS ' + specs.column('action_hourly', 'hour').sql_type + ') AS hour']
    selections.extend('CAST(v.' + qi(var) + ' AS ' +
                      specs.column('action_hourly', var).sql_type + ') AS ' + qi(var)
                      for var in variables)
    out = create('v07_vent_hourly', 'SELECT ' + ','.join(selections) +
                 f' FROM {qi(grid)} g LEFT JOIN {qi(hourly)} v USING(stay_id,hour)')
    actual, unique_keys = con.execute(
        f'SELECT count(*),count(DISTINCT (stay_id,hour)) FROM {qi(out)}').fetchone()
    expected = con.execute('SELECT count(*) FROM ' + qi(grid)).fetchone()[0]
    if actual != expected or actual != unique_keys:
        raise VentSettingsInvariantError('VentSettingsGridSizeOrKeyMismatch')
    for temporary in (raw, numeric, records, hourly):
        con.execute('DROP TABLE ' + qi(temporary))
    return out
