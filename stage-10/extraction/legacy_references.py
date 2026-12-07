import argparse
import ast
import json
import re
from pathlib import Path

import duckdb

from cohort import _metric_sql
from configuration import INPUT_TRUNCATION_GAP_HOURS
from runtime import DATA_ROOT, WORK, Reporter, qi, qs
from specs import load_specs


class LegacyReferenceError(RuntimeError):
    pass


def _stages(specs, db):
    tree = ast.parse((specs.project_root / 'stage-10/extraction/cohort.py')
                     .read_text(encoding='utf-8'))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_'+db)
    result = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id == 'stages'):
            key = ast.literal_eval(target.slice)
            value = ast.literal_eval(node.value)
            if key in result or not re.fullmatch(r'_c_[me][0-9]+', value):
                raise LegacyReferenceError('InvalidRetainedCohortStageMapping')
            result[key] = value
    expected = {r['metric'] for r in specs.expected_numbers
                if r['db'] == db and r['table'] == 'cohort'}
    if set(result) != expected:
        raise LegacyReferenceError('IncompleteRetainedCohortStageMapping')
    return result


def _parquet(data_root, db, table):
    return 'read_parquet(' + qs(Path(data_root)/db/(table+'.parquet')) + ')'


def metric_sql(row, stages, data_root=DATA_ROOT):
    db, table, metric = row['db'], row['table'], row['metric']
    if db not in ('mimic', 'eicu'):
        raise LegacyReferenceError('UnsupportedLegacyReferenceDatabase')
    outputs = {name: _parquet(data_root, db, name)
               for name in ('static','outcome','state_hourly','action_hourly','hospital_items')}
    if table in ('cohort', 'static', 'outcome'):
        query = _metric_sql(table, metric, stages)
        return re.sub(r'\b(FROM|JOIN)\s+("?)(static|outcome)\2(?=\s|$)',
                      lambda m: m.group(1)+' '+outputs[m.group(3)], query)
    if table == 'hourly' and metric == 'rows_state_and_action':
        return ('SELECT (SELECT count(*) FROM '+outputs['state_hourly']+'),'
                '(SELECT count(*) FROM '+outputs['action_hourly']+')')
    if table == 'state':
        if metric.endswith('_nonnull_hours'):
            expression = 'count('+qi(metric[:-len('_nonnull_hours')])+')'
        elif metric == 'urine_irrig_1_hours':
            expression = 'count(*) FILTER(WHERE urine_irrig=1)'
        elif metric == 'urine_n_total':
            expression = 'coalesce(sum(urine_n),0)'
        else:
            raise LegacyReferenceError('UnimplementedLegacyStateReference')
        return 'SELECT '+expression+' FROM '+outputs['state_hourly']
    if table == 'action':
        if db == 'mimic' and metric in ('truncation_guard_stays','truncation_guard_hours',
                                        'hours_in_input_unreliable_stays'):
            predicate = ('s.input_reliable=0' if metric == 'hours_in_input_unreliable_stays'
                         else 's.stay_year_lo>=2018 AND s.input_last_h IS NOT NULL '
                              'AND a.hour>=s.input_last_h+'+str(INPUT_TRUNCATION_GAP_HOURS))
            count = 'count(DISTINCT a.stay_id)' if metric == 'truncation_guard_stays' else 'count(*)'
            return ('SELECT '+count+' FROM '+outputs['action_hourly']+' a JOIN '+
                    outputs['static']+' s USING(stay_id) WHERE '+predicate)
        expressions = {
            'norepi_on_1_hours': 'count(*) FILTER(WHERE norepi_on=1)',
            'norepi_on_1_stays': 'count(DISTINCT stay_id) FILTER(WHERE norepi_on=1)',
            'fluid_ml_total': 'round(coalesce(sum(fluid_ml::DOUBLE ORDER BY stay_id,hour),0))',
            'care_limit_nonnull_hours': 'count(care_limit)',
            'care_limit_nonnull_stays': 'count(DISTINCT stay_id) FILTER(WHERE care_limit IS NOT NULL)',
        }
        if metric not in expressions:
            raise LegacyReferenceError('UnimplementedLegacyActionReference')
        return 'SELECT '+expressions[metric]+' FROM '+outputs['action_hourly']
    if db == 'eicu' and table == 'hospital_rules':
        if metric == 'be_usable_hospitals':
            return 'SELECT count(*) FROM hospital_lab_names WHERE has_be AND NOT has_bd'
        if metric == 'total_co2_as_hco3_hospitals':
            return 'SELECT count(*) FROM hospital_lab_names WHERE has_total_co2 AND NOT has_bicarbonate'
        if metric.startswith('ica_hospitals_'):
            return ('SELECT count(*) FROM hospital_ica_units WHERE unit_rule='+
                    qs(metric[len('ica_hospitals_'):]))
    if db == 'eicu' and table == 'hospital_items':
        expressions = {
            '_hospitals_reported': 'count(*) FILTER(WHERE reported=1)',
            '_stays_in_reporting_hospitals': 'coalesce(sum(n_stays) FILTER(WHERE reported=1),0)',
            '_stays_with_item': 'coalesce(sum(n_with_item),0)',
        }
        for suffix, expression in expressions.items():
            if metric.endswith(suffix):
                return ('SELECT '+expression+' FROM '+outputs['hospital_items']+
                        ' WHERE item='+qs(metric[:-len(suffix)]))
    raise LegacyReferenceError('UnimplementedLegacyReference')


def _actual(con, row, stages, data_root):
    try:
        aggregate = con.execute(metric_sql(row, stages, data_root)).fetchone()
    except duckdb.Error:
        raise LegacyReferenceError('LegacyAggregateQueryFailed.'+row['db']+'.'+
                                   row['table']+'.'+row['metric']) from None
    if row['table'] == 'hourly':
        if len(aggregate) != 2 or aggregate[0] != aggregate[1]:
            raise LegacyReferenceError('CurrentStateActionRowCountsDiffer.'+row['db'])
    elif len(aggregate) != 1:
        raise LegacyReferenceError('LegacyAggregateShapeMismatch')
    return aggregate[0]


def _save(work_root, selected, records):
    work_root.mkdir(parents=True, exist_ok=True)
    files = {'legacy_references_v0.7.json': records}
    files.update({'legacy_references_v0.7_'+db+'.json':
                  [r for r in records if r['db']==db] for db in selected})
    for filename, rows in files.items():
        path = work_root/filename
        temporary = path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)


def recheck(dbs=('mimic','eicu'), *, data_root=DATA_ROOT, work_root=WORK,
            specs=None, connections=None):
    if isinstance(dbs, str):
        dbs = ('mimic','eicu') if dbs == 'all' else (dbs,)
    selected = tuple(dbs)
    if not selected or len(set(selected)) != len(selected) or any(
            db not in ('mimic','eicu') for db in selected):
        raise ValueError('InvalidLegacyReferenceDatabaseSelection')
    specs = specs or load_specs()
    expectations = list(specs.expected_numbers)
    keys = {(r['db'],r['table'],r['metric']) for r in expectations}
    if len(expectations) != 179 or len(keys) != 179:
        raise LegacyReferenceError('OriginalReferenceSetMustContain179UniqueMetrics')
    reporter = Reporter()
    reporter.expected = {(r['db'],r['table'],r['metric']): dict(r) for r in expectations}
    work_root, data_root = Path(work_root), Path(data_root)
    try:
        for db in selected:
            stages = _stages(specs, db)
            tables = ('static','outcome','state_hourly','action_hourly')
            if db == 'eicu': tables += ('hospital_items',)
            if any(not (data_root/db/(table+'.parquet')).is_file() for table in tables):
                raise LegacyReferenceError('MissingCurrentOutputForLegacyReferences.'+db)
            supplied = (connections or {}).get(db)
            if supplied is None:
                if not (work_root/(db+'.duckdb')).is_file():
                    raise LegacyReferenceError('MissingRetainedWorkDatabase.'+db)
                con = duckdb.connect(str(work_root/(db+'.duckdb')), read_only=True)
            else:
                con = supplied
            try:
                for row in expectations:
                    if row['db'] != db:
                        continue
                    actual = _actual(con, row, stages, data_root)
                    reporter.metric(db,row['table'],row['metric'],actual)
            finally:
                if supplied is None:
                    con.close()
        wanted = sum(r['db'] in selected for r in expectations)
        if len(reporter.records) != wanted:
            raise LegacyReferenceError('LegacyReferenceCoverageIncomplete')
        return reporter.records
    finally:
        _save(work_root,selected,reporter.records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Recompute original references from current local outputs')
    parser.add_argument('--db',choices=('all','mimic','eicu'),default='all')
    arguments = parser.parse_args()
    recheck(arguments.db)
