import argparse
import csv
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path

sys.dont_write_bytecode = True

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from runtime import DATA_ROOT, PROJECT, WORK, qi, qs, safe_count, sha256


UNCHANGED = {
    'mimic': ('state_hourly', 'outcome', 'lab_events', 'lab_hourly_avail'),
    'eicu': ('state_hourly', 'outcome', 'lab_events', 'lab_hourly_avail', 'static', 'hospital_items'),
}
STATIC_CHANGED = frozenset(('weight_kg', 'weight_h', 'height_cm'))
NEW_ACTION_COLUMNS = ('vt_set', 'rr_set')
ARROW_TYPES = {'int8': pa.int8(), 'int16': pa.int16(), 'int32': pa.int32(),
               'int64': pa.int64(), 'float32': pa.float32(), 'string': pa.string()}


class V07ValidationError(RuntimeError):
    pass


def _csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def _schema(schema):
    return [{'name': f.name, 'type': str(f.type)} for f in schema]


def _check(records, db, code, actual, expected=0, count=True):
    record = dict(db=db, code=code, passed=actual == expected,
                  actual=safe_count(actual) if count else actual,
                  expected=safe_count(expected) if count else expected)
    records.append(record)
    print('[v0.7 验收] ' + json.dumps(record, ensure_ascii=False), flush=True)
    return record['passed']


def _stop_on_failure(records):
    if any(not row['passed'] for row in records):
        raise V07ValidationError('v0.7 validation failed; inspect aggregate checks')


def _float_difference(a, b):
    return f'''(({a} IS DISTINCT FROM {b}) OR
      (coalesce({a}=0 AND {b}=0 AND signbit({a})<>signbit({b}),FALSE)))'''


def compare_relations(con, before, after, fields, keys):
    out = {}
    key_sql = ','.join(qi(k) for k in keys)
    for label, rel in [('before', before), ('after', after)]:
        out[label+'_null_keys'] = con.execute('SELECT count(*) FROM '+rel+' WHERE '+
            ' OR '.join(qi(k)+' IS NULL' for k in keys)).fetchone()[0]
        out[label+'_duplicate_key_groups'] = con.execute('SELECT count(*) FROM (SELECT '+key_sql+
            ' FROM '+rel+' GROUP BY '+key_sql+' HAVING count(*)>1)').fetchone()[0]
    if any(out.values()):
        return out
    join = ' AND '.join('a.'+qi(k)+'=b.'+qi(k) for k in keys)
    missing = 'a.'+qi(keys[0])+' IS NULL OR b.'+qi(keys[0])+' IS NULL'
    different, zero_signs, nonfinite = [], [], []
    for field in fields:
        a, b = 'a.'+qi(field['name']), 'b.'+qi(field['name'])
        if field['type'] in ('float', 'double', 'float32', 'float64'):
            different.append(_float_difference(a,b))
            zero_signs.append(f'coalesce({a}=0 AND {b}=0 AND signbit({a})<>signbit({b}),FALSE)')
            nonfinite.extend([f'({a} IS NOT NULL AND NOT isfinite({a}))',
                              f'({b} IS NOT NULL AND NOT isfinite({b}))'])
        else:
            different.append('('+a+' IS DISTINCT FROM '+b+')')
    changed = ' OR '.join(different)
    cell_sum = '+'.join('CAST('+d+' AS BIGINT)' for d in different)
    sign_sum = '+'.join('CAST('+d+' AS BIGINT)' for d in zero_signs) or '0'
    invalid = ' OR '.join(nonfinite) or 'FALSE'
    row = con.execute(f'''SELECT count(*) FILTER(WHERE {missing}),
      count(*) FILTER(WHERE {changed}),coalesce(sum({cell_sum}),0),
      coalesce(sum({sign_sum}),0),count(*) FILTER(WHERE {invalid})
      FROM {before} a FULL JOIN {after} b ON {join}''').fetchone()
    out.update(zip(('key_set_difference_rows','changed_rows','changed_cells',
                    'signed_zero_changed_cells','nonfinite_rows'),row))
    return out


def _archive_checks(db, archive, current, columns, manifest, records):
    meta_path = archive/db/'meta.json'
    copied_meta=manifest['files'][db+'/meta.json']
    _check(records,db,'R.v07.archive.meta_sha256',sha256(meta_path)==copied_meta['sha256'],True,False)
    _check(records,db,'R.v07.archive.meta_bytes',meta_path.stat().st_size==copied_meta['bytes'],True,False)
    _stop_on_failure(records)
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    expected_tables = {r['table'] for r in columns if r[db] != 'no file'}
    wanted_files = {t+'.parquet' for t in expected_tables}
    _check(records,db,'R.v07.archive.output_manifest',set(meta.get('outputs',{})) == wanted_files,True,False)
    _check(records,db,'R.v07.archive.database',meta.get('database') == db,True,False)
    _check(records,db,'R.v07.archive.previous_acceptance',meta.get('acceptance') == 'passed',True,False)
    _stop_on_failure(records)
    for filename, recorded in sorted(meta['outputs'].items()):
        path = archive/db/filename
        _check(records,db,'R.v07.archive.exists.'+filename,path.is_file(),True,False)
        _stop_on_failure(records)
        footer = pq.ParquetFile(path)
        copied=manifest['files'][db+'/'+filename]
        _check(records,db,'R.v07.archive.sha256.'+filename,sha256(path)==recorded['sha256']==copied['sha256'],True,False)
        _check(records,db,'R.v07.archive.bytes.'+filename,path.stat().st_size==recorded['bytes']==copied['bytes'],True,False)
        _check(records,db,'R.v07.archive.rows.'+filename,footer.metadata.num_rows,recorded['rows'])
        _check(records,db,'R.v07.archive.schema.'+filename,_schema(footer.schema_arrow)==recorded['schema'],True,False)
    _stop_on_failure(records)
    old_static = meta['outputs']['static.parquet']['schema']
    old_action = meta['outputs']['action_hourly.parquet']['schema']
    _check(records,db,'R.v07.archive.static_columns',len(old_static),52,False)
    _check(records,db,'R.v07.archive.action_columns',len(old_action),35,False)
    _check(records,db,'R.v07.archive.no_new_action_columns',
           not any(f['name'] in NEW_ACTION_COLUMNS for f in old_action),True,False)
    _stop_on_failure(records)
    for table in UNCHANGED[db]:
        path = current/db/(table+'.parquet')
        _check(records,db,'R.v07.unchanged.sha256.'+table,
               path.is_file() and sha256(path)==meta['outputs'][table+'.parquet']['sha256'],True,False)
    _stop_on_failure(records)
    return meta, sha256(meta_path)


def _column_regression(con, db, table, before, after, old_fields, columns, records):
    expected = sorted((r for r in columns if r['table']==table),key=lambda r:int(r['position']))
    current_schema = _schema(pq.read_schema(after))
    approved_schema = [{'name':r['column'],'type':str(ARROW_TYPES[r['dtype']])} for r in expected]
    _check(records,db,'R.v07.schema.current.'+table,current_schema==approved_schema,True,False)
    if table=='static':
        _check(records,db,'R.v07.schema.static_unchanged',current_schema==old_fields,True,False)
        retained = [f for f in old_fields if f['name'] not in STATIC_CHANGED]
        _check(records,db,'R.v07.regression.static_retained_columns',len(retained),49,False)
        keys = ('stay_id',)
    else:
        _check(records,db,'R.v07.schema.action_first35',current_schema[:35]==old_fields,True,False)
        _check(records,db,'R.v07.schema.action_tail',
               [f['name'] for f in current_schema[35:]]==list(NEW_ACTION_COLUMNS),True,False)
        retained, keys = old_fields, ('stay_id','hour')
    _stop_on_failure(records)
    before_rel, after_rel = 'read_parquet('+qs(before)+')','read_parquet('+qs(after)+')'
    comparison = compare_relations(con,before_rel,after_rel,retained,keys)
    for metric, value in comparison.items():
        _check(records,db,'R.v07.regression.'+table+'.'+metric,value)
    _stop_on_failure(records)
    return {'compared_columns':len(retained),'keys':list(keys),
            'comparison':'NULL-safe exact finite values; signed zero distinguished',
            'all_unchanged':True,
            'aggregate_counts':{k:safe_count(v) for k,v in comparison.items()}}


def _converted_count(db, work, supplied_connection=None):
    con = supplied_connection or duckdb.connect(str(work/(db+'.duckdb')),read_only=True)
    try:
        row = con.execute('''SELECT count(*),min(converted_records),
          count(*) FILTER(WHERE converted_records IS NULL OR converted_records<0)
          FROM v07_vent_range_stats WHERE db=? AND variable='vt_set' ''',[db]).fetchone()
        if row[0] != 1 or row[2] != 0:
            raise V07ValidationError('Invalid v0.7 conversion summary cardinality')
        return row[1]
    finally:
        if supplied_connection is None: con.close()


def _references(con, db, current, work, expectations, records, references, connection=None):
    sql_by_metric = {
        ('static','weight_kg_nonnull'):'count(weight_kg)',
        ('static','weight_h_negative'):'count(*) FILTER(WHERE weight_h<0)',
        ('static','weight_kg_sum'):'sum(weight_kg::DOUBLE ORDER BY stay_id)',
        ('static','height_cm_nonnull'):'count(height_cm)',
        ('static','height_cm_sum'):'sum(height_cm::DOUBLE ORDER BY stay_id)',
    }
    for variable in NEW_ACTION_COLUMNS:
        sql_by_metric[('action',variable+'_nonnull_hours')] = 'count('+qi(variable)+')'
        sql_by_metric[('action',variable+'_nonnull_stays')] = 'count(DISTINCT stay_id) FILTER(WHERE '+qi(variable)+' IS NOT NULL)'
        sql_by_metric[('action',variable+'_sum')] = 'sum('+qi(variable)+'::DOUBLE ORDER BY stay_id,hour)'
    for row in [r for r in expectations if r['db']==db]:
        table,metric = row['table'],row['metric']
        if metric=='vt_set_rows_converted_from_litres':
            actual = _converted_count(db,work,connection)
        else:
            expression = sql_by_metric[(table,metric)]
            filename = ('action_hourly' if table=='action' else table)+'.parquet'
            actual = con.execute('SELECT '+expression+' FROM read_parquet('+qs(current/db/filename)+')').fetchone()[0]
        expected,tolerance = Decimal(row['expected']),row['tolerance']
        allowed = abs(expected)*Decimal(tolerance[:-1])/100 if tolerance.endswith('%') else Decimal(tolerance)
        finite = actual is not None and math.isfinite(actual)
        delta = Decimal(str(actual))-expected if finite else None
        passed = finite and abs(delta)<=allowed
        rec = dict(db=db,table=table,metric=metric,code='D.v07.'+table+'.'+metric,
                   expected=safe_count(float(expected)) if row['unit']=='count' else float(expected),
                   actual=(safe_count(actual) if row['unit']=='count' else actual) if finite else None,
                   tolerance=tolerance,unit=row['unit'],source=row['source'],passed=passed)
        if row['unit']!='count': rec['actual_minus_expected'] = float(delta) if delta is not None else None
        references.append(rec);records.append(rec)
        print('[v0.7 参考核对] '+json.dumps(rec,ensure_ascii=False),flush=True)
        _stop_on_failure(records)


def validate(db='all', *, data_root=DATA_ROOT, archive_root=None, work_root=WORK,
             spec_root=PROJECT/'spec', work_connections=None):
    if db not in ('mimic','eicu','all'): raise ValueError('Unsupported database selector')
    started=time.monotonic();current=Path(data_root);work=Path(work_root);spec=Path(spec_root)
    archive=Path(archive_root) if archive_root else current/'_archive_v0.6'
    work.mkdir(parents=True,exist_ok=True)
    output=work/('v07_validation_'+db+'.json')
    records,references=[],[]
    result={'spec_version':'v0.7','passed':False,'records':records,'checks':[],'references':references,
            'summary':{'databases':{},'source_database_opened':False}}
    try:
        columns=_csv(spec/'columns.csv')
        expectations=_csv(spec/'expected_numbers_v0.7.csv')
        if len(expectations)!=18 or len({(r['db'],r['table'],r['metric']) for r in expectations})!=18:
            raise V07ValidationError('Expected v0.7 reference list must contain 18 unique metrics')
        result['summary']['input_sha256']={name:sha256(spec/name) for name in
            ('columns.csv','expected_numbers_v0.7.csv','mappings/vent_settings.csv','addendum_v0.7.md')}
        manifest_path=archive/'archive_manifest.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest_files={name+'/'+table+'.parquet' for name in ('mimic','eicu')
                        for table in {r['table'] for r in columns if r[name]!='no file'}}
        manifest_files.update(name+'/meta.json' for name in ('mimic','eicu'))
        _check(records,'all','R.v07.archive.manifest_version',manifest.get('version')=='v0.6',True,False)
        _check(records,'all','R.v07.archive.copy_manifest_verified',manifest.get('all_copies_verified') is True,True,False)
        _check(records,'all','R.v07.archive.copy_manifest_files',set(manifest.get('files',{}))==manifest_files,True,False)
        _stop_on_failure(records)
        result['summary']['archive_manifest_sha256']=sha256(manifest_path)
        selected=('mimic','eicu') if db=='all' else (db,)
        for name in selected:
            meta,meta_sha=_archive_checks(name,archive,current,columns,manifest,records)
            details={'archive_meta_sha256':meta_sha,'archived_files_verified':len(meta['outputs']),
                     'unchanged_files_verified':len(UNCHANGED[name]),'column_regressions':{}}
            result['summary']['databases'][name]=details
            temp=work/('temp_v07_validation_'+name);temp.mkdir(exist_ok=True)
            con=duckdb.connect(':memory:',config={'temp_directory':str(temp),'memory_limit':'6GB','threads':4})
            try:
                for table in (('static','action_hourly') if name=='mimic' else ('action_hourly',)):
                    details['column_regressions'][table]=_column_regression(con,name,table,
                        archive/name/(table+'.parquet'),current/name/(table+'.parquet'),
                        meta['outputs'][table+'.parquet']['schema'],columns,records)
                if name=='mimic':
                    coverage={}
                    for label,folder in [('v0.6',archive),('v0.7',current)]:
                        row=con.execute('''SELECT count(weight_kg),count(height_cm),
                          count(*) FILTER(WHERE weight_h<0) FROM read_parquet('''+
                          qs(folder/name/'static.parquet')+')').fetchone()
                        coverage[label]={k:safe_count(v) for k,v in zip(
                            ('weight_kg_nonnull_stays','height_cm_nonnull_stays','weight_h_negative_stays'),row)}
                    details['static_coverage_comparison']=coverage
                _references(con,name,current,work,expectations,records,references,
                            (work_connections or {}).get(name))
            finally:con.close()
        result['passed']=all(r['passed'] for r in records)
        result['summary']['reference_metrics_verified']=len(references)
        result['summary']['formal_checks']=len(records)
        return result
    except Exception as exc:
        result['error_class']=type(exc).__name__
        raise V07ValidationError('v0.7 validation stopped; see masked aggregate JSON') from None
    finally:
        result['checks']=[r for r in records if not r['code'].startswith('D.v07.')]
        result['summary']['elapsed_seconds']=round(time.monotonic()-started,3)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def self_test():
    con=duckdb.connect(':memory:')
    fields=[{'name':'stay_id','type':'int64'},{'name':'x','type':'float'},
            {'name':'text','type':'string'}]
    try:
        con.execute('CREATE TABLE a(stay_id BIGINT,x FLOAT,text VARCHAR)')
        con.execute("INSERT INTO a VALUES(1,'0.0'::FLOAT,'a'),(2,NULL,NULL),(3,1.0,'b')")
        con.execute('CREATE TABLE b AS SELECT * FROM a')
        assert not any(compare_relations(con,'a','b',fields,('stay_id',)).values())
        con.execute('DELETE FROM b WHERE stay_id=1')
        con.execute("INSERT INTO b VALUES(1,'-0.0'::FLOAT,'a')")
        r=compare_relations(con,'a','b',fields,('stay_id',))
        assert r['signed_zero_changed_cells']==1 and r['changed_cells']==1
        con.execute('UPDATE b SET x=1.00000011920928955078125 WHERE stay_id=3')
        assert compare_relations(con,'a','b',fields,('stay_id',))['changed_cells']==2
        con.execute('DELETE FROM b WHERE stay_id=2')
        assert compare_relations(con,'a','b',fields,('stay_id',))['key_set_difference_rows']==1
        con.execute("UPDATE b SET x='NaN'::FLOAT WHERE stay_id=3")
        assert compare_relations(con,'a','b',fields,('stay_id',))['nonfinite_rows']==1
        con.execute('INSERT INTO b SELECT * FROM b WHERE stay_id=1')
        assert compare_relations(con,'a','b',fields,('stay_id',))['after_duplicate_key_groups']==1
        print('v0.7 synthetic comparison tests PASS',flush=True)
    finally:con.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',choices=('mimic','eicu','all'),default='all')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    try:
        if args.self_test:self_test()
        else:validate(args.db)
    except Exception as exc:
        print('[v0.7 验收停止] '+type(exc).__name__,flush=True)
        raise SystemExit(1)
