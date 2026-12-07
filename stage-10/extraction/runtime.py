import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import duckdb

PROJECT = Path(__file__).resolve().parents[2]
DB_ROOT = Path.home() / '数据库' / '重症数据库'
DATA_ROOT = Path.home() / '研究数据' / 'icu_world_model'
WORK = DATA_ROOT / '_work'
SOURCE_PATHS = {'mimic': DB_ROOT / 'MIMIC-IV-3.1' / 'mimic.duckdb',
                'eicu': DB_ROOT / 'eicu_v2.duckdb'}
SQL_TYPES = {'int8': 'TINYINT', 'int16': 'SMALLINT', 'int32': 'INTEGER',
             'int64': 'BIGINT', 'float32': 'FLOAT', 'string': 'VARCHAR'}


def qi(name):
    return '"' + str(name).replace('"', '""') + '"'


def qs(value):
    return "'" + str(value).replace("'", "''") + "'"


def safe_count(value):
    if value is None:
        return None
    return '<10' if 0 <= value < 10 else value


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def environment():
    import numpy
    import pandas
    import pyarrow
    return dict(python=platform.python_version(), executable=sys.executable,
                duckdb=duckdb.__version__, pyarrow=pyarrow.__version__,
                pandas=pandas.__version__, numpy=numpy.__version__, os=platform.platform())


def connect(db, suffix=''):
    if db not in SOURCE_PATHS:
        raise ValueError('Unsupported database')
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = WORK / ('temp_' + db + suffix)
    tmp.mkdir(exist_ok=True)
    con = duckdb.connect(str(WORK / (db + suffix + '.duckdb')),
                         config={'temp_directory': str(tmp), 'memory_limit': '8GB', 'threads': 4})
    con.execute('SET preserve_insertion_order=true')
    con.execute('ATTACH ' + qs(SOURCE_PATHS[db]) + ' AS src (READ_ONLY)')
    return con


class ReferenceMismatch(RuntimeError):
    pass


class Reporter:
    def __init__(self):
        self.started = time.time()
        self.records = []
        with (PROJECT / 'spec/expected_numbers.csv').open(encoding='utf-8', newline='') as f:
            self.expected = {(r['db'], r['table'], r['metric']): r for r in csv.DictReader(f)}

    def table(self, con, name, label=None, stay_col='stay_id', hospital_col=None):
        cols = {r[0] for r in con.execute('DESCRIBE ' + name).fetchall()}
        expr = ['count(*)']
        names = ['rows']
        if stay_col in cols:
            expr.append('count(distinct ' + qi(stay_col) + ')'); names.append('stays')
        if hospital_col and hospital_col in cols:
            expr.append('count(distinct ' + qi(hospital_col) + ')'); names.append('admissions')
        vals = con.execute('SELECT ' + ','.join(expr) + ' FROM ' + name).fetchone()
        safe = {k: safe_count(v) for k, v in zip(names, vals)}
        print('[汇总] ' + (label or name) + ' ' + json.dumps(safe, ensure_ascii=False), flush=True)
        return vals[0]

    def metric(self, db, table, metric, actual):
        key = (db, table, metric)
        r = self.expected[key]
        expected = float(r['expected'])
        tolerance = r['tolerance']
        allowance = abs(expected) * float(tolerance[:-1]) / 100 if tolerance.endswith('%') else float(tolerance)
        passed = actual is not None and abs(actual - expected) <= allowance
        record = dict(db=db, table=table, metric=metric,
                      expected=safe_count(expected) if r['unit'] == 'count' else expected,
                      actual=safe_count(actual) if r['unit'] == 'count' else actual,
                      tolerance=tolerance, passed=passed)
        self.records.append(record)
        print('[参考核对] ' + json.dumps(record, ensure_ascii=False), flush=True)
        if not passed:
            raise ReferenceMismatch('.'.join(key))
        return True

    def save(self, name):
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / name).write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding='utf-8')


def register_mappings(con, specs):
    specs.register_mappings(con, prefix='map_')


def export_table(con, specs, db, table, relation=None, out_dir=None):
    rows = specs.columns(table)
    relation = relation or table
    cols = {r[0] for r in con.execute('DESCRIBE ' + relation).fetchall()}
    select = []
    for r in rows:
        col, dtype = r.column, r.dtype
        if col not in cols and r.availability(db) != 'null':
            raise ValueError('Missing required output column: ' + table + '.' + col)
        value = 'NULL' if r.availability(db) == 'null' else qi(col)
        select.append('CAST(' + value + ' AS ' + SQL_TYPES[dtype] + ') AS ' + qi(col))
    if table == 'lab_events':
        order = ['stay_id', 'draw_min', 'variable', 'source', 'avail_min', 'value', 'arterial']
    elif table == 'hospital_items':
        order = ['hospital_id', 'item']
    elif table.endswith('hourly') or table == 'lab_hourly_avail':
        order = ['stay_id', 'hour']
    else:
        order = ['stay_id']
    folder = Path(out_dir) if out_dir else DATA_ROOT / db
    if DATA_ROOT.resolve() not in folder.resolve().parents:
        raise ValueError('Output must stay inside the approved data directory')
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (table + '.parquet')
    pending = folder / (table + '.pending.parquet')
    con.execute('SET threads=1')
    try:
        con.execute('COPY (SELECT ' + ','.join(select) + ' FROM ' + relation +
                    ' ORDER BY ' + ','.join(qi(c) + ' NULLS LAST' for c in order) +
                    ') TO ' + qs(pending) + ' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)')
        os.replace(pending, dest)
    finally:
        con.execute('SET threads=4')
    return dest
