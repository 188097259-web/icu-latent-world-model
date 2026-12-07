import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_KEYS = {
    'mimic_items': ('table', 'itemid'),
    'mimic_o2_device': ('value_trimmed',),
    'mimic_vent_mode': ('itemid', 'value'),
    'mimic_abx_items': ('itemid',),
    'mimic_fluid_items': ('itemid', 'ordercategoryname', 'amountuom_lower'),
    'mimic_code_status': ('source', 'value'),
    'mimic_prev_location': ('previous_eventtype', 'previous_careunit'),
    'mimic_next_location': ('next_eventtype', 'next_careunit'),
    'mimic_steroid_rx': ('drug_lower', 'route'),
    'eicu_items': ('table', 'label', 'value_name'),
    'eicu_infusion_names': ('drugname',),
    'eicu_o2_device': ('source', 'value_lower_trimmed'),
    'eicu_treatment_strings': ('treatmentstring',),
    'eicu_io_paths': ('cellpath',),
    'eicu_medication_names': ('drugname_lower',),
    'eicu_medication_hicl': ('drughiclseqno',),
    'eicu_routes': ('routeadmin_lower_trimmed',),
    'eicu_pasthistory_paths': ('pasthistorypath',),
    'eicu_gcs_values': ('label', 'value_name', 'value'),
    'eicu_care_limitation': ('cplitemvalue',),
    'eicu_unit_maps': ('column', 'value'),
    'vent_settings': ('db', 'table', 'itemid', 'label'),
}
MULTI_VALUE_FIELDS = {'eicu_pasthistory_paths': ('comorbidity',)}
SQL_TYPES = {'int8': 'TINYINT', 'int16': 'SMALLINT', 'int32': 'INTEGER',
             'int64': 'BIGINT', 'float32': 'FLOAT', 'string': 'VARCHAR'}


class SpecError(ValueError):
    pass


def _read_csv(path):
    try:
        with path.open('r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = tuple(reader.fieldnames or ())
            if not fields or len(fields) != len(set(fields)):
                raise SpecError('%s: missing or duplicate CSV header' % path.name)
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise SpecError('%s: malformed CSV at line %d' % (path.name, reader.line_num))
                rows.append(MappingProxyType(row))
    except (OSError, csv.Error, UnicodeError) as exc:
        raise SpecError('%s: cannot read CSV (%s)' % (path.name, type(exc).__name__)) from None
    if not rows:
        raise SpecError('%s: empty CSV' % path.name)
    return fields, tuple(rows)


def _number(value, source, integer=False, optional=False):
    if optional and value == '':
        return None
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise SpecError('%s: invalid numeric metadata' % source) from None
    if not result.is_finite() or (integer and result != int(result)):
        raise SpecError('%s: nonfinite or invalid numeric metadata' % source)
    return int(result) if integer else float(result)


def quote_identifier(value):
    return '"' + value.replace('"', '""') + '"'


@dataclass(frozen=True)
class ColumnSpec:
    table: str
    position: int
    name: str
    dtype: str
    kind: str
    unit: str
    lo: object
    hi: object
    mimic: str
    eicu: str
    comparability: str
    rule_section: str
    meaning: str

    def __getitem__(self, key):
        aliases = {'column': 'name', 'range_lo': 'lo', 'range_hi': 'hi'}
        attr = aliases.get(key, key)
        if attr not in self.__dataclass_fields__:
            raise KeyError(key)
        return getattr(self, attr)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    @property
    def column(self):
        return self.name

    @property
    def sql_type(self):
        return SQL_TYPES[self.dtype]

    def availability(self, db):
        if db not in ('mimic', 'eicu'):
            raise SpecError('unknown database selector')
        return getattr(self, db)

    def is_required(self, db=None):
        if db and self.availability(db) != 'yes':
            return False
        if '不为空' not in self.meaning:
            return False
        if 'MIMIC 不为空' in self.meaning:
            return db == 'mimic'
        return True

    def in_range(self, value):
        return (value is not None and math.isfinite(value)
                and (self.lo is None or value >= self.lo)
                and (self.hi is None or value <= self.hi))

    def range_sql(self, expression):
        parts = ['isfinite(%s)' % expression]
        if self.lo is not None:
            parts.append('%s >= %r' % (expression, self.lo))
        if self.hi is not None:
            parts.append('%s <= %r' % (expression, self.hi))
        return '(' + ' AND '.join(parts) + ')'


class SpecCatalog:
    def __init__(self, project_root=None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.spec_dir = self.project_root / 'spec'
        self.version = 'v0.7'
        fields, raw = _read_csv(self.spec_dir / 'columns.csv')
        required = ('table', 'position', 'column', 'dtype', 'kind', 'unit',
                    'range_lo', 'range_hi', 'mimic', 'eicu', 'comparability',
                    'rule_section', 'meaning')
        if fields != required:
            raise SpecError('columns.csv: unexpected header')
        self.raw_columns = raw
        self._columns = defaultdict(list)
        seen = set()
        for row in raw:
            table, name = row['table'], row['column']
            if not re.fullmatch(r'[a-z][a-z0-9_]*', table) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
                raise SpecError('columns.csv: invalid table or column identifier')
            if (table, name) in seen:
                raise SpecError('columns.csv: duplicate table-column key')
            seen.add((table, name))
            if row['dtype'] not in SQL_TYPES:
                raise SpecError('columns.csv: unsupported type')
            if row['kind'] not in ('category', 'flag', 'key', 'meta', 'outcome', 'value'):
                raise SpecError('columns.csv: unsupported column kind')
            if any(row[db] not in ('yes', 'null', 'no file') for db in ('mimic', 'eicu')):
                raise SpecError('columns.csv: invalid database applicability')
            pos = _number(row['position'], 'columns.csv', integer=True)
            lo = _number(row['range_lo'], 'columns.csv', optional=True)
            hi = _number(row['range_hi'], 'columns.csv', optional=True)
            if lo is not None and hi is not None and lo > hi:
                raise SpecError('columns.csv: reversed numeric bounds')
            if pos != len(self._columns[table]) + 1:
                raise SpecError('columns.csv: positions must be consecutive in file order')
            self._columns[table].append(ColumnSpec(
                table, pos, name, row['dtype'], row['kind'], row['unit'], lo, hi,
                row['mimic'], row['eicu'], row['comparability'], row['rule_section'], row['meaning']))
        self._columns = {key: tuple(value) for key, value in self._columns.items()}
        for table, columns in self._columns.items():
            for db in ('mimic', 'eicu'):
                availability = {c.availability(db) for c in columns}
                if 'no file' in availability and availability != {'no file'}:
                    raise SpecError('columns.csv: inconsistent file applicability')
        self._mappings = {}
        self._mapping_fields = {}
        self._indexes = {}
        actual = {path.stem for path in (self.spec_dir / 'mappings').glob('*.csv')}
        if actual != set(MAPPING_KEYS):
            raise SpecError('mapping file set differs from implementation section 1.7')
        self._mapping_summary = {}
        for name in sorted(actual):
            fields, rows = _read_csv(self.spec_dir / 'mappings' / (name + '.csv'))
            lookup_key = MAPPING_KEYS[name]
            value_key = MULTI_VALUE_FIELDS.get(name, ())
            if not set(lookup_key + value_key).issubset(fields):
                raise SpecError('%s.csv: missing key fields' % name)
            seen_rows, grouped = set(), defaultdict(list)
            for row in rows:
                key = tuple(row[col] for col in lookup_key)
                unique_key = key + tuple(row[col] for col in value_key)
                if unique_key in seen_rows:
                    raise SpecError('%s.csv: duplicate mapping row key' % name)
                seen_rows.add(unique_key)
                grouped[key].append(row)
            self._mappings[name] = rows
            self._mapping_fields[name] = fields
            self._indexes[name] = MappingProxyType({key: tuple(value) for key, value in grouped.items()})
            self._mapping_summary[name] = {
                'rows': len(rows), 'lookup_keys': len(grouped),
                'multivalued_lookup_keys': sum(len(value) > 1 for value in grouped.values()),
                'row_keys_unique': True,
                'lookup_key_columns': list(lookup_key),
                'row_key_columns': list(lookup_key + value_key),
                'multivalue_authority': 'implementation.md section 1.7' if value_key else None,
            }
            if name == 'vent_settings':
                source_keys=set()
                for row in rows:
                    if row['db'] not in ('mimic','eicu'):
                        raise SpecError('vent_settings.csv: unsupported database')
                    source_key=(row['db'],row['table'],row['itemid'] if row['db']=='mimic' else row['label'])
                    if source_key in source_keys:
                        raise SpecError('vent_settings.csv: duplicate source lookup key')
                    source_keys.add(source_key)
        fields, rows = _read_csv(self.spec_dir / 'expected_numbers.csv')
        if fields != ('db', 'table', 'metric', 'expected', 'tolerance', 'unit', 'source'):
            raise SpecError('expected_numbers.csv: unexpected header')
        self.expected_numbers = rows
        expected_keys = set()
        for row in rows:
            key = row['db'], row['table'], row['metric']
            if key in expected_keys or row['db'] not in ('mimic', 'eicu'):
                raise SpecError('expected_numbers.csv: invalid or duplicate key')
            expected_keys.add(key)
            _number(row['expected'], 'expected_numbers.csv')
            tolerance = row['tolerance']
            numeric_tolerance = tolerance[:-1] if tolerance.endswith('%') else tolerance
            if _number(numeric_tolerance, 'expected_numbers.csv') < 0:
                raise SpecError('expected_numbers.csv: negative tolerance')
        fields,rows=_read_csv(self.spec_dir/'expected_numbers_v0.7.csv')
        if fields != ('db','table','metric','expected','tolerance','unit','source'):
            raise SpecError('expected_numbers_v0.7.csv: unexpected header')
        self.expected_numbers_v07=rows
        for row in rows:
            key=row['db'],row['table'],row['metric']
            if key in expected_keys or row['db'] not in ('mimic','eicu'):
                raise SpecError('expected_numbers_v0.7.csv: invalid or overlapping key')
            expected_keys.add(key)
            _number(row['expected'],'expected_numbers_v0.7.csv')
            t=row['tolerance']
            if _number(t[:-1] if t.endswith('%') else t,'expected_numbers_v0.7.csv')<0:
                raise SpecError('expected_numbers_v0.7.csv: negative tolerance')
        if len(self.expected_numbers)!=179 or len(self.expected_numbers_v07)!=18:
            raise SpecError('Unexpected reference check coverage')

    @staticmethod
    def _mapping_name(name):
        return name[:-4] if name.endswith('.csv') else name

    @property
    def tables(self):
        return tuple(self._columns)

    @property
    def mapping_names(self):
        return tuple(self._mappings)

    def columns(self, table, db=None):
        result = self._columns[table]
        if db and all(col.availability(db) == 'no file' for col in result):
            return ()
        return result

    def column(self, table, name):
        for col in self.columns(table):
            if col.name == name:
                return col
        raise KeyError((table, name))

    def column_names(self, table, db=None):
        return tuple(col.name for col in self.columns(table, db))

    def bounds(self, table, name):
        col = self.column(table, name)
        return col.lo, col.hi

    def mapping(self, name):
        return self._mappings[self._mapping_name(name)]

    def mapping_fields(self, name):
        return self._mapping_fields[self._mapping_name(name)]

    def mapping_index(self, name):
        return self._indexes[self._mapping_name(name)]

    def unique_index(self, name):
        name = self._mapping_name(name)
        index = self.mapping_index(name)
        if name in MULTI_VALUE_FIELDS or any(len(value) != 1 for value in index.values()):
            raise SpecError('%s.csv: use mapping_index for one-to-many mapping' % name)
        return MappingProxyType({key: value[0] for key, value in index.items()})

    def arrow_schema(self, table):
        import pyarrow as pa
        types = {'int8': pa.int8(), 'int16': pa.int16(), 'int32': pa.int32(),
                 'int64': pa.int64(), 'float32': pa.float32(), 'string': pa.string()}
        return pa.schema([pa.field(col.name, types[col.dtype], nullable=True) for col in self.columns(table)])

    def cast_select(self, table, alias=None):
        prefix = quote_identifier(alias) + '.' if alias else ''
        return ', '.join('CAST(%s%s AS %s) AS %s' % (
            prefix, quote_identifier(col.name), col.sql_type, quote_identifier(col.name))
            for col in self.columns(table))

    def register_mappings(self, con, prefix='map_'):
        import pyarrow as pa
        names = {}
        for name in self.mapping_names:
            table_name = prefix + name
            arrow_name = '_spec_arrow_' + name
            fields = self.mapping_fields(name)
            data = {field: [row[field] for row in self.mapping(name)] for field in fields}
            con.register(arrow_name, pa.table(data, schema=pa.schema([(field, pa.string()) for field in fields])))
            try:
                con.execute('CREATE OR REPLACE TEMP TABLE %s AS SELECT * FROM %s' % (
                    quote_identifier(table_name), quote_identifier(arrow_name)))
            finally:
                con.unregister(arrow_name)
            names[name] = table_name
        return names

    def hashes(self):
        paths = [self.spec_dir / 'columns.csv', self.spec_dir / 'expected_numbers.csv',
                 self.spec_dir / 'data_spec.md', self.spec_dir / 'implementation.md',
                 self.spec_dir / 'columns.md', self.spec_dir / 'acceptance.md']
        paths += [self.spec_dir/'addendum_v0.7.md',self.spec_dir/'expected_numbers_v0.7.csv']
        paths += sorted((self.spec_dir / 'mappings').glob('*.csv'))
        return {str(path.relative_to(self.project_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in paths}

    def validate(self):
        return {'status': 'passed', 'columns': sum(map(len, self._columns.values())),
                'tables': {name: len(cols) for name, cols in self._columns.items()},
                'mapping_files': len(self._mappings), 'mappings': self._mapping_summary,
                'version':self.version,'expected_numbers': len(self.expected_numbers),
                'expected_numbers_v07':len(self.expected_numbers_v07)}


def load_specs(project_root=None):
    return SpecCatalog(project_root)


if __name__ == '__main__':
    try:
        print(json.dumps(load_specs().validate(), ensure_ascii=False, indent=2))
    except SpecError as exc:
        print('规格输入校验失败：%s' % exc)
        raise SystemExit(1)
