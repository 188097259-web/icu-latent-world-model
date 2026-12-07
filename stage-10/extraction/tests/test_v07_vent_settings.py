import datetime
import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms import grid_sql, materialize
from specs import load_specs
from vent_settings import build


class SilentReporter:
    def table(self, con, name, label=None, **kwargs):
        return con.execute('SELECT count(*) FROM ' + name).fetchone()[0]


class VentSettingsTests(unittest.TestCase):
    def setUp(self):
        self.specs = load_specs()
        self.con = duckdb.connect(config={'threads': 1})
        self.con.execute("ATTACH ':memory:' AS src")
        self.con.execute('CREATE SCHEMA src.mimiciv_icu')
        self.con.execute('CREATE SCHEMA src.eicu')
        self.con.execute('''CREATE TABLE src.mimiciv_icu.chartevents
          (stay_id BIGINT,itemid BIGINT,charttime TIMESTAMP,valuenum DOUBLE,value VARCHAR)''')
        self.con.execute('''CREATE TABLE src.eicu.respiratorycharting
          (patientunitstayid BIGINT,respchartoffset INTEGER,
           respchartvaluelabel VARCHAR,respchartvalue VARCHAR)''')
        self.con.execute('''CREATE TABLE coh
          (stay_id BIGINT,intime TIMESTAMP,end_s BIGINT,end_min DOUBLE)''')
        self.start = datetime.datetime(2020, 1, 1)
        self.con.executemany('INSERT INTO coh VALUES (?,?,?,?)',
                             [(1, self.start, 180*60, 180),
                              (2, self.start, 90*60, 90)])
        materialize(self.con, 'grid', grid_sql('coh'))
        self.specs.register_mappings(self.con)
        self.reporter = SilentReporter()

    def tearDown(self):
        self.con.close()

    def labels(self, variable):
        return [r['label'] for r in self.specs.mapping('vent_settings')
                if r['db'] == 'eicu' and r['variable'] == variable]

    def eicu(self, minute, value, variable='vt_set', stay=1, label=None):
        self.con.execute('INSERT INTO src.eicu.respiratorycharting VALUES (?,?,?,?)',
                         [stay, minute, label or self.labels(variable)[0], value])

    def mimic(self, second, value, variable='vt_set', stay=1, text='unused'):
        item = next(int(r['itemid']) for r in self.specs.mapping('vent_settings')
                    if r['db'] == 'mimic' and r['variable'] == variable)
        self.con.execute('INSERT INTO src.mimiciv_icu.chartevents VALUES (?,?,?,?,?)',
                         [stay, item, self.start + datetime.timedelta(seconds=second),
                          value, text])

    def rows(self, table):
        return self.con.execute('SELECT * FROM ' + table + ' ORDER BY stay_id,hour').fetchall()

    def test_eicu_045_litres_for_every_mapped_label_and_no_carry(self):
        for label in self.labels('vt_set'):
            self.eicu(0, '0.45', label=label)
        self.eicu(10, '18', variable='rr_set')
        out = build(self.con, 'eicu', self.specs, self.reporter, prefix='full_')
        self.assertEqual(out, 'full_v07_vent_hourly')
        self.assertEqual(self.rows(out), [(1, 0, 450.0, 18.0),
            (1, 1, None, None), (1, 2, None, None),
            (2, 0, None, None), (2, 1, None, None)])
        stats = self.con.execute('''SELECT raw_records,numeric_records,converted_records,
            valid_records,range_discarded_records,nonnumeric_records
            FROM full_v07_vent_range_stats WHERE variable='vt_set' ''').fetchone()
        self.assertEqual(stats, (4, 4, 4, 4, 0, 0))
        types = [(r[0], r[1]) for r in self.con.execute('DESCRIBE '+out).fetchall()]
        self.assertEqual(types, [('stay_id','BIGINT'),('hour','SMALLINT'),
                                ('vt_set','FLOAT'),('rr_set','FLOAT')])

    def test_eicu_conversion_then_inclusive_range_and_parse_stats(self):
        values = ['0.1', '2', '100', '2000', '0', '5', '4.999',
                  '0.0999', '2.001', '-1', 'not numeric', None, 'NaN', 'Infinity']
        for value in values:
            self.eicu(5, value)
        for value in ('1', '60', '0', '61', '0.45'):
            self.eicu(5, value, variable='rr_set')
        out = build(self.con, 'eicu', self.specs, self.reporter, prefix='bounds_')
        self.assertEqual(self.rows(out)[0], (1, 0, 1050.0, 30.5))
        stats = self.con.execute('''SELECT raw_records,numeric_records,converted_records,
            valid_records,range_discarded_records,nonnumeric_records
            FROM bounds_v07_vent_range_stats WHERE variable='vt_set' ''').fetchone()
        self.assertEqual(stats, (14, 12, 5, 4, 8, 2))
        rr = self.con.execute('''SELECT converted_records,valid_records,range_discarded_records
            FROM bounds_v07_vent_range_stats WHERE variable='rr_set' ''').fetchone()
        self.assertEqual(rr, (0, 2, 3))

    def test_eicu_exact_labels_window_boundaries_and_partial_hour(self):
        self.eicu(-1, '900', stay=2)
        self.eicu(0, '400', stay=2)
        self.eicu(59, '600', stay=2)
        self.eicu(60, '800', stay=2)
        self.eicu(89, '1000', stay=2)
        self.eicu(90, '1500', stay=2)
        self.eicu(10, '1800', stay=2, label=self.labels('vt_set')[0]+' ')
        self.eicu(10, '1800', stay=2, label=self.labels('vt_set')[0].lower())
        out = build(self.con, 'eicu', self.specs, self.reporter, prefix='window_')
        self.assertEqual(self.rows(out)[-2:], [(2,0,500.0,None),(2,1,900.0,None)])
        mapping = self.con.execute('''SELECT total_records,matched_records,unmatched_records
            FROM window_v07_vent_mapping_stats''').fetchone()
        self.assertEqual(mapping, (4, 4, 0))

    def test_mimic_uses_valuenum_without_litre_conversion_and_exact_seconds(self):
        for second,value in [(-1,900),(0,100),(3599,2000),(3600,400),(5399,600),(5400,1800)]:
            self.mimic(second, value, stay=2)
        self.mimic(1, None, stay=2, text='500')
        self.mimic(2, 0.45, stay=2)
        self.mimic(2, 0, stay=2)
        self.mimic(2, 2001, stay=2)
        for value in (1,60,0,61):
            self.mimic(0, value, variable='rr_set', stay=2)
        out = build(self.con, 'mimic', self.specs, self.reporter, prefix='mimic_')
        self.assertEqual(self.rows(out)[-2:], [(2,0,1050.0,30.5),(2,1,500.0,None)])
        stats = self.con.execute('''SELECT raw_records,numeric_records,converted_records,
            valid_records,range_discarded_records,nonnumeric_records
            FROM mimic_v07_vent_range_stats WHERE variable='vt_set' ''').fetchone()
        self.assertEqual(stats, (8, 7, 0, 4, 3, 1))

    def test_empty_inputs_keep_complete_grid_and_zero_stats(self):
        for db in ('mimic', 'eicu'):
            with self.subTest(db=db):
                out = build(self.con, db, self.specs, self.reporter, prefix=db+'_empty_')
                rows = self.rows(out)
                self.assertEqual(len(rows), 5)
                self.assertTrue(all(r[2:] == (None,None) for r in rows))
                stats = self.con.execute('SELECT raw_records,numeric_records,converted_records,'
                    'valid_records,range_discarded_records,nonnumeric_records FROM '+
                    db+'_empty_v07_vent_range_stats').fetchall()
                self.assertEqual(stats, [(0,0,0,0,0,0), (0,0,0,0,0,0)])

    def test_both_databases_truncation_invariance_and_repeated_build(self):
        for second,value in ((0,400),(3599,600),(3600,800),(7199,1000),(7200,1500)):
            self.mimic(second, value)
            self.eicu(second//60, str(value))
        materialize(self.con, 'short_coh', '''SELECT * REPLACE(
          least(end_s,7200)::BIGINT AS end_s,least(end_min,120)::DOUBLE AS end_min) FROM coh''')
        materialize(self.con, 'short_grid', grid_sql('short_coh'))
        for db in ('mimic', 'eicu'):
            with self.subTest(db=db):
                full = build(self.con, db, self.specs, self.reporter, prefix=db+'_full_')
                first = self.rows(full)
                repeat = build(self.con, db, self.specs, self.reporter, prefix=db+'_full_')
                self.assertEqual(first, self.rows(repeat))
                cut = build(self.con, db, self.specs, self.reporter, cohort='short_coh',
                            grid='short_grid', prefix=db+'_cut_')
                self.assertEqual(self.rows(cut), [r for r in first if r[1]<2])


if __name__ == '__main__':
    unittest.main()
