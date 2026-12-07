import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cohort import _mimic_static_measurements
from specs import load_specs


class _SilentSyntheticReporter:
    def table(self, con, name, label=None, stay_col='stay_id', hospital_col=None):
        return con.execute('SELECT count(*) FROM '+name).fetchone()[0]


class V07AnthropometryExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = load_specs()
        rows = [r for r in cls.specs.mapping('mimic_items') if r['table']=='chartevents']
        cls.weight_items = {r['note']:int(r['itemid']) for r in rows if r['variable']=='weight_kg'}
        cls.height_item = next(int(r['itemid']) for r in rows if r['variable']=='height_cm')
        cls.hr_item = next(int(r['itemid']) for r in rows if r['variable']=='hr')

    def setUp(self):
        self.con = duckdb.connect(':memory:',config={'threads':1})
        self.specs.register_mappings(self.con)
        self.con.execute("ATTACH ':memory:' AS src")
        self.con.execute('CREATE SCHEMA src.mimiciv_icu')
        self.con.execute('''CREATE TABLE src.mimiciv_icu.chartevents(
            stay_id BIGINT,itemid INTEGER,charttime TIMESTAMP,valuenum DOUBLE)''')
        self.con.execute("CREATE TABLE coh AS SELECT 1::BIGINT stay_id,TIMESTAMP '2000-01-02 12:00:00' intime")

    def tearDown(self):
        self.con.close()

    def event(self,item,offset_seconds,value):
        self.con.execute('''INSERT INTO src.mimiciv_icu.chartevents
            SELECT stay_id,?,intime+?*INTERVAL 1 SECOND,? FROM coh''',
            [item,offset_seconds,value])

    def build(self):
        _mimic_static_measurements(self.con,self.specs,_SilentSyntheticReporter())

    def test_pre_admission_30_minutes_and_unchanged_first_hr(self):
        self.event(self.weight_items['kg'],-1800,80)
        self.event(self.weight_items['kg'],0,90)
        self.event(self.height_item,-1800,170)
        self.event(self.height_item,0,180)
        self.event(self.hr_item,-1800,90)
        self.event(self.hr_item,90,80)
        self.build()
        self.assertEqual(self.con.execute('SELECT weight_kg,weight_h FROM _c_m_weight').fetchone(),(80,-0.5))
        self.assertEqual(self.con.execute('SELECT height_cm FROM _c_m_height').fetchone()[0],170)
        self.assertEqual(self.con.execute('SELECT first_hr_min FROM _c_m_hr').fetchone()[0],1.5)
        self.assertTrue(self.specs.column('static','weight_h').in_range(-0.5))

    def test_window_includes_minus_24h_excludes_plus_24h(self):
        for offset,value in ((-86401,71),(-86400,72),(86399,73),(86400,74)):
            self.event(self.weight_items['kg'],offset,value)
            self.event(self.height_item,offset,value+100)
        self.build()
        offsets=self.con.execute('SELECT DISTINCT offset_s FROM _c_m_chart_static ORDER BY offset_s').fetchall()
        self.assertEqual(offsets,[(-86400,),(86399,)])
        self.assertEqual(self.con.execute('SELECT weight_kg,weight_h FROM _c_m_weight').fetchone(),(72,-24))
        self.assertEqual(self.con.execute('SELECT height_cm FROM _c_m_height').fetchone()[0],172)

    def test_range_priority_and_tied_time_median_are_preserved(self):
        self.event(self.weight_items['kg'],-3000,20)
        self.event(self.weight_items['kg'],30,75)
        self.event(self.weight_items['kg'],30,85)
        self.event(self.weight_items['lbs'],-5000,200)
        self.event(self.weight_items['kg daily'],-6000,65)
        self.event(self.height_item,-3000,100)
        self.event(self.height_item,-1800,170)
        self.event(self.height_item,-1800,180)
        self.build()
        weight,hour=self.con.execute('SELECT weight_kg,weight_h FROM _c_m_weight').fetchone()
        self.assertEqual(weight,80)
        self.assertAlmostEqual(hour,30/3600)
        self.assertEqual(self.con.execute('SELECT height_cm FROM _c_m_height').fetchone()[0],175)

    def test_lbs_fallback_keeps_negative_time(self):
        self.event(self.weight_items['kg'],-3000,20)
        self.event(self.weight_items['lbs'],-1800,200)
        self.event(self.weight_items['kg daily'],-6000,65)
        self.build()
        weight,hour=self.con.execute('SELECT weight_kg,weight_h FROM _c_m_weight').fetchone()
        self.assertAlmostEqual(weight,90.7184)
        self.assertEqual(hour,-0.5)


if __name__=='__main__':
    unittest.main()
