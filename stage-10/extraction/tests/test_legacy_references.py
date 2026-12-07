import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy_references as legacy
from runtime import qi, qs, safe_count
from specs import load_specs


class RecordingReporter:
    def __init__(self):
        self.records = []
        self.expected = {}

    def metric(self, db, table, metric, actual):
        self.records.append(dict(db=db,table=table,metric=metric,
                                 actual=safe_count(actual)))


class LegacyReferencesTests(unittest.TestCase):
    def setUp(self):
        self.specs = load_specs()
        self.folder = tempfile.TemporaryDirectory(prefix='synthetic_legacy_references_')
        self.root = Path(self.folder.name)
        self.work = self.root/'work'
        self.work.mkdir()
        self.connections = {}
        for db in ('mimic','eicu'):
            folder = self.root/db
            folder.mkdir()
            con = duckdb.connect(str(self.work/(db+'.duckdb')))
            self.connections[db] = con
            for table in ('static','outcome','state_hourly','action_hourly','hospital_items'):
                cols = self.specs.columns(table)
                con.execute('CREATE TABLE '+qi(table)+' ('+
                            ','.join(qi(c.name)+' '+c.sql_type for c in cols)+')')
                if table == 'static':
                    con.execute('''INSERT INTO static
                      (stay_id,hospital_id,split,stay_year_lo,input_last_h,input_reliable,
                       diabetes_prior,diabetes,copd,chronic_dialysis)
                      VALUES (1,10,'train',2018,0,1,0,0,0,0),
                             (2,20,'test',2017,NULL,0,NULL,1,NULL,1)''')
                elif table == 'outcome':
                    con.execute('''INSERT INTO outcome
                      (stay_id,hosp_death,icu_death,obs_hours,icu_disch_to,end_reason)
                      VALUES (1,1,1,2,'death','death'),
                             (2,0,0,1,NULL,'discharge')''')
                elif table == 'state_hourly':
                    con.execute('''INSERT INTO state_hourly
                      (stay_id,hour,hr,map,urine,urine_n,urine_irrig,creat)
                      VALUES (1,23,70,65,50,2,0,1),
                             (1,24,NULL,70,NULL,3,1,NULL),
                             (2,0,80,NULL,30,1,0,NULL)''')
                elif table == 'action_hourly':
                    con.execute('''INSERT INTO action_hourly
                      (stay_id,hour,norepi_on,fluid_ml,care_limit)
                      VALUES (1,23,1,100.25,NULL),
                             (1,24,1,200.25,1),(2,0,NULL,NULL,0)''')
                else:
                    con.execute('''INSERT INTO hospital_items
                      (hospital_id,item,n_stays,n_with_item,reported)
                      VALUES (10,'vent_settings',100,20,1),
                             (20,'vent_settings',30,2,0)''')
                con.execute('COPY '+qi(table)+' TO '+qs(folder/(table+'.parquet'))+
                            ' (FORMAT PARQUET)')
                con.execute('DELETE FROM '+qi(table))
            for metric, relation in legacy._stages(self.specs,db).items():
                count = int(metric[4])
                con.execute('CREATE TABLE '+qi(relation)+' AS SELECT * FROM range(?)',[count])
            if db == 'eicu':
                con.execute('''CREATE TABLE hospital_lab_names AS SELECT * FROM
                  (VALUES (TRUE,FALSE,TRUE,FALSE),(TRUE,TRUE,FALSE,TRUE))
                  t(has_be,has_bd,has_bicarbonate,has_total_co2)''')
                con.execute('''CREATE TABLE hospital_ica_units AS SELECT * FROM
                  (VALUES ('mmol'),('mgdl_divide_4.008'),('null_too_few')) t(unit_rule)''')

    def tearDown(self):
        for con in self.connections.values():
            if con is not None:
                con.close()
        self.folder.cleanup()

    def value(self, db, table, metric):
        row = next(r for r in self.specs.expected_numbers if
                   (r['db'],r['table'],r['metric']) == (db,table,metric))
        return legacy._actual(self.connections[db],row,legacy._stages(self.specs,db),self.root)

    def test_all_179_routes_execute_without_source_catalog(self):
        count = 0
        for row in self.specs.expected_numbers:
            db = row['db']
            value = legacy._actual(self.connections[db],row,legacy._stages(self.specs,db),self.root)
            self.assertIsNotNone(value)
            count += 1
        self.assertEqual(count,179)

    def test_output_metrics_use_current_parquet_not_stale_work_tables(self):
        self.assertEqual(self.value('mimic','static','split_train_hosp_deaths'),1)
        self.assertEqual(self.value('mimic','static','comorbidity_prior_nonnull'),1)
        self.assertEqual(self.value('mimic','state','hr_nonnull_hours'),2)
        self.assertEqual(self.value('mimic','state','urine_n_total'),6)
        self.assertEqual(self.value('mimic','state','urine_irrig_1_hours'),1)
        self.assertEqual(self.value('mimic','action','norepi_on_1_hours'),2)
        self.assertEqual(self.value('mimic','action','norepi_on_1_stays'),1)
        self.assertEqual(self.value('mimic','action','fluid_ml_total'),301)
        self.assertEqual(self.value('mimic','action','truncation_guard_stays'),1)
        self.assertEqual(self.value('mimic','action','truncation_guard_hours'),1)
        self.assertEqual(self.value('mimic','action','hours_in_input_unreliable_stays'),1)
        self.assertEqual(self.value('eicu','action','care_limit_nonnull_hours'),2)
        self.assertEqual(self.value('eicu','action','care_limit_nonnull_stays'),2)
        self.assertEqual(self.value('eicu','hospital_items','vent_settings_hospitals_reported'),1)
        self.assertEqual(self.value('eicu','hospital_items','vent_settings_stays_in_reporting_hospitals'),100)
        self.assertEqual(self.value('eicu','hospital_items','vent_settings_stays_with_item'),22)

    def test_cohort_and_hospital_rule_aggregates_read_retained_relations(self):
        self.assertEqual(self.value('mimic','cohort','step1_all_icustays'),1)
        self.assertEqual(self.value('eicu','cohort','step7_final'),7)
        self.assertEqual(self.value('eicu','hospital_rules','be_usable_hospitals'),1)
        self.assertEqual(self.value('eicu','hospital_rules','total_co2_as_hco3_hospitals'),1)
        self.assertEqual(self.value('eicu','hospital_rules','ica_hospitals_mmol'),1)

    def test_state_action_row_disagreement_cannot_pass_one_reference(self):
        self.connections['mimic'].execute('COPY (SELECT * FROM read_parquet('+
            qs(self.root/'mimic'/'action_hourly.parquet')+') WHERE hour=0) TO '+
            qs(self.root/'mimic'/'short.parquet')+' (FORMAT PARQUET)')
        (self.root/'mimic'/'short.parquet').replace(self.root/'mimic'/'action_hourly.parquet')
        with self.assertRaisesRegex(legacy.LegacyReferenceError,'CurrentStateActionRowCountsDiffer'):
            self.value('mimic','hourly','rows_state_and_action')

    def test_recheck_readonly_connections_and_masked_json_per_database(self):
        for db,con in self.connections.items():
            con.close()
            self.connections[db] = None
        with patch.object(legacy,'Reporter',RecordingReporter):
            rows = legacy.recheck(data_root=self.root,work_root=self.work,specs=self.specs)
            self.assertEqual(len(rows),179)
            self.assertEqual(json.loads((self.work/'legacy_references_v0.7.json').read_text()),rows)
            for db in ('mimic','eicu'):
                stored = json.loads((self.work/('legacy_references_v0.7_'+db+'.json')).read_text())
                self.assertEqual(stored,[r for r in rows if r['db']==db])
            self.assertEqual(rows[0]['actual'],'<10')
            one = legacy.recheck('eicu',data_root=self.root,work_root=self.work,specs=self.specs)
            self.assertTrue(all(r['db']=='eicu' for r in one))
            self.assertEqual(json.loads((self.work/'legacy_references_v0.7.json').read_text()),one)

    def test_production_reporter_stops_on_a_real_mismatch_and_saves_masked_record(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(Exception) as caught:
                legacy.recheck(('mimic',),data_root=self.root,work_root=self.work,
                               specs=self.specs,connections=self.connections)
        self.assertEqual(type(caught.exception).__name__,'ReferenceMismatch')
        rows = json.loads((self.work/'legacy_references_v0.7.json').read_text())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['actual'],'<10')
        self.assertFalse(rows[0]['passed'])
        self.assertIn('"actual": "<10"',output.getvalue())


if __name__ == '__main__':
    unittest.main()
