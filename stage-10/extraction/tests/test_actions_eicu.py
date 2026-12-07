import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms import grid_sql,materialize
from actions_eicu import build
from specs import load_specs


class SilentReporter:
    def table(self,con,name,label=None,**kwargs):
        return con.execute('SELECT count(*) FROM '+name).fetchone()[0]

    def metric(self,*args):
        raise AssertionError('Synthetic prefixed run must not compare clinical references')


class EicuActionsIntegration(unittest.TestCase):
    def setUp(self):
        self.specs=load_specs()
        self.con=duckdb.connect(config={'threads':1})
        self.con.execute("ATTACH ':memory:' AS src")
        self.con.execute('CREATE SCHEMA src.eicu')
        definitions={
          'infusiondrug':'patientunitstayid BIGINT,infusiondrugid BIGINT,infusionoffset INTEGER,drugname VARCHAR,drugrate VARCHAR,patientweight VARCHAR',
          'intakeoutput':'patientunitstayid BIGINT,intakeoutputid BIGINT,intakeoutputoffset INTEGER,cellpath VARCHAR,cellvaluenumeric DOUBLE',
          'treatment':'patientunitstayid BIGINT,treatmentid BIGINT,treatmentoffset INTEGER,treatmentstring VARCHAR',
          'medication':'patientunitstayid BIGINT,medicationid BIGINT,drugstartoffset INTEGER,drugstopoffset INTEGER,drugordercancelled BOOLEAN,prn BOOLEAN,drughiclseqno BIGINT,drugname VARCHAR,routeadmin VARCHAR',
          'respiratorycharting':'patientunitstayid BIGINT,respchartid BIGINT,respchartoffset INTEGER,respchartvaluelabel VARCHAR,respchartvalue VARCHAR',
          'nursecharting':'patientunitstayid BIGINT,nursingchartid BIGINT,nursingchartoffset INTEGER,nursingchartcelltypevallabel VARCHAR,nursingchartcelltypevalname VARCHAR,nursingchartvalue VARCHAR',
          'careplangeneral':'patientunitstayid BIGINT,cplgeneralid BIGINT,cplitemoffset INTEGER,cplgroup VARCHAR,cplitemvalue VARCHAR',
          'lab':'patientunitstayid BIGINT,labresultoffset INTEGER,labresult DOUBLE,labname VARCHAR',
        }
        for table,definition in definitions.items():
            self.con.execute('CREATE TABLE src.eicu.'+table+'('+definition+')')
        self.con.execute('CREATE TABLE coh(stay_id BIGINT,end_min DOUBLE,end_m DOUBLE,hospitalid BIGINT,admissionweight DOUBLE)')
        self.con.executemany('INSERT INTO coh VALUES (?,?,?,?,?)',
                             [(i,1000,1000,1 if i<=5 else 2,80) for i in range(1,7)])
        materialize(self.con,'grid',grid_sql('coh'))
        self.specs.register_mappings(self.con)
        self.reporter=SilentReporter()
        self.sequence=0
        self.seed()

    def tearDown(self):
        self.con.close()

    def row(self,mapping,**conditions):
        for row in self.specs.mapping(mapping):
            if all(row[key]==value for key,value in conditions.items()):
                return row
        raise AssertionError('Synthetic fixture mapping is unavailable')

    def insert(self,table,values):
        self.con.execute('INSERT INTO src.eicu.'+table+' VALUES ('+
                         ','.join('?' for _ in values)+')',values)

    def seed(self):
        inf=self.row('eicu_infusion_names',drug_class='norepi',unit_class='mcg/min')['drugname']
        iv=self.row('eicu_routes',route_class='iv')['routeadmin_lower_trimmed']
        med={cls:self.row('eicu_medication_names',**{'class':cls})['drugname_lower']
             for cls in ('steroid','antibiotic','loop_diuretic','potassium')}
        resp={var:self.row('eicu_items',table='respiratorycharting',variable=var)['label']
              for var in ('vent_setting','vent_onoff','fio2','peep','o2_flow')}
        nc=self.row('eicu_items',table='nursecharting',variable='o2_device')
        device=self.row('eicu_o2_device',source='nursecharting|'+nc['label'],o2_support_level='1')['value_lower_trimmed']
        io={cls:self.row('eicu_io_paths',**{'class':cls})['cellpath'] for cls in ('fluid','blood')}
        trt={cls:self.row('eicu_treatment_strings',**{'class':cls})['treatmentstring'] for cls in ('rrt','transfusion')}
        care={level:self.row('eicu_care_limitation',care_limit_level=str(level))['cplitemvalue'] for level in (0,1,2)}
        lab=self.row('eicu_items',table='lab',variable='fio2')['label']
        for stay in range(1,6):
            key=stay*100
            self.insert('infusiondrug',(stay,key,0,inf,'8','80'))
            self.insert('intakeoutput',(stay,key,90,io['fluid'],100))
            self.insert('intakeoutput',(stay,key+1,90,io['blood'],0))
            self.insert('treatment',(stay,key,60,trt['rrt']))
            self.insert('treatment',(stay,key+1,180,trt['transfusion']))
            for idx,(cls,start,stop) in enumerate([
                ('steroid',60,180),('loop_diuretic',120,300),
                ('antibiotic',-10,120),('antibiotic',60,180),('potassium',0,120)]):
                self.insert('medication',(stay,key+idx,start,stop,False,False,None,med[cls],iv))
            for idx,(var,time,value) in enumerate([
                ('vent_setting',30,'14'),('vent_onoff',400,'Off'),
                ('fio2',65,'50%'),('peep',65,'5'),('o2_flow',65,'2')]):
                self.insert('respiratorycharting',(stay,key+idx,time,resp[var],value))
            self.insert('nursecharting',(stay,key,430,nc['label'],nc['value_name'],device))
            for idx,(time,level) in enumerate([(-30,0),(200,1),(900,2)]):
                self.insert('careplangeneral',(stay,key+idx,time,'Care Limitation',care[level]))
            self.insert('lab',(stay,65,70,lab));self.insert('lab',(stay,125,40,lab))

    def test_full_action_build_and_frozen_truncation(self):
        result=build(self.con,'eicu',self.specs,self.reporter,prefix='synthetic_')
        self.assertEqual(result['action_hourly'],'synthetic_action_hourly')
        columns=[row[0] for row in self.con.execute('DESCRIBE synthetic_action_hourly').fetchall()]
        self.assertEqual(columns,list(self.specs.column_names('action_hourly')))
        self.assertEqual(self.con.execute('SELECT count(*) FROM synthetic_action_hourly').fetchone()[0],102)
        rows=self.con.execute('''SELECT hour,norepi_on,norepi_rate,steroid_on,diuretic_on,abx_start,
          k_repl_on,o2_support,vent_on,fio2,peep,o2_flow,rrt_on,fluid_ml,fluid_known,blood_on,care_limit
          FROM synthetic_action_hourly WHERE stay_id=1 ORDER BY hour''').fetchall()
        self.assertEqual([r[1] for r in rows[:5]],[1,1,1,1,None])
        self.assertAlmostEqual(rows[0][2],0.1,places=6)
        self.assertEqual([r[3] for r in rows[:4]],[0,1,1,0])
        self.assertEqual([r[4] for r in rows[:4]],[0,0,1,0])
        self.assertTrue(all(row[5]==0 and row[6]==0 for row in rows))
        self.assertEqual(rows[6][7:9],(None,0));self.assertEqual(rows[7][7:9],(1,0))
        self.assertEqual(rows[1][9:12],(50,5,2));self.assertEqual(rows[2][9],40)
        self.assertEqual([r[12] for r in rows[:6]],[0,1,1,1,1,0])
        self.assertEqual(rows[0][13:15],(None,0));self.assertEqual(rows[1][13:15],(100,1))
        self.assertEqual(rows[1][15],0);self.assertEqual(rows[3][15],1)
        self.assertEqual([r[16] for r in rows],[0]*3+[1]*12+[2]*2)
        missing=self.con.execute('''SELECT norepi_on,norepi_rate,steroid_on,diuretic_on,vent_on,
          rrt_on,fluid_ml,fluid_known,blood_on,care_limit
          FROM synthetic_action_hourly WHERE stay_id=6 AND hour=0''').fetchone()
        self.assertEqual(missing,(None,None,None,None,None,None,None,0,None,None))
        materialize(self.con,'hospital_items','SELECT * FROM synthetic_hospital_items')
        materialize(self.con,'short_coh','SELECT * REPLACE(600::DOUBLE AS end_min,600::DOUBLE AS end_m) FROM coh')
        materialize(self.con,'short_grid',grid_sql('short_coh'))
        cut=build(self.con,'eicu',self.specs,self.reporter,cohort='short_coh',grid='short_grid',
                  prefix='cut_',frozen_rules=True)
        delta=self.con.execute('''SELECT count(*) FROM (
          (SELECT * FROM cut_action_hourly EXCEPT ALL SELECT * FROM synthetic_action_hourly WHERE hour<10)
          UNION ALL
          (SELECT * FROM synthetic_action_hourly WHERE hour<10 EXCEPT ALL SELECT * FROM cut_action_hourly))''').fetchone()[0]
        self.assertEqual(delta,0)
        self.assertEqual(cut['hospital_items'],'hospital_items')


if __name__=='__main__':
    unittest.main()
