import sys
import unittest
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import algorithms as a
from configuration import URINE_RECORD_MAX
from specs import load_specs


class AlgorithmExamples(unittest.TestCase):
    def setUp(self):
        self.con = duckdb.connect(config={'threads': 1})

    def tearDown(self):
        self.con.close()

    def table(self, name, schema, rows):
        self.con.execute('CREATE TABLE ' + name + '(' + schema + ')')
        if rows:
            self.con.executemany('INSERT INTO ' + name + ' VALUES (' +
                                 ','.join('?' for _ in rows[0]) + ')', rows)

    def grid(self, end, reported=1):
        self.table('coh', 'stay_id BIGINT,end_min DOUBLE,reported TINYINT', [(1,end,reported)])
        a.materialize(self.con,'grid',a.grid_sql('coh'))

    def result(self, sql, cols='*'):
        return self.con.execute('SELECT ' + cols + ' FROM (' + sql + ') ORDER BY ALL').fetchall()

    def test_T1_mimic_window(self):
        self.table('times','stay_id BIGINT,out_sec BIGINT,death_sec BIGINT',[
            (1,95400,None),(2,95400,90600),(3,95400,97200),(4,720000,None),
            (5,720000,700000),(6,604800,None)])
        rows=self.result(a.mimic_window_sql('times'))
        self.assertEqual(rows[0],(1,0,None,1590.0,26.5,27,'discharge'))
        self.assertEqual(rows[1],(2,1,90600/3600,1510.0,90600/3600,26,'death'))
        self.assertEqual(rows[2],(3,1,27.0,1590.0,26.5,27,'death'))
        self.assertEqual(rows[3][-3:],(168.0,168,'truncated_168h'))
        self.assertEqual(rows[4][-1],'truncated_168h')
        self.assertEqual(rows[5][-1],'discharge')
        a.materialize(self.con,'coh',a.mimic_window_sql('times'))
        self.assertEqual(self.con.execute('SELECT end_min-start_min FROM ('+a.grid_sql('coh')+
            ') WHERE stay_id=1 AND hour=26').fetchone()[0],30.0)

    def test_T2_hour_boundaries(self):
        sql='SELECT '+','.join(a.hour_sql(expr) for expr in ('3599/60.0','3600/60.0','59','60','-1'))
        self.assertEqual(self.con.execute(sql).fetchone(),(0,1,0,1,-1))
        self.grid(60)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,value DOUBLE,irrigation BOOLEAN',
                   [(1,0,10,False),(1,60,99,False)])
        self.assertEqual(self.result(a.urine_hourly_sql('ev','grid'))[0][2],10)

    def test_T3_forward_oxygen(self):
        self.grid(1860)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,level TINYINT,stopped BOOLEAN',
          [(1,-120,3,False),(1,210,1,False),(1,234,2,False),(1,1800,0,False)])
        rows=self.result(a.carry_level_sql('ev','grid'),'hour,level')
        expected=[3]*3+[2]*15+[None]*12+[0]
        self.assertEqual([r[1] for r in rows],expected)

    def test_T4_mimic_pump_average_and_caps(self):
        self.grid(270)
        self.table('seg','stay_id BIGINT,start_min DOUBLE,end_min DOUBLE,on_state TINYINT,rate DOUBLE',
          [(1,30,105,1,0.1),(1,105,180,1,0.2)])
        q=a.pump_hourly_sql('seg','grid',drug='norepi')
        rows=self.result(q,'hour,on_state,rate')
        self.assertEqual([r[1] for r in rows],[1,1,1,0,0])
        for row,val in zip(rows,[0.05,0.125,0.2,0,0]): self.assertAlmostEqual(row[2],val)
        self.con.execute('INSERT INTO seg VALUES (1,250,270,1,0.3)')
        self.assertAlmostEqual(self.result(q,'hour,on_state,rate')[4][2],0.2)
        self.con.execute('UPDATE seg SET rate=6 WHERE start_min=105')
        rows=self.result(q,'hour,on_state,rate')
        self.assertEqual(rows[1][1:],(1,None));self.assertEqual(rows[2][1:],(1,None))

    def test_T5_eicu_pump_three_states(self):
        self.grid(1000)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,on_state TINYINT,rate DOUBLE',
          [(1,-100,1,5/80),(1,50,1,8/80),(1,130,0,0),(1,400,1,None),(1,700,1,None)])
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh',drug='norepi'))
        q=a.pump_hourly_sql('seg','grid',drug='norepi')
        rows=self.result(q,'hour,on_state,rate')
        for h,v in enumerate([0.06875,0.1,0.1*10/60]): self.assertAlmostEqual(rows[h][2],v)
        self.assertEqual([r[1:] for r in rows[3:6]],[(0,0)]*3)
        self.assertEqual([r[1:] for r in rows[6:16]],[(1,None)]*10)
        self.assertEqual(rows[16][1:],(None,None))
        self.con.execute('DELETE FROM ev WHERE event_min=130')
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh',drug='norepi'))
        rows=self.result(q,'hour,on_state,rate')
        self.assertAlmostEqual(rows[2][2],0.1);self.assertAlmostEqual(rows[3][2],0.1)
        self.assertEqual(rows[4][1:],(1,None));self.assertEqual(rows[5][1:],(None,None))

    def test_T6_lab_priority_draw_and_availability(self):
        self.grid(480)
        self.table('labs','stay_id BIGINT,variable VARCHAR,source VARCHAR,source_rank INTEGER,'
                   'draw_min DOUBLE,avail_min DOUBLE,value DOUBLE,arterial TINYINT',[
            (1,'k','central',1,310,380,4.1,None),
            (1,'k','bloodgas',2,340,343,3.6,None),
            (1,'k','central',1,350,415,4.4,None),
            (1,'k','central',1,350,450,4.6,None)])
        a.materialize(self.con,'dedup',a.lab_dedup_sql('labs'))
        self.assertEqual(self.result(a.lab_hourly_sql('dedup','grid'),'hour,value'),[(5,4.4)])
        self.assertEqual(self.result(a.lab_hourly_sql('dedup','grid','avail'),'hour,value'),[(5,3.6),(6,4.4)])
        self.assertEqual(self.con.execute('SELECT count(*) FROM labs').fetchone()[0],4)

    def test_T7_gcs_selected_assessment(self):
        self.grid(60)
        rows=[]
        for minute,values in [(5,(4,5,6)),(40,(2,1,5)),(50,(2,1,5))]:
            for variable,value in zip(('gcs_eye','gcs_verbal','gcs_motor'),values):
                rows.append((1,minute,variable,value,variable=='gcs_verbal' and value==1,False))
        self.table('ev','stay_id BIGINT,event_min DOUBLE,variable VARCHAR,value DOUBLE,'
                   'verbal_untestable BOOLEAN,unable BOOLEAN',rows)
        result=self.result(a.gcs_hourly_sql('ev','grid','mimic'))[0]
        self.assertEqual(result,(1,0,2.0,1.0,5.0,8.0,1,None))
        self.con.execute("INSERT INTO ev VALUES (1,55,'gcs',NULL,false,true)")
        result=self.result(a.gcs_hourly_sql('ev','grid','eicu'))[0]
        self.assertEqual(result[-2:],(1,1))
        self.assertEqual(result[5],8)

    def test_T8a_mimic_care_limit_latest(self):
        self.grid(3600)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,level TINYINT',
          [(1,-300,0),(1,30.2*60,1),(1,50.5*60,0)])
        rows=self.result(a.care_limit_sql('ev','grid'),'hour,care_limit')
        self.assertEqual([r[1] for r in rows],[0]*30+[1]*20+[0]*10)

    def test_T8b_eicu_care_limit_reset(self):
        self.grid(1800)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,level TINYINT',
          [(1,-30,0),(1,200,1),(1,200,1),(1,900,2),(1,1500,0),(1,1600,1)])
        rows=self.result(a.care_limit_sql('ev','grid',cumulative=True),'hour,care_limit')
        self.assertEqual([r[1] for r in rows],[0]*3+[1]*12+[2]*10+[0]+[1]*4)

    def test_T9_fluid_proration(self):
        self.grid(300)
        self.table('fluid','stay_id BIGINT,start_min DOUBLE,end_min DOUBLE,amount DOUBLE',
          [(1,80,200,600),(1,240,241,500)])
        rows=self.result(a.fluid_hourly_sql('fluid','grid'),'hour,fluid_ml')
        self.assertEqual([r[1] for r in rows],[0,200,300,100,500])
        self.con.execute('INSERT INTO fluid VALUES (1,-60,60,120),(1,280,400,120),(1,120,120,10)')
        rows=self.result(a.fluid_hourly_sql('fluid','grid'),'hour,fluid_ml')
        self.assertEqual([r[1] for r in rows],[60,200,310,100,520])

    def test_T10_urine_record_filter_and_irrigation(self):
        self.grid(120)
        self.table('raw','stay_id BIGINT,event_min DOUBLE,value DOUBLE,irrigation BOOLEAN',
          [(1,10,80,False),(1,20,120,False),(1,30,-5,False),(1,40,6000,False)])
        lo=load_specs().column('state_hourly','urine').lo
        a.materialize(self.con,'ev',f'SELECT stay_id,event_min,CASE WHEN value BETWEEN {lo} AND {URINE_RECORD_MAX} '
          'THEN value END AS value,irrigation FROM raw')
        rows=self.result(a.urine_hourly_sql('ev','grid'))
        self.assertEqual(rows,[(1,0,200.0,2,0),(1,1,None,0,0)])
        self.con.execute('INSERT INTO ev VALUES (1,50,NULL,true)')
        self.assertEqual(self.result(a.urine_hourly_sql('ev','grid'))[0],(1,0,None,2,1))

    def test_T11_eicu_stop_interrupts_oxygen(self):
        self.grid(1500)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,level TINYINT,stopped BOOLEAN',
          [(1,30,3,False),(1,65,3,False),(1,400,None,True),(1,430,1,False)])
        q=a.carry_level_sql('ev','grid')
        rows=self.result(q,'hour,level,stopped')
        self.assertEqual([r[1] for r in rows],[3]*6+[None]+[1]*15+[None]*3)
        self.assertTrue(rows[6][2]);self.assertFalse(rows[22][2])
        vent=self.con.execute('SELECT hour,CASE WHEN level=3 THEN 1 ELSE 0 END FROM ('+q+') ORDER BY hour').fetchall()
        self.assertEqual([r[1] for r in vent],[1]*6+[0]*19)

    def test_gcs_total_present_unusable_and_partial_fallback(self):
        self.grid(120)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,variable VARCHAR,value DOUBLE,'
                   'verbal_untestable BOOLEAN,unable BOOLEAN',[
            (1,10,'gcs_eye',4,False,False),(1,10,'gcs_verbal',5,False,False),
            (1,10,'gcs_motor',6,False,False),(1,10,'gcs',None,False,True),
            (1,20,'gcs_eye',3,False,False)])
        result=self.result(a.gcs_hourly_sql('ev','grid','eicu'))
        self.assertEqual(result[0],(1,0,3,5,6,None,0,1))
        self.assertEqual(result[1],(1,1,None,None,None,None,None,None))

    def test_pump_overlap_unknown_gaps_and_duplicate_doses(self):
        self.grid(60)
        self.table('seg','stay_id BIGINT,start_min DOUBLE,end_min DOUBLE,on_state TINYINT,rate DOUBLE',
          [(1,0,40,1,0.1),(1,20,60,1,0.2)])
        row=self.result(a.pump_hourly_sql('seg','grid','norepi',default_state=None))[0]
        self.assertEqual(row[2],1);self.assertAlmostEqual(row[3],0.2)
        self.con.execute('DELETE FROM seg WHERE start_min=20')
        self.assertEqual(self.result(a.pump_hourly_sql('seg','grid','norepi',default_state=None))[0][2:],(1,None))
        self.table('ev','stay_id BIGINT,event_min DOUBLE,on_state TINYINT,rate DOUBLE',
          [(1,0,1,None),(1,0,1,0.1),(1,0,0,0),(1,0,1,0.3)])
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh','norepi'))
        self.assertAlmostEqual(self.result(a.pump_hourly_sql('seg','grid','norepi'))[0][3],0.2)
        self.con.execute('INSERT INTO ev VALUES (1,0,1,6)')
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh','norepi'))
        self.assertEqual(self.result(a.pump_hourly_sql('seg','grid','norepi'))[0][2:],(1,None))

    def test_eicu_pump_cutoff_invariance(self):
        self.grid(1000)
        self.table('ev','stay_id BIGINT,event_min DOUBLE,on_state TINYINT,rate DOUBLE',
          [(1,-100,1,0.1),(1,130,0,0),(1,400,1,0.2),(1,700,0,0)])
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh','norepi'))
        full=self.result(a.pump_hourly_sql('seg','grid','norepi'))
        self.con.execute('UPDATE coh SET end_min=600')
        a.materialize(self.con,'grid',a.grid_sql('coh'))
        a.materialize(self.con,'seg',a.eicu_pump_segments_sql('ev','coh','norepi'))
        short=self.result(a.pump_hourly_sql('seg','grid','norepi'))
        self.assertEqual(short,full[:10])


if __name__ == '__main__':
    unittest.main()
