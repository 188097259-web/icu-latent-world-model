#!/usr/bin/env python3
import argparse
import json
import sys
import time
import traceback
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
from runtime import DATA_ROOT, PROJECT, WORK, Reporter, connect, environment, export_table, register_mappings
from specs import load_specs


def status_path():
    WORK.mkdir(parents=True, exist_ok=True)
    return WORK/'extraction_stages.json'


def status():
    p=status_path()
    return json.loads(p.read_text()) if p.exists() else {}


def mark(key, state, **details):
    d=status();d[key]=dict(status=state,**details)
    status_path().write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')


def gate(key):
    if status().get(key,{}).get('status')!='passed':
        raise RuntimeError('Required stage has not passed: '+key)


def stage0(db):
    s=load_specs();s.validate()
    if s.version=='v0.7':
        from versioning import archive_v06,ensure_v07_manifest
        archive_v06();ensure_v07_manifest()
    from selfcheck import run_selfcheck
    for name in (('mimic','eicu') if db=='all' else (db,)):
        p=Path(__file__).parent/('selfcheck_'+name+'.json')
        d=json.loads(p.read_text()) if p.exists() else {}
        if d.get('status')!='passed_project_scope':
            run_selfcheck(db=name)
            d=json.loads(p.read_text())
        if d.get('status')!='passed_project_scope':
            raise RuntimeError('Database selfcheck failed')
    mark('0','passed',environment=environment(),spec_hashes=s.hashes(),selfcheck_scope='official_tables_only_authorized')


def stage1():
    gate('0')
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).parent/'tests'))
    if suite.countTestCases()<11:
        raise RuntimeError('T1-T11 test coverage has not been implemented')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Synthetic algorithm checks failed')
    mark('1','passed',tests=result.testsRun)


def extract_stage(db,stage):
    gate('1')
    if stage>2: gate(db+':'+str(stage-1))
    start=time.time();r=Reporter();s=load_specs();con=connect(db)
    try:
        register_mappings(con,s)
        if stage==2:
            import cohort
            cohort.build(con,db,s,r)
            tables=('static','outcome')
        elif stage==3:
            import state
            state.build(con,db,s,r)
            state.check_references(con,db,r)
            tables=('state_hourly',)
        elif stage==4:
            import labs
            labs.build(con,db,s,r)
            tables=('state_hourly','lab_events','lab_hourly_avail')
        elif stage==5:
            if db=='mimic':
                import actions_mimic
                actions_mimic.build(con,db,s,r)
                tables=('action_hourly',)
            else:
                tables=()
        elif stage==6:
            if db=='eicu':
                import actions_eicu
                actions_eicu.build(con,db,s,r)
                tables=('hospital_items','action_hourly')
            else:
                tables=()
        else:
            raise ValueError('Invalid extraction stage')
        for table in tables:
            export_table(con,s,db,table)
        r.save('stage_'+str(stage)+'_'+db+'_references.json')
    finally:
        con.close()
    if tables:
        from checks import structural_checks
        try:
            structural_checks(db,stages=tuple(range(2,stage+1)))
        except Exception:
            mark(db+':'+str(stage),'acceptance_not_passed',reference_checks=len(r.records),files=list(tables))
            raise
    mark(db+':'+str(stage),'passed',seconds=round(time.time()-start,2),reference_checks=len(r.records),files=list(tables))
    print('[阶段完成] '+db+' '+str(stage)+' '+str(round(time.time()-start,1))+'秒',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',choices=('mimic','eicu','all'),required=True)
    p.add_argument('--stage',default='all',help='all, a single stage, or a comma-separated stage list')
    p.add_argument('--upgrade-v07',action='store_true',help='Archive v0.6, update only approved outputs, and execute v0.7 acceptance')
    a=p.parse_args()
    if a.upgrade_v07:
        from upgrade_v07 import run_upgrade
        return run_upgrade(a.db)
    stages=list(range(8)) if a.stage=='all' else [int(v) for v in a.stage.split(',')]
    if any(v not in range(8) for v in stages): p.error('stage must be 0..7')
    for stage in stages:
        print('[开始阶段] '+str(stage),flush=True)
        if stage==0: stage0(a.db)
        elif stage==1: stage1()
        elif stage==7:
            import checks
            checks.finalize(a.db)
        else:
            for db in (('mimic','eicu') if a.db=='all' else (a.db,)):
                extract_stage(db,stage)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('[运行停止] '+type(exc).__name__,flush=True)
        for frame in traceback.extract_tb(exc.__traceback__):
            print('  code '+Path(frame.filename).name+':'+str(frame.lineno)+' '+frame.name,flush=True)
        raise SystemExit(1)
