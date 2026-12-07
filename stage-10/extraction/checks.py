import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from runtime import (DATA_ROOT, DB_ROOT, PROJECT, WORK, SOURCE_PATHS, Reporter, connect,
                     environment, export_table, qi, qs, register_mappings, safe_count, sha256)
from specs import load_specs


class AcceptanceError(RuntimeError):
    pass


def authorized_decisions(required_id=None):
    path=PROJECT/'stage-10/extraction/authorized_decisions.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    if required_id and not any(d.get('id')==required_id for d in data.get('decisions',[])):
        raise AcceptanceError('Required researcher authorization is absent')
    return data


def check_value(results,db,code,actual,expected=0):
    ok=actual==expected
    rec=dict(db=db,code=code,passed=ok,actual=safe_count(actual),expected=safe_count(expected))
    results.append(rec)
    print('[验收] '+json.dumps(rec,ensure_ascii=False),flush=True)
    return ok


def structural_checks(db,stages=(2,3,4,5,6),strict=True):
    if 4 in stages: authorized_decisions('tied_laboratory_median_provenance')
    s=load_specs();con=connect(db);results=[];diagnostics=[]
    required=set()
    if 2 in stages:required.update(('static','outcome'))
    if 3 in stages:required.add('state_hourly')
    if 4 in stages:required.update(('lab_events','lab_hourly_avail'))
    if (db=='mimic' and 5 in stages) or (db=='eicu' and 6 in stages):required.add('action_hourly')
    if db=='eicu' and 6 in stages:required.add('hospital_items')
    tables=[t for t in s.tables if t in required and s.columns(t,db) and (DATA_ROOT/db/(t+'.parquet')).exists()]
    try:
        for t in sorted(required):
            check_value(results,db,'A.file_present.'+t,int(t not in tables))
        for t in tables:
            path=DATA_ROOT/db/(t+'.parquet')
            got=pq.read_schema(path);wanted=s.arrow_schema(t)
            check_value(results,db,'A.schema.'+t,int(got!=wanted))
            con.execute('CREATE OR REPLACE TEMP VIEW '+qi('check_'+t)+' AS SELECT * FROM read_parquet('+qs(path)+')')
            rel=qi('check_'+t)
            if t!='lab_events':
                keys=['hospital_id','item'] if t=='hospital_items' else ['stay_id','hour'] if t in ('state_hourly','action_hourly','lab_hourly_avail') else ['stay_id']
                duplicate=con.execute('SELECT count(*) FROM (SELECT '+','.join(map(qi,keys))+' FROM '+rel+' GROUP BY ALL HAVING count(*)>1)').fetchone()[0]
                check_value(results,db,'A.unique.'+t,duplicate)
            for c in s.columns(t):
                if c.is_required(db) or c.availability(db)=='null':
                    condition=qi(c.name)+' IS '+('NOT ' if c.availability(db)=='null' else '')+'NULL'
                    cnt=con.execute('SELECT count(*) FROM '+rel+' WHERE '+condition).fetchone()[0]
                    check_value(results,db,'A.null.'+t+'.'+c.name,cnt)
                if c.dtype!='string':
                    bounds=['NOT isfinite('+qi(c.name)+')']
                    if c.lo is not None: bounds.append(qi(c.name)+'<CAST('+repr(c.lo)+' AS '+c.sql_type+')')
                    if c.hi is not None: bounds.append(qi(c.name)+'>CAST('+repr(c.hi)+' AS '+c.sql_type+')')
                    if c.kind=='flag' or (c.dtype=='int8' and c.lo is None and c.hi is None):
                        bounds.append(qi(c.name)+' NOT IN (0,1)')
                    cnt=con.execute('SELECT count(*) FROM '+rel+' WHERE '+qi(c.name)+' IS NOT NULL AND ('+' OR '.join(bounds)+')').fetchone()[0]
                    check_value(results,db,'B.range.'+t+'.'+c.name,cnt)
                elif c.kind=='category' or c.name in ('db','split','split_time','end_reason','icu_disch_to'):
                    values=re.findall(r"'([^']+)'",c.meaning)
                    if values:
                        cnt=con.execute('SELECT count(*) FROM '+rel+' WHERE '+qi(c.name)+' NOT IN ('+','.join(map(qs,values))+')').fetchone()[0]
                        check_value(results,db,'B.category.'+t+'.'+c.name,cnt)
        if 'outcome' in tables:
            count=con.execute('''SELECT count(*) FROM check_static s FULL JOIN check_outcome o USING(stay_id)
                WHERE s.stay_id IS NULL OR o.stay_id IS NULL''').fetchone()[0]
            check_value(results,db,'A.static_outcome_stays',count)
            for t in ('state_hourly','action_hourly','lab_hourly_avail'):
                if t in tables:
                    cnt=con.execute(f'''SELECT count(*) FROM check_outcome o FULL JOIN
                      (SELECT stay_id,count(*) n,min(hour) lo,max(hour) hi FROM check_{t} GROUP BY stay_id) h USING(stay_id)
                      WHERE o.stay_id IS NULL OR h.stay_id IS NULL OR n<>o.obs_hours OR lo<>0 OR hi<>o.obs_hours-1''').fetchone()[0]
                    check_value(results,db,'A.complete_grid.'+t,cnt)
        rules={}
        if 'state_hourly' in tables:
            rules.update({
              'C.bp_missing':('state_hourly','(bp_invasive IS NULL)<>("map" IS NULL)'),
              'C.urine_count':('state_hourly','urine IS NOT NULL AND (urine_n IS NULL OR urine_n<1)'),
              'C.irrigation':('state_hourly','urine_irrig=1 AND urine IS NOT NULL')})
            if 4 in stages: rules['C.bg_missing']=('state_hourly','(bg_specimen_unknown IS NULL)<>(ph IS NULL AND pao2 IS NULL AND paco2 IS NULL AND be IS NULL)')
            if db=='mimic': rules['C.gcs_sum']=('state_hourly','gcs IS NOT NULL AND gcs IS DISTINCT FROM (gcs_eye+gcs_verbal+gcs_motor)')
        if 'action_hourly' in tables:
            for c in s.columns('action_hourly'):
                if c.name.endswith('_rate'):
                    stem=c.name[:-5]
                    rules['C.pump.'+stem]=('action_hourly',f'({stem}_on IS NULL AND {stem}_rate IS NOT NULL) OR ({stem}_on=0 AND {stem}_rate IS DISTINCT FROM 0) OR ({stem}_on=1 AND {stem}_rate<=0)')
            rules.update({'C.vent':('action_hourly','o2_support=3 AND vent_on IS DISTINCT FROM 1'),
                          'C.fluid':('action_hourly','(fluid_known=1)<>(fluid_ml IS NOT NULL)')})
            cnt=con.execute('''SELECT count(*) FROM (SELECT care_limit,
              count(care_limit) OVER(PARTITION BY stay_id ORDER BY hour ROWS UNBOUNDED PRECEDING) seen
              FROM check_action_hourly) WHERE seen>0 AND care_limit IS NULL''').fetchone()[0]
            check_value(results,db,'C.care_continuity',cnt)
            if db=='mimic':
                input_cols=[c.name for c in s.columns('action_hourly') if c.name.endswith('_on') and c.name[:-3] in {r['variable'] for r in s.mapping('mimic_items') if r['table']=='inputevents'}]
                all_input=input_cols+[c.name for c in s.columns('action_hourly') if c.name.endswith('_rate')]+['fluid_ml','abx_start']
                cnt=con.execute('SELECT count(*) FROM check_action_hourly a JOIN check_static s USING(stay_id) WHERE input_reliable=0 AND ('+' OR '.join('a.'+qi(v)+' IS NOT NULL' for v in all_input)+')').fetchone()[0]
                check_value(results,db,'C.input_unreliable',cnt)
                cnt=con.execute('SELECT count(*) FROM check_action_hourly a JOIN check_static s USING(stay_id) WHERE input_reliable=1 AND NOT coalesce(stay_year_lo>=2018 AND hour>=input_last_h+24,FALSE) AND ('+' OR '.join('a.'+qi(v)+' IS NULL' for v in input_cols+['fluid_ml','abx_start'])+')').fetchone()[0]
                check_value(results,db,'C.input_known',cnt)
                rules['C.steroid_known']=('action_hourly','steroid_on IS NULL')
        if 'outcome' in tables:
            rules.update({'C.observation':('outcome','obs_hours<>ceil(obs_end_h) OR obs_end_h>168 OR obs_end_h>icu_los_h'),
                          'C.death_hour':('outcome','(death_hour IS NOT NULL)<>(icu_death IS NOT DISTINCT FROM 1)'),
                          'C.truncated':('outcome',"(end_reason='truncated_168h')<>(obs_end_h=168 AND icu_los_h>168)")})
            if db=='mimic': rules['C.death_nested']=('outcome','icu_death=1 AND hosp_death IS DISTINCT FROM 1')
        for code,(table,predicate) in rules.items():
            cnt=con.execute('SELECT count(*) FROM check_'+table+' WHERE '+predicate).fetchone()[0]
            check_value(results,db,code,cnt)
        if 4 in stages and 'lab_events' in tables:
            for table,clock in [('state_hourly','draw_min'),('lab_hourly_avail','avail_min')]:
                columns=[c.name for c in s.columns('lab_hourly_avail') if c.kind=='value']
                long_sql=' UNION ALL '.join('SELECT stay_id,hour,'+qs(v)+' AS variable,'+qi(v)+' AS value FROM check_'+table+' WHERE '+qi(v)+' IS NOT NULL' for v in columns)
                cnt=con.execute(f'''WITH h AS ({long_sql}), e AS (
                    SELECT DISTINCT stay_id,variable,CAST(floor({clock}/60.0) AS SMALLINT) AS hour,value FROM check_lab_events
                    WHERE {clock}>=0 AND draw_min>=0)
                    SELECT count(*) FROM h ANTI JOIN e USING(stay_id,hour,variable,value)''').fetchone()[0]
                rec=dict(db=db,code='C.lab_source_literal.'+table,
                         diagnostic_only=True,unit='non-null laboratory cells',
                         original_row_mismatch_cells=safe_count(cnt),
                         authorization_id='tied_laboratory_median_provenance',
                         interpretation='Tied medians need not equal any single original record; independent reconstruction is mandatory.')
                diagnostics.append(rec)
                print('[验收信息] '+json.dumps(rec,ensure_ascii=False),flush=True)
    finally: con.close()
    if 4 in stages:
        from diagnose_lab_medians import diagnose
        diagnosis=diagnose(db)
        for table in ('state_hourly','lab_hourly_avail'):
            item=diagnosis['hourly_tables'][table]
            check_value(results,db,'C.lab_reconstruction.values.'+table,
                        int(not item['all_hourly_cells_match_independent_reconstruction']))
            check_value(results,db,'C.lab_reconstruction.tied_median_explanation.'+table,
                        int(not item['every_original_row_mismatch_explained_by_tied_median']))
        (WORK/('lab_literal_provenance_info_'+db+'.json')).write_text(
            json.dumps(diagnostics,ensure_ascii=False,indent=2),encoding='utf-8')
    (WORK/('acceptance_'+db+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2))
    if strict and any(not r['passed'] for r in results): raise AcceptanceError('Structural or logical check failed')
    return results


def reference_records(dbs):
    found={}
    for db in dbs:
        for p in WORK.glob('stage_*_'+db+'_references.json'):
            for r in json.loads(p.read_text()): found[(r['db'],r['table'],r['metric'])]=r
    expected=load_specs().expected_numbers
    wanted={(r['db'],r['table'],r['metric']) for r in expected if r['db'] in dbs}
    if set(found)!=wanted or any(not r['passed'] for r in found.values()):
        print('Reference coverage:',len(found),'required:',len(wanted),flush=True)
        raise AcceptanceError('Reference checks incomplete or failed')
    return [found[k] for k in sorted(found)]


def truncate_check(db):
    import state,labs
    if db=='mimic': import actions_mimic as actions
    else: import actions_eicu as actions
    from algorithms import grid_sql
    from configuration import SEED
    s=load_specs();r=Reporter();con=connect(db);register_mappings(con,s)
    results=[]
    try:
        con.execute(f'''CREATE OR REPLACE TABLE f_sample AS SELECT stay_id,
          2+(hash(stay_id,{SEED}) % (obs_hours-2))::INTEGER t FROM coh WHERE obs_hours>=12
          ORDER BY md5('{SEED}-'||CAST(stay_id AS VARCHAR)),stay_id LIMIT 500''')
        check_value(results,db,'F.sample_size',con.execute('SELECT count(*) FROM f_sample').fetchone()[0],500)
        check_value(results,db,'F.sample_window_valid',con.execute('''SELECT count(*) FROM f_sample f
          JOIN coh c USING(stay_id) WHERE c.obs_hours<12 OR f.t<2 OR f.t>=c.obs_hours''').fetchone()[0])
        fields={x[0] for x in con.execute('DESCRIBE coh').fetchall()}
        replacements={'end_min':'f.t*60.0','end_seconds':'f.t*3600::BIGINT','obs_hours':'f.t::SMALLINT'}
        if db=='mimic': replacements['end_s']='f.t*3600::BIGINT'
        else: replacements['end_m']='f.t*60::BIGINT'
        select=','.join((replacements[c] if c in replacements else 'c.'+qi(c))+' AS '+qi(c) for c in sorted(fields))
        con.execute('CREATE OR REPLACE TABLE f_coh AS SELECT '+select+' FROM coh c JOIN f_sample f USING(stay_id)')
        con.execute('CREATE OR REPLACE TABLE f_grid AS '+grid_sql('f_coh'))
        state.build(con,db,s,r,cohort='f_coh',grid='f_grid',prefix='f_')
        labs.build(con,db,s,r,cohort='f_coh',grid='f_grid',prefix='f_',frozen_rules=True)
        kw=dict(cohort='f_coh',grid='f_grid',prefix='f_')
        if db=='eicu': kw['frozen_rules']=True
        actions.build(con,db,s,r,**kw)
        for table in ('state_hourly','action_hourly','lab_hourly_avail'):
            cast=s.cast_select(table)
            cols=s.columns(table)
            predicate=' OR '.join('a.'+qi(c.name)+' IS DISTINCT FROM b.'+qi(c.name) for c in cols)
            count=con.execute(f'''WITH a AS (SELECT {cast} FROM {qi('f_'+table)}), b AS (
                 SELECT p.* FROM read_parquet({qs(DATA_ROOT/db/(table+'.parquet'))}) p
                 JOIN f_sample f ON f.stay_id=p.stay_id AND p.hour<f.t)
                 SELECT count(*) FROM a FULL JOIN b USING(stay_id,hour) WHERE {predicate}''').fetchone()[0]
            check_value(results,db,'F.truncation.'+table,count)
        (WORK/('truncation_'+db+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2))
        if any(not x['passed'] for x in results):raise AcceptanceError('Truncation invariance failed')
        return results
    finally:con.close()


def finalize(db,upgrade=None):
    from run import gate,extract_stage,mark
    from configuration import metadata
    from datetime import datetime
    from zoneinfo import ZoneInfo
    dbs=('mimic','eicu') if db=='all' else (db,)
    for name in dbs: gate(name+':6')
    started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    specs=load_specs()
    if upgrade is None:upgrade=specs.version=='v0.7'
    if upgrade:
        from versioning import ARCHIVE, V07_MANIFEST, archive_v06, ensure_v07_manifest
        archive_v06();ensure_v07_manifest()
        for name in dbs:
            if len(pq.read_schema(DATA_ROOT/name/'action_hourly.parquet'))!=37:
                raise AcceptanceError('Run the v0.7 upgrade before final acceptance')
    initial={name:{t:sha256(DATA_ROOT/name/(t+'.parquet')) for t in specs.tables if specs.columns(t,name)} for name in dbs}
    if upgrade:
        from upgrade_v07 import rebuild_affected
        rebuild_affected(dbs)
    else:
        for stage in range(2,7):
            for name in dbs:extract_stage(name,stage)
    repeats=[]
    for name in dbs:
        for table,digest in initial[name].items():
            check_value(repeats,name,'G.repeat.'+table,int(sha256(DATA_ROOT/name/(table+'.parquet'))!=digest))
    if any(not r['passed'] for r in repeats):raise AcceptanceError('Repeated extraction changed bytes')
    all_checks=[]
    v07=None
    if upgrade:
        from v07_validation import validate
        v07=validate(db)
        all_checks.extend(v07['checks'])
    for name in dbs:
        all_checks.extend(structural_checks(name))
        all_checks.extend(truncate_check(name))
    if upgrade:
        from legacy_references import recheck
        refs=recheck(dbs)
    else:
        refs=reference_records(dbs)
    manifest=json.loads((V07_MANIFEST if upgrade else WORK/'input_manifest.json').read_text())
    current={str(x.relative_to(DB_ROOT)):{'size':x.stat().st_size,'mtime_ns':x.stat().st_mtime_ns}
             for x in DB_ROOT.rglob('*') if x.is_file()}
    check_value(all_checks,'all','G.source_directory_unchanged',int(current!=manifest['source_file_metadata']))
    changed=sum(sha256(PROJECT/rel)!=digest for rel,digest in manifest['protected_input_hashes'].items())
    check_value(all_checks,'all','G.protected_inputs_unchanged',changed)
    prohibited=[x for x in PROJECT.rglob('*') if x.is_file() and (x.suffix in ('.parquet','.duckdb','.db') or x.name.endswith('.duckdb.wal'))]
    check_value(all_checks,'all','G.no_patient_database_files_in_project',len(prohibited))
    new_tabular=[x for x in PROJECT.rglob('*') if x.is_file()
                 and x.suffix in ('.csv','.tsv','.xlsx','.arrow','.feather')
                 and str(x.relative_to(PROJECT)) not in manifest['protected_input_hashes']]
    check_value(all_checks,'all','G.no_unapproved_tabular_files_in_project',len(new_tabular))
    if any(not x['passed'] for x in all_checks):raise AcceptanceError('Final acceptance incomplete')
    codehash={str(p.relative_to(PROJECT)):sha256(p) for p in sorted((PROJECT/'stage-10/extraction').rglob('*.py'))}
    source_meta={name:dict(version='3.1' if name=='mimic' else '2.0',sha256=sha256(SOURCE_PATHS[name]),
                           bytes=SOURCE_PATHS[name].stat().st_size,mtime_ns=SOURCE_PATHS[name].stat().st_mtime_ns)
                 for name in ('mimic','eicu')}
    decisions=authorized_decisions('tied_laboratory_median_provenance')
    decisions_sha256=sha256(PROJECT/'stage-10/extraction/authorized_decisions.json')
    summaries={name:summarize(name) for name in dbs}
    from reporting import collect_additional, render_reports
    for name in dbs:
        outputs={}
        for table in specs.tables:
            if not specs.columns(table,name):continue
            p=DATA_ROOT/name/(table+'.parquet');pf=pq.ParquetFile(p)
            outputs[p.name]=dict(rows=pf.metadata.num_rows,bytes=p.stat().st_size,sha256=sha256(p),
                                 schema=[{'name':f.name,'type':str(f.type)} for f in pf.schema_arrow])
        meta=dict(database=name,spec_version=specs.version,sources=source_meta,code_sha256=codehash,spec_sha256=specs.hashes(),
                  authorized_decisions=decisions,authorized_decisions_sha256=decisions_sha256,
                  environment=environment(),configuration=metadata(),outputs=outputs,
                  started_at=started,ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  selfcheck_scope='MIMIC 168 checks; eICU 147 official-table checks; 7 nonofficial checks excluded by authorization',
                  acceptance='passed',repeat_byte_identical=True,truncation_test_stays=500)
        if upgrade:
            meta.update(upgrade_from='v0.6',archive_directory=str(ARCHIVE),
                        archive_manifest_sha256=sha256(ARCHIVE/'archive_manifest.json'),
                        vent_settings_sha256=sha256(PROJECT/'spec/mappings/vent_settings.csv'),
                        v07_validation_summary=v07['summary'],
                        legacy_reference_checks=sum(r['db']==name for r in refs),
                        legacy_reference_checks_total=len(refs),
                        new_reference_checks=sum(r['db']==name for r in v07['references']),
                        new_reference_checks_total=len(v07['references']),
                        repeat_scope='Recomputed 3 authorized outputs; kept 10 unchanged outputs; compared all 13 files')
        (DATA_ROOT/name/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    additional={name:collect_additional(name) for name in dbs}
    render_reports(dbs,refs,all_checks+repeats,summaries,additional)
    (WORK/'acceptance_final.json').write_text(json.dumps(all_checks+repeats,ensure_ascii=False,indent=2))
    if upgrade:
        (WORK/'acceptance_final_v0.7.json').write_text(json.dumps(all_checks+repeats,ensure_ascii=False,indent=2))
    mark('7','passed',databases=list(dbs),checks=len(all_checks+repeats),references=len(refs),
         spec_version=specs.version,new_references=len(v07['references']) if v07 else 0)


def summarize(db):
    specs=load_specs();con=connect(db);result={'tables':{},'quality':{},'coverage':{}}
    try:
        for table in specs.tables:
            if not specs.columns(table,db):continue
            path=DATA_ROOT/db/(table+'.parquet')
            con.execute('CREATE OR REPLACE TEMP VIEW summary_'+table+' AS SELECT * FROM read_parquet('+qs(path)+')')
        for table in specs.tables:
            if not specs.columns(table,db):continue
            cols=specs.columns(table);rel='summary_'+table
            expr=['count(*)']
            for c in cols:
                expr.append('count('+qi(c.name)+')')
                if c.dtype!='string' and c.kind!='key':expr.append('quantile_cont('+qi(c.name)+', [0.25,0.5,0.75])')
                if c.kind=='flag' or (c.dtype=='int8' and c.lo is None and c.hi is None):expr.append('count(*) FILTER(WHERE '+qi(c.name)+'=1)')
            row=con.execute('SELECT '+','.join(expr)+' FROM '+rel).fetchone();total=row[0];i=1
            stats={}
            for c in cols:
                nonnull=row[i];i+=1
                info={'nonnull':safe_count(nonnull),'nonnull_pct':round(100*nonnull/total,4) if total and nonnull>=10 else None}
                if c.dtype!='string' and c.kind!='key':
                    info['q25_median_q75']=row[i] if nonnull>=10 else None;i+=1
                if c.kind=='flag' or (c.dtype=='int8' and c.lo is None and c.hi is None):
                    ones=row[i];i+=1;info['ones']=safe_count(ones)
                    info['ones_pct_all_rows']=round(100*ones/total,4) if total and ones>=10 else None
                stats[c.name]=info
            result['tables'][table]={'rows':total,'columns':stats,'bytes':(DATA_ROOT/db/(table+'.parquet')).stat().st_size}
            if table not in ('static','state_hourly','action_hourly','lab_hourly_avail'):continue
            key='stay_year_lo' if db=='mimic' else 'hospital_id'
            source=rel+' t' if table=='static' else rel+' t JOIN summary_static s USING(stay_id)'
            group=('t.' if table=='static' else 's.')+key
            usable=[c for c in cols if c.kind!='key']
            expressions=[]
            for c in usable:
                expressions.append('CASE WHEN count(t.'+qi(c.name)+')>=10 THEN 100.0*count(t.'+qi(c.name)+')/count(*) END AS '+qi(c.name+'_nonnull'))
                if c.kind=='flag': expressions.append('CASE WHEN count(*) FILTER(WHERE t.'+qi(c.name)+'=1)>=10 THEN 100.0*count(*) FILTER(WHERE t.'+qi(c.name)+'=1)/count(*) END AS '+qi(c.name+'_ones'))
            if not expressions:continue
            inner=f'SELECT {group} group_id,'+','.join(expressions)+f' FROM {source} GROUP BY {group} HAVING count(distinct t.stay_id)>=10'
            names=[c.name+'_nonnull' for c in usable]
            names += [c.name+'_ones' for c in usable if c.kind=='flag']
            if db=='mimic':
                cur=con.execute(inner+' ORDER BY group_id');header=[x[0] for x in cur.description]
                result['coverage'][table]={'group':'stay_year_lo','rows':[dict(zip(header,x)) for x in cur.fetchall()]}
            else:
                expr=','.join('quantile_cont('+qi(n)+',[0,0.25,0.5,0.75,1]) AS '+qi(n) for n in names)
                row=con.execute('WITH groups AS ('+inner+') SELECT '+expr+' FROM groups').fetchone()
                result['coverage'][table]={'group':'distribution_across_hospitals_with_at_least_10_stays','percentiles':dict(zip(names,row))}
        available={x[0] for x in con.execute('SHOW TABLES').fetchall()}
        for table in ('cohort_range_stats','cohort_mapping_stats','state_range_stats','state_mapping_stats','lab_range_stats','lab_mapping_stats',
                      'action_range_stats','action_mapping_stats','action_infusion_stats',
                      'action_infusion_unit_stats','action_infusion_timeout_stats',
                      'v07_vent_range_stats','v07_vent_mapping_stats'):
            if table not in available:continue
            cur=con.execute('SELECT * FROM '+qi(table));headers=[x[0] for x in cur.description]
            safe=[]
            for row in cur.fetchall():
                d=dict(zip(headers,row))
                for k,v in d.items():
                    if isinstance(v,(int,float)) and any(s in k for s in ('records','hours','stays','count','rows','matched','total','valid','excluded')):
                        d[k]=safe_count(v)
                safe.append(d)
            result['quality'][table]=safe
        if db=='eicu':
            result['hospital_rules']={}
            if 'hospital_ica_units' in available:
                for rule,count in con.execute('SELECT unit_rule,count(*) FROM hospital_ica_units GROUP BY unit_rule ORDER BY unit_rule').fetchall():
                    result['hospital_rules'][rule]=count
        (WORK/('summary_'+db+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return result
    finally:con.close()


def write_reports(dbs,refs,checks,summaries):
    lines=['# 数据提取核查报告','', '范围：数据规格书 v0.6；仅提取，不建模、不训练。',
           '自检范围经研究者授权：MIMIC 168 项、eICU 官方表 147 项；7 项非官方表检查未执行。','',
           '## 纳入流程与参考数字','', '|数据库|项目|期望|实得|结果|','|---|---|---:|---:|---|']
    for r in refs:lines.append('|'+ '|'.join(map(str,[r['db'],r['table']+'.'+r['metric'],r['expected'],r['actual'],'通过' if r['passed'] else '未通过']))+'|')
    lines+=['','## 验收 A–G','', '|数据库|检查|结果|','|---|---|---|']
    for r in checks:lines.append('|'+ '|'.join([r['db'],r['code'],'通过' if r['passed'] else '未通过'])+'|')
    for db in dbs:
        lines+=['','## '+db+'：各列覆盖和数值分布','', '|表|列|非空比例%|取1比例%|四分位数/中位数|','|---|---|---:|---:|---|']
        for table,meta in summaries[db]['tables'].items():
            for col,stat in meta['columns'].items():
                lines.append('|'+ '|'.join(map(str,[table,col,stat.get('nonnull_pct'),stat.get('ones_pct_all_rows','—'),stat.get('q25_median_q75','—')]))+'|')
        lines+=['','### 按年份或医院的覆盖分布','', '以下均为分组汇总；不足 10 次住院的组不展示。','',
                '```json',json.dumps(summaries[db]['coverage'],ensure_ascii=False,indent=2),'```',
                '', '### 范围过滤和对照表匹配','', '```json',json.dumps(summaries[db]['quality'],ensure_ascii=False,indent=2),'```']
    lines+=['','## 运行环境','', '```json',json.dumps(environment(),ensure_ascii=False,indent=2),'```','']
    (PROJECT/'stage-10/data_check.md').write_text('\n'.join(lines),encoding='utf-8')
    report=['# ICU 世界模型数据提取报告','',
       '本次按已确认的 v0.6 规格提取本机 MIMIC-IV 3.1 和 eICU-CRD 2.0，生成静态背景、每小时状态、每小时治疗、结局、化验明细及按结果可得时间排列的化验表。eICU 另有医院项目上报表。数据仅保存在本机指定目录。','',
       '观察从入 ICU 开始，最长 168 小时；最后不足一小时的部分保留。MIMIC 用整数秒确定窗口，并在 ICU 内死亡时截断；eICU 用原始分钟偏移。年龄统一封顶 90 岁。','',
       '没有合格测量时保留缺失。治疗记录中“明确没有”和“不知道”分开；eICU 泵入药在用记录超过 4 小时而没有更新，按规则记为未知。呼吸支持证据最多延续 14 小时，肾替代证据最多延续 4 小时。','',
       '先按规格换算单位，再逐条过滤范围。血压优先使用合格有创读数；GCS 保留原始插管记法。化验保留全部合格明细，每小时表按来源优先级、抽血时间与最早可得结果选取；预测用的可得时间版本另存。','',
       'MIMIC 的院内死亡来自院内死亡标志；ICU 死亡按死亡时刻与 ICU 区间判断，死亡时间缺失且院内死亡时按规格使用出院时刻。eICU 仅使用 ICU 和医院出院状态，未知结局保留缺失。','',
       '项目范围自检已通过。原自检涉及的 7 项 eICU 非官方表检查经授权排除；原始数据库、规格、映射和参考数字未改动。全部原始取数只读完成。','']
    for db in dbs:
        report+=['## '+db,'','|文件|行数|大小（字节）|','|---|---:|---:|']
        for t,m in summaries[db]['tables'].items():report.append('|%s.parquet|%s|%s|'%(t,m['rows'],m['bytes']))
    report+=['','## 验收与复现','',
      '详细逐项检查见 data_check.md。完整提取连续运行两遍，逐文件比较 SHA-256；每库另抽 500 次住院，缩短观察窗后重新生成每小时数据，逐格核对保留的小时。实际通过状态见各库 meta.json。','',
      '## 使用限制','',
      '本次工作验证的是按规格提取的一致性，未验证模型效果。MIMIC 较晚年代的治疗记录不完整；eICU 各医院上报范围不同，血气无法可靠区分动静脉，部分化验需按医院处理单位。两库均未保留完整历史修订轨迹，床旁记录的录入延迟未在本规格中消除。','',
      'MIMIC 本次住院合并症来源于出院编码，默认不作为入科时已知信息；既往住院编码单独保存。eICU 首次住院不能完全确定者保留标记。人群纳入使用了入科后 24 小时内的记录。','']
    (PROJECT/'stage-10/extraction_report.md').write_text('\n'.join(report),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--db',choices=('mimic','eicu','all'),required=True)
    p.add_argument('--stage',type=int,default=7)
    a=p.parse_args()
    try:
        if a.stage==7:
            finalize(a.db)
        else:
            for name in (('mimic','eicu') if a.db=='all' else (a.db,)):
                structural_checks(name,stages=tuple(range(2,a.stage+1)))
    except Exception as exc:
        import traceback
        print('[检查停止] '+type(exc).__name__,flush=True)
        for frame in traceback.extract_tb(exc.__traceback__):
            print('  code '+Path(frame.filename).name+':'+str(frame.lineno)+' '+frame.name,flush=True)
        raise SystemExit(1)
