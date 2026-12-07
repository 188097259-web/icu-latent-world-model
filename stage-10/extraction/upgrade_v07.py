import json
from datetime import datetime
from zoneinfo import ZoneInfo

from runtime import DATA_ROOT, WORK, Reporter, connect, export_table, qi, qs, register_mappings
from specs import load_specs
from versioning import ARCHIVE, archive_v06, ensure_v07_manifest


def rebuild_affected(dbs=('mimic','eicu')):
    archive_v06()
    ensure_v07_manifest()
    specs=load_specs()
    for db in dbs:
        con=connect(db)
        reporter=Reporter()
        try:
            register_mappings(con,specs)
            if db=='mimic':
                import cohort
                cohort._mimic_static_measurements(con,specs,reporter)
                old=qs(ARCHIVE/db/'static.parquet')
                select=[]
                for col in specs.columns('static'):
                    source='w.' if col.name in ('weight_kg','weight_h') else 'h.' if col.name=='height_cm' else 'o.'
                    select.append(source+qi(col.name)+' AS '+qi(col.name))
                con.execute('CREATE OR REPLACE TABLE static AS SELECT '+','.join(select)+
                            ' FROM read_parquet('+old+') o LEFT JOIN _c_m_weight w USING(stay_id)'+
                            ' LEFT JOIN _c_m_height h USING(stay_id)')
                reporter.table(con,'static','v0.7 MIMIC静态合并后')
                cohort._audit_stats(con,db,specs)
                export_table(con,specs,db,'static')
            from vent_settings import build
            setting=build(con,db,specs,reporter)
            old_columns=specs.column_names('action_hourly')[:35]
            new_columns=specs.column_names('action_hourly')[35:]
            selection=','.join('o.'+qi(x) for x in old_columns)+','+','.join('v.'+qi(x) for x in new_columns)
            con.execute('CREATE OR REPLACE TABLE action_hourly AS SELECT '+selection+
                        ' FROM read_parquet('+qs(ARCHIVE/db/'action_hourly.parquet')+') o'+
                        ' LEFT JOIN '+qi(setting)+' v USING(stay_id,hour)')
            reporter.table(con,'action_hourly','v0.7 治疗小时表合并后')
            export_table(con,specs,db,'action_hourly')
        finally:
            con.close()


def run_upgrade(db='all'):
    from run import gate,stage1,mark
    gate('7')
    if db!='all':
        raise ValueError('The approved two-database upgrade must run with --db all')
    archive_v06(); ensure_v07_manifest()
    stage1()
    mark('v0.7','running',started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat())
    rebuild_affected()
    from v07_validation import validate
    validate()
    from legacy_references import recheck
    recheck()
    import checks
    checks.finalize('all',upgrade=True)
    mark('v0.7','passed',version='v0.7',legacy_references=179,new_references=18)
