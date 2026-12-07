import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True

import duckdb
from runtime import DATA_ROOT, WORK, qi, qs, safe_count
from specs import load_specs


def diagnose(db, max_seconds=7200):
    started = time.monotonic()
    scratch = WORK / ('temp_lab_median_diagnosis_' + db)
    scratch.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WORK / (db + '.duckdb')), read_only=True,
                         config={'temp_directory': str(scratch),
                                 'memory_limit': '6GB', 'threads': 4})
    timer = threading.Timer(max_seconds, con.interrupt)
    timer.daemon = True
    timer.start()
    report = {'db': db, 'input': 'local lab_candidates and exported Parquet',
              'source_database_opened': False,
              'unit_definition': 'cells = stay/hour/laboratory-variable cells; stays = distinct ICU stays, not people',
              'hourly_tables': {}}
    try:
        con.execute('''CREATE TEMP TABLE diag_eligible AS
          SELECT * FROM lab_candidates WHERE value IS NOT NULL AND draw_min>=0
            AND (variable NOT IN ('ph','pao2','paco2','be') OR arterial IS DISTINCT FROM 0)''')
        con.execute('''CREATE TEMP TABLE diag_first_availability AS
          SELECT stay_id,variable,source_rank,draw_min,min(avail_min) AS avail_min
          FROM diag_eligible GROUP BY stay_id,variable,source_rank,draw_min''')
        con.execute('''CREATE TEMP TABLE diag_tied_medians AS
          SELECT e.stay_id,e.variable,e.source_rank,e.draw_min,f.avail_min,
                 median(e.value) AS value,count(*) AS tied_records,
                 count(DISTINCT e.value) AS distinct_tied_values
          FROM diag_eligible e JOIN diag_first_availability f
            ON e.stay_id=f.stay_id AND e.variable=f.variable
            AND e.source_rank=f.source_rank AND e.draw_min=f.draw_min
            AND e.avail_min IS NOT DISTINCT FROM f.avail_min
          GROUP BY e.stay_id,e.variable,e.source_rank,e.draw_min,f.avail_min''')
        con.execute('CREATE TEMP VIEW diag_export_events AS SELECT * FROM read_parquet(' +
                    qs(DATA_ROOT / db / 'lab_events.parquet') + ')')
        names = [c.name for c in load_specs().columns('lab_hourly_avail') if c.kind == 'value']
        for table, clock in [('state_hourly', 'draw_min'), ('lab_hourly_avail', 'avail_min')]:
            con.execute('CREATE OR REPLACE TEMP VIEW diag_hourly AS SELECT * FROM read_parquet(' +
                        qs(DATA_ROOT / db / (table + '.parquet')) + ')')
            long_sql = ' UNION ALL '.join(
                'SELECT stay_id,hour,' + qs(v) + ' AS variable,' + qi(v) +
                ' AS value FROM diag_hourly WHERE ' + qi(v) + ' IS NOT NULL' for v in names)
            con.execute('CREATE OR REPLACE TEMP TABLE diag_actual AS ' + long_sql)
            con.execute(f'''CREATE OR REPLACE TEMP TABLE diag_original_mismatch AS
              WITH originals AS (SELECT DISTINCT stay_id,variable,
                    CAST(floor({clock}/60.0) AS SMALLINT) AS hour,value
                    FROM diag_export_events WHERE {clock}>=0 AND draw_min>=0)
              SELECT h.* FROM diag_actual h ANTI JOIN originals e
              USING(stay_id,hour,variable,value)''')
            con.execute(f'''CREATE OR REPLACE TEMP TABLE diag_expected AS
              SELECT m.stay_id,g.hour,m.variable,CAST(m.value AS FLOAT) AS value,
                     m.tied_records,m.distinct_tied_values,m.source_rank,m.draw_min,m.avail_min
              FROM diag_tied_medians m JOIN grid g
                ON m.stay_id=g.stay_id AND floor(m.{clock}/60.0)=g.hour
                AND m.{clock}>=g.start_min AND m.{clock}<g.end_min
              QUALIFY row_number() OVER(PARTITION BY m.stay_id,g.hour,m.variable
                ORDER BY m.source_rank,m.draw_min DESC,m.avail_min ASC NULLS LAST)=1''')
            total_cells = con.execute('SELECT count(*) FROM diag_actual').fetchone()[0]
            mismatch_cells, mismatch_stays = con.execute(
                'SELECT count(*),count(DISTINCT stay_id) FROM diag_original_mismatch').fetchone()
            reconstruction_errors = con.execute('''SELECT count(*)
              FROM diag_actual a FULL JOIN diag_expected e USING(stay_id,hour,variable)
              WHERE a.stay_id IS NULL OR e.stay_id IS NULL OR a.value IS DISTINCT FROM e.value''').fetchone()[0]
            explained, unsupported = con.execute('''SELECT
              count(*) FILTER(WHERE e.value IS NOT DISTINCT FROM a.value
                AND e.tied_records>=2 AND e.distinct_tied_values>=2),
              count(*) FILTER(WHERE e.stay_id IS NULL OR e.value IS DISTINCT FROM a.value
                OR e.tied_records<2 OR e.distinct_tied_values<2)
              FROM diag_original_mismatch a LEFT JOIN diag_expected e USING(stay_id,hour,variable)''').fetchone()
            member_hits = con.execute('''SELECT count(*) FROM (
              SELECT a.stay_id,a.hour,a.variable FROM diag_original_mismatch a
              JOIN diag_expected e USING(stay_id,hour,variable)
              JOIN diag_eligible raw ON raw.stay_id=e.stay_id AND raw.variable=e.variable
                AND raw.source_rank=e.source_rank AND raw.draw_min=e.draw_min
                AND raw.avail_min IS NOT DISTINCT FROM e.avail_min
                AND CAST(raw.value AS FLOAT)=a.value
              GROUP BY a.stay_id,a.hour,a.variable)''').fetchone()[0]
            safe = dict(total_nonnull_cells=safe_count(total_cells),
                        original_row_mismatch_cells=safe_count(mismatch_cells),
                        original_row_mismatch_stays=safe_count(mismatch_stays),
                        independently_reconstructed_disagreement_cells=safe_count(reconstruction_errors),
                        tied_median_explained_cells=safe_count(explained),
                        unexplained_mismatch_cells=safe_count(unsupported),
                        mismatch_cells_with_equal_tied_original_value=safe_count(member_hits),
                        all_hourly_cells_match_independent_reconstruction=reconstruction_errors == 0,
                        every_original_row_mismatch_explained_by_tied_median=(
                            mismatch_cells == explained and unsupported == 0 and member_hits == 0))
            report['hourly_tables'][table] = safe
            print('[化验中位数诊断] ' + json.dumps({'db': db, 'table': table, **safe}, ensure_ascii=False), flush=True)
        report['elapsed_seconds'] = round(time.monotonic() - started, 3)
        report['passed'] = all(v['all_hourly_cells_match_independent_reconstruction'] and
                              v['every_original_row_mismatch_explained_by_tied_median']
                              for v in report['hourly_tables'].values())
        path = WORK / ('lab_median_diagnosis_' + db + '.json')
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return report
    finally:
        timer.cancel()
        con.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', choices=('mimic', 'eicu', 'all'), default='all')
    args = parser.parse_args()
    reports = [diagnose(db) for db in (('mimic','eicu') if args.db == 'all' else (args.db,))]
    return 0 if all(r['passed'] for r in reports) else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('[诊断停止] ' + type(exc).__name__, flush=True)
        sys.exit(2)
