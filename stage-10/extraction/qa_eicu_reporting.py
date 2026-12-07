import json
import time
from pathlib import Path

import duckdb

from runtime import WORK, SOURCE_PATHS, qs, safe_count
from specs import load_specs


def run():
    started = time.monotonic()
    specs = load_specs()
    con = duckdb.connect(str(WORK / 'eicu.duckdb'), read_only=True)
    try:
        con.execute('SET temp_directory=' + qs(WORK / 'qa_eicu_report_temp'))
        con.execute("SET memory_limit='4GB'")
        con.execute('SET threads=2')
        con.execute('ATTACH ' + qs(SOURCE_PATHS['eicu']) + ' AS src (READ_ONLY)')
        specs.register_mappings(con)

        variables = [c for c in specs.columns('state_hourly')
                     if c.rule_section == '4.2' and c.name.startswith('gcs')
                     and c.kind == 'value']
        names = ','.join(qs(c.name) for c in variables)
        valid = ' OR '.join('(variable=' + qs(c.name) + ' AND ' +
                            c.range_sql('try_cast(raw_value AS DOUBLE)') + ')'
                            for c in variables)
        con.execute('''CREATE TEMP TABLE qa_gcs_dictionary AS
            SELECT d.variable,x.nursingchartcelltypevallabel AS label,
                x.nursingchartcelltypevalname AS value_name,
                x.nursingchartvalue AS raw_value,v.label IS NOT NULL AS mapped,
                count(*) AS records,count(DISTINCT c.stay_id) AS stays
            FROM src.eicu.nursecharting x JOIN map_eicu_items d
              ON d."table"='nursecharting'
                AND d.label=x.nursingchartcelltypevallabel
                AND d.value_name=x.nursingchartcelltypevalname
                AND d.variable IN (''' + names + ''')
            JOIN coh c ON c.stay_id=x.patientunitstayid
            LEFT JOIN map_eicu_gcs_values v
              ON v.label=x.nursingchartcelltypevallabel
                AND v.value_name=x.nursingchartcelltypevalname
                AND v.value=x.nursingchartvalue
            WHERE x.nursingchartoffset>=0 AND x.nursingchartoffset<c.end_m
            GROUP BY d.variable,x.nursingchartcelltypevallabel,
                x.nursingchartcelltypevalname,x.nursingchartvalue,
                v.label IS NOT NULL''')
        gcs = con.execute('''SELECT sum(records),
                sum(records) FILTER(WHERE mapped),
                sum(records) FILTER(WHERE NOT mapped),
                coalesce(sum(records) FILTER(WHERE NOT mapped AND (''' + valid + ''')),0),
                coalesce(sum(records) FILTER(WHERE NOT mapped
                    AND try_cast(raw_value AS DOUBLE) IS NOT NULL
                    AND NOT (''' + valid + ''')),0),
                coalesce(sum(records) FILTER(WHERE NOT mapped
                    AND try_cast(raw_value AS DOUBLE) IS NULL),0)
            FROM qa_gcs_dictionary''').fetchone()
        cur = con.execute('''SELECT variable,label,value_name,raw_value,records,stays
            FROM qa_gcs_dictionary WHERE NOT mapped AND stays>=10
            ORDER BY records DESC,variable,label,value_name,raw_value''')
        columns = [x[0] for x in cur.description]
        safe_values = [dict(zip(columns, row)) for row in cur.fetchall()]

        route = con.execute('''SELECT count(*) AS selected_med_records,
                count(*) FILTER(WHERE r.routeadmin_lower_trimmed IS NULL)
                    AS unmatched_route_records,
                count(DISTINCT c.stay_id) FILTER(WHERE r.routeadmin_lower_trimmed IS NULL)
                    AS unmatched_route_stays,
                count(*) FILTER(WHERE r.routeadmin_lower_trimmed IS NULL
                    AND lower(trim(coalesce(x.routeadmin,'')))='')
                    AS unmatched_blank_route_records,
                count(*) FILTER(WHERE r.routeadmin_lower_trimmed IS NULL
                    AND x.drugordercancelled IS NOT DISTINCT FROM TRUE)
                    AS unmatched_cancelled_records,
                count(*) FILTER(WHERE r.routeadmin_lower_trimmed IS NULL
                    AND x.prn IS NOT DISTINCT FROM TRUE)
                    AS unmatched_prn_records
            FROM coh c JOIN src.eicu.medication x ON x.patientunitstayid=c.stay_id
            LEFT JOIN map_eicu_medication_names n ON n.drugname_lower=lower(x.drugname)
            LEFT JOIN map_eicu_medication_hicl h
              ON try_cast(h.drughiclseqno AS BIGINT)=x.drughiclseqno
            LEFT JOIN map_eicu_routes r
              ON r.routeadmin_lower_trimmed=lower(trim(coalesce(x.routeadmin,'')))
            WHERE nullif(x.drugstartoffset,0)>=0
                AND nullif(x.drugstartoffset,0)<c.end_min
                AND (n.drugname_lower IS NOT NULL OR h.drughiclseqno IS NOT NULL)
            ''').fetchone()
        result = dict(
            db='eicu', source_database_opened_read_only=True, patient_rows_fetched=False,
            gcs=dict(zip(('total_records', 'matched_records', 'unmatched_records',
                          'unmapped_in_range_numeric_records',
                          'unmapped_out_of_range_numeric_records',
                          'unmapped_nonnumeric_records'), map(safe_count, gcs))),
            gcs_no_in_range_numeric_value_unmapped=gcs[3] == 0,
            gcs_unmatched_values_with_at_least_10_stays=safe_values,
            routes=dict(zip(('selected_med_records', 'unmatched_route_records',
                             'unmatched_route_stays', 'unmatched_blank_route_records',
                             'unmatched_cancelled_records', 'unmatched_prn_records'),
                            map(safe_count, route))),
            route_unmatched_all_blank=route[1] == route[3],
            route_unmatched_all_cancelled=route[1] == route[4],
            elapsed_seconds=round(time.monotonic() - started, 3),
        )
        (WORK / 'eicu_reporting_mapping_diagnosis.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result
    finally:
        con.close()


if __name__ == '__main__':
    try:
        print(json.dumps(run(), ensure_ascii=False, indent=2))
    except Exception as exc:
        import traceback
        print(type(exc).__name__)
        print([(Path(frame.filename).name, frame.lineno)
               for frame in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
