import json
import time
from pathlib import Path

import duckdb

from runtime import WORK, qs, safe_count
from specs import load_specs


def run():
    started=time.monotonic()
    specs=load_specs()
    con=duckdb.connect(str(WORK/'mimic.duckdb'),read_only=True)
    try:
        con.execute('SET temp_directory='+qs(WORK/'qa_mimic_report_temp'))
        con.execute("SET memory_limit='4GB'")
        con.execute('SET threads=2')
        specs.register_mappings(con)
        lab_variables=','.join(qs(c.name) for c in specs.columns('lab_hourly_avail') if c.kind=='value')
        labs=con.execute('''SELECT count(*) AS total_records,
            count(*) FILTER(WHERE x.key_matched) AS matched_records,
            count(*) FILTER(WHERE NOT x.key_matched) AS unmatched_records,
            count(*) FILTER(WHERE NOT x.key_matched AND m.itemid IS NULL) AS absent_from_target_item_map,
            count(*) FILTER(WHERE NOT x.key_matched AND m.itemid IS NOT NULL
              AND m.variable NOT IN ('''+lab_variables+''')) AS mapped_outside_23_labs,
            count(*) FILTER(WHERE NOT x.key_matched AND m.variable IN ('''+lab_variables+''')) AS approved_lab_key_missed
            FROM lab_raw x LEFT JOIN map_mimic_items m
              ON m."table"='labevents' AND m.itemid=x.source
            WHERE x.mapping_source='labevents' AND x.draw_min>=0''').fetchone()
        drug=con.execute('''SELECT count(*) AS total_records,
            count(*) FILTER(WHERE m.itemid IS NOT NULL) AS matched_records,
            count(*) FILTER(WHERE m.itemid IS NULL) AS unmatched_records,
            count(*) FILTER(WHERE m.itemid IS NULL AND (f.itemid IS NOT NULL OR a.itemid IS NOT NULL))
              AS outside_drug_map_but_fluid_or_abx_map,
            count(*) FILTER(WHERE m.itemid IS NULL AND f.itemid IS NULL AND a.itemid IS NULL)
              AS outside_all_three_input_maps,
            count(*) FILTER(WHERE m.itemid IS NULL AND i.itemid IN
              (SELECT CAST(itemid AS INTEGER) FROM map_mimic_items WHERE "table"='inputevents'))
              AS approved_input_key_missed
            FROM input_raw i LEFT JOIN map_mimic_items m
              ON m."table"='inputevents' AND CAST(m.itemid AS INTEGER)=i.itemid
            LEFT JOIN map_mimic_fluid_items f ON CAST(f.itemid AS INTEGER)=i.itemid
              AND f.ordercategoryname=i.ordercategoryname AND f.amountuom_lower=lower(i.amountuom)
            LEFT JOIN map_mimic_abx_items a ON CAST(a.itemid AS INTEGER)=i.itemid
            WHERE i.start_min>=0''').fetchone()
        counts=con.execute('''SELECT count(*) AS final_stays,
              count(*) FILTER(WHERE s.input_reliable=1) AS final_input_reliable_stays,
              count(*) FILTER(WHERE i.stay_id IS NOT NULL OR p.stay_id IS NOT NULL) AS old_either_source_reliable_stays
            FROM static s LEFT JOIN _c_m_input i USING(stay_id) LEFT JOIN _c_m_proc p USING(stay_id)''').fetchone()
        blood=con.execute('SELECT count(DISTINCT stay_id) FROM action_hourly WHERE blood_on=1').fetchone()[0]
        result=dict(db='mimic',source_database_opened=False,patient_rows_fetched=False,
            lab_mapping=dict(zip(('total_records','matched_records','unmatched_records','absent_from_target_item_map',
                                   'mapped_outside_23_labs','approved_lab_key_missed'),map(safe_count,labs))),
            input_mapping=dict(zip(('total_records','matched_records','unmatched_records','outside_drug_map_but_fluid_or_abx_map',
                                     'outside_all_three_input_maps','approved_input_key_missed'),map(safe_count,drug))),
            no_approved_lab_key_missed=labs[5]==0,no_approved_input_key_missed=drug[5]==0,
            lab_unmatched_partition_complete=labs[2]==labs[3]+labs[4],
            input_unmatched_partition_complete=drug[2]==drug[3]+drug[4],
            blood_denominator=dict(final_stays=safe_count(counts[0]),
                final_input_reliable_stays=safe_count(counts[1]),
                old_either_source_reliable_stays=safe_count(counts[2]),
                final_blood_stays=safe_count(blood),
                final_pct_all_stays=100.0*blood/counts[0],
                same_numerator_pct_old_reliable=100.0*blood/counts[2],
                same_numerator_pct_final_reliable=100.0*blood/counts[1],
                explanation='固定本次输血分子，仅换分母；不是对早期完整提取的逐条重跑'),
            elapsed_seconds=round(time.monotonic()-started,3))
        result['lab_mapping']['matched_pct']=100.0*labs[1]/labs[0]
        result['input_mapping']['matched_pct']=100.0*drug[1]/drug[0]
        (WORK/'mimic_reporting_denominators.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
    finally:
        con.close()


if __name__=='__main__':
    try:
        print(json.dumps(run(),ensure_ascii=False,indent=2))
    except Exception as exc:
        import traceback
        print(type(exc).__name__)
        print([(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(exc.__traceback__)])
        raise SystemExit(1)
