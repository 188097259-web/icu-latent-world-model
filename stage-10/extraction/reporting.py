import json
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import duckdb

from runtime import DATA_ROOT, PROJECT, WORK, environment, qi, qs, safe_count
from specs import load_specs


QUALITY_TABLES = (
    'cohort_range_stats', 'cohort_mapping_stats', 'state_range_stats',
    'state_mapping_stats', 'lab_range_stats', 'lab_mapping_stats',
    'action_range_stats', 'action_mapping_stats', 'action_infusion_stats',
    'v07_vent_range_stats', 'v07_vent_mapping_stats',
)

EARLY_SELECTORS = (
    ('temp', '至少有一次体温', 'state_hourly', 'temp IS NOT NULL', False),
    ('gcs', '至少有一次 GCS', 'state_hourly', 'gcs IS NOT NULL', False),
    ('rass', '至少有一次 RASS', 'state_hourly', 'rass IS NOT NULL', False),
    ('vent', '有创通气过', 'action_hourly', 'vent_on=1', False),
    ('rrt', '做过肾替代', 'action_hourly', 'rrt_on=1', False),
    ('norepi', '用过去甲肾上腺素', 'action_hourly', 'norepi_on=1', True),
    ('sedative', '镇静药 / 阿片类 / 肌松药', 'action_hourly', 'sedative_on=1', True),
    ('opioid', '镇静药 / 阿片类 / 肌松药', 'action_hourly', 'opioid_on=1', True),
    ('nmb', '镇静药 / 阿片类 / 肌松药', 'action_hourly', 'nmb_on=1', True),
    ('blood', '输过血', 'action_hourly', 'blood_on=1', False),
    ('care', '有治疗限制', 'action_hourly', 'care_limit>=1', False),
    ('sparse', 'vent_sparse_only', 'outcome', 'vent_sparse_only=1', False),
)

EARLY_EXPLANATIONS = {
    'temp': {
        'mimic': 'a2 对华氏条目统一作华氏换算；最终先按规格识别摄氏/华氏混记区间，再换算、过滤，并使用最终观察终点。',
        'eicu': 'a3 分别统计监护和护理来源，华氏护理条目统一作华氏换算；最终合并批准来源，并先按规格识别摄氏/华氏混记区间。',
    },
    'gcs': {
        'mimic': 'a2 分项统计眼、言语、运动评分的有记录住院；最终总分须由同一时刻的合格分项组合。单个分项有值不保证最终总分有值。',
        'eicu': 'a3 分别统计 GCS Total、Eyes、Verbal、Motor 和另一总分条目；最终按同次评分、总分/分项及不可测标记规则生成单一 gcs。',
    },
    'rass': {
        'mimic': 'a2 和最终代码均使用批准的 RASS 条目及范围。最终使用死亡截断后的观察终点；仅凭现有审计无法确认该差值由何种规则造成。',
        'eicu': 'a3 单独统计 Sedation Score 的范围内记录，未在该覆盖统计中连接同刻量表名称；最终对此类评分要求同刻量表为 RASS。独立 RASS 条目按批准映射接受，不要求另有量表名称行。',
    },
    'vent': {
        'mimic': 'a7 的通气原型连接相邻床旁证据，a4 另行比较床旁与操作记录；最终按批准映射结合床旁向后延续和可靠的 procedureevents 区间。尚未量化哪一部分影响本次住院比例。',
        'eicu': 'a7 同时查看密集记录、治疗记录和照护计划的多种组合；最终每小时通气只依赖批准的密集证据及向后延续，稀疏证据另存 vent_sparse_only。不能仅凭 a7 的多个原型组合确定本次差值来源。',
    },
    'rrt': {
        'mimic': 'a7 按指定床旁项目或操作区间是否有任意证据统计；最终由批准映射、proc_reliable 和有效区间生成小时状态，并使用最终观察终点。',
        'eicu': 'a7 以 treatmentstring 前缀及 Dialysis 路径前缀选记录；最终按批准映射精确匹配 treatmentstring/cellpath，再生成小时状态。这里不将 rrt_on 解释为已区分急性治疗与长期透析。',
    },
    'norepi': {'mimic': 'a4/a7 以 inputevents 或 procedureevents 任一有记录为可靠；最终 input_reliable 由输入记录及年份规则决定。a4 的项目覆盖统计含该项目任意记录，最终去甲肾上腺素在用状态要求 Continuous Med。最终还执行区间、记录截断和观察终点规则。'},
    'sedative': {'mimic': 'a7 与最终均要求 Continuous Med。a7 可靠分母是 inputevents 或 procedureevents 任一有记录；最终分母为 input_reliable=1，并执行最终区间、记录截断及观察终点规则。'},
    'opioid': {'mimic': 'a7 与最终均要求 Continuous Med。a7 可靠分母是 inputevents 或 procedureevents 任一有记录；最终分母为 input_reliable=1，并执行最终区间、记录截断及观察终点规则。'},
    'nmb': {'mimic': 'a7 与最终均要求 Continuous Med。a7 可靠分母是 inputevents 或 procedureevents 任一有记录；最终分母为 input_reliable=1，并执行最终区间、记录截断及观察终点规则。'},
    'blood': {
        'mimic': 'a7 的输血原型以可靠住院为分母，接受指定血制品项目的任意输入行；本对照按验收 E 的文字采用全体最终人群分母。最终仍按批准的“任意输入行”映射识别输血，另执行最终区间、记录截断及观察终点规则。',
        'eicu': 'a7 用血制品名称/治疗文字的正则匹配并按任意出入量行统计；最终按批准映射匹配，出入量血制品证据要求量 >0，治疗输血证据按映射接受。',
    },
    'care': {'eicu': 'a5 将 Full therapy 记 0、Comfort measures only 记 2，其余 Care Limitation 文字一概记 1；最终只接受批准映射中的分级，并按已知时刻生成累计治疗限制。'},
    'sparse': {'eicu': '验收 E 给的是约数；最终按批准的稀疏与密集证据集合定义 vent_sparse_only。这里将参考次数除以最终人群以应用 3 个百分点阈值，不改变原参考次数；尚未将早期约数逐项复算。'},
}


def _percentage(numerator, denominator):
    if not denominator or numerator is None or numerator < 10:
        return None
    return 100.0 * numerator / denominator


def _early_explanation(key, db):
    confirmed = EARLY_EXPLANATIONS.get(key, {}).get(db)
    if not confirmed:
        return '尚无核实到的规则差异可以解释此偏差，需要另行按相同口径分解。'
    return confirmed + '上述已核实的口径差异可能影响比例；其对本次差值的贡献尚未定量验证，不能据此认定偏差已完全解释。'


def _read_lab_median_diagnosis(db):
    path = WORK / ('lab_median_diagnosis_'+db+'.json')
    if not path.exists():
        return {'available': False}
    raw = json.loads(path.read_text(encoding='utf-8'))
    if raw.get('db') != db:
        raise ValueError('LaboratoryMedianDiagnosisDatabaseMismatch')
    count_keys = ('total_nonnull_cells', 'original_row_mismatch_cells',
                  'original_row_mismatch_stays', 'tied_median_explained_cells',
                  'independently_reconstructed_disagreement_cells',
                  'unexplained_mismatch_cells')
    boolean_keys = ('all_hourly_cells_match_independent_reconstruction',
                    'every_original_row_mismatch_explained_by_tied_median')
    selected = {}
    for table in ('state_hourly', 'lab_hourly_avail'):
        evidence = raw.get('hourly_tables', {}).get(table, {})
        selected[table] = {}
        for key in count_keys:
            value = evidence.get(key)
            if value is not None and value != '<10' and not isinstance(value, (int, float)):
                raise ValueError('LaboratoryMedianDiagnosisNonAggregateValue')
            selected[table][key] = safe_count(value) if isinstance(value, (int, float)) else value
        for key in boolean_keys:
            value = evidence.get(key)
            selected[table][key] = value if isinstance(value, bool) else None
    return dict(available=True, source=path.name, hourly_tables=selected,
                passed=raw.get('passed') is True,
                source_database_opened=raw.get('source_database_opened'))


def _read_v07_validation(db):
    paths=[p for p in (WORK/'v07_validation_all.json',WORK/('v07_validation_'+db+'.json')) if p.exists()]
    for path in sorted(paths,key=lambda p:p.stat().st_mtime_ns,reverse=True):
        raw=json.loads(path.read_text(encoding='utf-8'))
        details=raw.get('summary',{}).get('databases',{}).get(db)
        if raw.get('spec_version')!='v0.7':
            continue
        return dict(source=path.name,passed=raw.get('passed') is True and details is not None,
                    references=[r for r in raw.get('references',[]) if r.get('db')==db],
                    records=[r for r in raw.get('records',[]) if r.get('db') in (db,'all')],
                    summary=details or {},input_sha256=raw.get('summary',{}).get('input_sha256',{}))
    return dict(passed=False,references=[],records=[],summary={})


def _anthropometry_comparison_from_validation(validation,total):
    comparison=validation.get('summary',{}).get('static_coverage_comparison',{})
    if not comparison:
        return {'archive_available':False}
    result={'archive_available':True}
    for version in ('v0.6','v0.7'):
        source=comparison.get(version,{})
        result[version]={'stays':safe_count(total)}
        for field in ('weight_kg_nonnull','weight_h_negative','height_cm_nonnull'):
            count=source.get(field+'_stays')
            result[version][field]=safe_count(count) if isinstance(count,(int,float)) else count
            result[version][field+'_pct']=_percentage(count,total) if isinstance(count,(int,float)) else None
    return result


def _safe_stat_row(row):
    out = {}
    for key, value in row.items():
        count_field = any(x in key for x in
                          ('records', 'hours', 'stays', 'count', 'rows', 'matched',
                           'total', 'valid', 'excluded', 'numeric'))
        out[key] = safe_count(value) if count_field and not ('pct' in key or 'percent' in key) and isinstance(value, (int, float)) else value
    return out


def _aggregate_rows(con, sql):
    cur = con.execute(sql)
    names = [column[0] for column in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def _early_reference_rows():
    text = (PROJECT / 'spec/acceptance.md').read_text(encoding='utf-8')
    section = text.split('## E.', 1)[1].split('## F.', 1)[0]
    rows = []
    for line in section.splitlines():
        if not line.startswith('|'):
            continue
        cells = [x.strip() for x in line.strip('|').split('|')]
        if len(cells) == 3 and cells[0] != '指标' and not cells[0].startswith('---'):
            rows.append(dict(label=cells[0], mimic=cells[1], eicu=cells[2]))
    if len(rows) != 10:
        raise ValueError('AcceptanceEarlyAuditTableChanged')
    return rows


def _reference_for(key, label, db, rows):
    matching = [r for r in rows if label in r['label']]
    if len(matching) != 1:
        raise ValueError('EarlyAuditSelectorDoesNotMatchAcceptance')
    row = matching[0]
    reference = row[db]
    if key in ('sedative', 'opioid', 'nmb') and reference != '—':
        reference = reference.split('/')[('sedative', 'opioid', 'nmb').index(key)].strip()
    return row['label'], reference


def _compare_early(key, reference, count, total):
    if reference == '—':
        return None, None, None
    values = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', reference.replace(',', ''))]
    if not values:
        raise ValueError('EarlyAuditReferenceNotNumeric')
    if key == 'sparse':
        bounds = [100.0 * values[0] / total] if total else []
    else:
        bounds = values
    actual_pct = _percentage(count, total)
    if not bounds or actual_pct is None:
        return actual_pct, None, None
    low, high = min(bounds), max(bounds)
    delta = actual_pct-low if actual_pct<low else actual_pct-high if actual_pct>high else 0.0
    return actual_pct, delta, abs(delta) > 3.0


def _source_tables(db):
    schema = '(?:mimiciv_icu|mimiciv_hosp)' if db == 'mimic' else 'eicu'
    names = set()
    for filename in ('cohort.py', 'state.py', 'labs.py', 'actions_'+db+'.py','vent_settings.py'):
        source = (PROJECT / 'stage-10/extraction' / filename).read_text(encoding='utf-8')
        names.update(re.findall(r'src\.('+schema+r'\.[A-Za-z_][A-Za-z_0-9]*)', source))
    specs = load_specs()
    mapping = specs.mapping(db+'_items')
    dynamic = {'chartevents', 'outputevents'} if db=='mimic' else {'vitalperiodic', 'vitalaperiodic'}
    prefix = 'mimiciv_icu.' if db=='mimic' else 'eicu.'
    names.update(prefix+row['table'] for row in mapping if row['table'] in dynamic)
    return sorted(names)


def collect_additional(db):
    if db not in ('mimic', 'eicu'):
        raise ValueError('UnknownReportingDatabase')
    result = dict(db=db, collected_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  early_audit=[], quality={}, hospital_lab_medians={},
                  lab_event_quartiles=[], hospital_rules={}, hospital_items=[],
                  infusion_units=[], infusion_timeout=[], source_tables=_source_tables(db),
                  lab_median_diagnosis=_read_lab_median_diagnosis(db),
                  mapping_denominator_diagnosis={},
                  mapping_value_diagnosis={},
                  v07_validation=_read_v07_validation(db),anthropometry_comparison={},
                  environment=environment(), run_metadata={})
    con = duckdb.connect(str(WORK / (db+'.duckdb')), read_only=True)
    try:
        con.execute('SET temp_directory='+qs(WORK / ('report_temp_'+db)))
        con.execute("SET memory_limit='8GB'")
        con.execute('SET threads=4')
        available = {r[0] for r in con.execute('SHOW TABLES').fetchall()}
        specs = load_specs()
        for table in specs.tables:
            if specs.columns(table, db):
                con.execute('CREATE TEMP VIEW '+qi('report_'+table)+' AS SELECT * FROM read_parquet('
                            +qs(DATA_ROOT/db/(table+'.parquet'))+')')
        total, reliable = con.execute('SELECT count(*),count(*) FILTER(WHERE input_reliable=1) FROM report_static').fetchone()
        if db=='mimic':
            result['anthropometry_comparison']=_anthropometry_comparison_from_validation(result['v07_validation'],total)
        refs = _early_reference_rows()
        for table in ('state_hourly', 'action_hourly', 'outcome'):
            selectors = [x for x in EARLY_SELECTORS if x[2]==table]
            expressions = []
            for key, label, _, condition, reliability in selectors:
                gate = ' AND s.input_reliable=1' if db=='mimic' and reliability else ''
                expressions.append('count(DISTINCT t.stay_id) FILTER(WHERE ('+condition+')'+gate+')')
            counts = con.execute('SELECT '+','.join(expressions)+' FROM report_'+table+
                                 ' t JOIN report_static s USING(stay_id)').fetchone()
            for selector, count in zip(selectors, counts):
                key, label, _, condition, reliability = selector
                full_label, reference = _reference_for(key, label, db, refs)
                if reference == '—':
                    continue
                denominator = reliable if db=='mimic' and reliability else total
                pct, delta, exceeds = _compare_early(key, reference, count, denominator)
                result['early_audit'].append(dict(
                    key=key, label=full_label if key not in ('sedative','opioid','nmb') else
                    dict(sedative='镇静药持续泵入',opioid='阿片类持续泵入',nmb='肌松药持续泵入')[key],
                    reference=reference, stays=safe_count(count), denominator=safe_count(denominator),
                    denominator_name='input_reliable=1 的住院' if db=='mimic' and reliability else '全部最终人群',
                    actual_pct=pct, delta_pp=delta, exceeds_3pp=exceeds,
                    explanation=_early_explanation(key, db),
                    explanation_status='只陈述已核实的代码口径；差值归因尚未定量验证'))
        for table in QUALITY_TABLES:
            if table in available:
                rows = _aggregate_rows(con, 'SELECT * FROM '+qi(table))
                result['quality'][table] = [_safe_stat_row(row) for row in rows]
        denominator_qa=WORK/(db+'_reporting_denominators.json')
        if db=='mimic' and denominator_qa.exists():
            diagnostic=json.loads(denominator_qa.read_text(encoding='utf-8'))
            if diagnostic.get('db')!=db or diagnostic.get('patient_rows_fetched') is not False:
                raise ValueError('InvalidReportingDenominatorDiagnosis')
            result['mapping_denominator_diagnosis']=diagnostic
        value_qa=WORK/'eicu_reporting_mapping_diagnosis.json'
        if db=='eicu' and value_qa.exists():
            diagnostic=json.loads(value_qa.read_text(encoding='utf-8'))
            if diagnostic.get('db')!='eicu' or diagnostic.get('patient_rows_fetched') is not False:
                raise ValueError('InvalidReportingValueDiagnosis')
            result['mapping_value_diagnosis']=diagnostic
        rows = _aggregate_rows(con, '''SELECT variable,count(*) AS records,
            count(DISTINCT stay_id) AS stays,quantile_cont(value,[0.25,0.5,0.75]) AS quartiles
            FROM report_lab_events GROUP BY variable ORDER BY variable''')
        for row in rows:
            if row['stays']<10:
                row['quartiles']=None
            result['lab_event_quartiles'].append(_safe_stat_row(row))
        if db=='eicu':
            _collect_eicu(con, result, available)
        path = DATA_ROOT / db / 'meta.json'
        if path.exists():
            meta = json.loads(path.read_text(encoding='utf-8'))
            result['run_metadata'] = {key:meta[key] for key in
                ('started_at','ended_at','selfcheck_scope','acceptance','repeat_byte_identical',
                 'truncation_test_stays','configuration','spec_version') if key in meta}
        return result
    finally:
        con.close()


def _collect_eicu(con, result, available):
    for required in ('lab_raw','hospital_ica_units','hospital_lab_names',
                     'action_infusion_unit_stats','action_infusion_timeout_stats'):
        if required not in available:
            raise ValueError('MissingFinalReportingAggregate_'+required)
    result['hospital_rules']['ica'] = _aggregate_rows(con,
        'SELECT unit_rule,count(*) AS hospitals FROM hospital_ica_units GROUP BY unit_rule ORDER BY unit_rule')
    result['hospital_rules']['name_selection'] = _aggregate_rows(con, '''SELECT
        count(*) AS hospitals_with_lab_records,
        count(*) FILTER(WHERE has_be AND NOT has_bd) AS be_usable_hospitals,
        count(*) FILTER(WHERE has_bd) AS base_deficit_excluded_hospitals,
        count(*) FILTER(WHERE has_total_co2 AND NOT has_bicarbonate) AS total_co2_as_hco3_hospitals,
        count(*) FILTER(WHERE has_bicarbonate) AS bicarbonate_priority_hospitals
        FROM hospital_lab_names''')[0]
    result['hospital_lab_medians'] = dict(
        method='最终人群入科前 7 天至观察终点，先按协议换算单位并应用医院规则，尚未套数值范围。'
               '每项每院至少 20 条数值记录且至少 10 次住院；以各院中位数分布的 Q1−3×IQR、Q3+3×IQR 为筛查界限。'
               'IQR=0 时报告与共同中位数不同的医院。仅为质量筛查，不认定单位错误，不自动修改数据。',
        rows=_aggregate_rows(con, '''WITH hospital AS (
            SELECT variable,hospital_id,median(value) AS med,count(*) AS n,
              count(DISTINCT stay_id) AS ns FROM lab_raw
            WHERE variable IS NOT NULL AND rule_allowed AND isfinite(value)
            GROUP BY variable,hospital_id
          ), qualified AS (SELECT * FROM hospital WHERE n>=20 AND ns>=10),
          bounds AS (SELECT variable,quantile_cont(med,.25) AS q1,median(med) AS median,
              quantile_cont(med,.75) AS q3 FROM qualified GROUP BY variable),
          pooled AS (SELECT variable,CASE WHEN count(DISTINCT stay_id)>=10
              THEN median(value) END AS pooled_record_median FROM lab_raw
            WHERE variable IS NOT NULL AND rule_allowed AND isfinite(value)
            GROUP BY variable),
          counts AS (SELECT h.variable,count(*) AS hospitals_with_numeric,
              count(*) FILTER(WHERE h.n>=20 AND h.ns>=10) AS hospitals_screened,
              count(*) FILTER(WHERE h.n<20 OR h.ns<10) AS hospitals_too_sparse,
              count(*) FILTER(WHERE h.n>=20 AND h.ns>=10 AND
                 (h.med<b.q1-3*(b.q3-b.q1) OR h.med>b.q3+3*(b.q3-b.q1))) AS hospitals_flagged
            FROM hospital h LEFT JOIN bounds b USING(variable) GROUP BY h.variable)
          SELECT c.*,b.q1,b.median,b.q3,b.q1-3*(b.q3-b.q1) AS lower_qa,
            b.q3+3*(b.q3-b.q1) AS upper_qa,p.pooled_record_median
          FROM counts c LEFT JOIN bounds b USING(variable) LEFT JOIN pooled p USING(variable)
          ORDER BY variable'''))
    result['hospital_items'] = [_safe_stat_row(x) for x in _aggregate_rows(con, '''SELECT item,
        count(*) AS hospitals,count(*) FILTER(WHERE reported=1) AS reporting_hospitals,
        sum(n_stays) AS total_stays,sum(n_stays) FILTER(WHERE reported=1) AS stays_in_reporting_hospitals,
        sum(n_with_item) AS stays_with_item,
        quantile_cont(100.0*n_with_item/nullif(n_stays,0),[0,.25,.5,.75,1]) AS hospital_coverage_percentiles
        FROM report_hospital_items GROUP BY item ORDER BY item''')]
    pressors = sorted(c.name[:-5] for c in load_specs().columns('action_hourly') if c.name.endswith('_rate'))
    names = ','.join(qs(x) for x in pressors)
    rows = _aggregate_rows(con, '''WITH x AS (SELECT drug_class,unit_class,
            sum(positive_records) AS positive_records,max(stays) AS stays
          FROM action_infusion_unit_stats WHERE drug_class IN ('''+names+''') GROUP BY 1,2)
        SELECT *,sum(positive_records) OVER(PARTITION BY drug_class) AS drug_positive_records
        FROM x ORDER BY drug_class,unit_class''')
    for row in rows:
        if row['stays']<10:
            continue
        row['records_pct'] = _percentage(row['positive_records'],row['drug_positive_records'])
        result['infusion_units'].append(_safe_stat_row(row))
    result['infusion_timeout'] = []
    rows = _aggregate_rows(con,'SELECT * FROM action_infusion_timeout_stats WHERE drug_class IN ('+names+') ORDER BY drug_class')
    for row in rows:
        for field in ('any_timeout_hours','on_null_due_timeout_hours','rate_null_due_timeout_hours'):
            row[field+'_pct_all_hours'] = _percentage(row[field],row['total_hours'])
        values={k:v for k,v in row.items() if k.endswith('_pct_all_hours')}
        row=_safe_stat_row({k:v for k,v in row.items() if k not in values})
        row.update(values)
        result['infusion_timeout'].append(row)


def _fmt(value, decimals=4):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, float):
        return ('%.'+str(decimals)+'f') % value if math.isfinite(value) else '—'
    if isinstance(value, (list, tuple)):
        return ' / '.join(_fmt(x,decimals) for x in value)
    return str(value).replace('|','\\|').replace('\n',' ')


def _table(lines, headers, rows):
    lines += ['', '|'+ '|'.join(headers)+'|', '|'+ '|'.join('---' for _ in headers)+'|']
    lines += ['|'+ '|'.join(_fmt(x) for x in row)+'|' for row in rows]
    if not rows:
        lines.append('|'+ '|'.join(['未提供结果']+['—']*(len(headers)-1))+'|')


def _rate(row, numerator, denominator):
    a,b=row.get(numerator),row.get(denominator)
    return 100*a/b if isinstance(a,(int,float)) and isinstance(b,(int,float)) and b>0 else None


def _read_meta(db):
    path=DATA_ROOT/db/'meta.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def _reference_sets(dbs,refs,additional):
    specs=load_specs()
    def key(row):
        return row.get('db'),row.get('table'),row.get('metric')
    legacy_keys={key(r) for r in specs.expected_numbers}
    new_keys={key(r) for r in specs.expected_numbers_v07}
    legacy={key(r):r for r in refs if key(r) in legacy_keys and r.get('db') in dbs}
    new={key(r):r for db in dbs for r in additional.get(db,{}).get('v07_validation',{}).get('references',[])
         if key(r) in new_keys}
    new.update({key(r):r for r in refs if key(r) in new_keys and r.get('db') in dbs})
    return ([legacy[key(r)] for r in specs.expected_numbers if key(r) in legacy],
            [new[key(r)] for r in specs.expected_numbers_v07 if key(r) in new])


def _v07_complete(dbs,new_refs,additional):
    expected=sum(r['db'] in dbs for r in load_specs().expected_numbers_v07)
    return (len(new_refs)==expected and all(r.get('passed') is True for r in new_refs)
            and all(additional.get(db,{}).get('v07_validation',{}).get('passed') is True for db in dbs))


def _shared_check_note(checks):
    shared={(r.get('db'),r.get('code')) for r in checks
            if r.get('db')=='all' and r.get('code','').startswith('G.')}
    unique={(r.get('db'),r.get('code')) for r in checks}
    return ('G 中有 '+str(len(shared))+' 项共享检查（db=all），在每个库的概览中重复展示；'
            '按独立检查统计时每项只计一次。当前传入 '+str(len(checks))+' 条记录、'+str(len(unique))+
            ' 个不同的数据库/检查组合。旧 179 条参考、新 18 条参考及 v0.7 回归检查分别列示。')


def _append_v07(lines,dbs,new_refs,summaries,additional,detail=False):
    lines += ['', '## v0.7 两处变更与回归核查', '',
        '本次仅作两处已批准变更：MIMIC 身高体重取数窗扩展为入科前 24 小时至入科后 24 小时，'
        '左闭右开；两库动作表在原 35 列后追加设定潮气量 vt_set 和设定呼吸频率 rr_set，合计 37 列。'
        '其他规则沿用 v0.6。完整 v0.6 文件及 meta.json 的存档位于研究数据目录 _archive_v0.6。', '',
        '本次采用两次相同增量更新的验收流程：MIMIC static 重算三列并从存档保留另外 49 列，'
        '两库 action_hourly 新算两列并保留原 35 列。其余 10 个文件不重新生成，逐个与 v0.6 校验值比较；'
        '重复增量更新后比较全部 13 个输出文件的 SHA-256。F 另对两库各 500 次住院完整重建小时表，包含新列。'
        '旧 179 条参考由 legacy_references.py 对当前输出及保留的队列过程/医院规则重新聚合核对，未仅沿用旧 passed 标记。', '',
        '### MIMIC 身高体重新旧覆盖']
    comparison=additional.get('mimic',{}).get('anthropometry_comparison',{})
    if 'mimic' in dbs:
        rows=[]
        for field,label in (('weight_kg_nonnull','体重非空'),('weight_h_negative','选中体重记录在入科前'),('height_cm_nonnull','身高非空')):
            before=comparison.get('v0.6',{}).get(field);after=comparison.get('v0.7',{}).get(field)
            delta=after-before if all(isinstance(x,(int,float)) for x in (before,after)) else None
            if delta is not None and abs(delta)<10:delta='<10'
            rows.append([label,before,comparison.get('v0.6',{}).get(field+'_pct'),after,
                         comparison.get('v0.7',{}).get(field+'_pct'),delta])
        _table(lines,['指标','v0.6 住院','v0.6 %','v0.7 住院','v0.7 %','住院数变化'],rows)
        lines += ['', '以上为存档与当前输出的真实聚合，来自 v07_validation；缺少聚合证据时显示空缺。'
            'weight_h 为负表示该次体重记录发生在入科前。选择的来源优先级、合理范围和同刻中位数不变；eICU 身高体重不变。']
    lines += ['', '### 新增呼吸机设定的覆盖与分布', '',
        '每小时取该小时内全部合格记录的中位数；不向后延续，不依赖是否有创通气、输入记录可靠性或医院上报标记。'
        'eICU 四种潮气量条目中原值 >0 且 <5 的均先乘 1000，再逐条套范围。范围与单位由 columns.csv 读取。']
    new_by_key={(r['db'],r['table'],r['metric']):r for r in new_refs}
    coverage=[]
    distributions=[]
    for var in ('vt_set','rr_set'):
        distributions.append([var,load_specs().column('action_hourly',var).unit]+[
            summaries.get(db,{}).get('tables',{}).get('action_hourly',{}).get('columns',{}).get(var,{}).get('q25_median_q75')
            for db in ('mimic','eicu')])
        for db in dbs:
            column=summaries[db].get('tables',{}).get('action_hourly',{}).get('columns',{}).get(var,{})
            stays=new_by_key.get((db,'action',var+'_nonnull_stays'),{}).get('actual')
            total=summaries[db].get('tables',{}).get('static',{}).get('rows')
            pct=_percentage(stays,total) if isinstance(stays,(int,float)) else None
            coverage.append([db,var,column.get('nonnull'),column.get('nonnull_pct'),stays,pct])
    _table(lines,['数据库','新列','非空小时','全部小时中非空 %','至少有一次的住院','全部住院中有记录 %'],coverage)
    _table(lines,['新列','单位','MIMIC Q1/中位/Q3','eICU Q1/中位/Q3'],distributions)
    range_rows=[]
    for db in dbs:
        for row in additional.get(db,{}).get('quality',{}).get('v07_vent_range_stats',[]):
            range_rows.append([db]+[row.get(k) for k in ('variable','raw_records','numeric_records','converted_records',
                               'valid_records','range_discarded_records')]+[
                               _rate(row,'range_discarded_records','numeric_records'),row.get('nonnumeric_records')])
    lines += ['', '过滤比例分母为可读成数字的记录（numeric_records），分子为 range_discarded_records。'
        'raw_records 还包含空值和转不成数字的记录；这些另记 nonnumeric_records。非有限数值由范围检查排除。'
        'converted_records 是应用范围之前的单位换算次数，不等于最终保留次数。']
    _table(lines,['数据库','新列','原始记录','数值记录','按升换算记录','范围内记录','范围丢弃记录','范围丢弃 %','非数值记录'],range_rows)
    lines += ['', '### 新增参考与三类回归的状态']
    status=[];regressions=[];all_records=[]
    for db in dbs:
        validation=additional.get(db,{}).get('v07_validation',{})
        records=validation.get('records',[]);summary=validation.get('summary',{})
        reference=[r for r in new_refs if r['db']==db]
        required=sum(r['db']==db for r in load_specs().expected_numbers_v07)
        passed=len(reference)==required and all(r.get('passed') is True for r in reference)
        status.append([db,'v0.7 新参考',str(len(reference))+'/'+str(required),'通过预设容差' if passed else '未完整通过'])
        unchanged=[r for r in records if '.unchanged.sha256.' in r.get('code','')]
        good=bool(unchanged) and all(r.get('passed') is True for r in unchanged)
        regressions.append([db,'未受影响文件逐字节一致',summary.get('unchanged_files_verified'),
                            '通过' if good else '未完整通过',
                            ', '.join(r['code'].split('.unchanged.sha256.',1)[1] for r in unchanged)])
        for table,description in (('static','MIMIC 静态其余 49 列逐格一致'),('action_hourly','动作表原前 35 列逐格一致')):
            if table=='static' and db!='mimic':continue
            part=summary.get('column_regressions',{}).get(table,{})
            checks=[r for r in records if '.regression.'+table+'.' in r.get('code','')]
            good=part.get('all_unchanged') is True and bool(checks) and all(r.get('passed') is True for r in checks)
            regressions.append([db,description,part.get('compared_columns'),
                                '通过' if good else '未完整通过',part.get('comparison')])
        all_records.extend(r for r in records if not r.get('code','').startswith('D.v07.'))
    _table(lines,['数据库','检查集','已提供/要求','状态'],status)
    _table(lines,['数据库','回归检查','文件数或列数','状态','范围/方法'],regressions)
    lines += ['', '新增参考来自 expected_numbers_v0.7.csv，与旧 expected_numbers.csv 的 179 条分别核对；'
        '合并后的通过条件是旧参考、新参考、A–G 和上述回归检查均有真实通过记录。'
        '空值逐格对空值；有限浮点数精确比较，并区分正负零。F 截断检验的动作表采用更新后的 37 列，含两个新设定列。']
    _table(lines,['数据库','表','新增指标','参考','实际','容差','结果'],[
        [r.get(k) for k in ('db','table','metric','expected','actual','tolerance')]+[
        '通过' if r.get('passed') is True else '未通过'] for r in new_refs])
    _append_reference_tolerance(lines,new_refs)
    if detail:
        _table(lines,['数据库','v0.7 回归逐项检查','实际','期望','结果'],[
            [r.get('db'),r.get('code'),r.get('actual'),r.get('expected'),
             '通过' if r.get('passed') is True else '未通过'] for r in all_records])
    hashes=additional.get(dbs[0],{}).get('v07_validation',{}).get('input_sha256',{}) if dbs else {}
    lines += ['', 'vent_settings.csv 的 SHA-256（来自独立验证记录）：'+_fmt(hashes.get('mappings/vent_settings.csv'))+'。']


def _status_rows(dbs, refs, checks, additional):
    expected=load_specs().expected_numbers
    result=[]
    for db in dbs:
        subset=[r for r in checks if r.get('db') in (db,'all')]
        for letter,label in (('A','列结构、主键、小时网格'),('B','数值、标记及分类范围'),
                             ('C','表内/表间逻辑'),('F','截断不变性'),('G','重跑和安全检查')):
            group=[r for r in subset if r.get('code','').startswith(letter+'.')]
            state='未提供检查证据' if not group else ('所列检查通过' if all(r.get('passed') is True for r in group) else '未通过')
            result.append((db,letter,label,len(group),state))
        group=[r for r in refs if r.get('db')==db]
        required=sum(r['db']==db for r in expected)
        state='通过' if len(group)==required and all(r.get('passed') is True for r in group) else '未完整通过'
        result.append((db,'D','v0.6 延续参考数字',str(len(group))+'/'+str(required),state))
        early=additional.get(db,{}).get('early_audit',[])
        n=sum(r.get('exceeds_3pp') is True for r in early)
        result.append((db,'E','早期审计量级对照',len(early),
                       '已逐项对照；%d 项超过 3 个百分点并附口径说明'%n if early else '未提供对照证据'))
    return sorted(result,key=lambda x:(x[0],x[1]))


def _append_lab_interpretation(lines, dbs, checks, additional):
    lines += ['', '### C：用户批准的化验来源核验解释', '',
        '实现细则 4.4 规定：同一住院、变量、来源级别及抽血时刻先取最早可得时间；'
        '可得时间也并列时取中位数。lab_events 保留原始合格行，因此偶数个并列结果的中位数可能不等于其中任何单条原始值。'
        '验收 C 原文的“找到同一数值的一行”与这条中位数规则存在冲突。', '',
        '研究者已明确批准按中位数规则独立重算后核验并继续执行，授权标识为 '
        '`tied_laboratory_median_provenance`。原始单条相等条件不满足的事实及数量继续保留，不能表述为原字面检查通过。'
        '正式 C 检查验证全部小时化验单元格能否独立重建，以及每个原始行失配能否由并列中位数完整解释；'
        '下表“正式重算”只按传入的 C.lab_reconstruction 检查记录标记通过。', '',
        '单元格（cells）指“ICU 住院 × 小时 × 化验变量”；涉及住院数为不同 ICU 住院数。'
        '同一住院可贡献多个单元格，两张小时表的住院数也不能相加当作不同患者数。'
        '诊断中的 `<10` 保持原有遮蔽；是否全部一致由同时保存的布尔证据判定，不把 `<10` 擅自当作 0。']
    rows=[]
    for db in dbs:
        diagnosis=additional.get(db,{}).get('lab_median_diagnosis') or _read_lab_median_diagnosis(db)
        for table in ('state_hourly','lab_hourly_avail'):
            detail=diagnosis.get('hourly_tables',{}).get(table,{})
            values=[r for r in checks if r.get('db')==db and
                    r.get('code')=='C.lab_reconstruction.values.'+table]
            explanation=[r for r in checks if r.get('db')==db and
                         r.get('code')=='C.lab_reconstruction.tied_median_explanation.'+table]
            def state(records):
                return ('通过' if all(r.get('passed') is True for r in records) else '未通过') if records else '未提供检查证据'
            original=detail.get('original_row_mismatch_cells')
            literal=('原始单条相等条件不满足（中位数规则解释）'
                     if isinstance(original,(int,float)) and original>0 else '见原始诊断；未作通过推断')
            rows.append([db,table,detail.get('total_nonnull_cells'),original,
                         detail.get('original_row_mismatch_stays'),detail.get('tied_median_explained_cells'),
                         detail.get('all_hourly_cells_match_independent_reconstruction'),
                         detail.get('every_original_row_mismatch_explained_by_tied_median'),
                         literal,state(values),state(explanation)])
    _table(lines,['数据库','小时表','非空化验单元格','原始行失配单元格','失配涉及 ICU 住院',
                  '并列中位数解释的单元格','诊断重算全部一致','诊断失配全部获解释',
                  '原字面条件','正式重算检查','正式中位数解释检查'],rows)
    lines += ['', '原始汇总证据：研究数据目录 `_work/lab_median_diagnosis_mimic.json` 与 '
        '`_work/lab_median_diagnosis_eicu.json`。正式验收记录与仅供说明的原字面诊断分开保存；'
        '各库 meta.json 同时保留授权决定及其校验值。']


def _append_reference_tolerance(lines, refs):
    specs=load_specs()
    units={(r['db'],r['table'],r['metric']):r['unit'] for r in tuple(specs.expected_numbers)+tuple(specs.expected_numbers_v07)}
    differences=[]
    for r in refs:
        actual,expected=r.get('actual'),r.get('expected')
        if r.get('passed') is not True or not all(isinstance(x,(int,float)) for x in (actual,expected)):
            continue
        if actual!=expected:
            delta=actual-expected
            relative=('%.10f%%' % (100*abs(delta)/abs(expected))) if expected else '不适用'
            differences.append([r['db'],r['table']+'.'+r['metric'],expected,actual,delta,
                                units.get((r['db'],r['table'],r['metric'])),relative,r.get('tolerance')])
    lines += ['', '独立参考数字按预设容差判断：容差为 0 的要求完全相等；百分比容差按相对误差判断。'
        '“通过”表示满足这条预设标准，不能概括为所有数值都完全相等。']
    if differences:
        _table(lines,['数据库','指标','参考值','实际值','实际−参考','单位','绝对相对误差','预设容差'],differences)
        lines += ['', '以上为已通过容差但仍有非零差值的条目，保留原差值与原容差，没有为检查结果修改参考值。']


def _append_early(lines,dbs,additional):
    lines += ['', '### E：早期审计的量级对照', '',
        '参考文字直接读取 spec/acceptance.md 的 E 表，没有调整参考值。百分点差为本次比例减参考比例；'
        '对参考区间，落在区间内记 0，区间外取距最近边界的差。肌松等低频项目仍以全部可靠住院为分母。'
        'vent_sparse_only 的参考次数同时换算为本次最终人群的比例，以应用 3 个百分点阈值。']
    rows=[]
    for db in dbs:
        for r in additional.get(db,{}).get('early_audit',[]):
            rows.append((db,r['label'],r['reference'],r['stays'],r['denominator'],r['denominator_name'],
                         r['actual_pct'],r['delta_pp'],'需说明' if r['exceeds_3pp'] else '量级未超阈值'))
    _table(lines,['数据库','指标','原参考','本次住院数','分母','分母口径','本次 %','差（百分点）','结果'],rows)
    deviations=[(db,r) for db in dbs for r in additional.get(db,{}).get('early_audit',[]) if r.get('exceeds_3pp')]
    if deviations:
        lines += ['', '超过阈值的项目逐条说明：下面仅列代码能够确认的规则差异；'
                  '这些差异对本次偏差的影响仍属于可能原因，尚未完成同口径逐步分解，不能认定偏差已解释完毕。']
        for db,r in deviations:
            lines += ['', '- '+db+'，'+r['label']+'，差 '+_fmt(r['delta_pp'])+' 个百分点：'+r['explanation']]
    else:
        lines += ['', '已提供的 E 对照中没有超过 3 个百分点的项目。' if rows else '尚未运行 E 对照。']
    lines += ['', 'GCS 比较使用最终总分 gcs；单个分项有值不会被计为一次完整总分。'
        'MIMIC 去甲肾上腺素及三类持续泵入以 input_reliable=1 为分母，其余百分比按全体最终人群。'
        '这些是提取质量的量级核查，不能用于两库治疗率或疾病风险的推断比较。']
    evidence=additional.get('mimic',{}).get('mapping_denominator_diagnosis',{}).get('blood_denominator',{})
    if evidence:
        lines += ['', 'MIMIC 输血分母的确定性核查：固定本次 '+_fmt(evidence.get('final_blood_stays'))+
            ' 次输血住院，以全体 '+_fmt(evidence.get('final_stays'))+' 次住院为分母是 '+
            _fmt(evidence.get('final_pct_all_stays'))+'%；改用早期 a4/a7 的“inputevents 或 procedureevents 任一有记录”分母 '+
            _fmt(evidence.get('old_either_source_reliable_stays'))+'，同一分子对应 '+
            _fmt(evidence.get('same_numerator_pct_old_reliable'))+'%。这一步量化了仅改变分母的影响；'
            '没有复跑早期全部筛选，也不据此断言早期分子与本次分子完全相同。']


def _append_quality(lines,dbs,summaries,additional):
    lines += ['', '## 5. 范围过滤与对照表匹配', '',
        '比例是记录层面的比例；先完成规格要求的单位换算，再套规定范围。分母只针对该质控表记载的候选集，'
        '不同阶段/来源不能直接相加视为独立病人。匹配率低不自动等于映射错误：宽分母含不属于提取目标的项目，'
        '匹配率为 100% 也可能只表示已预筛目标项目。涉及完整值键的未匹配须结合候选范围判断。', '',
        'cohort：MIMIC 身高体重为入科前 24 小时至入科后 24 小时（左闭右开）的指定项目候选，eICU 为入科身高体重。'
        'MIMIC 前去向映射以全体最终住院为分母（无先前转运也有规定的 none 映射），后去向仅限实际存在的后续转运记录。'
        'eICU unit_maps 按来源字段匹配；既往史分母含入科 24 小时内全部路径，而映射只覆盖协议列出的合并症。', '',
        'state：生命体征、GCS、RASS、尿量以其已批准条目/来源筛出的候选为分母；'
        'eICU GCS 值映射另核原始评分值。state 的未保留也包含非数值或不满足项目专门规则的候选，不能全部解释为生理异常。'
        'lab：检验主表映射分母含观察窗内所有数值化验，'
        '未映射者含不在 23 项目标内的检验；床旁血糖只以批准的条目/标签为候选。'
        'lab 范围表涵盖入科前 7 天至终点，valid_records 同时要求医院规则允许和数值合格。', '',
        'action：以各来源的候选记录为分母，详细候选范围保留在 candidate_scope。'
        'eICU 输液名、出入量、治疗和用药名/HICL 的宽分母包含非目标项目；给药路径的分母限定为已匹配的目标药物。'
        '不能把用药名映射与 HICL 映射简单相加（两者可能指向同一条记录）。']
    for db in dbs:
        quality=dict(summaries[db].get('quality',{}));quality.update(additional.get(db,{}).get('quality',{}))
        lines += ['', '### '+db]
        for table,records in quality.items():
            lines += ['', '#### '+table]
            headers=list(dict.fromkeys(k for r in records for k in r))
            numeric_rows=[]
            for r in records:
                ext=dict(r)
                if 'matched_records' in r:
                    ext['匹配率 %']=_rate(r,'matched_records','total_records')
                if 'valid_records' in r or 'kept_records' in r:
                    keep='valid_records' if 'valid_records' in r else 'kept_records'
                    denominator=('numeric_records' if 'numeric_records' in r else
                                 'total_records' if 'total_records' in r else 'total_numeric')
                    kept=_rate(r,keep,denominator)
                    ext['保留率 %']=kept
                    ext['未保留比例 %']=100-kept if kept is not None else None
                    if 'hospital_rule_excluded' in r:
                        t,v,h=r.get(denominator),r.get(keep),r.get('hospital_rule_excluded')
                        ext['纯数值范围丢弃比例 %']=100*(t-v-h)/t if all(isinstance(x,(int,float)) for x in (t,v,h)) and t else None
                numeric_rows.append(ext)
            all_headers=list(dict.fromkeys(headers+[k for r in numeric_rows for k in r]))
            _table(lines,all_headers,[[r.get(k) for k in all_headers] for r in numeric_rows])
        used={str(r.get('mapping','')).removesuffix('.csv') for records in quality.values() for r in records if 'mapping' in r}
        expected={p.stem for p in (PROJECT/'spec/mappings').glob(db+'_*.csv')}
        expected.add('vent_settings')
        missing=sorted(expected-used)
        lines += ['', '对照表汇总覆盖：'+str(len(expected-used))+' 张尚无同名统计行。'+
                  ('未覆盖名称：'+', '.join(missing)+'。不可据此宣称全部映射均已完成匹配审计。' if missing else '本库各张批准映射均有统计行。')]
        evidence=additional.get(db,{}).get('mapping_denominator_diagnosis',{})
        if db=='mimic' and evidence:
            lab=evidence.get('lab_mapping',{}); drug=evidence.get('input_mapping',{})
            lines += ['', '#### 宽分母低匹配率的独立聚合分解', '',
                '以下仅只读检查 MIMIC 工作库与批准映射，不打开源库，不获取病例行。'
                '“目标之外”按现行批准名单定义，不代表这些记录没有临床意义。']
            _table(lines,['来源','候选记录','目标映射记录','匹配率 %','未匹配记录'],[
                ['labevents']+[lab.get(k) for k in ('total_records','matched_records','matched_pct','unmatched_records')],
                ['inputevents']+[drug.get(k) for k in ('total_records','matched_records','matched_pct','unmatched_records')]])
            _table(lines,['未匹配部分的分解','记录数'],[
                ['化验：编号不在目标项目映射',lab.get('absent_from_target_item_map')],
                ['化验：已在项目映射但不属于 23 项化验',lab.get('mapped_outside_23_labs')],
                ['输入：目标药物映射外，但属于液体或抗生素映射',drug.get('outside_drug_map_but_fluid_or_abx_map')],
                ['输入：不在本次三类输入映射内',drug.get('outside_all_three_input_maps')]])
            _table(lines,['聚合核对','结果'],[
                ['化验未匹配可由上述两组完整分解',evidence.get('lab_unmatched_partition_complete')],
                ['输入未匹配可由上述两组完整分解',evidence.get('input_unmatched_partition_complete')],
                ['批准化验目标键没有漏匹配',evidence.get('no_approved_lab_key_missed')],
                ['批准输入项目键没有漏匹配',evidence.get('no_approved_input_key_missed')]])
        value_evidence=additional.get(db,{}).get('mapping_value_diagnosis',{})
        if db=='eicu' and value_evidence:
            gcs=value_evidence.get('gcs',{}); routes=value_evidence.get('routes',{})
            groups=value_evidence.get('gcs_unmatched_values_with_at_least_10_stays',[])
            all_null=(groups and all(r.get('raw_value') is None for r in groups)
                      and sum(r.get('records',0) for r in groups)==gcs.get('unmatched_records'))
            lines += ['', '#### GCS 值键及给药路径的确定性核查', '',
                'eICU GCS 值映射的分母包括条目存在而评分内容为空的行。'
                '以下仅显示至少 10 次住院支持的字典分组；没有病例编号或单条病人记录。']
            _table(lines,['GCS 汇总','记录数'],[
                ['候选条目记录',gcs.get('total_records')],
                ['完整值键匹配',gcs.get('matched_records')],
                ['未匹配',gcs.get('unmatched_records')]])
            _table(lines,['分项','原始评分内容','未匹配记录','支持 ICU 住院'],[
                [r.get('variable'),'原始空值' if r.get('raw_value') is None else r.get('raw_value'),
                 r.get('records'),r.get('stays')] for r in groups])
            _table(lines,['核对结论','结果'],[
                ['全部 GCS 未匹配记录均为原始评分空值',bool(all_null)],
                ['没有范围内数字漏映射',value_evidence.get('gcs_no_in_range_numeric_value_unmapped')],
                ['全部未匹配给药路径来自已取消医嘱',value_evidence.get('route_unmatched_all_cancelled')]])
            lines += ['', '给药路径候选 '+_fmt(routes.get('selected_med_records'))+' 条，未匹配记录 '+
                _fmt(routes.get('unmatched_route_records'))+' 条，涉及 ICU 住院 '+
                _fmt(routes.get('unmatched_route_stays'))+'。'+
                ('这些记录全部为已取消医嘱，正式用药区间构建已按规格排除；不展示罕见原始路径。'
                 if value_evidence.get('route_unmatched_all_cancelled') else
                 '尚不能认定这些记录已全部被正式提取排除；不展示罕见原始路径。'), '',
                '既往史、检验、出入量、治疗、泵入名及药名/HICL 的其他较低匹配率使用宽分母：'
                '分母包含批准目标名单外的疾病、检验或治疗；匹配率不能直接解读为数据缺失率。'
                '药名与 HICL 两种识别方法互补，任一匹配即进入目标用药候选。']


def _append_eicu(lines,additional):
    a=additional.get('eicu')
    lines += ['', '## 6. eICU 医院规则与医院化验质量筛查']
    if not a:
        lines += ['', '本次未提供 eICU 汇总。'];return
    lines += ['', '离子钙：按医院候选结果数判断，少于 20 条不选单位；原始中位数 <2 按 mmol/L，'
        '≥3 按 mg/dL 除以 4.008，介于两者之间不确定而置空。Base Deficit 与 Base Excess 同院并存时，'
        '该院 BE 不使用；有 bicarbonate 时优先使用它，只有 Total CO2 而没有 bicarbonate 时才以 Total CO2 作 HCO3。'
        '以下计数单位为医院，少于 10 家可以展示；不展示医院编号。']
    _table(lines,['离子钙单位规则','医院数'],[[r['unit_rule'],r['hospitals']] for r in a.get('hospital_rules',{}).get('ica',[])])
    _table(lines,['医院名称规则','医院数'],list(a.get('hospital_rules',{}).get('name_selection',{}).items()))
    lab=a.get('hospital_lab_medians',{})
    lines += ['', '### 应用数值范围之前的医院中位数筛查', '', lab.get('method','未提供方法')]
    rows=[]
    for r in lab.get('rows',[]):
        rows.append([r[k] for k in ('variable','hospitals_with_numeric','hospitals_screened','hospitals_too_sparse',
                                    'hospitals_flagged','q1','median','q3','lower_qa','upper_qa','pooled_record_median')])
    _table(lines,['变量','有数值医院','纳入筛查','记录不足','标记医院','院中位数 Q1','院中位数中位','院中位数 Q3','QA 下界','QA 上界','全体记录中位数'],rows)
    lines += ['', '### 医院项目上报', '', 'reported=1 表示该院最终人群中至少 5 次住院出现该项目。'
        'n_with_item 按规定的完整原始 ICU 停留判断来源是否上报，不限于 168 小时观察窗，也不等于最终范围过滤后的有效测量数。'
        '上报医院住院数的分母为所有最终住院；医院覆盖百分位为每院 n_with_item/n_stays 的分布，不按住院数加权。']
    _table(lines,['项目','医院数','上报医院','全部住院','上报医院住院','有项目住院','医院覆盖 min/Q1/中位/Q3/max %'],
           [[r.get(k) for k in ('item','hospitals','reporting_hospitals','total_stays','stays_in_reporting_hospitals',
                                'stays_with_item','hospital_coverage_percentiles')] for r in a.get('hospital_items',[])])
    lines += ['', '## 7. eICU 五种升压药单位与记录超时', '',
        '单位比例分母为各药在 [−240 分钟, 观察终点) 内已映射、可判定在用的正剂量原始记录，按记录数加权。'
        '同一时刻重复记录在这里仍属于原始记录。单位类别来自批准的药名映射；不足 10 次住院支持的类别不展示，故展示比例之和可能不足 100%。'
        'mcg/kg/min 直接使用；mcg/min 除以合格体重；units/hr 除以 60；ml/hr、空单位及其他不可换算类别保留在用状态但剂量空。']
    _table(lines,['药物','单位类别','在用记录数','支持住院','该药全部在用记录','记录占比 %'],
           [[r.get(k) for k in ('drug_class','unit_class','positive_records','stays','drug_positive_records','records_pct')]
            for r in a.get('infusion_units',[])])
    lines += ['', '下表分母是每种药各自的全部最终住院小时。超时段指首次有效泵入状态之后，'
        '在用记录经过 4 小时未更新所产生的未知段；未上报医院入科时就未知的时段不计为超时。'
        '“含超时段”与“在用状态置空”不同：同一小时一部分明确在用、一部分未知时，状态仍可为 1，但平均剂量为未知。']
    _table(lines,['药物','全部小时','含超时段小时','占全部小时 %','因此状态空小时','占全部小时 %','因此剂量空小时','占全部小时 %'],
           [[r.get(k) for k in ('drug_class','total_hours','any_timeout_hours','any_timeout_hours_pct_all_hours',
                               'on_null_due_timeout_hours','on_null_due_timeout_hours_pct_all_hours',
                               'rate_null_due_timeout_hours','rate_null_due_timeout_hours_pct_all_hours')]
            for r in a.get('infusion_timeout',[])])


def render_reports(dbs, refs, checks, summaries, additional):
    dbs=tuple(dbs)
    if any(db not in ('mimic','eicu') or db not in summaries or db not in additional for db in dbs):
        raise ValueError('IncompleteReportInputs')
    specs=load_specs()
    additional={db:dict(additional[db]) for db in dbs}
    for db in dbs:
        if 'v07_validation' not in additional[db]:
            additional[db]['v07_validation']=_read_v07_validation(db)
        if db=='mimic' and not additional[db].get('anthropometry_comparison'):
            total=summaries[db].get('tables',{}).get('static',{}).get('rows')
            additional[db]['anthropometry_comparison']=_anthropometry_comparison_from_validation(additional[db]['v07_validation'],total)
    legacy_refs,new_refs=_reference_sets(dbs,refs,additional)
    base_checks=[r for r in checks if not r.get('code','').startswith(('D.v07.','R.v07.','V07.'))]
    statuses=_status_rows(dbs,legacy_refs,base_checks,additional)
    lines=['# 数据提取核查报告','',
           '规格：v0.7（按 addendum_v0.7.md 更新，未改部分沿用 v0.6）。仅提取与质量核查，不建模、不训练、不作临床效果分析。'
           '报告只含汇总；人数/记录数/小时数小于 10 的格子显示 `<10`，对应比例或分位数不反推出小样本。',
           '', '## 1. 两库纳入流程']
    _table(lines,['数据库','步骤','参考住院数','实际住院数','结果'],
           [[r['db'],r['metric'],r['expected'],r['actual'],'通过' if r.get('passed') else '未通过']
            for r in legacy_refs if r['table']=='cohort'])
    lines += ['', '## 2. 验收 A–G', '',
        '状态只来自传入的检查记录。E 是粗略量级对照，不要求与早期数字相等；超过阈值的项目单列说明。'
        '“所列检查通过”不替代缺失检查的证据。完整验收状态见主流程生成的 meta.json。', '',
        _shared_check_note(base_checks)]
    _table(lines,['数据库','验收项','内容','检查记录数','状态'],statuses)
    _table(lines,['数据库','逐项检查','实际','期望','结果'],
           [[r.get('db'),r.get('code'),r.get('actual'),r.get('expected'),
             '通过' if r.get('passed') is True else '未通过'] for r in base_checks])
    _append_lab_interpretation(lines,dbs,checks,additional)
    lines += ['', '### D：v0.6 的 179 条延续参考（按所选数据库展示）']
    _table(lines,['数据库','表','指标','期望','实际','容差','结果'],
           [[r.get(k) for k in ('db','table','metric','expected','actual','tolerance')]+[
               '通过' if r.get('passed') is True else '未通过'] for r in legacy_refs])
    _append_reference_tolerance(lines,legacy_refs)
    _append_v07(lines,dbs,new_refs,summaries,additional,detail=True)
    _append_early(lines,dbs,additional)
    lines += ['', '## 3. 每列非空与标记取 1 的比例', '',
        '分母是该表全部行；每小时表因此以住院小时计，static/outcome 以住院计。'
        '取 1 比例也以全部行（含缺失）为分母，不是仅在非空者中的比例。规格指定整库为空的列仍列出。']
    for db in dbs:
        lines += ['', '### '+db+'：全体覆盖']
        _table(lines,['表','列','非空数','非空 %','取 1 数','取 1 %'],
               [[table,col,stat.get('nonnull'),stat.get('nonnull_pct'),stat.get('ones'),stat.get('ones_pct_all_rows')]
                for table,meta in summaries[db]['tables'].items() for col,stat in meta['columns'].items()])
        lines += ['', '### '+db+'：按年份或医院的覆盖分布', '',
                  '仅纳入至少 10 次住院的分组；每个组的分母为该组对应表行数。医院分布不按医院住院量加权。']
        for table,cov in summaries[db].get('coverage',{}).items():
            lines += ['', '#### '+table]
            if db=='mimic':
                groups=cov.get('rows',[])
                metrics=sorted({k for r in groups for k in r if k!='group_id'})
                _table(lines,['变量/指标']+[str(r['group_id']) for r in groups],
                       [[metric]+[r.get(metric) for r in groups] for metric in metrics])
            else:
                _table(lines,['变量/指标','最小 %','Q1 %','中位 %','Q3 %','最大 %'],
                       [[key]+(value if value else [None]*5) for key,value in sorted(cov.get('percentiles',{}).items())])
    lines += ['', '## 4. 数值变量并排对照', '',
        '顺序均为 Q1 / 中位数 / Q3；按各表的行粒度统计。取值不代表经人群或病例组合调整后的两库差异。'
        '数值键不计算分位数；lab_events.value 按化验变量分别列出，避免混合单位。']
    quartiles=[]
    for table in specs.tables:
        for col in specs.columns(table):
            if col.dtype=='string' or col.kind=='key' or (table=='lab_events' and col.name=='value'):
                continue
            quartiles.append([table,col.name,col.unit]+[
                summaries.get(db,{}).get('tables',{}).get(table,{}).get('columns',{}).get(col.name,{}).get('q25_median_q75')
                for db in ('mimic','eicu')])
    _table(lines,['表','列','单位','MIMIC Q1/中位/Q3','eICU Q1/中位/Q3'],quartiles)
    lab_q={db:{r['variable']:r['quartiles'] for r in additional.get(db,{}).get('lab_event_quartiles',[])} for db in ('mimic','eicu')}
    variables=sorted(set(lab_q['mimic'])|set(lab_q['eicu']))
    _table(lines,['化验明细变量','单位','MIMIC Q1/中位/Q3','eICU Q1/中位/Q3'],
           [[v,specs.column('state_hourly',v).unit,lab_q['mimic'].get(v),lab_q['eicu'].get(v)] for v in variables])
    _append_quality(lines,dbs,summaries,additional)
    _append_eicu(lines,additional)
    lines += ['', '## 8. 运行环境、文件和来源']
    _table(lines,['环境项目','实际值'],list(environment().items()))
    for db in dbs:
        lines += ['', '### '+db]
        _table(lines,['文件','行数','字节数','MiB'],
               [[table+'.parquet',safe_count(meta['rows']),meta['bytes'],meta['bytes']/1024**2]
                for table,meta in summaries[db]['tables'].items()])
        meta=_read_meta(db)
        _table(lines,['运行信息','记录值'],[[k,meta.get(k)] for k in
                ('spec_version','started_at','ended_at','selfcheck_scope','acceptance','repeat_byte_identical',
                 'truncation_test_stays','authorized_decisions_sha256')])
        lines += ['', '数据库版本：'+('MIMIC-IV 3.1' if db=='mimic' else 'eICU-CRD 2.0')+'。实际提取代码引用的官方表：']
        _table(lines,['官方表'],[[x] for x in additional[db]['source_tables']])
    lines += ['', '参考和代码来源：spec/addendum_v0.7.md、spec/acceptance.md、spec/columns.csv、'
        'spec/expected_numbers.csv、spec/expected_numbers_v0.7.csv、spec/mappings/vent_settings.csv；'
        '早期口径审阅 stage-10/audit/a2_state_mimic.py、a3_state_eicu.py、a4_action_mimic.py、a5_action_eicu.py、'
        'a7_new_columns_and_prototypes.py；v0.7 独立参考由 a10_v07_reference_numbers.py 提供。'
        '执行采用研究者提供的 v0.7 输入，没有自行修改规格、映射或参考数字。', '']
    check_path=PROJECT/'stage-10/data_check.md'
    check_path.write_text('\n'.join(lines),encoding='utf-8')
    report=_clinical_report(dbs,legacy_refs,checks,summaries,additional,statuses,new_refs)
    report_path=PROJECT/'stage-10/extraction_report.md'
    report_path.write_text('\n'.join(report),encoding='utf-8')
    return dict(data_check=str(check_path),extraction_report=str(report_path),
                reference_records=len(legacy_refs),v07_reference_records=len(new_refs),check_records=len(checks),
                early_audit_deviations=sum(r.get('exceeds_3pp') is True for db in dbs for r in additional[db]['early_audit']))


def _clinical_report(dbs,refs,checks,summaries,additional,statuses,new_refs):
    all_passed=bool(checks) and all(r.get('passed') is True for r in checks)
    all_refs=all(r.get('passed') is True for r in refs) and len(refs)==sum(
        r['db'] in dbs for r in load_specs().expected_numbers)
    lines=['# ICU 世界模型数据提取报告','',
        '本次按已确认的 v0.7 补充规格，对本机 MIMIC-IV 3.1 与 eICU-CRD 2.0 的 v0.6 成果作增量更新。'
        '输出按静态背景、每小时状态、每小时治疗、结局、化验明细、按结果可得时间排列的每小时化验组织；eICU 另有医院项目上报表。实际生成的文件见下表。'
        '仅做提取和质量核查，未训练模型、未作临床效果分析。数据保存在本机指定研究数据目录，报告只含汇总。','',
        ('按研究者批准的化验核验解释，本次传入报告的正式自动检查全部通过；'+str(len(refs))+
         ' 条旧参考与 '+str(len(new_refs))+' 条新增参考分别通过预设容差核对，v0.7 回归核查通过。'
         if all_passed and all_refs and _v07_complete(dbs,new_refs,additional) else
         '本次传入的验收证据尚未全部通过或不完整；以下按实际记录报告，不能据此认定全部验收通过。'),'',
        '## 人群、产物与核对结果']
    for db in dbs:
        t=summaries[db]['tables']
        lines += ['', '### '+('MIMIC-IV 3.1' if db=='mimic' else 'eICU-CRD 2.0'),'',
            '最终纳入 '+_fmt(t.get('static',{}).get('rows'))+' 次住院；每小时表含 '+
            _fmt(t.get('state_hourly',{}).get('rows'))+' 行。']
        _table(lines,['文件','行数','大小 MiB'],[[key+'.parquet',safe_count(v['rows']),v['bytes']/1024**2] for key,v in t.items()])
        lines += ['', '实际读取的官方表：'+ '、'.join(additional[db]['source_tables'])+'。']
    _table(lines,['数据库','验收','内容','证据项数','结果'],statuses)
    lines += ['', _shared_check_note(checks)]
    _append_reference_tolerance(lines,refs)
    _append_lab_interpretation(lines,dbs,checks,additional)
    _append_v07(lines,dbs,new_refs,summaries,additional)
    lines += ['', '详细的全部独立参考数字、逐项逻辑检查、各列覆盖、分位数、映射与范围过滤比例见 data_check.md。'
        '重复运行一致性和随机截断测试只在对应检查记录通过时成立；运行时间、软件版本和文件校验值记录在各库 meta.json。', '',
        '## 时间、单位与缺失处理', '',
        '从首次符合纳入规则的 ICU 停留开始，最长观察 168 小时，末尾不足一小时的部分保留。'
        'MIMIC 用整数秒确定边界，在出 ICU、ICU 内死亡和 168 小时中取较早终点；eICU 使用原始分钟偏移。'
        '小时区间左闭右开，每小时只允许使用该小时结束前已发生的记录。入科前化验单独保留在明细中，不能并入第 0 小时。', '',
        '两库年龄均封顶 90 岁。MIMIC 根据锚定年龄与年份推算，eICU 的 >89 按 90 岁处理。'
        'MIMIC 身高体重在入科前 24 小时至入科后 24 小时（左闭右开）内，按指定来源优先级取首次合格记录；'
        'weight_h 可为负。eICU 仍使用入科身高体重。'
        '合并症的入科背景与出院编码来源分开标记，避免把晚于入科才明确的诊断误当作当时已知信息。', '',
        '先按规格换算单位，再按预先确定的合理范围筛除。包括华氏转摄氏、磅转千克、FiO2 比例转百分比、'
        '允许单位的升压药剂量换算，以及 eICU 镁与按医院判断的离子钙单位。不能可靠换算的药物记录可保留“在用”，剂量为空。'
        '医院化验中位数异常仅标记为质量核查线索，不自行更改单位或结果。', '',
        '未测量、不合格或来源不可靠时保留缺失，不把“不知道”当作没有治疗。MIMIC 对输入记录不可靠或疑似提前停止记录的时段按规格置空。'
        'eICU 上报项目由该医院至少 5 次住院出现记录来判断；泵入在用记录超过 4 小时未更新后进入未知状态，明确停止可持续到下一次更新。'
        '吸氧/通气证据最多向后延续 14 小时，肾替代证据最多 4 小时，不根据未来记录往前补齐。', '',
        '血压每项分别优先使用合格有创读数；GCS 按同次评分与插管/不可测规则组合。'
        '化验明细保留所有合格结果，每小时按批准的来源优先级、抽血时间和最早可得结果规则选择；'
        '另提供按结果可得时间排列的版本，便于以后避免把尚未可得的化验误用作预测输入。', '',
        '## 死亡与观察结束', '',
        'MIMIC 的住院死亡来自院内死亡标志；ICU 死亡按死亡时刻是否位于入科至出科后 1 小时内判断。'
        '院内死亡但缺少死亡时刻时按规格使用出院时刻。eICU 使用 ICU 和医院出院状态，未知状态保留缺失，'
        '两种死亡状态冲突另有标记，住院死亡时间早于 ICU 出科时间时不强行计算。死亡时间可能落在小时表终点之外，原结局时间保留。', '',
        '## 与早期预期不同的地方']
    _append_early(lines,dbs,additional)
    lines += ['', 'v0.7 已修订 MIMIC 身高体重取数窗，纳入入科前记录；新旧覆盖见上表。'
        '这一窗口仍不等同于 a1 的整个 ICU 停留期间统计。最终覆盖以实际输出汇总为准。', '',
        '## 仍需保留的使用限制', '',
        '验收证明代码按现有规格运行且符合参考数字，不证明原始病历完整、跨院单位完全一致或未来模型有效。'
        'MIMIC 较晚年代治疗记录可能不完整；eICU 各医院上报范围不同，部分医院的少量记录不能代表稳定上报。'
        'eICU 的血气不能可靠区分动静脉；医院间化验中位数差异也可能来自病例组合，不能自动归因于单位错误。', '',
        '两库没有完整历史修订轨迹，床旁记录录入延迟未在本规格中全部消除。'
        'MIMIC 本次住院出院编码默认不能作为入科时已知输入；eICU 是否确为首次住院不能完全确定者已保留标记。'
        '纳入条件使用了入科后 24 小时内心率和血压信息，因此当前人群不能直接等同于入 ICU 当刻无需等待即可定义的人群。', '',
        '数据安全与自检的实际证据见验收 G 和各库 meta.json；未使用非官方 eICU 派生表。'
        '若早期量级差异仍需按相同人群、分母和筛选步骤定量分解，本次报告仅给出已核实的口径差异，未编造归因人数。', '']
    return lines
