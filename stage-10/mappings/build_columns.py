import csv
from pathlib import Path

SPEC = Path(__file__).resolve().parents[2] / 'spec'
R = []

def add(table, column, dtype, kind, meaning, unit='', lo='', hi='', mimic='yes', eicu='yes', grade='', rule=''):
    R.append([table, column, dtype, kind, unit, lo, hi, mimic, eicu, grade, rule, meaning])

T = 'static'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。MIMIC 的 stay_id，eICU 的 patientunitstayid。不为空，唯一', rule='2')
add(T, 'patient_id', 'string', 'key', '患者编号（字符串）。MIMIC 的 subject_id，eICU 的 uniquepid。不为空，唯一', rule='2')
add(T, 'db', 'string', 'meta', "数据库：'mimic' 或 'eicu'。不为空", rule='3')
add(T, 'hospital_id', 'int32', 'meta', '医院编号（patient.hospitalid）', mimic='null', rule='3.2')
add(T, 'region', 'string', 'meta', '医院所在地区（hospital.region 原值；空串记空）', mimic='null', rule='3.2')
add(T, 'teaching', 'int8', 'meta', '教学医院 1 / 否 0（hospital.teachingstatus）', mimic='null', rule='3.2')
add(T, 'bed_size', 'string', 'meta', '床位规模（hospital.numbedscategory 原值；空串记空）', mimic='null', rule='3.2')
add(T, 'stay_year_lo', 'int16', 'meta', '这次住院真实年份的下界', rule='3.1')
add(T, 'stay_year_hi', 'int16', 'meta', '这次住院真实年份的上界（eICU 上下界相同）', rule='3.1')
add(T, 'first_stay_certain', 'int8', 'meta', '能证明取的是首次住院记 1，不能证明记 0。MIMIC 恒为 1。不为空', rule='2')
add(T, 'first_hr_min', 'float32', 'meta', 't0 到 t0 之后首条心率记录的分钟数。不为空（人群第 ⑦ 步保证）', unit='min', lo='0', hi='1440', rule='3.1')
add(T, 'input_reliable', 'int8', 'meta', '用药和输液记录（inputevents）可用记 1，否则 0', eicu='null', rule='3.1')
add(T, 'proc_reliable', 'int8', 'meta', '操作记录（procedureevents）可用记 1，否则 0', eicu='null', rule='3.1')
add(T, 'input_last_h', 'float32', 'meta', '该住院 inputevents 最晚的 endtime 距 t0 的小时数；没有记录记空', unit='h', eicu='null', rule='3.1')
add(T, 'split', 'string', 'meta', "数据划分。MIMIC：'train' / 'val' / 'test'；eICU：'external'。不为空", rule='8')
add(T, 'split_time', 'string', 'meta', "按年份的划分：'train' / 'test' / 'straddle'", eicu='null', rule='8')
add(T, 'race', 'string', 'meta', '种族原值（MIMIC admissions.race，eICU patient.ethnicity；空串记空）。只用于亚组', rule='3')
add(T, 'service_at_admit', 'string', 'meta', '入 ICU 时所在科室（services 表中 transfertime ≤ t0 的最后一行）；没有记空', eicu='null', rule='3.1')
add(T, 'admit_dx_raw', 'string', 'meta', 'APACHE 入科诊断原值（patient.apacheadmissiondx；空串记空）', mimic='null', rule='3.2')
add(T, 'age', 'int16', 'value', '入 ICU 时的年龄，封顶 90。不为空', unit='岁', lo='18', hi='90', grade='A', rule='3')
add(T, 'sex', 'string', 'category', "'M' / 'F'；其他取值记空", grade='A', rule='3')
add(T, 'weight_kg', 'float32', 'value', '入科体重；没有合格记录记空。MIMIC 取入科前 24 小时到入科后 24 小时内的记录（v0.7）', unit='kg', lo='30', hi='300', grade='A', rule='3')
add(T, 'weight_h', 'float32', 'meta', '体重这条记录距 t0 的小时数（−24 到 24 之间；负数表示记在入科之前，v0.7）', unit='h', lo='-24', hi='24', eicu='null', rule='3.1')
add(T, 'height_cm', 'float32', 'value', '身高；没有合格记录记空。MIMIC 取入科前 24 小时到入科后 24 小时内的记录（v0.7）', unit='cm', lo='120', hi='220', grade='B', rule='3')
add(T, 'unit_type', 'string', 'category', "ICU 类型：'medical' / 'surgical' / 'cardiac' / 'neuro' / 'mixed'。不为空", grade='A', rule='3')
add(T, 'admit_source', 'string', 'category', "入 ICU 前在哪：'emergency' / 'operating_room' / 'ward_or_other_unit' / 'direct'；eICU 来源不明的记空", grade='B', rule='3')
add(T, 'surgical', 'int8', 'flag', '术后入科 1 / 否 0；admit_source 为空且没有其他依据时记空', grade='B', rule='3')
add(T, 'elective_surgery', 'int8', 'flag', '择期手术 1 / 否 0；eICU 术后入科但没有 APACHE 记录的记空', grade='C', rule='3')
add(T, 'pre_icu_hours', 'float32', 'value', '入 ICU 前已住院的小时数；ICU 早于入院的记 0。不为空', unit='h', lo='0', grade='A', rule='3')
add(T, 'admit_clock_hour', 'int8', 'value', '入科的钟点。MIMIC 是当地时间；eICU 不是当地时间', lo='0', hi='23', grade='C', rule='3')
CM = [('diabetes', '糖尿病', 'B'), ('hiv', 'HIV/AIDS', 'B'), ('copd', '慢阻肺', 'B'), ('chronic_dialysis', '长期透析', 'B'), ('chf', '心力衰竭', 'C'), ('ckd', '慢性肾病', 'C'),
      ('cirrhosis', '肝硬化', 'C'), ('metastatic_cancer', '转移癌', 'C'), ('lymphoma', '淋巴瘤', 'C'), ('leukemia', '白血病', 'C'), ('immunosupp', '免疫抑制', 'C')]
for c, zh, g in CM:
    add(T, c, 'int8', 'flag', f'{zh}：有 1 / 确认没有 0 / 没有可用来源记空。MIMIC 来自本次住院的出院编码（默认不作模型输入）；eICU 来自入科 24 小时内的既往史和 APACHE 标志', grade=g, rule='3')
for c, zh, g in CM:
    add(T, c + '_prior', 'int8', 'flag', f'{zh}：只看本次入 ICU 之前已出院的住院编码。有 1 / 没有 0 / 没有更早的住院记空', eicu='null', grade=g, rule='3.1')

T = 'state_hourly'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。不为空', rule='1')
add(T, 'hour', 'int16', 'key', '小时编号 h，从 0 到 obs_hours − 1，连续不缺。不为空', lo='0', hi='167', rule='1')
for c, zh, u, lo, hi in [('hr', '心率', '次/分', 20, 250), ('sbp', '收缩压', 'mmHg', 40, 300), ('dbp', '舒张压', 'mmHg', 10, 200), ('map', '平均动脉压', 'mmHg', 20, 250),
                         ('rr', '呼吸频率', '次/分', 3, 70), ('spo2', '脉搏氧饱和度', '%', 50, 100), ('temp', '体温', '℃', 30, 43)]:
    add(T, c, 'float32', 'value', f'{zh}：该小时内合格读数的中位数；没有读数记空', unit=u, lo=lo, hi=hi, grade='A', rule='4.1')
add(T, 'gcs_eye', 'int8', 'value', 'GCS 睁眼分；该小时没有评分记空', lo=1, hi=4, grade='B', rule='4.2')
add(T, 'gcs_verbal', 'int8', 'value', 'GCS 言语分（插管病人按原始记法，多为 1）；没有记空', lo=1, hi=5, grade='B', rule='4.2')
add(T, 'gcs_motor', 'int8', 'value', 'GCS 运动分；没有记空', lo=1, hi=6, grade='B', rule='4.2')
add(T, 'gcs', 'int8', 'value', 'GCS 总分：该小时内总分最低的那一次；没有完整评分记空', lo=3, hi=15, grade='B', rule='4.2')
add(T, 'rass', 'int8', 'value', 'RASS：该小时内最后一次；没有记空', lo=-5, hi=4, grade='B', rule='4.2')
add(T, 'urine', 'float32', 'value', '该小时记录的尿量之和。没有记录记空；有记录且合计为 0 记 0；有膀胱冲洗的小时记空', unit='mL', lo=0, grade='B', rule='4.3')
add(T, 'urine_n', 'int16', 'value', '该小时合格的尿量记录条数；没有记 0。不为空', lo=0, grade='B', rule='4.3')
LABS = [('lactate', '乳酸', 'mmol/L', 0.1, 30, 'A'), ('creat', '肌酐', 'mg/dL', 0.1, 25, 'A'), ('bun', '尿素氮', 'mg/dL', 1, 300, 'A'), ('na', '钠', 'mmol/L', 100, 190, 'A'), ('k', '钾', 'mmol/L', 1.5, 10, 'A'),
        ('cl', '氯', 'mmol/L', 60, 150, 'A'), ('hco3', '碳酸氢根', 'mmol/L', 2, 60, 'A'), ('glucose', '血糖', 'mg/dL', 20, 1500, 'A'), ('hgb', '血红蛋白', 'g/dL', 2, 25, 'A'), ('wbc', '白细胞', 'K/µL', 0.1, 200, 'A'),
        ('plt', '血小板', 'K/µL', 1, 2000, 'A'), ('inr', 'INR', '', 0.5, 20, 'A'), ('bili', '总胆红素', 'mg/dL', 0.1, 70, 'A'), ('alb', '白蛋白', 'g/dL', 0.5, 7, 'A'), ('mg', '镁', 'mg/dL', 0.3, 10, 'B'),
        ('phos', '磷', 'mg/dL', 0.3, 20, 'A'), ('ast', 'AST', 'U/L', 1, 20000, 'A'), ('alt', 'ALT', 'U/L', 1, 20000, 'A'), ('ph', '动脉血 pH', '', 6.5, 8.0, 'B'), ('pao2', '动脉血氧分压', 'mmHg', 20, 700, 'B'),
        ('paco2', '动脉血二氧化碳分压', 'mmHg', 5, 200, 'B'), ('be', '碱剩余', 'mmol/L', -40, 40, 'B'), ('ica', '离子钙', 'mmol/L', 0.3, 3, 'B')]
for c, zh, u, lo, hi, g in LABS:
    add(T, c, 'float32', 'value', f'{zh}：该小时内抽血时间最晚的一个合格结果；没有记空', unit=u, lo=lo, hi=hi, grade=g, rule='4.4')
add(T, 'bp_invasive', 'int8', 'flag', '该小时的 map 来自有创读数记 1，来自无创记 0；map 为空时记空', grade='A', rule='4.1')
add(T, 'gcs_verbal_untestable', 'int8', 'flag', '该小时有“言语项因插管不可评”的记录记 1；有 GCS 记录但没有这种记录记 0；没有 GCS 记录记空', grade='C', rule='4.2')
add(T, 'gcs_unable', 'int8', 'flag', '该小时有“因用药无法评分”的记录记 1；有 GCS 记录但没有这种记录记 0；没有 GCS 记录记空', mimic='null', grade='C', rule='4.2')
add(T, 'bg_specimen_unknown', 'int8', 'flag', 'ph、pao2、paco2、be 四项中有取值来自“没有标本类型记录”的结果记 1；四项有值且都确认是动脉记 0；四项全空记空。eICU 有值时恒为 1', grade='B', rule='4.4')
add(T, 'urine_irrig', 'int8', 'flag', '该小时有膀胱冲洗记录记 1，否则 0', eicu='null', grade='C', rule='4.3')

T = 'action_hourly'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。不为空', rule='1')
add(T, 'hour', 'int16', 'key', '小时编号，同 state_hourly。不为空', lo='0', hi='167', rule='1')
ON = '该小时在泵入记 1；有可靠来源且确认没有记 0；不知道记空'
for c, zh, cap, u in [('norepi', '去甲肾上腺素', 5, 'µg/kg/min'), ('epi', '肾上腺素', 5, 'µg/kg/min'), ('phenyl', '去氧肾上腺素', 20, 'µg/kg/min'), ('dopa', '多巴胺', 50, 'µg/kg/min'), ('vasopressin', '血管加压素', 0.2, 'U/min')]:
    add(T, c + '_on', 'int8', 'flag', f'{zh}：{ON}', grade='B', rule='5.1 / 6.2')
    add(T, c + '_rate', 'float32', 'value', f'{zh}该小时的平均剂量。_on 为 0 时记 0；_on 为空时记空；_on 为 1 但剂量算不出或超过上限时记空', unit=u, lo=0, hi=cap, grade='C', rule='5.1 / 6.2')
for c, zh in [('dobutamine_on', '多巴酚丁胺'), ('milrinone_on', '米力农'), ('antihtn_on', '降压或扩血管药')]:
    add(T, c, 'int8', 'flag', f'{zh}持续泵入：{ON}', grade='B', rule='5.1 / 6.2')
add(T, 'vent_on', 'int8', 'flag', '有创机械通气：在用 1 / 确认没有 0 / 不知道记空', grade='B', rule='5.4 / 6.4')
add(T, 'o2_support', 'int8', 'category', '呼吸支持级别：0 不吸氧 / 1 普通氧疗 / 2 高流量或无创 / 3 有创通气；最近 14 小时内没有记录记空', lo=0, hi=3, grade='C', rule='5.4 / 6.4')
add(T, 'fio2', 'float32', 'value', '吸入氧浓度设定值：该小时中位数；没有记录记空（不向后延续）', unit='%', lo=21, hi=100, grade='B', rule='5.5 / 6.5')
add(T, 'peep', 'float32', 'value', 'PEEP 设定值：该小时中位数；没有记录记空', unit='cmH2O', lo=0, hi=30, grade='B', rule='5.5 / 6.5')
add(T, 'o2_flow', 'float32', 'value', '吸氧流量：该小时中位数；没有记录记空', unit='L/min', lo=0, hi=80, grade='B', rule='5.5 / 6.5')
add(T, 'rrt_on', 'int8', 'flag', '肾替代治疗：在做 1 / 确认没有 0 / 不知道记空', grade='C', rule='5.6 / 6.6')
add(T, 'fluid_ml', 'float32', 'value', '该小时静脉晶体和胶体入量。MIMIC：可靠住院没有记录记 0，不可靠记空；eICU：该小时有这类记录才有值，否则记空', unit='mL', lo=0, grade='C', rule='5.2 / 6.7')
add(T, 'fluid_known', 'int8', 'flag', 'fluid_ml 有值记 1，为空记 0。不为空', grade='C', rule='5.2 / 6.7')
add(T, 'diuretic_on', 'int8', 'flag', '袢利尿剂（泵入或推注）：该小时给了 1 / 确认没有 0 / 不知道记空', grade='C', rule='5.1 / 6.3')
add(T, 'blood_on', 'int8', 'flag', '输红细胞、血浆、血小板或冷沉淀：该小时在输 1 / 确认没有 0 / 不知道记空', grade='C', rule='5.1 / 6.7')
for c, zh in [('sedative_on', '镇静药'), ('opioid_on', '阿片类'), ('nmb_on', '肌松药'), ('insulin_on', '胰岛素')]:
    add(T, c, 'int8', 'flag', f'{zh}持续泵入：{ON}', grade='B', rule='5.1 / 6.2')
add(T, 'steroid_on', 'int8', 'flag', '全身激素医嘱有效期内记 1；没有记 0。MIMIC 不为空；eICU 医院不上报激素医嘱时记空', grade='B', rule='5.3 / 6.3')
add(T, 'abx_start', 'int8', 'flag', '该小时新开始一种静脉抗感染药记 1；没有记 0；来源不可用记空', grade='C', rule='5.3 / 6.3')
for c, zh in [('k_repl_on', '静脉补钾'), ('mg_repl_on', '静脉补镁'), ('bicarb_on', '碳酸氢钠')]:
    add(T, c, 'int8', 'flag', f'{zh}：该小时在给 1 / 确认没有 0 / 不知道记空', grade='C', rule='5.1 / 6.3')
add(T, 'care_limit', 'int8', 'category', '治疗限制：0 全力救治 / 1 限制部分治疗 / 2 仅舒适治疗；首条记录之前记空', lo=0, hi=2, grade='C', rule='5.7 / 6.8')
add(T, 'vt_set', 'float32', 'value', '呼吸机设定潮气量：该小时中位数；没有记录记空（不向后延续）。v0.7 新增', unit='mL', lo=100, hi=2000, grade='B', rule='v0.7 补充规格 2')
add(T, 'rr_set', 'float32', 'value', '呼吸机设定呼吸频率：该小时中位数；没有记录记空（不向后延续）。v0.7 新增', unit='次/分', lo=1, hi=60, grade='B', rule='v0.7 补充规格 2')

T = 'outcome'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。不为空，唯一', rule='7')
add(T, 'icu_death', 'int8', 'outcome', 'ICU 内死亡 1 / 否 0；eICU 出科状态为空时记空', rule='7')
add(T, 'hosp_death', 'int8', 'outcome', '住院死亡 1 / 否 0；eICU 出院状态为空时记空', rule='7')
add(T, 'icu_los_h', 'float32', 'outcome', 'ICU 停留小时数。不为空', unit='h', lo=0, rule='7')
add(T, 'death_hour', 'float32', 'outcome', 'ICU 内死亡距 t0 的小时数；icu_death 不为 1 时记空', unit='h', lo=0, rule='7')
add(T, 'hosp_death_hour', 'float32', 'outcome', '住院死亡距 t0 的小时数；hosp_death 不为 1 时记空；eICU 出院时间早于出科时间的记空', unit='h', lo=0, rule='7')
add(T, 'obs_end_h', 'float32', 'outcome', '窗口终点距 t0 的小时数 = min(出 ICU, ICU 内死亡, 168)。不为空', unit='h', lo=0, hi=168, rule='1')
add(T, 'obs_hours', 'int16', 'outcome', '每小时表里这次住院的行数 = obs_end_h 向上取整。不为空', lo=1, hi=168, rule='1')
add(T, 'end_reason', 'string', 'outcome', "序列怎么结束：'truncated_168h' / 'death' / 'transfer_icu'（仅 eICU）/ 'discharge'。不为空", rule='7')
add(T, 'icu_disch_to', 'string', 'outcome', "出 ICU 后去哪：'death' / 'ward_or_other_unit' / 'stepdown' / 'other_icu'（仅 eICU）/ 'left_hospital'；去向不明记空", rule='7')
add(T, 'icu_readmit_gap_h', 'float32', 'outcome', '同一次住院内距下一次入 ICU 的小时数；没有下一次记空', unit='h', rule='7')
add(T, 'death_conflict', 'int8', 'outcome', 'ICU 内死亡但出院状态为存活记 1，否则 0', mimic='null', rule='7')
add(T, 'vent_sparse_only', 'int8', 'outcome', '只有稀疏的有创通气证据（治疗记录或照护计划）、没有密集记录记 1，否则 0', mimic='null', rule='7')

T = 'lab_events'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。不为空', rule='4.5')
add(T, 'variable', 'string', 'key', '变量名，23 个化验列名之一。不为空', rule='4.5')
add(T, 'source', 'string', 'meta', "来源：MIMIC 写项目编号（如 '50912'），eICU 写化验名称；床旁血糖写 'chart:225664' 或 'nurse:Bedside Glucose'。不为空", rule='4.5')
add(T, 'draw_min', 'float32', 'value', '抽血时间距 t0 的分钟数（可为负，最早到 −10080）。不为空', unit='min', rule='4.5')
add(T, 'avail_min', 'float32', 'value', '结果可得时间距 t0 的分钟数；缺失或早于抽血时间记空', unit='min', rule='4.5')
add(T, 'value', 'float32', 'value', '换算单位并通过范围过滤后的数值。不为空', rule='4.5')
add(T, 'arterial', 'int8', 'flag', '血气仪结果的标本：动脉 1 / 非动脉 0 / 没有标本类型记录或不是血气仪结果记空。eICU 恒为空', rule='4.5')

T = 'lab_hourly_avail'
add(T, 'stay_id', 'int64', 'key', 'ICU 住院编号。不为空', rule='4.6')
add(T, 'hour', 'int16', 'key', '小时编号，同 state_hourly（每次住院每小时一行）。不为空', lo='0', hi='167', rule='4.6')
for c, zh, u, lo, hi, g in LABS:
    add(T, c, 'float32', 'value', f'{zh}：在该小时“变得可得”的结果里抽血时间最晚的一个；没有记空', unit=u, lo=lo, hi=hi, grade=g, rule='4.6')

T = 'hospital_items'
add(T, 'hospital_id', 'int32', 'key', '医院编号。不为空', mimic='no file', rule='6.1')
add(T, 'item', 'string', 'key', '项目名，见实现细则 6.1 的清单。不为空', mimic='no file', rule='6.1')
add(T, 'n_stays', 'int32', 'value', '这家医院在最终人群里的住院数。不为空', mimic='no file', rule='6.1')
add(T, 'n_with_item', 'int32', 'value', '其中出现过该项目的住院数。不为空', mimic='no file', rule='6.1')
add(T, 'reported', 'int8', 'flag', 'n_with_item ≥ 5 记 1，否则 0。不为空', mimic='no file', rule='6.1')

HEAD = ['table', 'position', 'column', 'dtype', 'kind', 'unit', 'range_lo', 'range_hi', 'mimic', 'eicu', 'comparability', 'rule_section', 'meaning']
pos = {}
with open(SPEC / 'columns.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(HEAD)
    for r in R:
        pos[r[0]] = pos.get(r[0], 0) + 1
        w.writerow([r[0], pos[r[0]]] + r[1:])

names = {'static': '第 1 类 静态背景 `static.parquet`（每次住院一行）', 'state_hourly': '第 2 类 每小时状态 `state_hourly.parquet`（每次住院每小时一行）',
         'action_hourly': '第 3 类 每小时动作 `action_hourly.parquet`（每次住院每小时一行）', 'outcome': '第 4 类 结局 `outcome.parquet`（每次住院一行）',
         'lab_events': '化验明细 `lab_events.parquet`（每个结果一行）', 'lab_hourly_avail': '按“结果可得时间”放的化验 `lab_hourly_avail.parquet`', 'hospital_items': '医院 × 项目 `hospital_items.parquet`（只有 eICU）'}
out = ['# 输出列清单（规格书 v0.6）', '',
       '本文件由 `stage-10/mappings/build_columns.py` 生成，和 `spec/columns.csv` 内容相同。**程序读 `columns.csv`**（列名、顺序、类型、范围都以它为准），这份是给人看的。不要手改这两个文件。', '',
       '怎么读这张表：', '',
       '- **类型**：`int8`、`int16`、`int32`、`int64` 都是可以为空的整数；`float32` 是 32 位浮点；`string` 是字符串。',
       '- **范围**：单条记录的合理范围，两端都包含。超出范围的记录在小时汇总之前丢弃。尿量和液体量是小时合计，只有下限。',
       '- **MIMIC / eICU**：`yes` 表示这个库会填值；`null` 表示这个库这一列全是空（列仍然存在，两个库的文件列完全一样）。',
       '- **可比**：A 两库同口径；B 意思相同、证据来源不同；C 只在一个库可靠或口径对不上。',
       '- **细则**：`spec/implementation.md` 里对应的章节号。', '']
for t in names:
    rows = [r for r in R if r[0] == t]
    out += [f'## {names[t]}', '', f'共 {len(rows)} 列。', '', '| # | 列 | 类型 | 单位 | 范围 | MIMIC | eICU | 可比 | 细则 | 含义，以及空和 0 的意思 |', '|---:|---|---|---|---|---|---|---|---|---|']
    for i, r in enumerate(rows, 1):
        rng = '' if r[5] == '' and r[6] == '' else f'{r[5]} – {r[6]}' if r[6] != '' else f'≥ {r[5]}'
        out.append(f'| {i} | `{r[1]}` | {r[2]} | {r[4]} | {rng} | {r[7]} | {r[8]} | {r[9]} | {r[10]} | {r[11]} |')
    out.append('')
(SPEC / 'columns.md').write_text('\n'.join(out), encoding='utf-8')
print({t: sum(1 for r in R if r[0] == t) for t in names})
