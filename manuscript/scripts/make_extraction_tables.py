import csv
import re
from pathlib import Path

D = Path(__file__).resolve().parents[1]; ROOT = D.parent
SPEC = (ROOT / "02_列清单与规格" / "data_spec.md").read_text(encoding="utf-8") + (ROOT / "02_列清单与规格" / "对照表" / "vent_settings.csv").read_text(encoding="utf-8")
REP = (ROOT / "03_核对记录" / "extraction_report.md").read_text(encoding="utf-8")
COLS = list(csv.DictReader(open(ROOT / "02_列清单与规格" / "columns.csv", encoding="utf-8-sig")))
C = {(r["table"], r["column"]): r for r in COLS}
UNIT = {"次/分": "/min", "℃": "°C", "岁": "years"}
out = []
w = out.append


def n(v):
    s = f"{v:,}"
    assert s in SPEC or str(v) in SPEC, f"规格书里找不到 {s}"
    return s


def rng(table, col):
    r = C[(table, col)]; lo, hi = r["range_lo"], r["range_hi"]; lo, hi = lo.replace("-", "−"), hi.replace("-", "−")
    return f"{lo}–{hi}" if lo and hi else (f"≥{lo}" if lo else "—")


def unit(table, col):
    u = C[(table, col)]["unit"]; return UNIT.get(u, u) or "—"


def grade(table, col): return C[(table, col)]["comparability"] or "—"


def ids_ok(text):
    for i in re.findall(r"\b\d{5,6}\b", text): assert i in SPEC, f"规格书里找不到项目编号 {i}"
    return text


flow = {db: {r["步骤"].strip(): int(r["人数"]) for r in csv.DictReader(open(ROOT / "10_事后分析" / "表格" / f"{db}_A13_人群流程.csv", encoding="utf-8-sig"))} for db in ("mimic", "eicu")}
assert flow["mimic"]["提取的 ICU 住院"] == 60069 and flow["eicu"]["提取的 ICU 住院"] == 126696
PB = '<div class="pb"></div>\n'
w(PB)
w("## Supplementary Table S15. Selection of ICU stays during extraction\n")
w("Steps applied to the source databases to obtain the extracted stays (the first box of Supplementary Figure S1). Stays were not excluded by length of ICU stay at extraction; the later criteria for the analysis cohorts are in Supplementary Figure S1 and in the Methods. "
  "Counts for steps 1–5 in MIMIC-IV are from the audit run before extraction; the independent check (Supplementary Note 2.2) re-derived the cohort from the source databases and reproduced step 6 and the final number in MIMIC-IV and every step in eICU-CRD.\n")
w("**a, MIMIC-IV v3.1**\n")
w("| Step | Rule | ICU stays remaining |\n|---|---|---|")
for i, (rule, v, extra) in enumerate([
    ("All rows of `icustays`", 94458, f" ({n(65366)} patients)"),
    ("First care unit is one of eight adult ICU types (medical, medical/surgical, cardiac vascular, surgical, coronary care, trauma surgical, neuro surgical, and \"Intensive Care Unit\")", 86965, f" ({n(60207)} patients)"),
    ("Age at ICU admission ≥18 years", 86965, ""),
    ("First ICU stay of each patient (earliest `intime`; ties broken by `outtime`, then `stay_id`)", 60207, ""),
    ("`outtime` recorded and later than `intime`", 60194, ""),
    ("Exclude stays with a recorded time of death before `intime`", 60178, ""),
    ("At least one heart rate and one blood pressure reading in the first 24 hours after admission (or during the stay if shorter)", 60069, "")], 1):
    w(f"| {i} | {rule} | {n(v)}{extra} |")
w("\n**b, eICU-CRD v2.0**\n")
w("| Step | Rule | ICU stays remaining |\n|---|---|---|")
for i, (rule, v, extra) in enumerate([
    ("All rows of `patient` (ICU unit stays)", 200859, f" ({n(139367)} patients)"),
    ("First ICU unit stay of each hospitalisation (lowest `unitvisitnumber`)", 166355, ""),
    ("One hospitalisation per patient: ordered by discharge year, in-hospital death (deaths last) and age; when the first two candidates were identical on all three, the choice was made by a fixed hash of the hospitalisation identifier", 139367, ""),
    ("Unit stay type is \"admit\" (patients whose selected stay was a transfer or readmission were excluded, not replaced)", 129098, ""),
    ("Age known and ≥18 years (\"> 89\" recorded as 90)", 128622, ""),
    ("Positive ICU discharge offset", 128332, ""),
    ("At least one heart rate and one blood pressure reading (bedside monitor or nurse charting) in the first 24 hours", 126696, "")], 1):
    w(f"| {i} | {rule} | {n(v)}{extra} |")
w(f"\neICU-CRD does not give the order of a patient's hospitalisations within a year; a flag marks the {n(9508)} extracted stays (7.5%) for which the selected hospitalisation could not be shown to be the first. Step 7 in both databases uses information recorded after admission (see the limitations in the Discussion).\n")

def tables_read(db):
    m = re.search(r"实际读取的官方表：([^。]+)。", REP.split("### MIMIC-IV 3.1" if db == "mimic" else "### eICU-CRD 2.0")[1])
    return [t.split(".", 1)[1] if db == "eicu" else t.replace("mimiciv_", "") for t in m.group(1).split("、")]


def rows(db):
    sec = REP.split("### MIMIC-IV 3.1" if db == "mimic" else "### eICU-CRD 2.0")[1].split("实际读取")[0]
    return {a: int(b) for a, b in re.findall(r"\|(\w+)\.parquet\|(\d+)\|", sec)}


tm, te, rm, re_ = tables_read("mimic"), tables_read("eicu"), rows("mimic"), rows("eicu")
assert len(tm) == 14 and len(te) == 15 and rm["static"] == 60069 and re_["static"] == 126696
ncol = lambda t: sum(r["table"] == t for r in COLS)
w("## Supplementary Table S16. Source tables read and files produced by the extraction\n")
w("The extraction was run on local copies of the two databases held in DuckDB 1.4.5 and opened read-only (Python 3.9.6). Only tables distributed with the databases were read; derived tables from other sources were not used. "
  "The output is one set of Parquet files per database with identical column definitions. Patient-level files are held locally under the PhysioNet data use agreements and are not shared.\n")
w("**a, Source tables**\n")
w("| Database | Tables read |\n|---|---|")
w(f"| MIMIC-IV v3.1 ({len(tm)} tables) | " + ", ".join(f"`{t}`" for t in tm) + " |")
w(f"| eICU-CRD v2.0 ({len(te)} tables) | " + ", ".join(f"`{t}`" for t in te) + " |")
w("\n**b, Files produced**\n")
w("| File | One row per | Content | Columns | Rows, MIMIC-IV | Rows, eICU-CRD |\n|---|---|---|---|---|---|")
for f, per, what in [
    ("static", "ICU stay", "Identifiers, data-quality flags, demographics, admission information, comorbidity flags (not used as model inputs)"),
    ("state_hourly", "ICU stay × hour", "Vital signs, Glasgow Coma Scale and RASS, urine output and 23 laboratory tests placed at the hour of sampling, with source flags"),
    ("action_hourly", "ICU stay × hour", "Treatments: 21 on/off/unknown indicators, vasopressor doses, respiratory support and ventilator settings, fluid intake, care limitation"),
    ("outcome", "ICU stay", "ICU and in-hospital death and their times, length of ICU stay, end of observation and reason, discharge destination; never used as input"),
    ("lab_events", "laboratory result", "Every eligible result from 7 days before ICU admission to the end of observation, with time of sampling and time the result became available"),
    ("lab_hourly_avail", "ICU stay × hour", "The same 23 laboratory tests placed at the hour the result became available (used for model inputs)"),
    ("hospital_items", "hospital × item", "eICU-CRD only: whether each hospital reports each type of treatment record")]:
    w(f"| `{f}` | {per} | {what} | {ncol(f)} | {rm[f]:,} | " + (f"{re_[f]:,}" if f in re_ else "—") + " |" if f in rm else f"| `{f}` | {per} | {what} | {ncol(f)} | — | {re_[f]:,} |")
w("\nOutcome events other than death (Supplementary Table S1) and the modelling index with the data split were derived from these files in later steps (Methods).\n")

w("## Supplementary Table S17. Extracted variables: units, plausible ranges, hourly rule and source items\n")
w("Plausible ranges were applied to single records after unit conversion and before hourly aggregation; values outside the range were set to missing and boundary values were kept. Numbers in the MIMIC-IV column are item identifiers (`chartevents`, `outputevents` and `inputevents` for six-digit identifiers; `labevents` for five-digit identifiers). "
  "Comparability between databases: A, same kind of evidence and same definition; B, same meaning from different kinds of evidence; C, reliable in one database only or definitions that cannot be fully aligned. No value was imputed at extraction.\n")
w("**a, Physiological state (`state_hourly`)**\n")
w("| Variable | Unit | Plausible range | Value for the hour | MIMIC-IV source | eICU-CRD source | Comparability |\n|---|---|---|---|---|---|---|")
MED, LAST = "Median of readings", "Latest sample in the hour"
STATE = [
    ("hr", "Heart rate", MED, "220045", "`vitalperiodic` heart rate; nurse charting"),
    ("sbp", "Systolic blood pressure", MED + "; invasive preferred", "Invasive 220050, 225309; non-invasive 220179", "`vitalperiodic` (invasive), `vitalaperiodic` (non-invasive); nurse charting"),
    ("dbp", "Diastolic blood pressure", MED + "; invasive preferred", "Invasive 220051, 225310; non-invasive 220180", "As for systolic pressure"),
    ("map", "Mean arterial pressure", MED + "; invasive preferred", "Invasive 220052, 225312; non-invasive 220181", "As for systolic pressure"),
    ("rr", "Respiratory rate", MED, "220210, 224690", "`vitalperiodic` respiration; nurse charting"),
    ("spo2", "Oxygen saturation (pulse oximetry)", MED, "220277", "`vitalperiodic` SaO2; nurse charting"),
    ("temp", "Temperature", MED, "223761 (°F, converted), 223762", "Nurse charting; `vitalperiodic` temperature"),
    ("gcs_eye", "GCS, eye", "From the assessment with the lowest total", "220739", "Nurse charting, GCS components"),
    ("gcs_verbal", "GCS, verbal (as charted; usually 1 when intubated)", "From the assessment with the lowest total", "223900", "Nurse charting, GCS components"),
    ("gcs_motor", "GCS, motor", "From the assessment with the lowest total", "223901", "Nurse charting, GCS components"),
    ("gcs", "GCS, total", "Lowest total in the hour", "Sum of the three components charted together", "Charted total, or sum of the three components"),
    ("rass", "Richmond Agitation–Sedation Scale", "Last value in the hour", "228096", "Nurse charting, sedation score with scale RASS"),
    ("urine", "Urine output", "Sum of records; missing in hours with bladder irrigation", "226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558", "`intakeoutput` entries classified as urine"),
    ("lactate", "Lactate", LAST, "50813, 53154", "lactate"),
    ("creat", "Creatinine", LAST, "50912, 52546; blood gas 52024", "creatinine"),
    ("bun", "Urea nitrogen", LAST, "51006, 52647", "BUN"),
    ("na", "Sodium", LAST, "50983, 52623; blood gas 50824", "sodium"),
    ("k", "Potassium", LAST, "50971, 52610; blood gas 50822", "potassium"),
    ("cl", "Chloride", LAST, "50902, 52535; blood gas 50806", "chloride"),
    ("hco3", "Bicarbonate", LAST, "50882; blood gas 50803", "bicarbonate; blood-gas HCO3; total CO2 in hospitals without bicarbonate"),
    ("glucose", "Glucose", LAST, "50931, 52569; blood gas 50809; fingerstick 225664", "glucose; bedside glucose (laboratory and nurse charting)"),
    ("hgb", "Haemoglobin", LAST, "51222; blood gas 50811", "Hgb"),
    ("wbc", "White cell count", LAST, "51301", "WBC x 1000"),
    ("plt", "Platelet count", LAST, "51265", "platelets x 1000"),
    ("inr", "INR", LAST, "51237", "PT - INR"),
    ("bili", "Total bilirubin", LAST, "50885", "total bilirubin"),
    ("alb", "Albumin", LAST, "50862", "albumin"),
    ("mg", "Magnesium", LAST, "50960", "magnesium (mEq/L converted)"),
    ("phos", "Phosphate", LAST, "50970", "phosphate"),
    ("ast", "AST", LAST, "50878", "AST (SGOT)"),
    ("alt", "ALT", LAST, "50861", "ALT (SGPT)"),
    ("ph", "pH (arterial)", LAST, "50820, arterial specimens", "pH (specimen type not recorded)"),
    ("pao2", "PaO2", LAST, "50821, arterial specimens", "paO2"),
    ("paco2", "PaCO2", LAST, "50818, arterial specimens", "paCO2"),
    ("be", "Base excess", LAST, "50802, arterial specimens", "Base Excess, only in the 127 hospitals that never chart \"Base Deficit\""),
    ("ica", "Ionised calcium", LAST, "50808, 51624", "ionized calcium; unit decided per hospital from the hospital median"),
]
assert len(STATE) == 36
for col, name, rule, ms, es in STATE:
    w(f"| {name} | {unit('state_hourly', col)} | {rng('state_hourly', col)} | {rule} | {ids_ok(ms)} | {es} | {grade('state_hourly', col)} |")
w("\nThe 35 variables other than urine output are the forecast targets of the world model; all 36 are model inputs (urine output as a rate). Five flag columns accompany these variables: mean arterial pressure from an invasive reading, verbal score not testable because of intubation, score not possible because of medication (eICU-CRD), blood-gas specimen type unknown, and bladder irrigation in the hour (MIMIC-IV). "
  "For laboratory tests, when several results had the same sampling time the one reported first was used (the median if also reported at the same time), and central-laboratory results took precedence over blood-gas analyser results, and these over fingerstick glucose.\n")

w("**b, Treatments (`action_hourly`)**\n")
w("| Variable | Coding, unit and range | MIMIC-IV source | eICU-CRD source | Comparability |\n|---|---|---|---|---|")
ONOFF = "1 on / 0 confirmed off / missing unknown"
INF = "`infusiondrug`, by drug name"
ACT = [
    (["norepi_on", "norepi_rate"], "Norepinephrine", "221906", INF),
    (["epi_on", "epi_rate"], "Epinephrine", "221289", INF),
    (["phenyl_on", "phenyl_rate"], "Phenylephrine", "221749, 229630, 229632", INF),
    (["dopa_on", "dopa_rate"], "Dopamine", "221662", INF),
    (["vasopressin_on", "vasopressin_rate"], "Vasopressin", "222315", INF),
    (["dobutamine_on"], "Dobutamine infusion", "221653", INF),
    (["milrinone_on"], "Milrinone infusion", "221986", INF),
    (["antihtn_on"], "Antihypertensive or vasodilator infusion", "222042, 229624, 229234, 225153, 221429, 222051, 222056", INF),
    (["sedative_on"], "Sedative infusion", "222168, 221668, 221385, 225150, 229420, 221712", INF),
    (["opioid_on"], "Opioid infusion", "221744, 225942, 225154, 221833", INF),
    (["nmb_on"], "Neuromuscular blocker infusion", "221555, 229233, 222062", INF),
    (["insulin_on"], "Insulin infusion", "223258", INF),
    (["diuretic_on"], "Loop diuretic (infusion or bolus)", "221794, 228340, 229639", "`infusiondrug`; intravenous orders in `medication`"),
    (["blood_on"], "Transfusion of red cells, plasma, platelets or cryoprecipitate", "225168, 220970, 225170, 225171", "`intakeoutput` blood-product entries; `treatment` transfusion entries"),
    (["k_repl_on"], "Intravenous potassium replacement", "225166, 227522, 225834", "Intravenous orders in `medication`"),
    (["mg_repl_on"], "Intravenous magnesium replacement", "222011, 227523", "Intravenous orders in `medication`"),
    (["bicarb_on"], "Sodium bicarbonate", "220995, 227533", "Intravenous orders in `medication`; `infusiondrug`"),
    (["steroid_on"], "Systemic corticosteroid order active", "`prescriptions` (hydrocortisone, methylprednisolone, dexamethasone, prednisone, prednisolone; systemic routes)", "Systemic orders in `medication`"),
    (["abx_start"], "Start of a new intravenous anti-infective (1 in the hour of the first dose of each drug)", "`inputevents`, category \"08-Antibiotics (IV)\"", "Intravenous orders in `medication`"),
    (["vent_on"], "Invasive mechanical ventilation", "Ventilator mode and oxygen device (226732, 223849, 229314); procedure 225792", "`respiratorycharting` set tidal volume, set rate and ventilator on/off entries"),
    (["rrt_on"], "Renal replacement therapy", "15 charted \"dialysis running\" items, carried forward 4 h; procedures 225441, 225802, 225803, 225805, 225809, 225955", "`treatment` and `intakeoutput` dialysis entries, carried forward 4 h"),
    (["o2_support"], "Respiratory support level: 0 none, 1 conventional oxygen, 2 high-flow or non-invasive, 3 invasive; carried forward up to 14 h", "226732, 223849, 229314", "Oxygen-device entries in nurse and respiratory charting; ventilator evidence"),
    (["fio2"], "Set FiO2, median in the hour", "223835; laboratory 50816", "`respiratorycharting` FiO2 entries; laboratory FiO2"),
    (["peep"], "Set PEEP, median in the hour", "220339", "`respiratorycharting` PEEP"),
    (["o2_flow"], "Oxygen flow, median in the hour", "223834, 227582", "`respiratorycharting` LPM O2; nurse charting O2 L/% (values ≤15)"),
    (["vt_set"], "Set tidal volume, median in the hour", "224684", "`respiratorycharting` set tidal volume (values <5 taken as litres)"),
    (["rr_set"], "Set respiratory rate, median in the hour", "224688", "`respiratorycharting` set rate"),
    (["fluid_ml", "fluid_known"], "Intravenous crystalloid and colloid intake in the hour, with an indicator that the amount is known", "`inputevents`, three fluid categories, amount apportioned to hours", "`intakeoutput` fluid entries (75 hospitals)"),
    (["care_limit"], "Care limitation: 0 full treatment, 1 some treatments limited, 2 comfort measures only", "223758, 228687; code-status orders (`poe`)", "`careplangeneral`, group \"Care Limitation\""),
]
seen = set()
for cols, name, ms, es in ACT:
    seen.update(cols); c0 = cols[0]; r = C[("action_hourly", c0)]
    if r["kind"] == "flag" and len(cols) == 1: coding = ONOFF
    elif len(cols) == 2 and cols[1].endswith("_rate"): coding = f"{ONOFF}; mean dose in the hour, {unit('action_hourly', cols[1])}, {rng('action_hourly', cols[1])}"
    elif c0 == "fluid_ml": coding = "mL; single records 0–5,000 in eICU-CRD"
    elif r["kind"] == "category": coding = "Ordered category"
    else: coding = f"{unit('action_hourly', c0)}, {rng('action_hourly', c0)}"
    w(f"| {name} | {coding} | {ids_ok(ms)} | {es} | {'/'.join(dict.fromkeys(grade('action_hourly', c) for c in cols))} |")
assert seen == {r["column"] for r in COLS if r["table"] == "action_hourly" and r["kind"] != "key"}, "治疗列没有列全"
w("\nThe first 21 rows are the 21 treatments coded as on, confirmed off or unknown in the models. A dose was set to missing, with the treatment still coded as on, when it could not be converted to the stated unit (for example eICU-CRD rates in mL/h) or exceeded the upper limit.\n")

w(PB)
w("**c, Static information (`static`)**\n")
w("| Variable | Definition | Use |\n|---|---|---|")
for a, b, c in [
    ("Age", "Years at ICU admission, capped at 90 in both databases", "Model input"),
    ("Sex", "Male or female; other values missing", "Model input"),
    ("Weight, height", f"Weight {rng('static', 'weight_kg')} kg, height {rng('static', 'height_cm')} cm. MIMIC-IV: first eligible record from 24 h before to 24 h after admission; eICU-CRD: admission values", "Model input"),
    ("ICU type", "Medical, surgical, cardiac, neuro or mixed", "Model input; subgroups"),
    ("Admission source", "Emergency department, operating room, ward or other unit, direct admission or other hospital", "Model input"),
    ("Postoperative admission, elective surgery", "Flags; missing when the source is not available", "Model input; subgroups"),
    ("Pre-ICU hospital time", "Hours in hospital before ICU admission", "Model input"),
    ("Admission clock hour", "Local time in MIMIC-IV; not local time in eICU-CRD", "Model input within a database; set to zero across databases"),
    ("Admission category", "MIMIC-IV: service at ICU admission; eICU-CRD: APACHE admission diagnosis", "Model input within a database; set to zero across databases"),
    ("Comorbidity flags (11)", "MIMIC-IV: discharge codes of the same and of earlier admissions, stored separately; eICU-CRD: past history entered within 24 h of admission", "Not used as input"),
    ("Race and ethnicity; hospital identifier, region, teaching status, bed size", "As recorded", "Not used as input; subgroups and hospital-level analyses"),
    ("Record-quality flags", "MIMIC-IV: input and procedure events usable for the stay; eICU-CRD: first hospitalisation certain; both: minutes from admission to first heart rate, range of calendar years", "Eligibility and data split; not inputs"),
]: w(f"| {a} | {b} | {c} |")
w("")

w("## Supplementary Table S18. General rules of the extraction\n")
w("Rules common to all variables. The complete specification, the item mappings and the code are available with the analysis code on request.\n")
w("| Topic | Rule |\n|---|---|")
for a, b in [
    ("Time zero and hourly grid", "Time zero is ICU admission (`intime` in MIMIC-IV, offset 0 in eICU-CRD). Hour h covers [t0 + h, t0 + h + 1), h = 0 to 167."),
    ("End of observation", "The earliest of ICU discharge, death in the ICU and 168 hours; the last hour may be incomplete."),
    ("Only past information", "The value for an hour depends only on records made before the end of that hour. This was tested by truncating the source records of 500 stays per database at random times and confirming that earlier hours were unchanged."),
    ("Records before admission", "Not entered in the hourly tables, except to establish treatments already running at admission (infusions and procedures spanning t0, the last oxygen-device or ventilation record in the preceding 14 h, the last code-status record of the hospitalisation, orders active at t0). Laboratory results from the 7 days before admission are kept in the table of laboratory results only."),
    ("Missing versus zero", "Missing means unknown; zero means that a reliable source confirms absence. Unknown was never written as zero, and nothing was imputed."),
    ("Units and plausible ranges", "Units were converted first (°F to °C, lb to kg, FiO2 fractions to per cent, vasopressor doses to µg/kg/min or U/min, eICU-CRD magnesium from mEq/L, eICU-CRD ionised calcium per hospital), then single records outside the plausible range were set to missing. Hospitals with unusual laboratory medians were listed for review and not corrected automatically."),
    ("Vital signs", "Median of all eligible readings in the hour; for each blood-pressure component, invasive readings were used when present in the hour, otherwise non-invasive readings. In eICU-CRD, monitor and nurse-charted readings were pooled."),
    ("Laboratory tests", "MIMIC-IV results were joined by patient and time, not by admission identifier. Numeric results only. Two versions were stored: by time of sampling, and by the time the result became available (`storetime` in MIMIC-IV; the revision offset in eICU-CRD, an upper bound). Models used the second."),
    ("Treatment records in MIMIC-IV", "For stays without usable input or procedure events, the treatments derived from those tables were set to unknown; otherwise no record meant confirmed off. A continuous infusion was on in every hour its interval overlapped; the hourly dose was the time-weighted mean rate."),
    ("Treatment records in eICU-CRD", "A hospital was taken to report a type of record if at least 5 of its extracted stays contained it. Without evidence of treatment, the hour was coded confirmed off in reporting hospitals and unknown elsewhere. An infusion was on if the last record within 4 h had a positive rate, off after a stop record, and unknown when a running infusion had no new record for more than 4 h. Cancelled and as-needed orders were excluded."),
    ("Carrying forward", "Respiratory support level up to 14 h; evidence of renal replacement therapy up to 4 h; care limitation until the next record. Ventilator settings and all physiological measurements were not carried forward at extraction. Nothing was filled backwards from later records."),
    ("Death", "MIMIC-IV: in-hospital death from the hospital expiry flag; ICU death if the time of death fell between ICU admission and 1 h after ICU discharge. eICU-CRD: unit and hospital discharge status; unknown status left missing."),
    ("Automated checks", "675 checks of structure, ranges, logic, agreement with 197 reference numbers computed beforehand from the source databases, truncation invariance and repeatability (identical SHA-256 of all 13 files on a repeated run); all passed."),
    ("Independent check", "Every column of every table was recomputed from the source databases with separately written queries and compared cell by cell; no extraction error was found (Supplementary Note 2.2)."),
    ("Privacy", "Source databases were opened read-only; logs and reports contain aggregates only, with counts below 10 masked."),
]: w(f"| {a} | {b} |")

for s in ("675", "179", "18 条", "500 次", "至少 5 次", "4 小时", "14 小时"): assert s in REP or s in SPEC, s
(D / "parts_supp" / "S17_extraction.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("已写 parts_supp/S17_extraction.md：", sum(l.startswith("|") for l in out), "行表格；状态变量", len(STATE), "个；治疗行", len(ACT))
