from specs import load_specs

SEED = 20261109
SECONDS_PER_HOUR = 3600
MINUTES_PER_HOUR = 60
WINDOW_HOURS = 168
CARRY_O2_MIN = 14 * MINUTES_PER_HOUR
CARRY_RRT_MIN = 4 * MINUTES_PER_HOUR
CARRY_INFUSION_MIN = 4 * MINUTES_PER_HOUR
HOSPITAL_REPORTING_MIN_STAYS = 5
LAB_LOOKBACK_MIN = 7 * 24 * MINUTES_PER_HOUR
ICA_MIN_RESULTS = 20
INPUT_TRUNCATION_GAP_HOURS = 24
URINE_RECORD_MAX = 5000
FLUID_RECORD_MAX = 5000

RATE_CAPS = {c.name[:-5]: c.hi for c in load_specs().columns('action_hourly')
             if c.name.endswith('_rate')}


def metadata():
    return dict(seed=SEED, window_hours=WINDOW_HOURS,
                carry_o2_min=CARRY_O2_MIN, carry_rrt_min=CARRY_RRT_MIN,
                carry_infusion_min=CARRY_INFUSION_MIN, rate_caps=RATE_CAPS,
                hospital_reporting_min_stays=HOSPITAL_REPORTING_MIN_STAYS,
                lab_lookback_min=LAB_LOOKBACK_MIN, ica_min_results=ICA_MIN_RESULTS,
                input_truncation_gap_hours=INPUT_TRUNCATION_GAP_HOURS,
                urine_record_max=URINE_RECORD_MAX, fluid_record_max=FLUID_RECORD_MAX)
