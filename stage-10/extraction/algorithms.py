import re

from configuration import (MINUTES_PER_HOUR, SECONDS_PER_HOUR, WINDOW_HOURS,
                           CARRY_O2_MIN, CARRY_RRT_MIN, CARRY_INFUSION_MIN,
                           RATE_CAPS)


def _rel(name):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*', name):
        raise ValueError('SQL relation must be a qualified identifier')
    return '.'.join('"' + part + '"' for part in name.split('.'))


def _num(value):
    value = float(value)
    if not (-float('inf') < value < float('inf')):
        raise ValueError('Algorithm parameter must be finite')
    return repr(value)


def materialize(con, output, sql, temporary=False):
    con.execute('CREATE OR REPLACE ' + ('TEMP ' if temporary else '') +
                'TABLE ' + _rel(output) + ' AS ' + sql)
    return output


def hour_sql(time_expression):
    return 'CAST(floor((%s) / %d.0) AS SMALLINT)' % (time_expression, MINUTES_PER_HOUR)


def mimic_window_sql(stays):
    return f'''WITH a AS (
      SELECT *, CAST(death_sec IS NOT NULL AND death_sec >= 0
                         AND death_sec <= out_sec + {SECONDS_PER_HOUR} AS TINYINT) AS icu_death
      FROM {_rel(stays)}
    ), b AS (
      SELECT *, least(out_sec, CASE WHEN icu_death=1 THEN death_sec ELSE out_sec END) AS natural_end_sec
      FROM a
    ), c AS (
      SELECT *, least(natural_end_sec, {WINDOW_HOURS * SECONDS_PER_HOUR}) AS end_sec FROM b
    ) SELECT stay_id, icu_death,
        CASE WHEN icu_death=1 THEN death_sec/{SECONDS_PER_HOUR}.0 END AS death_hour,
        end_sec/{MINUTES_PER_HOUR}.0 AS end_min,
        end_sec/{SECONDS_PER_HOUR}.0 AS obs_end_h,
        CAST((end_sec + {SECONDS_PER_HOUR-1}) // {SECONDS_PER_HOUR} AS SMALLINT) AS obs_hours,
        CASE WHEN natural_end_sec > {WINDOW_HOURS * SECONDS_PER_HOUR} THEN 'truncated_168h'
             WHEN icu_death=1 THEN 'death' ELSE 'discharge' END AS end_reason
      FROM c'''


def grid_sql(cohort):
    return f'''SELECT c.stay_id, CAST(h AS SMALLINT) AS hour,
       CAST(h * {MINUTES_PER_HOUR} AS DOUBLE) AS start_min,
       least((h+1) * {MINUTES_PER_HOUR}, c.end_min)::DOUBLE AS end_min
       FROM {_rel(cohort)} c,
       unnest(range(0, CAST(ceil(c.end_min/{MINUTES_PER_HOUR}.0) AS BIGINT))) t(h)
       WHERE c.end_min > 0'''


def carry_level_sql(events, grid, ttl_min=CARRY_O2_MIN):
    ttl = _num(ttl_min)
    return f'''WITH ev AS (
      SELECT stay_id,event_min,max(level) AS level,
             (max(level) IS NULL AND bool_or(coalesce(stopped,false))) AS stopped
      FROM {_rel(events)} GROUP BY 1,2
    ), inside AS (
      SELECT g.stay_id,g.hour,count(*) AS n,max(e.level) AS level,
             (max(e.level) IS NULL AND bool_or(e.stopped)) AS stopped
      FROM {_rel(grid)} g JOIN ev e ON e.stay_id=g.stay_id
        AND floor(e.event_min/{MINUTES_PER_HOUR}.0)=g.hour
        AND e.event_min>=g.start_min AND e.event_min<g.end_min
      GROUP BY 1,2
    ), prior AS (
      SELECT g.stay_id,g.hour,e.event_min,e.level,e.stopped
      FROM {_rel(grid)} g ASOF LEFT JOIN ev e
        ON g.stay_id=e.stay_id AND g.start_min>e.event_min
    ) SELECT g.*,
       CASE WHEN i.n>0 THEN i.level
            WHEN p.event_min+{ttl}>g.start_min THEN p.level END AS level,
       CASE WHEN i.n>0 THEN i.stopped
            WHEN p.event_min+{ttl}>g.start_min THEN coalesce(p.stopped,false)
            ELSE false END AS stopped,
       (coalesce(i.n>0,false) OR coalesce(p.event_min+{ttl}>g.start_min,false)) AS has_evidence
    FROM {_rel(grid)} g LEFT JOIN inside i USING(stay_id,hour)
      LEFT JOIN prior p USING(stay_id,hour)'''


def interval_overlap_sql(intervals, grid):
    return f'''SELECT g.stay_id,g.hour,
       i.* EXCLUDE(stay_id,start_min,end_min),
       i.start_min AS interval_start_min,i.end_min AS interval_end_min,
       g.start_min AS hour_start_min,g.end_min AS hour_end_min,
       (g.end_min-g.start_min) AS hour_minutes,
       CASE WHEN i.end_min>i.start_min THEN i.end_min-i.start_min ELSE 0 END AS interval_minutes,
       CASE WHEN i.end_min>i.start_min
            THEN least(i.end_min,g.end_min)-greatest(i.start_min,g.start_min)
            ELSE 0 END AS overlap_min
    FROM {_rel(grid)} g JOIN {_rel(intervals)} i ON g.stay_id=i.stay_id AND (
       (i.end_min>i.start_min AND i.start_min<g.end_min AND i.end_min>g.start_min)
       OR ((i.end_min IS NULL OR i.end_min<=i.start_min)
           AND i.start_min>=g.start_min AND i.start_min<g.end_min))'''


def interval_hourly_sql(intervals, grid):
    return f'''WITH overlap_rows AS ({interval_overlap_sql(intervals,grid)}),
      hit AS (SELECT DISTINCT stay_id,hour FROM overlap_rows)
      SELECT g.stay_id,g.hour,CAST(h.stay_id IS NOT NULL AS TINYINT) AS evidence_on
      FROM {_rel(grid)} g LEFT JOIN hit h USING(stay_id,hour)'''


def evidence_carry_sql(events, grid, ttl_min=CARRY_RRT_MIN):
    return f'''WITH hit AS (
      SELECT DISTINCT g.stay_id,g.hour FROM {_rel(grid)} g JOIN {_rel(events)} e
       ON e.stay_id=g.stay_id AND e.event_min<g.end_min
       AND e.event_min+{_num(ttl_min)}>g.start_min
    ) SELECT g.stay_id,g.hour,CAST(h.stay_id IS NOT NULL AS TINYINT) AS evidence_on
      FROM {_rel(grid)} g LEFT JOIN hit h USING(stay_id,hour)'''


def fluid_hourly_sql(intervals, grid):
    return f'''WITH overlap_rows AS ({interval_overlap_sql(intervals,grid)}),
      f AS (SELECT stay_id,hour,sum(CASE WHEN interval_minutes>0
                   THEN amount*overlap_min/interval_minutes ELSE amount END
                   ORDER BY interval_start_min,interval_end_min,amount) AS fluid_ml
            FROM overlap_rows WHERE amount>0 GROUP BY 1,2)
      SELECT g.stay_id,g.hour,coalesce(f.fluid_ml,0)::DOUBLE AS fluid_ml
      FROM {_rel(grid)} g LEFT JOIN f USING(stay_id,hour)'''


def care_limit_sql(events, grid, cumulative=False):
    if cumulative:
        state = '''epochs AS (
          SELECT *,sum(CASE WHEN level=0 THEN 1 ELSE 0 END) OVER (
            PARTITION BY stay_id ORDER BY event_min ROWS UNBOUNDED PRECEDING) AS epoch
          FROM grouped
        ), states AS (
          SELECT stay_id,event_min,max(level) OVER (
            PARTITION BY stay_id,epoch ORDER BY event_min ROWS UNBOUNDED PRECEDING) AS level
          FROM epochs
        )'''
    else:
        state = 'states AS (SELECT * FROM grouped)'
    return f'''WITH grouped AS (
      SELECT stay_id,event_min,max(level) AS level FROM {_rel(events)}
      WHERE level IS NOT NULL GROUP BY 1,2
    ), {state}
    SELECT g.stay_id,g.hour,CAST(s.level AS TINYINT) AS care_limit
    FROM {_rel(grid)} g ASOF LEFT JOIN states s
      ON g.stay_id=s.stay_id AND g.end_min>s.event_min'''


def gcs_hourly_sql(events, grid, db='eicu'):
    if db not in ('mimic','eicu'):
        raise ValueError('Unknown GCS database')
    agg = 'median' if db == 'mimic' else 'min'
    return f'''WITH points AS (
      SELECT e.stay_id,e.event_min,g.hour,
       {agg}(value) FILTER(WHERE variable='gcs_eye') AS eye,
       {agg}(value) FILTER(WHERE variable='gcs_verbal') AS verbal,
       {agg}(value) FILTER(WHERE variable='gcs_motor') AS motor,
       min(value) FILTER(WHERE variable='gcs') AS total,
       bool_or(variable='gcs') AS total_seen,
       bool_or(coalesce(verbal_untestable,false)) AS vu,
       bool_or(coalesce(unable,false)) AS un
      FROM {_rel(events)} e JOIN {_rel(grid)} g ON e.stay_id=g.stay_id
       AND floor(e.event_min/{MINUTES_PER_HOUR}.0)=g.hour
       AND e.event_min>=g.start_min AND e.event_min<g.end_min
      GROUP BY 1,2,3
    ), scored AS (
      SELECT *,CASE WHEN total_seen THEN total ELSE eye+verbal+motor END AS score
      FROM points
    ), best AS (
      SELECT * FROM scored WHERE score IS NOT NULL
      QUALIFY row_number() OVER(PARTITION BY stay_id,hour ORDER BY score,event_min DESC)=1
    ), fallback AS (
      SELECT stay_id,hour,
       arg_max(eye,event_min) AS eye,arg_max(verbal,event_min) AS verbal,
       arg_max(motor,event_min) AS motor,
       bool_or(vu) AS vu,bool_or(un) AS un
      FROM scored GROUP BY 1,2
    ) SELECT g.stay_id,g.hour,
       CASE WHEN b.score IS NOT NULL THEN b.eye ELSE f.eye END AS gcs_eye,
       CASE WHEN b.score IS NOT NULL THEN b.verbal ELSE f.verbal END AS gcs_verbal,
       CASE WHEN b.score IS NOT NULL THEN b.motor ELSE f.motor END AS gcs_motor,
       b.score AS gcs,
       CAST(f.vu AS TINYINT) AS gcs_verbal_untestable,
       {'NULL::TINYINT' if db == 'mimic' else 'CAST(f.un AS TINYINT)'} AS gcs_unable
    FROM {_rel(grid)} g LEFT JOIN best b USING(stay_id,hour)
      LEFT JOIN fallback f USING(stay_id,hour)'''


def lab_dedup_sql(candidates):
    return f'''WITH eligible AS (
      SELECT * FROM {_rel(candidates)}
      WHERE value IS NOT NULL AND (variable NOT IN ('ph','pao2','paco2','be')
                                  OR arterial IS DISTINCT FROM 0)
    ), ranked AS (
      SELECT *,dense_rank() OVER(PARTITION BY stay_id,variable,source_rank,draw_min
                                ORDER BY avail_min ASC NULLS LAST) AS rnk
      FROM eligible
    ) SELECT stay_id,variable,min(source) AS source,source_rank,draw_min,avail_min,
        median(value) AS value,
        CASE WHEN count(arterial)<count(*) THEN NULL ELSE min(arterial) END AS arterial
      FROM ranked WHERE rnk=1 GROUP BY stay_id,variable,source_rank,draw_min,avail_min'''


def lab_hourly_sql(dedup, grid, clock='draw'):
    if clock not in ('draw','avail'):
        raise ValueError('Lab clock must be draw or avail')
    time = 'draw_min' if clock == 'draw' else 'avail_min'
    return f'''SELECT d.*,g.hour FROM {_rel(dedup)} d JOIN {_rel(grid)} g
      ON d.stay_id=g.stay_id AND floor(d.{time}/{MINUTES_PER_HOUR}.0)=g.hour
      AND d.{time}>=g.start_min AND d.{time}<g.end_min
      WHERE d.draw_min>=0 AND (d.variable NOT IN ('ph','pao2','paco2','be')
                               OR d.arterial IS DISTINCT FROM 0)
      QUALIFY row_number() OVER(PARTITION BY d.stay_id,g.hour,d.variable
        ORDER BY d.source_rank,d.draw_min DESC,d.avail_min ASC NULLS LAST,d.source)=1'''


def urine_hourly_sql(events, grid):
    return f'''WITH u AS (
      SELECT g.stay_id,g.hour,bool_or(coalesce(e.irrigation,false)) AS irrig,
        count(e.value) FILTER(WHERE NOT coalesce(e.irrigation,false)) AS n,
        sum(e.value ORDER BY e.event_min,e.value) FILTER(WHERE NOT coalesce(e.irrigation,false)) AS volume
      FROM {_rel(grid)} g JOIN {_rel(events)} e ON e.stay_id=g.stay_id
        AND floor(e.event_min/{MINUTES_PER_HOUR}.0)=g.hour
        AND e.event_min>=g.start_min AND e.event_min<g.end_min GROUP BY 1,2
    ) SELECT g.stay_id,g.hour,
       CASE WHEN u.irrig THEN NULL ELSE u.volume END AS urine,
       coalesce(u.n,0) AS urine_n,CAST(coalesce(u.irrig,false) AS TINYINT) AS urine_irrig
      FROM {_rel(grid)} g LEFT JOIN u USING(stay_id,hour)'''


def eicu_pump_segments_sql(events, cohort, drug=None):
    if drug is not None and drug not in RATE_CAPS:
        raise ValueError('Unknown rate-cap drug')
    cap = 'false' if drug is None else 'rate>' + _num(RATE_CAPS[drug])
    ttl = _num(CARRY_INFUSION_MIN)
    return f'''WITH grouped AS (
      SELECT e.stay_id,e.event_min,max(e.on_state) AS on_state,
        median(e.rate) FILTER(WHERE e.on_state=1 AND isfinite(e.rate)) AS rate,
        bool_or(e.on_state=1 AND ({cap})) AS over_cap
      FROM {_rel(events)} e JOIN {_rel(cohort)} c USING(stay_id)
      WHERE e.on_state IN (0,1) AND e.event_min>=-{ttl} AND e.event_min<c.end_min
      GROUP BY 1,2
    ), timeline AS (
      SELECT e.*,c.end_min AS window_end,
        coalesce(lead(e.event_min) OVER(PARTITION BY e.stay_id ORDER BY e.event_min),c.end_min) AS next_min
      FROM grouped e JOIN {_rel(cohort)} c USING(stay_id)
    ), first_event AS (
      SELECT stay_id,min(event_min) AS first_min FROM grouped GROUP BY 1
    ), segments AS (
      SELECT c.stay_id,0::DOUBLE AS start_min,
        least(coalesce(f.first_min,c.end_min),c.end_min)::DOUBLE AS end_min,
        CASE WHEN c.reported=1 THEN 0 ELSE NULL END::TINYINT AS on_state,
        CASE WHEN c.reported=1 THEN 0 ELSE NULL END::DOUBLE AS rate
      FROM {_rel(cohort)} c LEFT JOIN first_event f USING(stay_id)
      UNION ALL
      SELECT stay_id,greatest(event_min,0),
        least(next_min,window_end,CASE WHEN on_state=1 THEN event_min+{ttl} ELSE window_end END),
        on_state,CASE WHEN on_state=0 THEN 0 WHEN over_cap THEN NULL ELSE rate END
      FROM timeline
      UNION ALL
      SELECT stay_id,greatest(event_min+{ttl},0),least(next_min,window_end),
        NULL::TINYINT,NULL::DOUBLE
      FROM timeline WHERE on_state=1 AND next_min>event_min+{ttl}
    ) SELECT * FROM segments WHERE end_min>start_min'''


def pump_hourly_sql(segments, grid, drug=None, default_state=0):
    if drug is not None and drug not in RATE_CAPS:
        raise ValueError('Unknown rate-cap drug')
    default = 'NULL' if default_state is None else str(default_state)
    cap = 'false' if drug is None else 's.rate>' + _num(RATE_CAPS[drug])
    return f'''WITH clipped AS (
      SELECT g.stay_id,g.hour,greatest(s.start_min,g.start_min) AS a,
        least(s.end_min,g.end_min) AS b,s.on_state,s.rate,
        s.on_state=1 AND (s.rate IS NULL OR NOT isfinite(s.rate) OR {cap}) AS bad_rate
      FROM {_rel(grid)} g JOIN {_rel(segments)} s ON g.stay_id=s.stay_id
        AND s.start_min<g.end_min AND s.end_min>g.start_min AND s.end_min>s.start_min
    ), sums AS (
      SELECT stay_id,hour,bool_or(on_state=1) AS has_on,
        bool_or(on_state IS NULL) AS has_unknown,bool_or(bad_rate) AS bad_rate,
        sum(CASE WHEN on_state=1 THEN rate*(b-a) ELSE 0 END
             ORDER BY a,b,on_state NULLS LAST,rate NULLS LAST) AS amount
      FROM clipped GROUP BY 1,2
    ), edges AS (
      SELECT DISTINCT stay_id,hour,a,b FROM clipped
    ), previous AS (
      SELECT *,max(b) OVER(PARTITION BY stay_id,hour ORDER BY a,b
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS previous_end
      FROM edges
    ), covered AS (
      SELECT stay_id,hour,sum(greatest(b-greatest(a,coalesce(previous_end,a)),0)
        ORDER BY a,b) AS covered_minutes FROM previous GROUP BY 1,2
    ), status AS (
      SELECT g.stay_id,g.hour,g.end_min-g.start_min AS duration,
        coalesce(s.has_on,false) AS has_on,
        (coalesce(s.has_unknown,false) OR
          (({default}) IS NULL AND coalesce(c.covered_minutes,0)<g.end_min-g.start_min)) AS has_unknown,
        coalesce(s.bad_rate,false) AS bad_rate,s.amount
      FROM {_rel(grid)} g LEFT JOIN sums s USING(stay_id,hour)
        LEFT JOIN covered c USING(stay_id,hour)
    ) SELECT stay_id,hour,
        CASE WHEN has_on THEN 1 WHEN has_unknown THEN NULL ELSE 0 END::TINYINT AS on_state,
        CASE WHEN has_unknown OR bad_rate THEN NULL
             WHEN has_on THEN amount/duration ELSE 0 END::DOUBLE AS rate
      FROM status'''
