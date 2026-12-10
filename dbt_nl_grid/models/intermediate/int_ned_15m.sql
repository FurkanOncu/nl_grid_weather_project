{{
    config(materialized='table')
}}

WITH spine AS (
    SELECT start_utc, end_utc
    FROM {{ ref('int_time_spine_15m') }}
),

ned AS (
    SELECT
        validfrom_utc,
        validto_utc,
        fuel_type,
        classification,
        capacity_mw,
        generation_mwh
    FROM {{ ref('stg_ned_utilization') }}
    WHERE classification IN ('actual', 'forecast')
      AND fuel_type IN ('solar', 'wind_onshore', 'wind_offshore', 'fossil_gas')
),

interval_overlaps AS (
    SELECT
        s.start_utc,
        n.fuel_type,
        n.classification,
        EPOCH(LEAST(s.end_utc, n.validto_utc) - GREATEST(s.start_utc, n.validfrom_utc)) AS overlap_sec,
        EPOCH(n.validto_utc - n.validfrom_utc) AS interval_sec,
        n.capacity_mw,
        n.generation_mwh
    FROM spine AS s
    INNER JOIN ned AS n
        ON TIME_BUCKET(INTERVAL '30 minutes', s.start_utc) = TIME_BUCKET(INTERVAL '30 minutes', n.validfrom_utc)
       AND n.validfrom_utc < s.end_utc
       AND n.validto_utc > s.start_utc
    WHERE EPOCH(LEAST(s.end_utc, n.validto_utc) - GREATEST(s.start_utc, n.validfrom_utc)) > 0
),

aggregated AS (
    SELECT
        start_utc,
        fuel_type,
        classification,
        SUM(generation_mwh * (overlap_sec / interval_sec)) AS generation_mwh,
        SUM(capacity_mw * overlap_sec) / NULLIF(SUM(overlap_sec), 0) AS capacity_mw
    FROM interval_overlaps
    GROUP BY start_utc, fuel_type, classification
),

pivoted AS (
    SELECT
        start_utc,
        MAX(CASE WHEN fuel_type = 'solar' AND classification = 'actual' THEN generation_mwh END) AS solar_actual_mwh,
        MAX(CASE WHEN fuel_type = 'solar' AND classification = 'actual' THEN capacity_mw END) AS solar_actual_mw,
        MAX(CASE WHEN fuel_type = 'solar' AND classification = 'forecast' THEN capacity_mw END) AS solar_forecast_mw,

        MAX(CASE WHEN fuel_type = 'wind_onshore' AND classification = 'actual' THEN generation_mwh END) AS wind_onshore_actual_mwh,
        MAX(CASE WHEN fuel_type = 'wind_onshore' AND classification = 'actual' THEN capacity_mw END) AS wind_onshore_actual_mw,
        MAX(CASE WHEN fuel_type = 'wind_onshore' AND classification = 'forecast' THEN capacity_mw END) AS wind_onshore_forecast_mw,

        MAX(CASE WHEN fuel_type = 'wind_offshore' AND classification = 'actual' THEN generation_mwh END) AS wind_offshore_actual_mwh,
        MAX(CASE WHEN fuel_type = 'wind_offshore' AND classification = 'actual' THEN capacity_mw END) AS wind_offshore_actual_mw,
        MAX(CASE WHEN fuel_type = 'wind_offshore' AND classification = 'forecast' THEN capacity_mw END) AS wind_offshore_forecast_mw,

        MAX(CASE WHEN fuel_type = 'fossil_gas' AND classification = 'actual' THEN generation_mwh END) AS fossil_gas_actual_mwh,
        MAX(CASE WHEN fuel_type = 'fossil_gas' AND classification = 'actual' THEN capacity_mw END) AS fossil_gas_actual_mw,
        MAX(CASE WHEN fuel_type = 'fossil_gas' AND classification = 'forecast' THEN capacity_mw END) AS fossil_gas_forecast_mw
    FROM aggregated
    GROUP BY start_utc
)

SELECT
    start_utc,
    solar_actual_mwh,
    solar_actual_mw,
    solar_forecast_mw,
    solar_actual_mw - solar_forecast_mw AS solar_forecast_error_mw,

    wind_onshore_actual_mwh,
    wind_onshore_actual_mw,
    wind_onshore_forecast_mw,
    wind_onshore_actual_mw - wind_onshore_forecast_mw AS wind_onshore_forecast_error_mw,

    wind_offshore_actual_mwh,
    wind_offshore_actual_mw,
    wind_offshore_forecast_mw,
    wind_offshore_actual_mw - wind_offshore_forecast_mw AS wind_offshore_forecast_error_mw,

    COALESCE(wind_onshore_actual_mwh, 0.0) + COALESCE(wind_offshore_actual_mwh, 0.0) AS wind_total_actual_mwh,
    COALESCE(wind_onshore_actual_mw, 0.0) + COALESCE(wind_offshore_actual_mw, 0.0) AS wind_total_actual_mw,
    COALESCE(wind_onshore_forecast_mw, 0.0) + COALESCE(wind_offshore_forecast_mw, 0.0) AS wind_total_forecast_mw,
    (COALESCE(wind_onshore_actual_mw, 0.0) + COALESCE(wind_offshore_actual_mw, 0.0))
        - (COALESCE(wind_onshore_forecast_mw, 0.0) + COALESCE(wind_offshore_forecast_mw, 0.0))
        AS wind_total_forecast_error_mw,

    fossil_gas_actual_mwh,
    fossil_gas_actual_mw,
    fossil_gas_forecast_mw,
    fossil_gas_actual_mw - fossil_gas_forecast_mw AS fossil_gas_forecast_error_mw,

    COALESCE(solar_actual_mwh, 0.0)
        + COALESCE(wind_onshore_actual_mwh, 0.0)
        + COALESCE(wind_offshore_actual_mwh, 0.0) AS total_renewable_actual_mwh,
    COALESCE(solar_actual_mw, 0.0)
        + COALESCE(wind_onshore_actual_mw, 0.0)
        + COALESCE(wind_offshore_actual_mw, 0.0) AS total_renewable_actual_mw
FROM pivoted
ORDER BY start_utc
