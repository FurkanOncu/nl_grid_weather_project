{{
    config(materialized='table')
}}

WITH station_meta AS (
    SELECT DISTINCT
        station_id,
        station_name,
        is_coastal,
        lon,
        lat,
        has_wind_sensor,
        has_solar_sensor,
        has_temp_sensor
    FROM {{ ref('stg_knmi_weather') }}
),

time_bounds AS (
    SELECT
        MIN(validfrom_utc) AS min_ts,
        MAX(validfrom_utc) AS max_ts
    FROM {{ ref('stg_knmi_weather') }}
),

spine_10m AS (
    SELECT
        UNNEST(
            GENERATE_SERIES(
                time_bounds.min_ts,
                time_bounds.max_ts,
                INTERVAL '10 minutes'
            )
        ) AS validfrom_utc
    FROM time_bounds
),

grid AS (
    SELECT
        m.station_id,
        m.station_name,
        m.is_coastal,
        m.lon,
        m.lat,
        m.has_wind_sensor,
        m.has_solar_sensor,
        m.has_temp_sensor,
        s.validfrom_utc,
        s.validfrom_utc + INTERVAL '10 minutes' AS validto_utc,
        k.wind_speed_10m_ms AS ff_raw,
        k.solar_irradiance_wm2 AS qg_raw,
        k.air_temp_c AS ta_raw
    FROM station_meta AS m
    CROSS JOIN spine_10m AS s
    LEFT JOIN {{ ref('stg_knmi_weather') }} AS k
        ON m.station_id = k.station_id
       AND s.validfrom_utc = k.validfrom_utc
),

neighbors AS (
    SELECT
        *,
        LAST_VALUE(ff_raw IGNORE NULLS) OVER w_prev AS ff_prev,
        LAST_VALUE(CASE WHEN ff_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_prev AS ff_prev_ts,
        FIRST_VALUE(ff_raw IGNORE NULLS) OVER w_next AS ff_next,
        FIRST_VALUE(CASE WHEN ff_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_next AS ff_next_ts,

        LAST_VALUE(qg_raw IGNORE NULLS) OVER w_prev AS qg_prev,
        LAST_VALUE(CASE WHEN qg_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_prev AS qg_prev_ts,
        FIRST_VALUE(qg_raw IGNORE NULLS) OVER w_next AS qg_next,
        FIRST_VALUE(CASE WHEN qg_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_next AS qg_next_ts,

        LAST_VALUE(ta_raw IGNORE NULLS) OVER w_prev AS ta_prev,
        LAST_VALUE(CASE WHEN ta_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_prev AS ta_prev_ts,
        FIRST_VALUE(ta_raw IGNORE NULLS) OVER w_next AS ta_next,
        FIRST_VALUE(CASE WHEN ta_raw IS NOT NULL THEN validfrom_utc END IGNORE NULLS) OVER w_next AS ta_next_ts
    FROM grid
    WINDOW
        w_prev AS (PARTITION BY station_id ORDER BY validfrom_utc ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
        w_next AS (PARTITION BY station_id ORDER BY validfrom_utc ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)
),

imputed AS (
    SELECT
        station_id,
        station_name,
        is_coastal,
        lon,
        lat,
        has_wind_sensor,
        has_solar_sensor,
        has_temp_sensor,
        validfrom_utc,
        validto_utc,

        CASE
            WHEN NOT has_wind_sensor THEN NULL
            WHEN ff_raw IS NOT NULL THEN ff_raw
            WHEN ff_prev_ts IS NOT NULL
             AND ff_next_ts IS NOT NULL
             AND (EPOCH(ff_next_ts - ff_prev_ts) / 60.0 - 10.0) <= 30.0
                THEN ff_prev + (ff_next - ff_prev) * (EPOCH(validfrom_utc - ff_prev_ts) / EPOCH(ff_next_ts - ff_prev_ts))
            ELSE NULL
        END AS wind_speed_10m_ms,
        (
            has_wind_sensor
            AND ff_raw IS NULL
            AND ff_prev_ts IS NOT NULL
            AND ff_next_ts IS NOT NULL
            AND (EPOCH(ff_next_ts - ff_prev_ts) / 60.0 - 10.0) <= 30.0
        ) AS is_wind_imputed,

        CASE
            WHEN NOT has_solar_sensor THEN NULL
            WHEN qg_raw IS NOT NULL THEN qg_raw
            WHEN qg_prev_ts IS NOT NULL
             AND qg_next_ts IS NOT NULL
             AND (EPOCH(qg_next_ts - qg_prev_ts) / 60.0 - 10.0) <= 30.0
                THEN qg_prev + (qg_next - qg_prev) * (EPOCH(validfrom_utc - qg_prev_ts) / EPOCH(qg_next_ts - qg_prev_ts))
            ELSE NULL
        END AS solar_irradiance_wm2,
        (
            has_solar_sensor
            AND qg_raw IS NULL
            AND qg_prev_ts IS NOT NULL
            AND qg_next_ts IS NOT NULL
            AND (EPOCH(qg_next_ts - qg_prev_ts) / 60.0 - 10.0) <= 30.0
        ) AS is_solar_imputed,

        CASE
            WHEN NOT has_temp_sensor THEN NULL
            WHEN ta_raw IS NOT NULL THEN ta_raw
            WHEN ta_prev_ts IS NOT NULL
             AND ta_next_ts IS NOT NULL
             AND (EPOCH(ta_next_ts - ta_prev_ts) / 60.0 - 10.0) <= 30.0
                THEN ta_prev + (ta_next - ta_prev) * (EPOCH(validfrom_utc - ta_prev_ts) / EPOCH(ta_next_ts - ta_prev_ts))
            ELSE NULL
        END AS air_temp_c,
        (
            has_temp_sensor
            AND ta_raw IS NULL
            AND ta_prev_ts IS NOT NULL
            AND ta_next_ts IS NOT NULL
            AND (EPOCH(ta_next_ts - ta_prev_ts) / 60.0 - 10.0) <= 30.0
        ) AS is_temp_imputed
    FROM neighbors
)

SELECT
    *,
    (is_wind_imputed OR is_solar_imputed OR is_temp_imputed) AS is_imputed
FROM imputed
ORDER BY station_id, validfrom_utc
