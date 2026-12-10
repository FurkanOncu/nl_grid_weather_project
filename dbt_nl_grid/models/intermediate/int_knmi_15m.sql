{{
    config(materialized='table')
}}

WITH spine AS (
    SELECT start_utc, end_utc
    FROM {{ ref('int_time_spine_15m') }}
),

knmi AS (
    SELECT
        station_id,
        station_name,
        is_coastal,
        validfrom_utc,
        validto_utc,
        wind_speed_10m_ms,
        solar_irradiance_wm2,
        air_temp_c,
        has_wind_sensor,
        has_solar_sensor,
        has_temp_sensor,
        is_imputed
    FROM {{ ref('int_knmi_10m_imputed') }}
),

station_15m AS (
    SELECT
        s.start_utc,
        k.station_id,
        k.is_coastal,
        k.has_wind_sensor,
        k.has_solar_sensor,
        k.has_temp_sensor,
        SUM(
            CASE WHEN k.wind_speed_10m_ms IS NOT NULL
                THEN k.wind_speed_10m_ms * EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ) / NULLIF(SUM(
            CASE WHEN k.wind_speed_10m_ms IS NOT NULL
                THEN EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ), 0) AS wind_speed_10m_ms,
        SUM(
            CASE WHEN k.solar_irradiance_wm2 IS NOT NULL
                THEN k.solar_irradiance_wm2 * EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ) / NULLIF(SUM(
            CASE WHEN k.solar_irradiance_wm2 IS NOT NULL
                THEN EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ), 0) AS solar_irradiance_wm2,
        SUM(
            CASE WHEN k.air_temp_c IS NOT NULL
                THEN k.air_temp_c * EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ) / NULLIF(SUM(
            CASE WHEN k.air_temp_c IS NOT NULL
                THEN EPOCH(LEAST(s.end_utc, k.validto_utc) - GREATEST(s.start_utc, k.validfrom_utc))
            END
        ), 0) AS air_temp_c,
        BOOL_OR(k.is_imputed) AS any_sensor_imputed
    FROM spine AS s
    INNER JOIN knmi AS k
        ON TIME_BUCKET(INTERVAL '30 minutes', s.start_utc) = TIME_BUCKET(INTERVAL '30 minutes', k.validfrom_utc)
       AND k.validfrom_utc < s.end_utc
       AND k.validto_utc > s.start_utc
    GROUP BY s.start_utc, k.station_id, k.is_coastal, k.has_wind_sensor, k.has_solar_sensor, k.has_temp_sensor
),

national_15m AS (
    SELECT
        start_utc,
        AVG(CASE WHEN has_wind_sensor THEN wind_speed_10m_ms END) AS national_wind_speed_ms,
        AVG(CASE WHEN is_coastal AND has_wind_sensor THEN wind_speed_10m_ms END) AS coastal_wind_speed_ms,
        AVG(CASE WHEN NOT is_coastal AND has_wind_sensor THEN wind_speed_10m_ms END) AS inland_wind_speed_ms,
        AVG(CASE WHEN has_solar_sensor THEN solar_irradiance_wm2 END) AS national_solar_irradiance_wm2,
        AVG(CASE WHEN has_temp_sensor THEN air_temp_c END) AS national_air_temp_c,
        COUNT(DISTINCT CASE WHEN wind_speed_10m_ms IS NOT NULL THEN station_id END) AS reporting_wind_stations,
        COUNT(DISTINCT CASE WHEN solar_irradiance_wm2 IS NOT NULL THEN station_id END) AS reporting_solar_stations,
        BOOL_OR(any_sensor_imputed) AS has_imputed_weather
    FROM station_15m
    GROUP BY start_utc
)

SELECT
    start_utc,
    national_wind_speed_ms,
    coastal_wind_speed_ms,
    inland_wind_speed_ms,
    national_solar_irradiance_wm2,
    national_air_temp_c,
    coastal_wind_speed_ms - LAG(coastal_wind_speed_ms) OVER (ORDER BY start_utc) AS delta_coastal_wind_ms,
    national_wind_speed_ms - LAG(national_wind_speed_ms) OVER (ORDER BY start_utc) AS delta_national_wind_ms,
    national_solar_irradiance_wm2 - LAG(national_solar_irradiance_wm2) OVER (ORDER BY start_utc) AS delta_solar_irradiance_wm2,
    reporting_wind_stations,
    reporting_solar_stations,
    has_imputed_weather
FROM national_15m
ORDER BY start_utc
