{{
    config(materialized='view')
}}

WITH source_raw AS (
    SELECT
        station_id,
        station_name,
        is_coastal,
        lon,
        lat,
        timestamp_utc,
        ff,
        qg,
        ta,
        has_wind_sensor,
        has_solar_sensor,
        has_temp_sensor,
        ingested_at
    FROM {{ source('bronze', 'raw_knmi_weather') }}
),

cleaned AS (
    SELECT
        station_id,
        station_name,
        is_coastal,
        lon,
        lat,
        CAST(timestamp_utc AS TIMESTAMPTZ) - INTERVAL '10 minutes' AS validfrom_utc,
        CAST(timestamp_utc AS TIMESTAMPTZ) AS validto_utc,
        CAST(ff AS DOUBLE) AS wind_speed_10m_ms,
        CASE
            WHEN qg IS NULL THEN NULL
            WHEN qg < 0 THEN 0.0
            ELSE CAST(qg AS DOUBLE)
        END AS solar_irradiance_wm2,
        CAST(ta AS DOUBLE) AS air_temp_c,
        has_wind_sensor,
        has_solar_sensor,
        has_temp_sensor,
        ingested_at
    FROM source_raw
)

SELECT
    station_id,
    station_name,
    is_coastal,
    lon,
    lat,
    validfrom_utc,
    validto_utc,
    wind_speed_10m_ms,
    solar_irradiance_wm2,
    air_temp_c,
    has_wind_sensor,
    has_solar_sensor,
    has_temp_sensor,
    ingested_at
FROM cleaned
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY station_id, validfrom_utc
    ORDER BY ingested_at DESC
) = 1
