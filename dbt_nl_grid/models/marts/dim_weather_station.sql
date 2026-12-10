{{
    config(materialized='table')
}}

SELECT
    station_id,
    MAX(station_name) AS station_name,
    BOOL_OR(is_coastal) AS is_coastal,
    CASE WHEN BOOL_OR(is_coastal) THEN 'Coastal' ELSE 'Inland' END AS station_zone,
    MAX(lon) AS lon,
    MAX(lat) AS lat,
    BOOL_OR(has_wind_sensor) AS has_wind_sensor,
    BOOL_OR(has_solar_sensor) AS has_solar_sensor,
    BOOL_OR(has_temp_sensor) AS has_temp_sensor,
    MIN(validfrom_utc) AS first_observation_utc,
    MAX(validto_utc) AS last_observation_utc,
    COUNT(*) AS total_10m_observations
FROM {{ ref('stg_knmi_weather') }}
GROUP BY station_id
ORDER BY station_id
