{{
    config(materialized='table')
}}

SELECT
    1 AS type_id,
    'wind_onshore' AS fuel_type,
    'Wind Onshore' AS display_name,
    TRUE AS is_renewable,
    TRUE AS is_weather_dependent,
    '10Min' AS source_granularity
UNION ALL
SELECT
    2 AS type_id,
    'solar' AS fuel_type,
    'Solar PV' AS display_name,
    TRUE AS is_renewable,
    TRUE AS is_weather_dependent,
    '10Min' AS source_granularity
UNION ALL
SELECT
    17 AS type_id,
    'wind_offshore' AS fuel_type,
    'Wind Offshore' AS display_name,
    TRUE AS is_renewable,
    TRUE AS is_weather_dependent,
    '10Min' AS source_granularity
UNION ALL
SELECT
    18 AS type_id,
    'fossil_gas' AS fuel_type,
    'Fossil Gas Power' AS display_name,
    FALSE AS is_renewable,
    FALSE AS is_weather_dependent,
    '15Min' AS source_granularity
