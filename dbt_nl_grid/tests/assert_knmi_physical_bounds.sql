-- Verify KNMI physical bounds after nighttime drift clamping & short-gap interpolation.
SELECT
    station_id,
    validfrom_utc,
    wind_speed_10m_ms,
    solar_irradiance_wm2,
    air_temp_c
FROM {{ ref('int_knmi_10m_imputed') }}
WHERE (wind_speed_10m_ms IS NOT NULL AND (wind_speed_10m_ms < 0 OR wind_speed_10m_ms > 55))
   OR (solar_irradiance_wm2 IS NOT NULL AND (solar_irradiance_wm2 < 0 OR solar_irradiance_wm2 > 1400))
   OR (air_temp_c IS NOT NULL AND (air_temp_c < -40 OR air_temp_c > 50))
