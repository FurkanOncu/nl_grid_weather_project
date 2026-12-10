{{
    config(materialized='table')
}}

WITH spine AS (
    SELECT start_utc, end_utc
    FROM {{ ref('int_time_spine_15m') }}
),

tennet AS (
    SELECT *
    FROM {{ ref('stg_tennet_prices') }}
),

ned AS (
    SELECT *
    FROM {{ ref('int_ned_15m') }}
),

knmi AS (
    SELECT *
    FROM {{ ref('int_knmi_15m') }}
)

SELECT
    s.start_utc,
    s.end_utc,
    CAST(strftime(s.start_utc AT TIME ZONE 'Europe/Amsterdam', '%Y%m%d') AS INTEGER) AS local_date_key,
    CAST(strftime(s.start_utc, '%Y%m%d') AS INTEGER) AS utc_date_key,
    t.local_date,
    t.isp_number,

    -- TenneT imbalance pricing & grid state
    t.shortage_price_eur_mwh,
    t.surplus_price_eur_mwh,
    t.shortage_price_eur_mwh - t.surplus_price_eur_mwh AS imbalance_spread_eur_mwh,
    t.dispatch_up_price_eur_mwh,
    t.dispatch_down_price_eur_mwh,
    t.regulation_state,
    t.regulating_condition,
    t.has_incident_reserve_up,
    t.has_incident_reserve_down,
    COALESCE(t.surplus_price_eur_mwh < 0, FALSE) AS is_negative_surplus_price,
    COALESCE(t.shortage_price_eur_mwh < 0, FALSE) AS is_negative_shortage_price,
    COALESCE(t.regulation_state = 2, FALSE) AS is_dual_pricing_state,

    -- NED.nl 15m aligned generation (MWh) & power (MW) + forecast errors
    n.solar_actual_mwh,
    n.solar_actual_mw,
    n.solar_forecast_mw,
    n.solar_forecast_error_mw,

    n.wind_onshore_actual_mwh,
    n.wind_onshore_actual_mw,
    n.wind_onshore_forecast_mw,
    n.wind_onshore_forecast_error_mw,

    n.wind_offshore_actual_mwh,
    n.wind_offshore_actual_mw,
    n.wind_offshore_forecast_mw,
    n.wind_offshore_forecast_error_mw,

    n.wind_total_actual_mwh,
    n.wind_total_actual_mw,
    n.wind_total_forecast_mw,
    n.wind_total_forecast_error_mw,

    n.fossil_gas_actual_mwh,
    n.fossil_gas_actual_mw,
    n.fossil_gas_forecast_mw,
    n.fossil_gas_forecast_error_mw,

    n.total_renewable_actual_mwh,
    n.total_renewable_actual_mw,

    -- KNMI 15m aligned weather & 15m ramp deltas
    k.national_wind_speed_ms,
    k.coastal_wind_speed_ms,
    k.inland_wind_speed_ms,
    k.national_solar_irradiance_wm2,
    k.national_air_temp_c,
    k.delta_coastal_wind_ms,
    k.delta_national_wind_ms,
    k.delta_solar_irradiance_wm2,
    k.reporting_wind_stations,
    k.reporting_solar_stations,
    COALESCE(k.has_imputed_weather, FALSE) AS has_imputed_weather
FROM spine AS s
LEFT JOIN tennet AS t
    ON s.start_utc = t.start_utc
LEFT JOIN ned AS n
    ON s.start_utc = n.start_utc
LEFT JOIN knmi AS k
    ON s.start_utc = k.start_utc
ORDER BY s.start_utc
