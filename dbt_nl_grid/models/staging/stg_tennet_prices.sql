{{
    config(materialized='view')
}}

WITH source_raw AS (
    SELECT
        time_interval_start_local,
        time_interval_end_local,
        isp,
        incident_reserve_up,
        incident_reserve_down,
        dispatch_up,
        dispatch_down,
        shortage,
        surplus,
        regulation_state,
        regulating_condition,
        mrid,
        price_unit,
        currency,
        ingested_at
    FROM {{ source('bronze', 'raw_tennet_prices') }}
),

typed AS (
    SELECT
        CAST(LEFT(time_interval_start_local, 10) AS DATE) AS local_date,
        CAST(isp AS INTEGER) AS isp_number,
        (
            (CAST(LEFT(time_interval_start_local, 10) AS TIMESTAMP) AT TIME ZONE 'Europe/Amsterdam')
            + (CAST(isp AS INTEGER) - 1) * INTERVAL '15 minutes'
        ) AS start_utc,
        (
            (CAST(LEFT(time_interval_start_local, 10) AS TIMESTAMP) AT TIME ZONE 'Europe/Amsterdam')
            + CAST(isp AS INTEGER) * INTERVAL '15 minutes'
        ) AS end_utc,
        TRY_CAST(NULLIF(TRIM(shortage), '') AS DOUBLE) AS shortage_price_eur_mwh,
        TRY_CAST(NULLIF(TRIM(surplus), '') AS DOUBLE) AS surplus_price_eur_mwh,
        TRY_CAST(NULLIF(TRIM(dispatch_up), '') AS DOUBLE) AS dispatch_up_price_eur_mwh,
        TRY_CAST(NULLIF(TRIM(dispatch_down), '') AS DOUBLE) AS dispatch_down_price_eur_mwh,
        CAST(regulation_state AS INTEGER) AS regulation_state,
        regulating_condition,
        COALESCE(UPPER(TRIM(incident_reserve_up)) = 'YES', FALSE) AS has_incident_reserve_up,
        COALESCE(UPPER(TRIM(incident_reserve_down)) = 'YES', FALSE) AS has_incident_reserve_down,
        mrid,
        price_unit,
        currency,
        ingested_at
    FROM source_raw
)

SELECT
    start_utc,
    end_utc,
    local_date,
    isp_number,
    shortage_price_eur_mwh,
    surplus_price_eur_mwh,
    dispatch_up_price_eur_mwh,
    dispatch_down_price_eur_mwh,
    regulation_state,
    regulating_condition,
    has_incident_reserve_up,
    has_incident_reserve_down,
    mrid,
    price_unit,
    currency,
    ingested_at
FROM typed
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY start_utc
    ORDER BY ingested_at DESC
) = 1
