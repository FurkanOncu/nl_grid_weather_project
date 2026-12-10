{{
    config(materialized='table')
}}

WITH spine AS (
    SELECT start_utc, end_utc
    FROM {{ ref('int_time_spine_15m') }}
),

enriched AS (
    SELECT
        start_utc,
        end_utc,
        start_utc AT TIME ZONE 'Europe/Amsterdam' AS start_local_ts,
        start_utc AT TIME ZONE 'UTC' AS start_utc_ts,
        CAST(start_utc AT TIME ZONE 'Europe/Amsterdam' AS DATE) AS local_date,
        CAST(start_utc AT TIME ZONE 'UTC' AS DATE) AS utc_date,
        CAST(strftime(start_utc AT TIME ZONE 'Europe/Amsterdam', '%Y%m%d') AS INTEGER) AS local_date_key,
        CAST(strftime(start_utc, '%Y%m%d') AS INTEGER) AS utc_date_key,
        EXTRACT(YEAR FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_year,
        EXTRACT(MONTH FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_month,
        strftime(start_utc AT TIME ZONE 'Europe/Amsterdam', '%B') AS local_month_name,
        EXTRACT(DAY FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_day,
        EXTRACT(HOUR FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_hour,
        EXTRACT(MINUTE FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_minute,
        EXTRACT(ISODOW FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER AS local_iso_dow,
        strftime(start_utc AT TIME ZONE 'Europe/Amsterdam', '%A') AS local_day_name,
        EXTRACT(ISODOW FROM start_utc AT TIME ZONE 'Europe/Amsterdam')::INTEGER IN (6, 7) AS is_weekend,
        EXTRACT(HOUR FROM start_utc AT TIME ZONE 'UTC')::INTEGER AS utc_hour,
        (EPOCH((start_utc AT TIME ZONE 'Europe/Amsterdam') - (start_utc AT TIME ZONE 'UTC')) / 3600.0)::INTEGER AS utc_offset_hours
    FROM spine
)

SELECT
    start_utc,
    end_utc,
    local_date_key,
    utc_date_key,
    local_date,
    utc_date,
    local_year,
    local_month,
    local_month_name,
    local_day,
    local_hour,
    local_minute,
    local_iso_dow,
    local_day_name,
    is_weekend,
    utc_hour,
    utc_offset_hours,
    utc_offset_hours = 2 AS is_dst,
    CASE WHEN utc_offset_hours = 2 THEN 'CEST' ELSE 'CET' END AS amsterdam_tz_abbr,
    CASE
        WHEN local_month IN (12, 1, 2) THEN 'Winter'
        WHEN local_month IN (3, 4, 5) THEN 'Spring'
        WHEN local_month IN (6, 7, 8) THEN 'Summer'
        ELSE 'Autumn'
    END AS season,
    COUNT(*) OVER (PARTITION BY local_date) AS local_day_isp_count,
    COUNT(*) OVER (PARTITION BY local_date) != 96 AS is_dst_transition_day
FROM enriched
ORDER BY start_utc
