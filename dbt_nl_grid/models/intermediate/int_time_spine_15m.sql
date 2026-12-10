{{
    config(materialized='table')
}}

WITH bounds AS (
    SELECT
        MIN(start_utc) AS min_start_utc,
        MAX(start_utc) AS max_start_utc
    FROM {{ ref('stg_tennet_prices') }}
),

spine AS (
    SELECT
        UNNEST(
            GENERATE_SERIES(
                bounds.min_start_utc,
                bounds.max_start_utc,
                INTERVAL '15 minutes'
            )
        ) AS start_utc
    FROM bounds
)

SELECT
    start_utc,
    start_utc + INTERVAL '15 minutes' AS end_utc
FROM spine
ORDER BY start_utc
