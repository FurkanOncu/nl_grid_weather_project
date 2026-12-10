-- Verify 10m -> 15m overlap resampling preserves daily MWh within < 0.01% on complete UTC days.
WITH daily_10m AS (
    SELECT
        CAST(validfrom_utc AT TIME ZONE 'UTC' AS DATE) AS utc_date,
        SUM(generation_mwh) AS total_10m_mwh,
        COUNT(*) AS row_count_10m
    FROM {{ ref('stg_ned_utilization') }}
    WHERE classification = 'actual'
      AND fuel_type IN ('solar', 'wind_onshore', 'wind_offshore')
    GROUP BY 1
    HAVING COUNT(*) = 432  -- 3 fuels x 144 10-min intervals
),

daily_15m AS (
    SELECT
        CAST(start_utc AT TIME ZONE 'UTC' AS DATE) AS utc_date,
        SUM(
            COALESCE(solar_actual_mwh, 0.0)
            + COALESCE(wind_onshore_actual_mwh, 0.0)
            + COALESCE(wind_offshore_actual_mwh, 0.0)
        ) AS total_15m_mwh,
        COUNT(*) AS row_count_15m
    FROM {{ ref('int_ned_15m') }}
    GROUP BY 1
    HAVING COUNT(*) = 96
)

SELECT
    a.utc_date,
    a.total_10m_mwh,
    b.total_15m_mwh,
    ABS(b.total_15m_mwh - a.total_10m_mwh) / NULLIF(a.total_10m_mwh, 0) AS rel_diff
FROM daily_10m AS a
INNER JOIN daily_15m AS b
    ON a.utc_date = b.utc_date
WHERE ABS(b.total_15m_mwh - a.total_10m_mwh) / NULLIF(a.total_10m_mwh, 0) > 0.0001
