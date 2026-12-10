{{
    config(materialized='view')
}}

WITH source_raw AS (
    SELECT
        ned_id,
        point_uri,
        type_uri,
        granularity_uri,
        granularity_tz_uri,
        activity_uri,
        classification_uri,
        capacity,
        volume,
        percentage,
        emission,
        emissionfactor,
        validfrom,
        validto,
        lastupdate,
        ingested_at
    FROM {{ source('bronze', 'raw_ned_utilization') }}
),

parsed AS (
    SELECT
        ned_id,
        CAST(LIST_EXTRACT(STRING_SPLIT(point_uri, '/'), -1) AS INTEGER) AS point_id,
        CAST(LIST_EXTRACT(STRING_SPLIT(type_uri, '/'), -1) AS INTEGER) AS type_id,
        CAST(LIST_EXTRACT(STRING_SPLIT(granularity_uri, '/'), -1) AS INTEGER) AS granularity_id,
        CAST(LIST_EXTRACT(STRING_SPLIT(activity_uri, '/'), -1) AS INTEGER) AS activity_id,
        CAST(LIST_EXTRACT(STRING_SPLIT(classification_uri, '/'), -1) AS INTEGER) AS classification_id,
        CASE CAST(LIST_EXTRACT(STRING_SPLIT(type_uri, '/'), -1) AS INTEGER)
            WHEN 1 THEN 'wind_onshore'
            WHEN 2 THEN 'solar'
            WHEN 17 THEN 'wind_offshore'
            WHEN 18 THEN 'fossil_gas'
            ELSE 'other'
        END AS fuel_type,
        CASE CAST(LIST_EXTRACT(STRING_SPLIT(classification_uri, '/'), -1) AS INTEGER)
            WHEN 1 THEN 'forecast'
            WHEN 2 THEN 'actual'
            WHEN 3 THEN 'backcast'
            ELSE 'unknown'
        END AS classification,
        CAST(validfrom AS TIMESTAMPTZ) AS validfrom_utc,
        CAST(validto AS TIMESTAMPTZ) AS validto_utc,
        CAST(lastupdate AS TIMESTAMPTZ) AS lastupdate_utc,
        CAST(capacity AS DOUBLE) / 1000.0 AS capacity_mw,
        CAST(volume AS DOUBLE) / 1000.0 AS generation_mwh,
        CAST(percentage AS DOUBLE) AS utilization_ratio,
        CAST(emission AS DOUBLE) AS emission_kg,
        CAST(emissionfactor AS DOUBLE) AS emission_factor,
        ingested_at
    FROM source_raw
)

SELECT
    ned_id,
    point_id,
    type_id,
    granularity_id,
    activity_id,
    classification_id,
    fuel_type,
    classification,
    validfrom_utc,
    validto_utc,
    lastupdate_utc,
    EPOCH(lastupdate_utc - validfrom_utc) / 3600.0 AS revision_lag_hours,
    capacity_mw,
    generation_mwh,
    utilization_ratio,
    emission_kg,
    emission_factor,
    ingested_at
FROM parsed
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY validfrom_utc, type_id, classification_id
    ORDER BY lastupdate_utc DESC, ingested_at DESC
) = 1
