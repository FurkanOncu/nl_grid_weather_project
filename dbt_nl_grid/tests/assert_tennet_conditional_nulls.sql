-- Verify TenneT structural NULL semantics against observed market invariants:
--   * Pure upward (state = 1): dispatch_up must be populated (unless 0/0 settlement).
--   * Pure downward (state = -1): dispatch_down must be populated (unless 0/0 settlement).
--   * Dual pricing (state = 2): at least one directional dispatch price must be populated.
SELECT
    start_utc,
    regulation_state,
    shortage_price_eur_mwh,
    surplus_price_eur_mwh,
    dispatch_up_price_eur_mwh,
    dispatch_down_price_eur_mwh
FROM {{ ref('stg_tennet_prices') }}
WHERE (
    regulation_state = 1
    AND dispatch_up_price_eur_mwh IS NULL
    AND NOT (shortage_price_eur_mwh = 0.0 AND surplus_price_eur_mwh = 0.0)
)
   OR (
    regulation_state = -1
    AND dispatch_down_price_eur_mwh IS NULL
    AND NOT (shortage_price_eur_mwh = 0.0 AND surplus_price_eur_mwh = 0.0)
)
   OR (
    regulation_state = 2
    AND dispatch_up_price_eur_mwh IS NULL
    AND dispatch_down_price_eur_mwh IS NULL
)
