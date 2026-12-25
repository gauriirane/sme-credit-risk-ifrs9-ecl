-- =============================================================================
-- 02_vintage_and_lgd.sql
-- Purpose: Production SQL analytics (CTEs & Window Functions) producing:
--   1. Annual Origination Vintage Cumulative Default Curves (12m–84m MOB)
--   2. Empirical Gross LGD vs. Bank Net LGD (Guarantee Shield) by Sector
--   3. Annual Default Rate joined to FRED Macro (Unemployment Δ & GDP YoY%)
-- =============================================================================

-- 1. Origination Vintage Cumulative Default Curves (MOB = Months on Book)
WITH vintage_base AS (
    SELECT
        approval_fy,
        COUNT(*) AS cohort_loans,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 12 THEN 1 ELSE 0 END) AS d_12m,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 24 THEN 1 ELSE 0 END) AS d_24m,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 36 THEN 1 ELSE 0 END) AS d_36m,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 48 THEN 1 ELSE 0 END) AS d_48m,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 60 THEN 1 ELSE 0 END) AS d_60m,
        SUM(CASE WHEN is_default = 1 AND months_to_default <= 84 THEN 1 ELSE 0 END) AS d_84m,
        SUM(is_default)                                                              AS d_lifetime
    FROM loans_clean
    GROUP BY approval_fy
)
SELECT
    approval_fy,
    cohort_loans,
    ROUND(100.0 * d_12m / cohort_loans, 2)      AS cum_dr_12m,
    ROUND(100.0 * d_24m / cohort_loans, 2)      AS cum_dr_24m,
    ROUND(100.0 * d_36m / cohort_loans, 2)      AS cum_dr_36m,
    ROUND(100.0 * d_48m / cohort_loans, 2)      AS cum_dr_48m,
    ROUND(100.0 * d_60m / cohort_loans, 2)      AS cum_dr_60m,
    ROUND(100.0 * d_84m / cohort_loans, 2)      AS cum_dr_84m,
    ROUND(100.0 * d_lifetime / cohort_loans, 2) AS cum_dr_lifetime,
    -- Window function: YoY change in lifetime default rate (bps)
    ROUND(10000.0 * (
        d_lifetime * 1.0 / cohort_loans
        - LAG(d_lifetime * 1.0 / cohort_loans) OVER (ORDER BY approval_fy)
    ), 0) AS yoy_dr_delta_bps
FROM vintage_base
ORDER BY approval_fy;

-- 2. Sector-Level Risk, Gross LGD vs. Bank Net LGD (Guarantee Mitigation)
WITH sector_stats AS (
    SELECT
        naics_2,
        COUNT(*) AS loans,
        SUM(gross_approval) AS total_exposure,
        AVG(is_default) AS default_rate,
        AVG(guarantee_pct) AS avg_guarantee_pct,
        AVG(gross_lgd) AS avg_gross_lgd,
        AVG(bank_net_lgd) AS avg_bank_net_lgd,
        AVG(initial_apr) AS avg_initial_apr,
        SUM(gross_chargeoff_amt) AS total_gross_loss,
        SUM(gross_chargeoff_amt * (1.0 - guarantee_pct)) AS total_net_bank_loss
    FROM loans_clean
    WHERE naics_2 IS NOT NULL AND naics_2 <> '00'
    GROUP BY naics_2
    HAVING COUNT(*) >= 1000
)
SELECT
    naics_2,
    loans,
    ROUND(total_exposure / 1e9, 2) AS exposure_bn,
    ROUND(100.0 * default_rate, 2) AS dr_pct,
    ROUND(100.0 * avg_guarantee_pct, 1) AS guarantee_pct,
    ROUND(100.0 * avg_gross_lgd, 1) AS gross_lgd_pct,
    ROUND(100.0 * avg_bank_net_lgd, 1) AS net_bank_lgd_pct,
    ROUND(avg_initial_apr, 2) AS avg_apr_pct,
    -- Expected loss rate (% of exposure) using bank net LGD
    ROUND(100.0 * total_net_bank_loss / NULLIF(total_exposure, 0), 2) AS realized_net_el_pct,
    RANK() OVER (ORDER BY total_net_bank_loss / NULLIF(total_exposure, 0) DESC) AS loss_rank
FROM sector_stats
ORDER BY realized_net_el_pct DESC;

-- 3. Default Rate by Macro Regime (Annual Cohort joined to FRED Peak/Originating Macro)
SELECT
    l.approval_fy,
    COUNT(*) AS loans,
    ROUND(100.0 * AVG(l.is_default), 2) AS default_rate_pct,
    ROUND(100.0 * AVG(l.gross_lgd), 2) AS gross_lgd_pct,
    ROUND(100.0 * AVG(l.bank_net_lgd), 2) AS bank_net_lgd_pct,
    ROUND(m.unrate_avg, 2) AS unrate_orig_pct,
    ROUND(m.unrate_next_1y_delta, 2) AS unrate_fwd_1y_delta,
    ROUND(m.unrate_max_2y_delta, 2) AS unrate_fwd_2y_peak_delta,
    ROUND(m.gdp_yoy_avg, 2) AS gdp_yoy_orig_pct,
    ROUND(m.gdp_yoy_fwd_1y, 2) AS gdp_yoy_fwd_1y_pct
FROM loans_clean l
LEFT JOIN macro_annual m
    ON l.approval_fy = m.year
GROUP BY
    l.approval_fy, m.unrate_avg, m.unrate_next_1y_delta,
    m.unrate_max_2y_delta, m.gdp_yoy_avg, m.gdp_yoy_fwd_1y
ORDER BY l.approval_fy;
