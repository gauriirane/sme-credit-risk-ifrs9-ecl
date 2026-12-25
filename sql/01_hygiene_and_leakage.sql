-- =============================================================================
-- 01_hygiene_and_leakage.sql
-- Purpose: Build clean, leak-free modeling table `loans_clean` from official
--          US SBA 7(a) FOIA CSVs (FY2000–FY2019, as of Sep 30, 2026) + FRED.
-- Engine:  DuckDB
-- =============================================================================

-- 1. Raw audit: volume, status distribution, and FY span
SELECT
    LoanStatus,
    COUNT(*) AS loan_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_share,
    MIN(ApprovalFY) AS min_fy,
    MAX(ApprovalFY) AS max_fy
FROM raw_sba
GROUP BY LoanStatus
ORDER BY loan_count DESC;

-- 2. Build clean resolved cohort (FY2000–FY2016)
--    Rationale: As of Sep 2026, FY2000–FY2016 loans have >= 10 years of seasoning,
--    virtually eliminating right-censoring bias while spanning TWO full macro
--    cycles (2001 recession, 2008–09 GFC, and 2010–16 expansion).
CREATE OR REPLACE TABLE loans_clean AS
WITH parsed AS (
    SELECT
        -- IDs & origination timestamps
        TRY_CAST(ApprovalFY AS INTEGER)                             AS approval_fy,
        COALESCE(
            TRY_STRPTIME(CAST(ApprovalDate AS VARCHAR), '%m/%d/%Y'),
            TRY_CAST(ApprovalDate AS DATE)
        )                                                           AS approval_date,
        COALESCE(
            TRY_STRPTIME(CAST(FirstDisbursementDate AS VARCHAR), '%m/%d/%Y'),
            TRY_CAST(FirstDisbursementDate AS DATE)
        )                                                           AS disbursement_date,
        COALESCE(
            TRY_STRPTIME(CAST(ChargeOffDate AS VARCHAR), '%m/%d/%Y'),
            TRY_CAST(ChargeOffDate AS DATE)
        )                                                           AS chargeoff_date,
        COALESCE(
            TRY_STRPTIME(CAST(PaidInFullDate AS VARCHAR), '%m/%d/%Y'),
            TRY_CAST(PaidInFullDate AS DATE)
        )                                                           AS pif_date,

        -- Loan terms & credit risk mitigation (available AT ORIGINATION)
        TRY_CAST(GrossApproval AS DOUBLE)                           AS gross_approval,
        TRY_CAST(SBAGuaranteedApproval AS DOUBLE)                   AS sba_guaranteed_approval,
        TRY_CAST(InitialInterestRate AS DOUBLE)                     AS initial_apr,
        NULLIF(TRIM(CAST(FixedorVariableInterestInd AS VARCHAR)), '') AS rate_type,
        TRY_CAST(TermInMonths AS INTEGER)                           AS term_months,
        COALESCE(TRY_CAST(RevolverStatus AS INTEGER), 0)            AS is_revolver,
        CASE
            WHEN UPPER(TRIM(CAST(CollateralInd AS VARCHAR))) = 'Y' THEN 1
            WHEN UPPER(TRIM(CAST(CollateralInd AS VARCHAR))) = 'N' THEN 0
            ELSE NULL
        END                                                         AS has_collateral,
        CASE
            WHEN UPPER(TRIM(CAST(SoldSecMrktInd AS VARCHAR))) = 'Y' THEN 1
            ELSE 0
        END                                                         AS sold_sec_mkt,

        -- Borrower / business profile (available AT ORIGINATION)
        LPAD(TRIM(CAST(NaicsCode AS VARCHAR)), 6, '0')              AS naics_code,
        SUBSTR(LPAD(TRIM(CAST(NaicsCode AS VARCHAR)), 6, '0'), 1, 2) AS naics_2,
        NULLIF(TRIM(CAST(NaicsDescription AS VARCHAR)), '')         AS naics_desc,
        COALESCE(NULLIF(TRIM(CAST(BusinessType AS VARCHAR)), ''), 'UNKNOWN') AS business_type,
        COALESCE(NULLIF(TRIM(CAST(BusinessAge AS VARCHAR)), ''), 'UNKNOWN')  AS business_age,
        NULLIF(TRIM(CAST(ProcessingMethod AS VARCHAR)), '')         AS processing_method,
        CASE
            WHEN FranchiseCode IS NOT NULL
                 AND TRIM(CAST(FranchiseCode AS VARCHAR)) NOT IN ('', '0', '1', '00000', '00001')
            THEN 1 ELSE 0
        END                                                         AS is_franchise,
        GREATEST(COALESCE(TRY_CAST(JobsSupported AS DOUBLE), 0), 0) AS jobs_supported,
        NULLIF(TRIM(CAST(BorrState AS VARCHAR)), '')                AS borr_state,
        NULLIF(TRIM(CAST(BankState AS VARCHAR)), '')                AS bank_state,

        -- POST-ORIGINATION OUTCOMES ONLY (strictly EXCLUDED from PD model features!)
        REPLACE(UPPER(TRIM(CAST(LoanStatus AS VARCHAR))), ' ', '')  AS loan_status,
        COALESCE(TRY_CAST(GrossChargeOffAmount AS DOUBLE), 0.0)     AS gross_chargeoff_amt
    FROM raw_sba
)
SELECT
    *,
    -- Guarantee coverage ratio (Basel/RBI Credit Risk Mitigation shield)
    LEAST(GREATEST(sba_guaranteed_approval / NULLIF(gross_approval, 0), 0.0), 1.0) AS guarantee_pct,
    -- Same-state lender relationship proxy
    CASE WHEN borr_state IS NOT NULL AND bank_state IS NOT NULL AND borr_state = bank_state
         THEN 1 ELSE 0 END                                                         AS same_state_lender,
    -- Binary default target (1 = Charged Off, 0 = Paid In Full)
    CASE WHEN loan_status = 'CHGOFF' THEN 1 ELSE 0 END                             AS is_default,
    -- Time to default (months from disbursement, fallback to approval)
    CASE
        WHEN loan_status = 'CHGOFF' AND chargeoff_date IS NOT NULL
        THEN GREATEST(
            DATEDIFF('day', COALESCE(disbursement_date, approval_date), chargeoff_date) / 30.4375,
            0.0
        )
        ELSE NULL
    END                                                                            AS months_to_default,
    -- Empirical GROSS LGD (clipped cleanly to [0, 1]) for defaulted loans
    CASE
        WHEN loan_status = 'CHGOFF' AND gross_approval > 0
        THEN LEAST(GREATEST(gross_chargeoff_amt / gross_approval, 0.0), 1.0)
        ELSE NULL
    END                                                                            AS gross_lgd,
    -- Empirical BANK NET LGD (exposure unshielded by SBA guarantee)
    CASE
        WHEN loan_status = 'CHGOFF' AND gross_approval > 0
        THEN LEAST(GREATEST(gross_chargeoff_amt / gross_approval, 0.0), 1.0)
             * (1.0 - LEAST(GREATEST(sba_guaranteed_approval / gross_approval, 0.0), 1.0))
        ELSE NULL
    END                                                                            AS bank_net_lgd,
    -- Strict Out-of-Time split column
    CASE
        WHEN approval_fy BETWEEN 2000 AND 2006 THEN 'TRAIN'
        WHEN approval_fy BETWEEN 2007 AND 2009 THEN 'OOT_CRISIS'
        WHEN approval_fy BETWEEN 2010 AND 2013 THEN 'OOT_RECOVERY'
        WHEN approval_fy BETWEEN 2014 AND 2016 THEN 'OOT_NORMAL'
        ELSE 'EXCLUDE'
    END                                                                            AS cohort_split
FROM parsed
WHERE
    loan_status IN ('PIF', 'CHGOFF')
    AND approval_fy BETWEEN 2000 AND 2016
    AND gross_approval > 0
    AND term_months BETWEEN 1 AND 360;

-- 3. Post-hygiene split summary (check sample sizes & crisis default spike!)
SELECT
    cohort_split,
    MIN(approval_fy) AS fy_start,
    MAX(approval_fy) AS fy_end,
    COUNT(*) AS loans,
    ROUND(SUM(gross_approval) / 1e9, 2) AS gross_exposure_bn,
    ROUND(100.0 * AVG(is_default), 2) AS default_rate_pct,
    ROUND(100.0 * AVG(gross_lgd), 2) AS avg_gross_lgd_pct,
    ROUND(100.0 * AVG(bank_net_lgd), 2) AS avg_net_lgd_pct,
    ROUND(100.0 * AVG(guarantee_pct), 2) AS avg_guarantee_pct
FROM loans_clean
GROUP BY cohort_split
ORDER BY fy_start;
