# Commercial (SME) Credit Risk Underwriting & Ind AS 109 / IFRS 9 ECL Engine

**Author:** Gauri Rane — B.S. Economics (Minor: Mathematics & Computing), IIT Kharagpur | CFA Level I Passed  
**Data Sources (100% Official Primary U.S. Government Data — Zero Kaggle Mirrors, Zero Synthetic Data):**
- **US SBA 7(a) FOIA Loan-Level Datasets (`asof_260930`):** `FY2000–FY2009` & `FY2010–FY2019` via [data.sba.gov](https://data.sba.gov/dataset/7a-504-foia) (**1,236,084 raw rows → 912,927 resolved commercial loans, $207.96B gross exposure**, FY2000–FY2016)
- **FRED Macroeconomic Series:** `UNRATE` (Civilian Unemployment Rate) & `GDPC1` (Real GDP) via [fred.stlouisfed.org](https://fred.stlouisfed.org)

> **Design Principle — Efficiency in Simplicity:** Zero model-zoo bloat. Just **one glass-box monotonic WoE/IV scorecard** benchmarked against **one LightGBM**, connected cleanly to **empirical guarantee-adjusted LGD**, **3-stage IFRS 9 / Ind AS 109 ECL provisioning**, a **1-factor FRED macro stress link**, and a **risk-based APR & profit-optimal cutoff** decision layer.

---

## Executive Headline Results

| Dimension | Verified Result | Why It Matters to a Risk Team |
| :--- | :--- | :--- |
| **SR 11-7 Leakage Caught** | Dropped `TermInMonths`: LightGBM OOT AUC dropped from **`0.9676` (invalid)** → **`0.6367` (clean)** | SBA records shorten effective term upon default/workout (median `53 mo` CHGOFF vs. `84 mo` PIF). Also caught pre-FY2010 `CollateralInd` back-fill sign flip (`46.5%` vs. `18.8%` DR). |
| **Simplicity vs. Complexity** | **WoE/IV Logistic Scorecard** OOT AUC **`0.6201`** vs. LightGBM **`0.6367`** (**97.4%** retained) | **7× smaller overfitting gap** (Train→OOT drop: **`0.0106`** vs. `0.0770`), green **`PSI = 0.046`**, all 8 features **`VIF ≤ 1.43`**, 100% monotone & auditable. |
| **Risk Separation (OOT)** | **`28.50%` DR** (`≤510`) → **`2.24%` DR** (`>590`) across `148,521` unseen loans | **12.7×** monotonic separation with zero band inversions. |
| **Guarantee-Adjusted LGD** | Empirical Gross LGD **`68.2%`** → Bank Net LGD **`21.5%`** (FY2010–13) | Real Basel/RBI credit risk mitigation: SBA guarantee shields **`73.5%`** of gross ECL (`$2.40B → $637M` baseline; `$8.20B → $2.18B` severe shock). |
| **Macro Stress Link (FRED)** | `logit(DR) = -1.981 + 0.332 · ΔUnemp_2y` (**`p = 0.0003`**, **`R² = 0.593`**) | Pure Stage 1→2 **ex-ante ECL jumps 1.95×** in Mild Downturn (`$150M → $292M`, `29 → 57 bps`) and **11.9×** in Severe Shock (`$1,786M`, `351 bps`). |
| **Pricing & Optimal Cutoff** | Riskiest band (`≤510`) **underpriced by `-137 bps`** (`6.49%` actual vs. `7.86%` floor) | Optimal cutoff tightens **`515 → 530 → 535`** across Baseline / Mild / Severe, avoiding **`$7.9M–$22.7M`** in expected losses. |

---

## Visual Walkthrough

### 1. Commercial Loan Vintages & Macro Co-Movement (FY2000–FY2016)
![Vintage Default Curves and Macro Co-Movement](outputs/charts/01_vintage_default_curves.png)
*Peak GFC origination vintage **FY2007** surged to **36.90% lifetime default rate** (Gross LGD **81.2%**, Net Bank LGD **33.2%**) ahead of a **+4.67 pp** 2-year unemployment jump; post-crisis **FY2014–FY2016** stabilized at **7.28% DR** (`$50.82B`, `0%` schema missingness).*

### 2. Glass-Box Scorecard vs. LightGBM & Real Guarantee-Adjusted LGD Shield
![Scorecard Simplicity Audit and LGD Shield](outputs/charts/02_scorecard_vs_lgbm_and_lgd.png)

| Split | Model | Loans | Actual DR | Pred PD | AUC | KS | Brier | PSI vs. Train |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MOD_TRAIN (10–13)` | **WoE/IV Logistic (Champion)** | 160,535 | 7.23% | 7.24% | **0.6307** | 0.1855 | 0.0657 | — |
| `MOD_TRAIN (10–13)` | LightGBM (Benchmark) | 160,535 | 7.23% | 7.23% | 0.7137 | 0.3059 | 0.0638 | — |
| `MOD_OOT (14–16)` | **WoE/IV Logistic (Champion)** | 148,521 | 7.28% | **6.54%** | **0.6201** | 0.1793 | 0.0667 | **0.0460** |
| `MOD_OOT (14–16)` | LightGBM (Benchmark) | 148,521 | 7.28% | 6.38% | 0.6367 | 0.1992 | 0.0666 | 0.0411 |

### 3. Ind AS 109 / IFRS 9 3-Stage ECL Under Macro Stress (`MOD_OOT`: FY2014–FY2016, $50.82B EAD)
![IFRS 9 ECL Under Macro Stress](outputs/charts/03_ifrs9_ecl_macro_stress.png)

- **Stage 1 (Performing, 12m ECL):** Annualized via constant-hazard formula $PD_{12m} = 1 - (1 - PD_{\text{life}})^{1/T_{\text{eff}}}$ to avoid SBA's formal liquidation paperwork lag (median `56.1` months from disbursement to `ChargeOffDate`).
- **Stage 2 (SICR, Lifetime ECL):** Triggered when stressed PD ≥ **1.75×** origination PD OR lifetime PD ≥ **15%**.
- **Stage 3 (Defaulted, Specific):** `100% × LGD_net × EAD` on realized `CHGOFF` accounts (`7.28%` of book).

### 4. Risk-Based APR Floor vs. Actual Bank APR & Profit-Optimal Cutoff
![Profit-Optimal Cutoff and Risk-Based Pricing](outputs/charts/04_profit_cutoff_and_pricing.png)

*Illustrative FY2014–2016 bank unit economics (explicitly documented in `03_DECISIONS_AND_ASSUMPTIONS.md`): Cost of Funds `1.75%`, Opex `1.25%`, Capital Charge `0.96%` (`8%` Tier-1 × `12%` target ROE) → Fixed Hurdle **`3.96% p.a.`***

---

## Reproducible Pipeline Structure

```text
Credit_Risk_ECL_Project/
├── sql/
│   ├── 01_hygiene_and_leakage.sql   # DuckDB cleaning, PIF space fix, Gross/Net LGD, splits
│   └── 02_vintage_and_lgd.sql       # CTEs & window functions (LAG/RANK) for vintages & macro
├── src/
│   ├── 01_ingest_and_clean.py       # Official SBA + FRED ingestion -> DuckDB + Parquet
│   ├── 02_scorecard_woe_lgbm.py     # SR 11-7 clean WoE/IV scorecard (300–900) vs LightGBM
│   ├── 03_ifrs9_ecl_macro.py        # 3-stage ECL + 1-factor FRED OLS macro stress overlay
│   ├── 04_pricing_and_cutoff.py     # Risk-based APR floor vs actual APR + cutoff sweep
│   └── 05_make_charts.py            # 4 publication-grade static PNG charts
└── outputs/
    ├── charts/                      # All 4 PNG figures
    └── tables/                      # CSV/JSON audit tables (IV, VIF, PSI, Fairness, ECL, Pricing)
```

### Run End-to-End
```bash
python src/01_ingest_and_clean.py
python src/02_scorecard_woe_lgbm.py
python src/03_ifrs9_ecl_macro.py
python src/04_pricing_and_cutoff.py
python src/05_make_charts.py
```

---

## Key Limitations & Transparency Notes
1. **No Borrower Financial Statements / Bureau Scores:** Public SBA FOIA data omits DSCR, leverage, and owner FICO, which explains realistic clean OOT AUC (`0.62–0.64`). Private bank bureau feeds typically lift this to `0.75–0.85`.
2. **No Monthly `30/60/90 DPD` Snapshots:** Stage 2 SICR therefore uses IFRS 9's permitted **relative PD deterioration rule (`≥1.75×`)** rather than a 30-DPD delinquency trigger.
3. **Guarantee Coverage Policy Link:** Just as US SBA 7(a) shields `~73.5%` of gross bank losses, India's **CGTMSE** scheme creates the same structural wedge between Gross Economic Loss and Bank Net ECL in MSME underwriting.
