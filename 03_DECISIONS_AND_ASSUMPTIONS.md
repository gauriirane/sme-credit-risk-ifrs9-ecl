# Decisions & Assumptions Ledger — Project 1 (Credit Risk & ECL Engine)

> Track every architectural, dataset, modeling, and business-policy choice here so every number in the code, HTML simulator, CV 2 bullets, and interview prep guide stays **100% consistent and defensible**.

---

## 1. Architecture & Process Decisions

| ID | Date | Decision | Choice Made | Rationale | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D-01** | 2026-12-24 | CV 2 Project Slot 1 | Rebuild **Credit Risk Underwriting & Ind AS 109 / IFRS 9 ECL** from scratch | Fills traditional regulated banking credit gap left by `UCO Bank` (thin-file MSME ML) | **Locked** |
| **D-02** | 2026-12-24 | Design Philosophy | **Unique yet simple** — 2 models max (`WoE/IV Logistic` + `1 LightGBM` benchmark) | Avoids model-zoo bloat; highlights interpretability, stability (PSI), and P&L linkage | **Locked** |
| **D-03** | 2026-12-24 | Legacy File Hygiene | Delete standalone old ECL files; preserve `UCO Bank` and shared multi-project docs | Eliminates stale fabricated numbers/distractions without losing other projects | **Locked** |
| **D-04** | 2026-12-24 | Session Context Hygiene | Maintain 4 living `.md` files inside `Credit_Risk_ECL_Project/` | Preserves exact state, rationale & continuity across all sessions | **Locked** |
| **D-05** | 2026-12-24 | Primary Dataset | **Option A — US SBA 7(a) (`SBAnational.csv`) + FRED Macro (`UNRATE`, `GDPC1`)** | Real commercial/SME loans (~899k), 2008 GFC cycle, empirical Gross & Net LGD via guarantee shield | **Locked** |
| **D-06** | 2026-12-24 | Interactive Deliverable | **SKIPPED** (static PNG charts + tables + `README.md` + `metrics_summary.json` only) | User directive: keep simple, zero UI bloat | **Locked** |
| **D-07** | 2026-12-24 | Raw Data Access | Direct public mirror / SBA / FRED download (check Kaggle CLI as fallback) | Automated reproducible download without friction | **In Progress** |

---

## 2. Modeling & Bank Policy Assumptions *(To Be Calibrated & Locked in Phases 1–5)*

| Parameter | Planned Default / Method | Justification | Status |
| :--- | :--- | :--- | :--- |
| **SQL Engine** | DuckDB (local, zero-server) | Fast analytical SQL (CTEs, window functions) on 1.23M raw rows | **Locked** |
| **OOT Split** | Macro panel: `FY2000–2016`; Scorecard: `MOD_TRAIN FY10–13` → `MOD_OOT FY14–16` | Eliminates pre-2010 `CollateralInd` back-fill break while retaining full GFC macro cycle | **Locked** |
| **Dropped Features (SR 11-7)** | `TermInMonths`, `initial_apr`, pre-2010 `rate_type` | Workout truncation leakage (`0.9676 → 0.6367`), pricing circularity, 100% pre-2009 nulls | **Locked** |
| **Scorecard Scaling** | `Base = 600` at `50:1` good:bad odds, `PDO = 20`, clipped `300–900` | Global retail/commercial credit scorecard convention | **Locked** |
| **Feature Screening** | `IV ≥ 0.02`, `VIF < 5.0` (actual max `1.43`), strict negative WoE sign-guard | 8 strictly monotonic auditable features | **Locked** |
| **PD_12m Conversion** | Constant-hazard annualization `1 − (1 − PD_life)^(1 / eff_life_yrs)` | Avoids SBA formal liquidation paperwork lag (median `56.1` mo to `ChargeOffDate`) | **Locked** |
| **Stage 2 SICR Rule** | Relative PD jump `≥ 1.75×` origination PD OR lifetime `PD ≥ 15%` | Permitted under IFRS 9 / Ind AS 109 when monthly DPD panel unavailable | **Locked** |
| **LGD** | Empirical `TRAIN` sector-shrunk Gross LGD (`68.17%`) & post-guarantee Net LGD (`21.54%`) | Real credit risk mitigation (`~73.5%` ECL shield, analogous to India's CGTMSE) | **Locked** |
| **Revolving CCF** | `0.50` conservative Basel CCF *(all clean FY2010–16 loans are `is_revolver=0` term)* | Transparent policy parameter | **Locked** |
| **Pricing Parameters** | `CoF = 1.75%`, `Opex = 1.25%`, `CapCharge = 0.96%` (`8%` Tier-1 × `12%` ROE) → **`3.96%` hurdle** | Calibrated to FY2014–2016 US low-rate environment (avg actual SBA APR `~6.19%`) | **Locked** |
