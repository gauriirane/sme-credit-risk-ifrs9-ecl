"""
03_ifrs9_ecl_macro.py
Phase 4: Simple, auditable Ind AS 109 / IFRS 9 3-Stage ECL Engine
         with empirical Gross vs. Bank Net LGD and a 1-factor FRED macro stress overlay.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import duckdb
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_TBL.mkdir(parents=True, exist_ok=True)

REVOLVER_CCF = 0.50         # Standard conservative Credit Conversion Factor for revolvers
SICR_PD_MULT = 1.75         # Stage 2 trigger: stressed/current PD >= 1.75x origination PD
MACRO_SCENARIOS = {
    "Baseline": 0.0,        # 0.0 pp 2-yr unemployment surge
    "Mild_Downturn": 1.5,   # +1.5 pp unemployment surge
    "Severe_Shock": 4.0,    # +4.0 pp GFC-scale unemployment surge
}


def logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main() -> None:
    con = duckdb.connect()
    pq_mod = (PROC / "scored_modern.parquet").as_posix()
    pq_full = (PROC / "loans_clean.parquet").as_posix()
    df = con.execute(f"SELECT * FROM read_parquet('{pq_mod}')").df()
    full_df = con.execute(f"SELECT approval_fy, is_default, months_to_default, gross_lgd, bank_net_lgd FROM read_parquet('{pq_full}')").df()
    con.close()

    macro = pd.read_csv(OUT_TBL / "macro_annual.csv")
    tr = df[df["mod_split"] == "MOD_TRAIN"].copy()

    # ------------------------------------------------------------------
    # 1. Empirical Time-to-Default Share (converts Lifetime PD <-> 12m PD)
    # ------------------------------------------------------------------
    tr_def_mtd = tr.loc[(tr["is_default"] == 1) & (tr["months_to_default"].notna()), "months_to_default"]
    yr1_share = float((tr_def_mtd <= 12).mean())
    yr2_share = float((tr_def_mtd <= 24).mean())
    yr3_share = float((tr_def_mtd <= 36).mean())
    yr5_share = float((tr_def_mtd <= 60).mean())
    median_mtd = float(tr_def_mtd.median())
    print(f"[timing] TRAIN defaults with valid ChgOffDate={len(tr_def_mtd):,}")
    print(f"         Cumulative share: 12m={yr1_share:.3f}, 24m={yr2_share:.3f}, 36m={yr3_share:.3f}, 60m={yr5_share:.3f}, median={median_mtd:.1f} mo")

    # Simple hazard ratio from empirical year-1 default share
    # 12m PD = min(1, yr1_share * Lifetime_PD) keeps 12m strictly <= Lifetime PD & auditable!
    # Also compute exact 1-yr share curve CSV for transparency
    mob_rows = []
    for m in [12, 24, 36, 48, 60, 72, 84, 120]:
        mob_rows.append({"months_on_book": m, "cum_share_of_defaults": round(float((tr_def_mtd <= m).mean()), 4)})
    pd.DataFrame(mob_rows).to_csv(OUT_TBL / "empirical_default_timing.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Empirical Segment LGD (Gross vs. Bank Net after SBA Guarantee)
    #    Estimated strictly on TRAIN defaulted loans (zero OOT leakage!)
    # ------------------------------------------------------------------
    tr_def = tr[tr["is_default"] == 1].copy()
    global_gross_lgd = float(tr_def["gross_lgd"].mean())
    sec_lgd = tr_def.groupby("naics_2")["gross_lgd"].agg(["count", "mean"]).reset_index()
    # Shrink small sectors (<100 defaults) smoothly toward global TRAIN mean
    k = 100.0
    sec_lgd["gross_lgd_shrunk"] = (sec_lgd["count"] * sec_lgd["mean"] + k * global_gross_lgd) / (sec_lgd["count"] + k)
    lgd_map = sec_lgd.set_index("naics_2")["gross_lgd_shrunk"].to_dict()

    print(f"[lgd] Global TRAIN empirical Gross LGD = {100*global_gross_lgd:.2f}%, Mean Net LGD = {100*tr_def['bank_net_lgd'].mean():.2f}%")

    # ------------------------------------------------------------------
    # 3. Simple 1-Factor Macro Stress Overlay (OLS on FULL FY2000–FY2016 Vintage Log-Odds!)
    # ------------------------------------------------------------------
    ann = full_df.groupby("approval_fy").agg(
        loans=("is_default", "count"),
        dr=("is_default", "mean"),
    ).reset_index().merge(macro, left_on="approval_fy", right_on="year", how="left")
    ann = ann.dropna(subset=["unrate_max_2y_delta", "dr"]).copy()
    ann["logit_dr"] = logit(ann["dr"].values)

    # Parsimonious 1-factor model: logit(DR) = alpha + beta * max_2y_unrate_delta
    X_m1 = sm.add_constant(ann[["unrate_max_2y_delta"]])
    ols_1f = sm.OLS(ann["logit_dr"], X_m1).fit()
    beta_unemp = float(ols_1f.params["unrate_max_2y_delta"])
    r2_1f = float(ols_1f.rsquared)
    pval_1f = float(ols_1f.pvalues["unrate_max_2y_delta"])

    # Also test 2-factor (adds forward GDP YoY) just to check parsimony
    X_m2 = sm.add_constant(ann[["unrate_max_2y_delta", "gdp_yoy_fwd_1y"]].dropna())
    ols_2f = sm.OLS(ann.loc[X_m2.index, "logit_dr"], X_m2).fit()

    print("\n=== MACRO STRESS LINK (OLS on Annual Vintage Log-Odds, FY2000–FY2016) ===")
    print(f"1-Factor (ΔUnemp_2y_peak): alpha={ols_1f.params['const']:.4f}, beta={beta_unemp:.4f} (p={pval_1f:.5f}), R²={r2_1f:.3f}, Adj-R²={ols_1f.rsquared_adj:.3f}")
    print(f"2-Factor (+GDP_fwd_1y):    Adj-R²={ols_2f.rsquared_adj:.3f}, p(ΔUnemp)={ols_2f.pvalues['unrate_max_2y_delta']:.4f}, p(GDP)={ols_2f.pvalues['gdp_yoy_fwd_1y']:.4f}")
    # Keep strictly positive economic beta; cap only if weirdly negative (won't happen with GFC)
    assert beta_unemp > 0, f"Unexpected negative macro beta: {beta_unemp}"

    ann[["approval_fy", "loans", "dr", "unrate_avg", "unrate_max_2y_delta", "gdp_yoy_fwd_1y"]].to_csv(
        OUT_TBL / "macro_link_data.csv", index=False
    )

    # ------------------------------------------------------------------
    # 4. Run 3-Stage Ind AS 109 / IFRS 9 ECL on MOD_OOT Book (FY2014–FY2016)
    # ------------------------------------------------------------------
    book = df[df["mod_split"] == "MOD_OOT"].copy().reset_index(drop=True)
    # EAD: Full approved principal for Term Loans; 50% CCF for Revolving Lines
    book["ead"] = np.where(book["is_revolver"] == 1, book["gross_approval"] * REVOLVER_CCF, book["gross_approval"])
    # Empirical Gross LGD from TRAIN sector map; Net LGD after SBA guarantee shield
    book["lgd_gross_est"] = book["naics_2"].map(lgd_map).fillna(global_gross_lgd)
    book["lgd_net_est"] = book["lgd_gross_est"] * (1.0 - book["guarantee_pct"])
    # Origination Lifetime PD from Champion WoE Scorecard
    book["pd_life_orig"] = np.clip(book["pd_woe"], 1e-5, 0.9999)
    # Annualized 12-month PD via constant-hazard formula: PD_12m = 1 - (1 - PD_life)^(1 / eff_life_yrs)
    # (Avoids SBA's formal liquidation ChargeOffDate paperwork lag, where only 1.0% of defaults write off <=12m
    #  and median formal charge-off is 56.1 months; actual ChargeOffDate timing table is saved for transparency.)
    book["eff_life_yrs"] = np.clip(book["term_months"].values / 24.0, 1.0, 6.0)
    book["pd_12m_orig"] = np.clip(1.0 - (1.0 - book["pd_life_orig"]) ** (1.0 / book["eff_life_yrs"]), 1e-5, 0.9999)

    ecl_rows = []
    for scen, d_unemp in MACRO_SCENARIOS.items():
        # Shift log-odds using the empirically estimated macro beta
        shift = beta_unemp * d_unemp
        pd_life_s = sigmoid(logit(book["pd_life_orig"].values) + shift)
        pd_12m_s = np.clip(1.0 - (1.0 - pd_life_s) ** (1.0 / book["eff_life_yrs"].values), 1e-5, 0.9999)

        # 3-Stage IFRS 9 / Ind AS 109 Assignment:
        #   Stage 3: Realized defaults (is_default == 1) -> Specific provision (100% * LGD * EAD)
        #   Stage 2: SICR — relative PD jump >= 1.75x OR elevated absolute risk (PD_life >= 15%) -> Lifetime ECL
        #   Stage 1: Performing without SICR -> 12-Month ECL
        pd_ratio = pd_life_s / book["pd_life_orig"].values
        is_s3 = book["is_default"].values == 1
        is_s2 = (~is_s3) & ((pd_ratio >= SICR_PD_MULT) | (pd_life_s >= 0.15))
        is_s1 = (~is_s3) & (~is_s2)

        ecl_net = np.where(
            is_s3, 1.0 * book["lgd_net_est"].values * book["ead"].values,
            np.where(is_s2, pd_life_s * book["lgd_net_est"].values * book["ead"].values,
                     pd_12m_s * book["lgd_net_est"].values * book["ead"].values),
        )
        ecl_gross = np.where(
            is_s3, 1.0 * book["lgd_gross_est"].values * book["ead"].values,
            np.where(is_s2, pd_life_s * book["lgd_gross_est"].values * book["ead"].values,
                     pd_12m_s * book["lgd_gross_est"].values * book["ead"].values),
        )

        tot_ead = book["ead"].sum()
        row = {
            "scenario": scen,
            "delta_unemp_pp": d_unemp,
            "logit_shift": round(shift, 4),
            "loans": int(len(book)),
            "total_ead_bn": round(tot_ead / 1e9, 2),
            "avg_pd_life_pct": round(100 * pd_life_s.mean(), 2),
            "avg_pd_12m_pct": round(100 * pd_12m_s.mean(), 2),
            "s1_share_pct": round(100 * is_s1.mean(), 2),
            "s2_share_pct": round(100 * is_s2.mean(), 2),
            "s3_share_pct": round(100 * is_s3.mean(), 2),
            "s1_ecl_net_m": round(ecl_net[is_s1].sum() / 1e6, 2),
            "s2_ecl_net_m": round(ecl_net[is_s2].sum() / 1e6, 2),
            "s3_ecl_net_m": round(ecl_net[is_s3].sum() / 1e6, 2),
            "total_ecl_net_m": round(ecl_net.sum() / 1e6, 2),
            "total_ecl_gross_m": round(ecl_gross.sum() / 1e6, 2),
            "ecl_net_coverage_pct": round(100 * ecl_net.sum() / tot_ead, 2),
            "ecl_gross_coverage_pct": round(100 * ecl_gross.sum() / tot_ead, 2),
            "guarantee_shield_saving_m": round((ecl_gross.sum() - ecl_net.sum()) / 1e6, 2),
            "guarantee_shield_pct": round(100 * (ecl_gross.sum() - ecl_net.sum()) / ecl_gross.sum(), 1),
        }
        ecl_rows.append(row)

        # Save Baseline loan-level outputs for Phase 5 Pricing/Cutoff
        if scen == "Baseline":
            book["ecl_net_baseline"] = ecl_net
            book["ecl_gross_baseline"] = ecl_gross
            book["pd_life_base"] = pd_life_s
            book["pd_12m_base"] = pd_12m_s

    ecl_df = pd.DataFrame(ecl_rows)
    ecl_df.to_csv(OUT_TBL / "ecl_macro_summary.csv", index=False)
    print("\n=== IND AS 109 / IFRS 9 3-STAGE ECL UNDER MACRO STRESS (OOT_NORMAL BOOK: FY2014–FY2016) ===")
    print(ecl_df[[
        "scenario", "delta_unemp_pp", "s1_share_pct", "s2_share_pct", "s3_share_pct",
        "total_ecl_net_m", "ecl_net_coverage_pct", "total_ecl_gross_m", "guarantee_shield_pct"
    ]].to_string(index=False))

    # Also save an origination-only "performing book" stress summary (excl. realized S3)
    # so recruiters see pure ex-ante provisioning (Stage 1 -> Stage 2 cliff!)
    perf_rows = []
    for scen, d_unemp in MACRO_SCENARIOS.items():
        shift = beta_unemp * d_unemp
        pd_life_s = sigmoid(logit(book["pd_life_orig"].values) + shift)
        pd_12m_s = np.clip(1.0 - (1.0 - pd_life_s) ** (1.0 / book["eff_life_yrs"].values), 1e-5, 0.9999)
        pd_ratio = pd_life_s / book["pd_life_orig"].values
        is_s2 = (pd_ratio >= SICR_PD_MULT) | (pd_life_s >= 0.15)
        is_s1 = ~is_s2
        ecl_net_p = np.where(is_s2, pd_life_s, pd_12m_s) * book["lgd_net_est"].values * book["ead"].values
        ecl_gross_p = np.where(is_s2, pd_life_s, pd_12m_s) * book["lgd_gross_est"].values * book["ead"].values
        perf_rows.append({
            "scenario": scen,
            "delta_unemp_pp": d_unemp,
            "s1_share_pct": round(100 * is_s1.mean(), 2),
            "s2_share_pct": round(100 * is_s2.mean(), 2),
            "s1_ecl_net_m": round(ecl_net_p[is_s1].sum() / 1e6, 2),
            "s2_ecl_net_m": round(ecl_net_p[is_s2].sum() / 1e6, 2),
            "total_ecl_net_m": round(ecl_net_p.sum() / 1e6, 2),
            "ecl_net_bps": round(10000 * ecl_net_p.sum() / book["ead"].sum(), 1),
            "total_ecl_gross_m": round(ecl_gross_p.sum() / 1e6, 2),
            "ecl_gross_bps": round(10000 * ecl_gross_p.sum() / book["ead"].sum(), 1),
        })
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(OUT_TBL / "ecl_exante_performing.csv", index=False)
    print("\n=== EX-ANTE ORIGINATION PROVISIONING (PURE STAGE 1 vs STAGE 2 CLIFF) ===")
    print(perf_df.to_string(index=False))

    # Save macro link params & ECL parameters for Phase 5
    macro_meta = {
        "revolver_ccf": REVOLVER_CCF,
        "sicr_pd_mult": SICR_PD_MULT,
        "yr1_default_share": round(yr1_share, 4),
        "median_months_to_default": round(median_mtd, 1),
        "global_train_gross_lgd": round(global_gross_lgd, 4),
        "macro_1f_alpha": round(float(ols_1f.params["const"]), 4),
        "macro_1f_beta_unemp": round(beta_unemp, 4),
        "macro_1f_pvalue": round(pval_1f, 6),
        "macro_1f_r2": round(r2_1f, 4),
        "macro_1f_adj_r2": round(float(ols_1f.rsquared_adj), 4),
        "macro_2f_adj_r2": round(float(ols_2f.rsquared_adj), 4),
        "scenarios": MACRO_SCENARIOS,
    }
    (OUT_TBL / "ecl_macro_meta.json").write_text(json.dumps(macro_meta, indent=2))

    # Save OOT_NORMAL enriched book for Phase 5
    out_con = duckdb.connect()
    out_con.register("book_df", book)
    out_pq = (PROC / "oot_normal_ecl.parquet").as_posix()
    out_con.execute(f"COPY book_df TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    out_con.close()
    print(f"\n[done] Saved {out_pq} and ECL summary tables.")


if __name__ == "__main__":
    main()
