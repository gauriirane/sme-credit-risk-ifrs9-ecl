"""
04_pricing_and_cutoff.py
Phase 5: Risk-Based APR Pricing Floor (vs. Actual Bank APR!) and
         Profit-Optimal Cutoff Score Sweep across Baseline, Mild & Severe Macro Regimes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_TBL = ROOT / "outputs" / "tables"

# Transparent illustrative bank unit-economics policy assumptions
# Calibrated to actual FY2014–2016 US low-rate environment (Fed Funds ~0.1–0.5%, avg SBA APR ~6.19%)
COST_OF_FUNDS = 0.0175     # 1.75% p.a. blended deposit/wholesale funding cost
OPEX_RATE = 0.0125         # 1.25% p.a. servicing / origination opex
CAPITAL_RATIO = 0.08       # 8.00% regulatory Tier-1 equity allocation
TARGET_ROE = 0.12          # 12.0% target Return on Equity
CAP_CHARGE = CAPITAL_RATIO * TARGET_ROE   # 0.96% p.a.
FIXED_HURDLE = COST_OF_FUNDS + OPEX_RATE + CAP_CHARGE  # 3.96% p.a.


def logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def main() -> None:
    con = duckdb.connect()
    pq = (PROC / "oot_normal_ecl.parquet").as_posix()
    book = con.execute(f"SELECT * FROM read_parquet('{pq}')").df()
    con.close()

    meta = json.loads((OUT_TBL / "ecl_macro_meta.json").read_text())
    beta_unemp = meta["macro_1f_beta_unemp"]
    scenarios = meta["scenarios"]

    # Annualize lifetime expected loss over effective loan horizon (term capped cleanly at 10 yrs, floor 1 yr)
    # Using approx avg outstanding life = 0.5 * term (amortizing principal proxy) -> conservative floor 1 yr
    eff_life_yrs = np.clip(book["term_months"].values / 24.0, 1.0, 6.0)
    # Fallback actual APR to portfolio median strictly for P&L simulation when missing
    med_apr = float(book["initial_apr"].median())
    actual_apr = np.where(book["initial_apr"].notna(), book["initial_apr"].values / 100.0, med_apr / 100.0)
    book["apr_used"] = actual_apr
    book["eff_life_yrs"] = eff_life_yrs

    # ------------------------------------------------------------------
    # 1. Risk-Based APR Floor vs. Actual Bank APR by Score Band (Baseline)
    # ------------------------------------------------------------------
    book["el_rate_ann_net"] = (book["pd_life_base"].values * book["lgd_net_est"].values) / eff_life_yrs
    book["apr_floor_net"] = FIXED_HURDLE + book["el_rate_ann_net"]
    book["el_rate_ann_gross"] = (book["pd_life_base"].values * book["lgd_gross_est"].values) / eff_life_yrs
    book["apr_floor_gross"] = FIXED_HURDLE + book["el_rate_ann_gross"]

    book["score_band"] = pd.cut(
        book["score_woe"],
        bins=[300, 510, 535, 560, 590, 900],
        include_lowest=True,
    ).astype(str)

    pricing_df = book.groupby("score_band", observed=False).agg(
        loans=("is_default", "count"),
        exposure_bn=("ead", lambda x: round(x.sum() / 1e9, 2)),
        actual_dr_pct=("is_default", lambda x: round(100 * x.mean(), 2)),
        pred_pd_life_pct=("pd_life_base", lambda x: round(100 * x.mean(), 2)),
        avg_guarantee_pct=("guarantee_pct", lambda x: round(100 * x.mean(), 1)),
        actual_bank_apr_pct=("initial_apr", lambda x: round(x.mean(), 2)),
        model_apr_floor_net_pct=("apr_floor_net", lambda x: round(100 * x.mean(), 2)),
        model_apr_floor_gross_pct=("apr_floor_gross", lambda x: round(100 * x.mean(), 2)),
    ).reset_index()
    pricing_df["pricing_spread_vs_floor_bps"] = np.round(
        100 * (pricing_df["actual_bank_apr_pct"] - pricing_df["model_apr_floor_net_pct"]), 0
    )
    pricing_df.to_csv(OUT_TBL / "risk_based_pricing_by_band.csv", index=False)
    print("=== RISK-BASED APR FLOOR VS. ACTUAL BANK APR (OOT_NORMAL, FY2014–FY2016) ===")
    print(pricing_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Profit-Optimal Cutoff Sweep (480 -> 595, step 5) across 3 Scenarios
    # ------------------------------------------------------------------
    cutoffs = list(range(480, 600, 5))
    sweep_rows = []
    opt_rows = []
    scores = book["score_woe"].values
    ead = book["ead"].values
    lgd_net = book["lgd_net_est"].values
    tot_ead = ead.sum()
    tot_n = len(book)

    # Note: Interest margin on performing dollars minus Expected Credit Loss on net exposure
    for scen, d_unemp in scenarios.items():
        pd_s = sigmoid(logit(book["pd_life_orig"].values) + beta_unemp * d_unemp)
        # Lifetime net profit per loan (simple, transparent bank P&L equation):
        #   Revenue margin = (APR - CoF - Opex - CapCharge) * eff_life_yrs * (1 - PD) * EAD
        #   Expected Loss  = PD * LGD_net * EAD
        loan_profit = (actual_apr - FIXED_HURDLE) * eff_life_yrs * (1.0 - pd_s) * ead - (pd_s * lgd_net * ead)
        loan_el = pd_s * lgd_net * ead

        scen_best = None
        for c in cutoffs:
            m = scores >= c
            if m.sum() == 0:
                continue
            prof_m = float(loan_profit[m].sum() / 1e6)
            app_ead = float(ead[m].sum())
            row = {
                "scenario": scen,
                "cutoff": c,
                "approved_loans": int(m.sum()),
                "approval_rate_pct": round(100 * m.sum() / tot_n, 2),
                "approved_ead_bn": round(app_ead / 1e9, 2),
                "portfolio_pd_pct": round(100 * pd_s[m].mean(), 2),
                "expected_loss_m": round(loan_el[m].sum() / 1e6, 2),
                "el_rate_pct": round(100 * loan_el[m].sum() / app_ead, 2),
                "net_profit_m": round(prof_m, 2),
                "risk_adj_margin_bps": round(10000 * loan_profit[m].sum() / app_ead, 1),
            }
            sweep_rows.append(row)
            if scen_best is None or prof_m > scen_best["net_profit_m"]:
                scen_best = row

        # Also log "Approve All" (cutoff = 480, min score = 483.9) for clean lift comparison
        approve_all = [r for r in sweep_rows if r["scenario"] == scen and r["cutoff"] == 480][0]
        opt_rows.append({
            "scenario": scen,
            "delta_unemp_pp": d_unemp,
            "approve_all_profit_m": approve_all["net_profit_m"],
            "optimal_cutoff": scen_best["cutoff"],
            "opt_approval_rate_pct": scen_best["approval_rate_pct"],
            "opt_portfolio_pd_pct": scen_best["portfolio_pd_pct"],
            "opt_el_rate_pct": scen_best["el_rate_pct"],
            "opt_net_profit_m": scen_best["net_profit_m"],
            "profit_lift_vs_all_m": round(scen_best["net_profit_m"] - approve_all["net_profit_m"], 2),
            "el_avoided_vs_all_m": round(approve_all["expected_loss_m"] - scen_best["expected_loss_m"], 2),
        })

    sweep_df = pd.DataFrame(sweep_rows)
    opt_df = pd.DataFrame(opt_rows)
    sweep_df.to_csv(OUT_TBL / "cutoff_sweep.csv", index=False)
    opt_df.to_csv(OUT_TBL / "optimal_cutoff_summary.csv", index=False)

    print("\n=== PROFIT-OPTIMAL CUTOFF BY MACRO SCENARIO (USING ACTUAL BANK APR VS. FIXED HURDLE) ===")
    print(opt_df.to_string(index=False))

    # Save policy params
    pol = {
        "cost_of_funds": COST_OF_FUNDS,
        "opex_rate": OPEX_RATE,
        "capital_ratio": CAPITAL_RATIO,
        "target_roe": TARGET_ROE,
        "capital_charge": CAP_CHARGE,
        "fixed_hurdle": FIXED_HURDLE,
        "fallback_median_apr_pct": round(med_apr, 2),
    }
    (OUT_TBL / "pricing_policy.json").write_text(json.dumps(pol, indent=2))
    print("\n[done] Saved pricing & cutoff sweep tables.")


if __name__ == "__main__":
    main()
