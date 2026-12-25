"""
05_make_charts.py
Generate 4 clean, publication-grade static PNG charts for GitHub README & portfolio review.
Palette: Deep Slate Navy (#1E3A5F), Steel Blue (#3B82F6), Amber (#D97706), Crimson (#B91C1C), Slate Gray (#64748B).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path(__file__).resolve().parents[1]
TBL = ROOT / "outputs" / "tables"
CHT = ROOT / "outputs" / "charts"
CHT.mkdir(parents=True, exist_ok=True)

NAVY = "#1E3A5F"
BLUE = "#2563EB"
TEAL = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
GRAY = "#64748B"
LIGHT = "#E2E8F0"

NAICS_NAMES = {
    "72": "Accommodation & Food",
    "44": "Retail Trade (44)",
    "45": "Retail Trade (45)",
    "23": "Construction",
    "62": "Health Care",
    "54": "Professional Services",
    "42": "Wholesale Trade",
    "48": "Transportation (48)",
    "31": "Manufacturing (31)",
    "32": "Manufacturing (32)",
    "33": "Manufacturing (33)",
    "81": "Other Services",
    "56": "Admin & Waste",
    "53": "Real Estate",
    "52": "Finance & Insurance",
    "71": "Arts & Entertainment",
    "51": "Information",
    "61": "Education",
    "11": "Agriculture",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def chart_1_vintages() -> None:
    v = pd.read_csv(TBL / "vintage_curves.csv")
    m = pd.read_csv(TBL / "macro_co_movement.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)

    mobs = [12, 24, 36, 48, 60, 84]
    cols = [f"cum_dr_{k}m" for k in mobs]
    highlight = {
        2003: (TEAL, "FY2003 (Calm)", 2.0),
        2006: (AMBER, "FY2006 (Pre-GFC)", 2.2),
        2007: (CRIMSON, "FY2007 (GFC Peak)", 2.6),
        2008: ("#7F1D1D", "FY2008 (Crisis)", 2.2),
        2012: (BLUE, "FY2012 (Recovery)", 2.0),
        2015: (NAVY, "FY2015 (Normal)", 2.0),
    }
    for _, r in v.iterrows():
        fy = int(r["approval_fy"])
        if fy in highlight:
            col, lbl, lw = highlight[fy]
            ax1.plot(mobs, [r[c] for c in cols], color=col, linewidth=lw, marker="o", markersize=4, label=lbl, zorder=4)
        else:
            ax1.plot(mobs, [r[c] for c in cols], color="#CBD5E1", linewidth=1.0, zorder=2)

    ax1.set_title("A. Origination Vintage Cumulative Default Curves")
    ax1.set_xlabel("Months on Book (MOB)")
    ax1.set_ylabel("Cumulative Default Rate (%)")
    ax1.set_xticks(mobs)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: Lifetime DR vs 2-Yr Peak Unemployment Jump
    ax2.bar(m["approval_fy"], m["default_rate_pct"], color=NAVY, alpha=0.85, width=0.68, label="Vintage Default Rate (%)")
    ax2.set_ylabel("Lifetime Default Rate (%)", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_xlabel("Approval Fiscal Year")
    ax2.set_title("B. Default Rate vs. Forward 2-Yr Unemployment Shock")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(m["approval_fy"], m["unrate_fwd_2y_peak_delta"], color=CRIMSON, marker="s", markersize=4.5, linewidth=2.0, label="Fwd 2-Yr ΔUnemployment (pp)")
    ax2b.axhline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax2b.set_ylabel("Fwd 2-Yr Peak ΔUnemployment (pp)", color=CRIMSON)
    ax2b.tick_params(axis="y", labelcolor=CRIMSON)
    ax2b.grid(False)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8.5, loc="upper right")

    fig.suptitle("US SBA 7(a) Commercial Loan Vintages & Macro Co-Movement (FY2000–FY2016, Official FOIA Data)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHT / "01_vintage_default_curves.png", bbox_inches="tight")
    plt.close(fig)


def chart_2_scorecard_and_lgd() -> None:
    comp = pd.read_csv(TBL / "model_comparison.csv")
    sec = pd.read_csv(TBL / "sector_lgd.csv").head(10).copy()
    sec["label"] = sec["naics_2"].astype(str).str.zfill(2).map(NAICS_NAMES).fillna("NAICS " + sec["naics_2"].astype(str))
    sec = sec.sort_values("gross_lgd_pct", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)

    splits = ["MOD_TRAIN (10–13)", "OOT_2014", "OOT_2015", "OOT_2016"]
    labels = ["Train\n(FY10–13)", "OOT\nFY2014", "OOT\nFY2015", "OOT\nFY2016"]
    x = np.arange(len(splits))
    w = 0.36
    woe_auc = [comp[(comp["cohort_split"] == s) & (comp["model"] == "WoE_Logistic_Scorecard")]["auc"].values[0] for s in splits]
    lgb_auc = [comp[(comp["cohort_split"] == s) & (comp["model"] == "LightGBM_Benchmark")]["auc"].values[0] for s in splits]
    woe_psi = [comp[(comp["cohort_split"] == s) & (comp["model"] == "WoE_Logistic_Scorecard")]["psi_vs_train"].values[0] for s in splits]

    b1 = ax1.bar(x - w / 2, woe_auc, width=w, color=NAVY, label="WoE/IV Logistic (Champion)")
    b2 = ax1.bar(x + w / 2, lgb_auc, width=w, color="#93C5FD", label="LightGBM (Benchmark)")
    ax1.set_ylim(0.52, 0.78)
    for bar, v in zip(b1, woe_auc):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)
    for bar, v in zip(b2, lgb_auc):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, color="#1D4ED8")
    for i, psi in enumerate(woe_psi):
        if i > 0:
            ax1.text(x[i], 0.530, f"PSI: {psi:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEAL, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#F0FDFA", ec=TEAL, lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("ROC-AUC (Clean Origination Features)")
    ax1.set_title("A. Glass-Box Scorecard vs. LightGBM (SR 11-7 Clean OOT)")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Right: Empirical Gross vs Bank Net LGD (Guarantee Shield)
    y = np.arange(len(sec))
    ax2.barh(y + 0.18, sec["gross_lgd_pct"], height=0.35, color=CRIMSON, alpha=0.85, label="Gross LGD (Total Economic Loss)")
    ax2.barh(y - 0.18, sec["net_bank_lgd_pct"], height=0.35, color=TEAL, label="Bank Net LGD (Post-SBA Guarantee)")
    for i, (_, r) in enumerate(sec.iterrows()):
        ax2.text(r["gross_lgd_pct"] + 0.8, i + 0.18, f"{r['gross_lgd_pct']:.1f}%", va="center", fontsize=7.5, color=CRIMSON)
        ax2.text(r["net_bank_lgd_pct"] + 0.8, i - 0.18, f"{r['net_bank_lgd_pct']:.1f}%", va="center", fontsize=7.5, color=TEAL, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(sec["label"], fontsize=8.8)
    ax2.set_xlim(0, max(sec["gross_lgd_pct"].max() * 1.18, 80))
    ax2.set_xlabel("Empirical Loss Given Default (%)")
    ax2.set_title("B. Guarantee-Adjusted LGD Shield (Top 10 Sectors)", pad=22)
    ax2.legend(frameon=False, fontsize=8.3, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)

    fig.suptitle("Scorecard Simplicity Audit & Real Credit Risk Mitigation (Gross vs. Net LGD)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHT / "02_scorecard_vs_lgbm_and_lgd.png", bbox_inches="tight")
    plt.close(fig)


def chart_3_ecl_stress() -> None:
    ecl = pd.read_csv(TBL / "ecl_macro_summary.csv")
    perf = pd.read_csv(TBL / "ecl_exante_performing.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)
    sc_lbls = ["Baseline\n(ΔUnemp 0 pp)", "Mild Downturn\n(+1.5 pp)", "Severe Shock\n(+4.0 pp)"]
    x = np.arange(len(perf))

    # Left: Ex-ante Stage 1 vs Stage 2 Cliff (pure origination provisioning!)
    s1 = perf["s1_ecl_net_m"].values
    s2 = perf["s2_ecl_net_m"].values
    ax1.bar(x, s1, width=0.55, color=NAVY, label="Stage 1 (12m ECL)")
    ax1.bar(x, s2, bottom=s1, width=0.55, color=AMBER, label="Stage 2 (Lifetime ECL — SICR Trigger)")
    for i, tot in enumerate(s1 + s2):
        ax1.text(x[i], tot + max(s1 + s2) * 0.025, f"${tot:,.0f}M\n({perf['ecl_net_bps'].iloc[i]:.0f} bps)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_lbls)
    ax1.set_ylabel("Bank Net ECL Provision ($ Millions)")
    ax1.set_ylim(0, (s1 + s2).max() * 1.25)
    ax1.set_title("A. Ex-Ante Provisioning: Stage 1 → Stage 2 SICR Cliff")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Right: Full 3-Stage ECL (Gross vs Bank Net)
    w = 0.36
    g_vals = ecl["total_ecl_gross_m"].values
    n_vals = ecl["total_ecl_net_m"].values
    b1 = ax2.bar(x - w / 2, g_vals, width=w, color=CRIMSON, alpha=0.82, label="Gross Economic ECL (Unshielded)")
    b2 = ax2.bar(x + w / 2, n_vals, width=w, color=TEAL, label="Bank Net ECL (After SBA Guarantee)")
    for bar, v in zip(b1, g_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + g_vals.max() * 0.02, f"${v:,.0f}M", ha="center", va="bottom", fontsize=8, color=CRIMSON)
    for bar, v in zip(b2, n_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + g_vals.max() * 0.02, f"${v:,.0f}M", ha="center", va="bottom", fontsize=8, fontweight="bold", color=TEAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sc_lbls)
    ax2.set_ylabel("Total 3-Stage ECL ($ Millions)")
    ax2.set_ylim(0, g_vals.max() * 1.22)
    ax2.set_title("B. Total 3-Stage ECL: Gross vs. Guarantee-Shielded Net")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Ind AS 109 / IFRS 9 Expected Credit Loss Under Macro Stress (OOT_NORMAL Book: FY2014–FY2016)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHT / "03_ifrs9_ecl_macro_stress.png", bbox_inches="tight")
    plt.close(fig)


def chart_4_cutoff_and_pricing() -> None:
    sw = pd.read_csv(TBL / "cutoff_sweep.csv")
    opt = pd.read_csv(TBL / "optimal_cutoff_summary.csv")
    pr = pd.read_csv(TBL / "risk_based_pricing_by_band.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)

    cmap = {"Baseline": (NAVY, "Baseline (0 pp)"), "Mild_Downturn": (AMBER, "Mild (+1.5 pp)"), "Severe_Shock": (CRIMSON, "Severe (+4.0 pp)")}
    for scen, (col, lbl) in cmap.items():
        sub = sw[sw["scenario"] == scen]
        ax1.plot(sub["cutoff"], sub["net_profit_m"], color=col, linewidth=2.2, label=lbl)
        best = opt[opt["scenario"] == scen].iloc[0]
        ax1.scatter([best["optimal_cutoff"]], [best["opt_net_profit_m"]], color=col, s=65, zorder=5, edgecolor="white", linewidth=1.2)
        ax1.annotate(
            f"{int(best['optimal_cutoff'])}",
            (best["optimal_cutoff"], best["opt_net_profit_m"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, fontweight="bold", color=col,
        )
    ax1.axhline(0, color=GRAY, linestyle="--", linewidth=0.9)
    ax1.set_title("A. Net Expected Profit vs. Approval Score Cutoff")
    ax1.set_xlabel("Minimum Approval Score Cutoff (300–900)")
    ax1.set_ylabel("Net Expected Profit ($ Millions)")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.02, 0.06))

    # Right: Actual Bank APR vs Risk-Based APR Floor
    x = np.arange(len(pr))
    w = 0.27
    ax2.bar(x - w, pr["actual_bank_apr_pct"], width=w, color=NAVY, label="Actual Avg Bank APR")
    ax2.bar(x, pr["model_apr_floor_net_pct"], width=w, color=TEAL, label="Model APR Floor (Net LGD)")
    ax2.bar(x + w, pr["model_apr_floor_gross_pct"], width=w, color=CRIMSON, alpha=0.75, label="Model APR Floor (Gross LGD)")
    ax2.set_xticks(x)
    clean_band_labels = ["≤ 510", "510–535", "535–560", "560–590", "> 590"]
    ax2.set_xticklabels(clean_band_labels, rotation=0, ha="center", fontsize=9.0)
    ax2.set_ylabel("Annualized Rate (%)")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xlabel("WoE Scorecard Band")
    ax2.set_title("B. Actual Bank APR vs. Risk-Based APR Floor")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    fig.suptitle("Underwriting Decision Layer: Profit-Optimal Cutoff & Risk-Based Pricing (OOT_NORMAL)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(CHT / "04_profit_cutoff_and_pricing.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    chart_1_vintages()
    chart_2_scorecard_and_lgd()
    chart_3_ecl_stress()
    chart_4_cutoff_and_pricing()
    print("[done] Generated 4 PNG charts in", CHT)


if __name__ == "__main__":
    main()
