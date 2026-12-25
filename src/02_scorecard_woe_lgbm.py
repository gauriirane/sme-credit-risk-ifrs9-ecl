"""
02_scorecard_woe_lgbm.py
Phase 3: Strict Out-of-Time Credit Scorecard Modeling on CLEAN Modern Schema (FY2010–FY2016).
  - TRAIN:    FY2010–FY2013 (160,535 commercial loans, $51.92B, 0% missing schema)
  - OOT TEST: FY2014–FY2016 (148,521 commercial loans, $50.82B, 10+ yr seasoned)

SR 11-7 Model Risk Hygiene Catches (documented in outputs/tables/leakage_audit.csv):
  1. `term_months` EXCLUDED — SBA FOIA overwrites/shortens TermInMonths on defaulted loans
     (med 46–56 mo for CHGOFF vs 84 mo for PIF), creating severe post-default target leakage.
  2. Pre-FY2010 cohorts EXCLUDED from scorecard training — `CollateralInd` was back-filled
     primarily on defaults in FY2000–2006 (46.5% DR when Y vs 18.8% when N), reversing sign!
     Full FY2000–2016 panel IS retained for Phase 4 macro-cycle vintage & stress estimation.
  3. `initial_apr` EXCLUDED from PD model to prevent pricing circularity; reserved as
     external market APR benchmark in Phase 5.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import duckdb
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from statsmodels.stats.outliers_influence import variance_inflation_factor
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_TBL.mkdir(parents=True, exist_ok=True)

BASE_SCORE = 600.0
BASE_ODDS = 50.0   # 50:1 Good:Bad odds at score 600
PDO = 20.0         # Points to Double the Good:Bad Odds
FACTOR = PDO / np.log(2.0)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)


def calc_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0]).statistic)


def calc_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    e_cnt = np.histogram(expected, bins=qs)[0].astype(float)
    a_cnt = np.histogram(actual, bins=qs)[0].astype(float)
    e_pct = np.clip(e_cnt / e_cnt.sum(), 1e-6, 1.0)
    a_pct = np.clip(a_cnt / a_cnt.sum(), 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def fit_woe_encoder(df_tr: pd.DataFrame, y_tr: np.ndarray, num_cols: list[str], cat_cols: list[str]):
    total_good = (y_tr == 0).sum()
    total_bad = (y_tr == 1).sum()
    eps = 0.5
    spec, iv_rows = {}, []

    def compute_bin_stats(s_bin: pd.Series):
        tmp = pd.DataFrame({"bin": s_bin.astype(str), "y": y_tr})
        grp = tmp.groupby("bin")["y"].agg(["count", "sum"])
        grp["good"] = grp["count"] - grp["sum"]
        grp["bad"] = grp["sum"]
        grp["dist_good"] = (grp["good"] + eps) / (total_good + eps * len(grp))
        grp["dist_bad"] = (grp["bad"] + eps) / (total_bad + eps * len(grp))
        # Convention: WoE > 0 means SAFER (higher good share vs bad share)
        grp["woe"] = np.log(grp["dist_good"] / grp["dist_bad"])
        grp["iv_part"] = (grp["dist_good"] - grp["dist_bad"]) * grp["woe"]
        grp["bad_rate"] = grp["bad"] / grp["count"]
        grp["share"] = grp["count"] / len(tmp)
        return grp

    for col in num_cols:
        s = df_tr[col].copy()
        valid = s.dropna()
        if valid.nunique() <= 5:
            edges = np.sort(valid.unique())
            if len(edges) <= 1:
                continue
            bins = [-np.inf] + list((edges[:-1] + edges[1:]) / 2.0) + [np.inf]
        else:
            qs = np.unique(np.quantile(valid, np.linspace(0, 1, 7)))
            if len(qs) < 3:
                continue
            bins = [-np.inf] + list(qs[1:-1]) + [np.inf]
        labels = [f"({bins[i]:.3g}, {bins[i+1]:.3g}]" for i in range(len(bins) - 1)]
        binned = pd.cut(s, bins=bins, labels=labels, include_lowest=True).astype(object).fillna("MISSING")
        stats = compute_bin_stats(binned)
        iv = float(stats["iv_part"].sum())
        spec[col] = {
            "type": "num", "bins": bins, "labels": labels,
            "woe_map": stats["woe"].to_dict(), "default_woe": 0.0,
            "stats": stats.reset_index(), "iv": iv,
        }
        iv_rows.append({"feature": col, "type": "numeric", "n_bins": len(stats), "iv": round(iv, 4)})

    for col in cat_cols:
        s = df_tr[col].fillna("MISSING").astype(str)
        freq = s.value_counts(normalize=True)
        keep = set(freq[freq >= 0.01].index)
        s_grp = s.where(s.isin(keep), "OTHER")
        stats = compute_bin_stats(s_grp)
        iv = float(stats["iv_part"].sum())
        spec[col] = {
            "type": "cat", "keep": sorted(keep),
            "woe_map": stats["woe"].to_dict(),
            "default_woe": float(stats.loc["OTHER", "woe"]) if "OTHER" in stats.index else 0.0,
            "stats": stats.reset_index(), "iv": iv,
        }
        iv_rows.append({"feature": col, "type": "categorical", "n_bins": len(stats), "iv": round(iv, 4)})

    return spec, pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)


def transform_woe(df: pd.DataFrame, spec: dict, features: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in features:
        info = spec[col]
        if info["type"] == "num":
            b = pd.cut(df[col], bins=info["bins"], labels=info["labels"], include_lowest=True).astype(object).fillna("MISSING")
            out[col] = b.astype(str).map(info["woe_map"]).fillna(info["default_woe"]).astype(float)
        else:
            s = df[col].fillna("MISSING").astype(str)
            s = s.where(s.isin(info["keep"]), "OTHER")
            out[col] = s.map(info["woe_map"]).fillna(info["default_woe"]).astype(float)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_gross_approval"] = np.log1p(out["gross_approval"].clip(lower=0))
    out["jobs_per_100k"] = np.where(
        out["gross_approval"] > 0,
        (out["jobs_supported"] / (out["gross_approval"] / 100000.0)).clip(0, 50),
        0.0,
    )
    out["has_collateral_str"] = out["has_collateral"].map({1: "YES", 0: "NO"}).fillna("MISSING")
    out["is_revolver_str"] = out["is_revolver"].map({1: "REVOLVER", 0: "TERM"}).fillna("MISSING")
    out["is_franchise_str"] = out["is_franchise"].map({1: "FRANCHISE", 0: "INDEPENDENT"}).fillna("MISSING")
    out["same_state_str"] = out["same_state_lender"].map({1: "SAME_STATE", 0: "OUT_OF_STATE"}).fillna("MISSING")
    out["rate_type"] = out["rate_type"].fillna("MISSING").astype(str)
    out["processing_method"] = out["processing_method"].fillna("MISSING").astype(str)
    out["naics_2"] = out["naics_2"].fillna("00").astype(str)
    out["business_type"] = out["business_type"].fillna("UNKNOWN").astype(str)
    out["business_age"] = out["business_age"].fillna("UNKNOWN").astype(str)
    return out


def main() -> None:
    con = duckdb.connect(str(PROC / "sba_credit.duckdb"), read_only=True)
    full_df = con.execute("SELECT * FROM loans_clean").df()
    con.close()

    # Keep modern clean schema FY2010–FY2016 (0% missingness on ALL fields, zero back-fill break)
    df = engineer_features(full_df[full_df["approval_fy"].between(2010, 2016)].copy())
    df["mod_split"] = np.where(df["approval_fy"] <= 2013, "MOD_TRAIN", "MOD_OOT")
    print(f"[load] Clean modern cohort FY2010–FY2016: {len(df):,} loans (TRAIN={sum(df['mod_split']=='MOD_TRAIN'):,}, OOT={sum(df['mod_split']=='MOD_OOT'):,})")

    # Strictly clean origination-time features ONLY (NO term_months, NO initial_apr!)
    num_cols = ["log_gross_approval", "guarantee_pct", "jobs_per_100k"]
    cat_cols = [
        "naics_2", "business_type", "business_age", "processing_method",
        "rate_type", "is_revolver_str", "has_collateral_str",
        "is_franchise_str", "same_state_str",
    ]

    tr = df[df["mod_split"] == "MOD_TRAIN"].copy()
    y_tr = tr["is_default"].values.astype(int)
    oot = df[df["mod_split"] == "MOD_OOT"].copy()
    y_oot = oot["is_default"].values.astype(int)

    # 1. WoE & IV screening on MOD_TRAIN ONLY
    woe_spec, iv_df = fit_woe_encoder(tr, y_tr, num_cols, cat_cols)
    iv_df.to_csv(OUT_TBL / "feature_iv.csv", index=False)
    print("\n=== INFORMATION VALUE (IV) SCREEN ON CLEAN MOD_TRAIN (FY2010–FY2013) ===")
    print(iv_df.to_string(index=False))

    selected_feats = iv_df[iv_df["iv"] >= 0.02]["feature"].tolist()
    print(f"\n[select] Kept {len(selected_feats)} features with IV >= 0.02: {selected_feats}")

    # 2. Iterative VIF check (drop only if VIF >= 5.0)
    X_tr_woe = transform_woe(tr, woe_spec, selected_feats)
    while True:
        X_np = X_tr_woe.values
        vif_df = pd.DataFrame([
            {"feature": c, "vif": float(variance_inflation_factor(X_np, i))}
            for i, c in enumerate(selected_feats)
        ]).sort_values("vif", ascending=False)
        if len(selected_feats) > 3 and vif_df["vif"].max() >= 5.0:
            drop_f = vif_df.iloc[0]["feature"]
            print(f"[vif] Dropping collinear: {drop_f} (VIF={vif_df.iloc[0]['vif']:.2f})")
            selected_feats.remove(drop_f)
            X_tr_woe = transform_woe(tr, woe_spec, selected_feats)
        else:
            break
    vif_df.to_csv(OUT_TBL / "feature_vif.csv", index=False)
    print("\n=== VIF CHECK (MOD_TRAIN WoE MATRIX) ===")
    print(vif_df.to_string(index=False))

    # 3. Fit Glass-Box Logistic Regression with iterative strict sign-guard
    #    (WoE > 0 = SAFER -> every coefficient MUST be strictly negative for bad=1)
    while True:
        lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        lr.fit(X_tr_woe, y_tr)
        coef_df = pd.DataFrame({"feature": selected_feats, "coef": lr.coef_[0]})
        pos = coef_df[coef_df["coef"] >= -1e-4].sort_values("coef", ascending=False)
        if len(pos) > 0 and len(selected_feats) > 3:
            drop_f = pos.iloc[0]["feature"]
            print(f"[sign-guard] Dropping non-monotonic/near-zero WoE feature: {drop_f} (coef={pos.iloc[0]['coef']:.4f})")
            selected_feats.remove(drop_f)
            X_tr_woe = transform_woe(tr, woe_spec, selected_feats)
        else:
            break

    coef_df["iv"] = coef_df["feature"].map(iv_df.set_index("feature")["iv"])
    coef_df = coef_df.sort_values("iv", ascending=False)
    print(f"\n=== CHAMPION SCORECARD LOGISTIC MODEL (intercept={lr.intercept_[0]:.4f}) ===")
    print(coef_df.to_string(index=False))

    # Exact 300–900 Scorecard Points Table
    n_f = len(selected_feats)
    b0 = float(lr.intercept_[0])
    sc_rows = []
    for f, b_i in zip(selected_feats, lr.coef_[0]):
        st = woe_spec[f]["stats"]
        for _, r in st.iterrows():
            pts = (OFFSET / n_f) - FACTOR * (b0 / n_f + b_i * r["woe"])
            sc_rows.append({
                "feature": f, "bin": r["bin"],
                "share_pct": round(100 * r["share"], 2),
                "bad_rate_pct": round(100 * r["bad_rate"], 2),
                "woe": round(r["woe"], 4), "points": round(pts, 1),
            })
    pd.DataFrame(sc_rows).to_csv(OUT_TBL / "scorecard_points_table.csv", index=False)

    # Score MOD_TRAIN & MOD_OOT
    X_all_woe = transform_woe(df, woe_spec, selected_feats)
    df["pd_woe"] = lr.predict_proba(X_all_woe)[:, 1]
    logit_bad = np.log(np.clip(df["pd_woe"], 1e-6, 1 - 1e-6) / np.clip(1 - df["pd_woe"], 1e-6, 1 - 1e-6))
    df["score_woe"] = np.clip(OFFSET - FACTOR * logit_bad, 300.0, 900.0)

    # 4. Single Benchmark Model: Lightly Regularized LightGBM (identical CLEAN features)
    lgb_feats = num_cols + cat_cols
    X_lgb = df[lgb_feats].copy()
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")
    tr_mask = df["mod_split"] == "MOD_TRAIN"
    lgbm = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=31,
        min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgbm.fit(X_lgb.loc[tr_mask], df.loc[tr_mask, "is_default"].astype(int))
    df["pd_lgbm"] = lgbm.predict_proba(X_lgb)[:, 1]

    # 5. SR 11-7 Leakage Audit: Quantify fake lift if leaked `term_months` were included!
    X_lgb_leak = X_lgb.copy()
    X_lgb_leak["term_months"] = df["term_months"].values
    lgbm_leak = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=31,
        min_child_samples=200, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgbm_leak.fit(X_lgb_leak.loc[tr_mask], df.loc[tr_mask, "is_default"].astype(int))
    p_leak_oot = lgbm_leak.predict_proba(X_lgb_leak.loc[~tr_mask])[:, 1]
    p_clean_oot = df.loc[~tr_mask, "pd_lgbm"].values
    leak_audit = pd.DataFrame([
        {
            "version": "With Leaked term_months (INVALID)",
            "oot_auc": round(roc_auc_score(y_oot, p_leak_oot), 4),
            "oot_ks": round(calc_ks(y_oot, p_leak_oot), 4),
            "note": "Post-default shortened term (med 53 mo CHGOFF vs 84 mo PIF)",
        },
        {
            "version": "Clean Origination Only (VALID)",
            "oot_auc": round(roc_auc_score(y_oot, p_clean_oot), 4),
            "oot_ks": round(calc_ks(y_oot, p_clean_oot), 4),
            "note": "Strictly zero post-origination fields; auditable under SR 11-7",
        },
    ])
    leak_audit.to_csv(OUT_TBL / "leakage_audit.csv", index=False)
    print("\n=== SR 11-7 LEAKAGE AUDIT (WHY WE DROPPED TermInMonths!) ===")
    print(leak_audit.to_string(index=False))

    # 6. Champion vs Benchmark Comparison Table (also per-year stability: 2014, 2015, 2016)
    tr_pd_w = df.loc[tr_mask, "pd_woe"].values
    tr_pd_l = df.loc[tr_mask, "pd_lgbm"].values
    comp_rows = []
    for label, sub in [
        ("MOD_TRAIN (10–13)", df[df["mod_split"] == "MOD_TRAIN"]),
        ("MOD_OOT (14–16)", df[df["mod_split"] == "MOD_OOT"]),
        ("OOT_2014", df[df["approval_fy"] == 2014]),
        ("OOT_2015", df[df["approval_fy"] == 2015]),
        ("OOT_2016", df[df["approval_fy"] == 2016]),
    ]:
        y = sub["is_default"].values.astype(int)
        for mname, pcol, ref in [("WoE_Logistic_Scorecard", "pd_woe", tr_pd_w), ("LightGBM_Benchmark", "pd_lgbm", tr_pd_l)]:
            p = sub[pcol].values
            auc = roc_auc_score(y, p)
            comp_rows.append({
                "cohort_split": label, "model": mname, "loans": int(len(sub)),
                "actual_dr_pct": round(100 * y.mean(), 2),
                "mean_pred_pd_pct": round(100 * p.mean(), 2),
                "cal_gap_bps": round(10000 * (p.mean() - y.mean()), 0),
                "auc": round(auc, 4), "gini": round(2 * auc - 1, 4),
                "ks": round(calc_ks(y, p), 4),
                "brier": round(brier_score_loss(y, p), 4),
                "psi_vs_train": round(calc_psi(ref, p), 4) if label != "MOD_TRAIN (10–13)" else 0.0,
            })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_TBL / "model_comparison.csv", index=False)
    print("\n=== CHAMPION (WoE SCORECARD) VS BENCHMARK (LightGBM) — CLEAN OOT ===")
    print(comp_df.to_string(index=False))

    # 7. Score Band Calibration Table (MOD_OOT: FY2014–FY2016)
    oot_sc = df[df["mod_split"] == "MOD_OOT"].copy()
    print(f"\n[score range] MOD_OOT min={oot_sc['score_woe'].min():.1f}, p10={oot_sc['score_woe'].quantile(0.1):.1f}, median={oot_sc['score_woe'].median():.1f}, p90={oot_sc['score_woe'].quantile(0.9):.1f}, max={oot_sc['score_woe'].max():.1f}")
    # Clean meaningful commercial bands centered around empirical distribution
    band_edges = [300, 480, 510, 535, 560, 590, 620, 900]
    oot_sc["score_band"] = pd.cut(oot_sc["score_woe"], bins=band_edges, include_lowest=True).astype(str)
    band_df = oot_sc.groupby("score_band", observed=False).agg(
        loans=("is_default", "count"),
        actual_dr_pct=("is_default", lambda x: round(100 * x.mean(), 2)),
        pred_pd_pct=("pd_woe", lambda x: round(100 * x.mean(), 2)),
        avg_guarantee_pct=("guarantee_pct", lambda x: round(100 * x.mean(), 1)),
        avg_apr_pct=("initial_apr", lambda x: round(x.mean(), 2)),
    ).reset_index()
    band_df.to_csv(OUT_TBL / "score_band_calibration.csv", index=False)
    print("\n=== MONOTONIC SCORE BAND CALIBRATION (MOD_OOT: FY2014–FY2016) ===")
    print(band_df.to_string(index=False))

    # 8. Fairness / Disparity Audit (on MOD_OOT, cutoff at 25th pct score)
    cut_ref = float(np.quantile(oot_sc["score_woe"], 0.25))
    oot_sc["approved_p25"] = (oot_sc["score_woe"] >= cut_ref).astype(int)
    disp_rows = []
    for dim in ["has_collateral_str", "business_age", "is_revolver_str"]:
        g = oot_sc.groupby(dim).agg(
            loans=("is_default", "count"),
            approval_rate_pct=("approved_p25", lambda x: round(100 * x.mean(), 2)),
            actual_dr_pct=("is_default", lambda x: round(100 * x.mean(), 2)),
            avg_score=("score_woe", lambda x: round(x.mean(), 1)),
        ).reset_index().rename(columns={dim: "segment"})
        g.insert(0, "dimension", dim)
        g["disparate_impact_ratio"] = round(g["approval_rate_pct"] / g["approval_rate_pct"].max(), 3)
        disp_rows.append(g)
    fair_df = pd.concat(disp_rows, ignore_index=True)
    fair_df.to_csv(OUT_TBL / "fairness_disparity_audit.csv", index=False)
    print(f"\n=== FAIRNESS / DISPARITY AUDIT (MOD_OOT, REF CUTOFF={cut_ref:.1f}) ===")
    print(fair_df.to_string(index=False))

    # Save scored modern dataset + full vintage metadata
    keep_cols = [
        "approval_fy", "cohort_split", "mod_split", "naics_2", "term_months", "is_revolver",
        "gross_approval", "sba_guaranteed_approval", "guarantee_pct", "initial_apr",
        "is_default", "months_to_default", "gross_lgd", "bank_net_lgd",
        "pd_woe", "score_woe", "pd_lgbm",
    ]
    out_con = duckdb.connect()
    out_con.register("scored_mod_df", df[keep_cols])
    out_pq = (PROC / "scored_modern.parquet").as_posix()
    out_con.execute(f"COPY scored_mod_df TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    out_con.close()

    meta = {
        "train_period": "FY2010–FY2013",
        "oot_period": "FY2014–FY2016",
        "base_score": BASE_SCORE, "base_odds": BASE_ODDS, "pdo": PDO,
        "intercept": float(lr.intercept_[0]),
        "selected_features": selected_feats,
        "feature_coefficients": {f: round(float(c), 4) for f, c in zip(selected_feats, lr.coef_[0])},
        "band_edges": band_edges,
        "excluded_sr11_7": [
            "term_months (post-default workout truncation leakage)",
            "initial_apr (pricing circularity; kept as external APR benchmark)",
            "FY2000–FY2009 for scorecard fit (CollateralInd back-fill reporting break; retained for macro stress OLS)",
        ],
    }
    (OUT_TBL / "scorecard_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[done] Saved {out_pq} + all clean scorecard tables.")


if __name__ == "__main__":
    main()
