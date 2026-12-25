"""
01_ingest_and_clean.py
Phase 1 & 2: Load official US SBA 7(a) FOIA CSVs (FY2000–FY2019, as of Sep 2026)
and FRED macro series (UNRATE, GDPC1) into DuckDB, execute hygiene/leakage SQL,
and export vintage, empirical LGD, macro co-movement tables + clean parquet.
"""
from pathlib import Path
import json
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT_TBL = ROOT / "outputs" / "tables"
SQL_DIR = ROOT / "sql"

PROC.mkdir(parents=True, exist_ok=True)
OUT_TBL.mkdir(parents=True, exist_ok=True)


def build_macro_annual() -> pd.DataFrame:
    unrate = pd.read_csv(RAW / "FRED_UNRATE.csv")
    unrate.columns = ["date", "unrate"]
    unrate["date"] = pd.to_datetime(unrate["date"])
    unrate["unrate"] = pd.to_numeric(unrate["unrate"], errors="coerce")
    unrate["year"] = unrate["date"].dt.year
    un_ann = unrate.groupby("year", as_index=False)["unrate"].mean().rename(columns={"unrate": "unrate_avg"})

    gdpc = pd.read_csv(RAW / "FRED_GDPC1.csv")
    gdpc.columns = ["date", "gdpc1"]
    gdpc["date"] = pd.to_datetime(gdpc["date"])
    gdpc["gdpc1"] = pd.to_numeric(gdpc["gdpc1"], errors="coerce")
    gdpc = gdpc.sort_values("date")
    gdpc["gdp_yoy"] = gdpc["gdpc1"].pct_change(4) * 100.0
    gdpc["year"] = gdpc["date"].dt.year
    gdp_ann = gdpc.groupby("year", as_index=False)["gdp_yoy"].mean().rename(columns={"gdp_yoy": "gdp_yoy_avg"})

    macro = un_ann.merge(gdp_ann, on="year", how="outer").sort_values("year").reset_index(drop=True)
    # Forward-looking macro stress felt by a loan vintage originated in `year`
    macro["unrate_next_1y_delta"] = macro["unrate_avg"].shift(-1) - macro["unrate_avg"]
    macro["unrate_max_2y_delta"] = (
        pd.concat([macro["unrate_avg"].shift(-1), macro["unrate_avg"].shift(-2)], axis=1).max(axis=1)
        - macro["unrate_avg"]
    )
    macro["gdp_yoy_fwd_1y"] = macro["gdp_yoy_avg"].shift(-1)
    macro = macro[(macro["year"] >= 1995) & (macro["year"] <= 2025)].reset_index(drop=True)
    macro.to_csv(OUT_TBL / "macro_annual.csv", index=False)
    return macro


def split_sql_statements(sql_text: str) -> list[str]:
    stmts, buf = [], []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmts.append("\n".join(buf).rstrip(";"))
            buf = []
    if buf:
        rem = "\n".join(buf).strip()
        if rem:
            stmts.append(rem)
    return stmts


def main() -> None:
    db_path = PROC / "sba_credit.duckdb"
    if db_path.exists():
        db_path.unlink()

    macro = build_macro_annual()
    print(f"[macro] Built macro_annual: {len(macro)} years ({macro['year'].min()}–{macro['year'].max()})")

    con = duckdb.connect(str(db_path))
    con.register("macro_annual_df", macro)
    con.execute("CREATE OR REPLACE TABLE macro_annual AS SELECT * FROM macro_annual_df")

    csv_files = sorted(RAW.glob("FOIA_7a_*_asof_*.csv"))
    assert len(csv_files) >= 2, f"Expected SBA FOIA CSVs in {RAW}, found: {csv_files}"
    print("[ingest] Loading CSVs:", [f.name for f in csv_files])

    file_list_sql = ", ".join(f"'{str(p).replace(chr(92), '/')}'" for p in csv_files)
    con.execute(f"""
        CREATE OR REPLACE TABLE raw_sba AS
        SELECT * FROM read_csv(
            [{file_list_sql}],
            header=true,
            all_varchar=true,
            union_by_name=true,
            ignore_errors=true
        )
    """)

    raw_cnt = con.execute("SELECT COUNT(*) FROM raw_sba").fetchone()[0]
    cols = [r[0] for r in con.execute("DESCRIBE raw_sba").fetchall()]
    print(f"[ingest] raw_sba rows={raw_cnt:,}, cols={len(cols)}")
    print("[ingest] columns:", cols)

    # Save exact schema inventory
    (OUT_TBL / "raw_columns.json").write_text(json.dumps({"rows": raw_cnt, "columns": cols}, indent=2))

    # Run 01_hygiene_and_leakage.sql
    s1 = split_sql_statements((SQL_DIR / "01_hygiene_and_leakage.sql").read_text(encoding="utf-8"))
    raw_status_df = con.execute(s1[0]).df()
    raw_status_df.to_csv(OUT_TBL / "raw_status_audit.csv", index=False)
    print("\n=== RAW LOAN STATUS AUDIT ===")
    print(raw_status_df.to_string(index=False))

    con.execute(s1[1])
    split_df = con.execute(s1[2]).df()
    split_df.to_csv(OUT_TBL / "split_summary.csv", index=False)
    print("\n=== CLEAN COHORT SPLIT SUMMARY (FY2000–FY2016, PIF/CHGOFF ONLY) ===")
    print(split_df.to_string(index=False))

    # Check feature missingness on loans_clean
    miss_df = con.execute("""
        SELECT
            cohort_split,
            COUNT(*) AS total_rows,
            ROUND(100.0 * AVG(CASE WHEN initial_apr IS NULL THEN 1 ELSE 0 END), 2) AS miss_apr_pct,
            ROUND(100.0 * AVG(CASE WHEN has_collateral IS NULL THEN 1 ELSE 0 END), 2) AS miss_collateral_pct,
            ROUND(100.0 * AVG(CASE WHEN rate_type IS NULL THEN 1 ELSE 0 END), 2) AS miss_rate_type_pct,
            ROUND(100.0 * AVG(CASE WHEN processing_method IS NULL THEN 1 ELSE 0 END), 2) AS miss_proc_pct,
            ROUND(100.0 * AVG(CASE WHEN naics_2 IS NULL OR naics_2 = '00' THEN 1 ELSE 0 END), 2) AS miss_naics_pct,
            ROUND(100.0 * AVG(CASE WHEN months_to_default IS NULL AND is_default=1 THEN 1 ELSE 0 END), 2) AS miss_mtd_def_pct,
            ROUND(100.0 * AVG(CASE WHEN gross_chargeoff_amt <= 0 AND is_default=1 THEN 1 ELSE 0 END), 2) AS zero_chgoff_def_pct
        FROM loans_clean
        GROUP BY cohort_split
        ORDER BY MIN(approval_fy)
    """).df()
    miss_df.to_csv(OUT_TBL / "missingness_audit.csv", index=False)
    print("\n=== MISSINGNESS AUDIT ===")
    print(miss_df.to_string(index=False))

    # Run 02_vintage_and_lgd.sql
    s2 = split_sql_statements((SQL_DIR / "02_vintage_and_lgd.sql").read_text(encoding="utf-8"))
    vintage_df = con.execute(s2[0]).df()
    sector_df = con.execute(s2[1]).df()
    macro_co_df = con.execute(s2[2]).df()

    vintage_df.to_csv(OUT_TBL / "vintage_curves.csv", index=False)
    sector_df.to_csv(OUT_TBL / "sector_lgd.csv", index=False)
    macro_co_df.to_csv(OUT_TBL / "macro_co_movement.csv", index=False)

    print("\n=== TOP 10 SECTORS BY REALIZED NET BANK EXPECTED LOSS ===")
    print(sector_df.head(10).to_string(index=False))

    print("\n=== ANNUAL DEFAULT RATE VS FRED MACRO ===")
    print(macro_co_df.to_string(index=False))

    # Export clean parquet directly from DuckDB (fast, zero pyarrow needed)
    pq_path = (PROC / "loans_clean.parquet").as_posix()
    con.execute(f"COPY loans_clean TO '{pq_path}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    print(f"\n[done] Wrote {pq_path} and {db_path}")
    con.close()


if __name__ == "__main__":
    main()
