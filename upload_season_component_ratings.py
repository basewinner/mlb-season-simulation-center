from pathlib import Path
from datetime import datetime
import argparse

import pandas as pd
from sqlalchemy import create_engine, text


# ============================================================
# CONFIG
# ============================================================

DB_NAME = "mlb_ratings"
DB_USER = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"

CSV_FILE = Path(__file__).parent / "season_component_ratings.csv"


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Upload season component ratings snapshot to PostgreSQL."
)

parser.add_argument(
    "--run-date",
    required=True,
    help="Snapshot date in YYYY-MM-DD format. Example: 2026-08-20"
)

parser.add_argument(
    "--file",
    default=str(CSV_FILE),
    help="Optional path to season component ratings CSV."
)

args = parser.parse_args()


# ============================================================
# VALIDATE RUN DATE
# ============================================================

try:
    run_date = datetime.strptime(args.run_date, "%Y-%m-%d").date()
except ValueError:
    raise SystemExit(
        "ERROR: --run-date must be in YYYY-MM-DD format."
    )


csv_path = Path(args.file)

if not csv_path.exists():
    raise SystemExit(
        f"ERROR: File not found: {csv_path}"
    )


# ============================================================
# READ COMPONENT RATINGS FILE
# ============================================================

df = pd.read_csv(
    csv_path,
    encoding="utf-8-sig"
)

# Standardize column names
df.columns = (
    df.columns
      .str.strip()
      .str.lower()
)


# ============================================================
# VERIFY REQUIRED INPUT COLUMNS
# ============================================================

required_columns = [
    "team_id",
    "team",
    "team_short",
    "sxip",
    "sp_rating",
    "rp_rating",
    "fielding_rating",
    "off_rating",
    "rs_per_game",
    "ra_per_game",
    "run_diff",
    "run_diff_rank",
    "sp_rank",
    "rp_rank",
    "fielding_rank",
    "off_rank",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise SystemExit(
        "ERROR: Missing required columns:\n"
        + "\n".join(missing_columns)
    )


# ============================================================
# BASIC DATA VALIDATION
# ============================================================

if len(df) != 30:
    raise SystemExit(
        f"ERROR: Expected 30 MLB teams but found {len(df)}."
    )


if df["team_short"].nunique() != 30:
    duplicates = df[
        df["team_short"].duplicated(keep=False)
    ][["team_short", "team"]]

    raise SystemExit(
        "ERROR: Duplicate team abbreviations found:\n"
        + duplicates.to_string(index=False)
    )


# ============================================================
# PREPARE DATABASE DATA
# ============================================================

upload_df = pd.DataFrame({
    "run_date": run_date,

    # Short team code goes into DB column "team"
    "team": df["team_short"].str.strip(),

    "team_id": df["team_id"],

    # Full team name goes into DB column "team_name"
    "team_name": df["team"].str.strip(),

    "sx_ip": df["sxip"],

    "sp_rating": df["sp_rating"],
    "rp_rating": df["rp_rating"],
    "fielding_rating": df["fielding_rating"],
    "off_rating": df["off_rating"],

    "rs_per_game": df["rs_per_game"],
    "ra_per_game": df["ra_per_game"],

    "run_diff": df["run_diff"],
    "run_diff_rank": df["run_diff_rank"],

    "sp_rank": df["sp_rank"],
    "rp_rank": df["rp_rank"],
    "fielding_rank": df["fielding_rank"],
    "off_rank": df["off_rank"],
})


# ============================================================
# CONNECT TO POSTGRESQL
# ============================================================

DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(DATABASE_URL)


# ============================================================
# UPSERT
# ============================================================

upsert_sql = text("""
    INSERT INTO public.season_component_ratings (
        run_date,
        team,
        team_id,
        team_name,
        sx_ip,
        sp_rating,
        rp_rating,
        fielding_rating,
        off_rating,
        rs_per_game,
        ra_per_game,
        run_diff,
        run_diff_rank,
        sp_rank,
        rp_rank,
        fielding_rank,
        off_rank
    )
    VALUES (
        :run_date,
        :team,
        :team_id,
        :team_name,
        :sx_ip,
        :sp_rating,
        :rp_rating,
        :fielding_rating,
        :off_rating,
        :rs_per_game,
        :ra_per_game,
        :run_diff,
        :run_diff_rank,
        :sp_rank,
        :rp_rank,
        :fielding_rank,
        :off_rank
    )

    ON CONFLICT (run_date, team)

    DO UPDATE SET
        team_id = EXCLUDED.team_id,
        team_name = EXCLUDED.team_name,
        sx_ip = EXCLUDED.sx_ip,
        sp_rating = EXCLUDED.sp_rating,
        rp_rating = EXCLUDED.rp_rating,
        fielding_rating = EXCLUDED.fielding_rating,
        off_rating = EXCLUDED.off_rating,
        rs_per_game = EXCLUDED.rs_per_game,
        ra_per_game = EXCLUDED.ra_per_game,
        run_diff = EXCLUDED.run_diff,
        run_diff_rank = EXCLUDED.run_diff_rank,
        sp_rank = EXCLUDED.sp_rank,
        rp_rank = EXCLUDED.rp_rank,
        fielding_rank = EXCLUDED.fielding_rank,
        off_rank = EXCLUDED.off_rank;
""")


records = upload_df.to_dict(orient="records")


with engine.begin() as conn:

    conn.execute(
        upsert_sql,
        records
    )

    count = conn.execute(
        text("""
            SELECT COUNT(*)
            FROM public.season_component_ratings
            WHERE run_date = :run_date
        """),
        {"run_date": run_date}
    ).scalar()


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 60)
print("SEASON COMPONENT RATINGS UPLOAD")
print("=" * 60)

print(f"Run date:   {run_date}")
print(f"Source:     {csv_path}")
print(f"Teams read: {len(upload_df)}")
print(f"DB rows:    {count}")

print()

if count == 30:
    print("SUCCESS: 30 teams stored in season_component_ratings.")
else:
    print(
        f"WARNING: Expected 30 database rows, found {count}."
    )

print("=" * 60)

print()

print(
    upload_df[
        [
            "team",
            "sp_rating",
            "rp_rating",
            "fielding_rating",
            "off_rating",
            "rs_per_game",
            "ra_per_game",
            "run_diff"
        ]
    ].to_string(index=False)
)