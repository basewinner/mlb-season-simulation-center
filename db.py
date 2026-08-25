import os

from sqlalchemy import create_engine, text


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

PG_USER = os.getenv("PGUSER", "postgres")
PG_PASSWORD = os.getenv("PGPASSWORD")
PG_HOST = os.getenv("PGHOST", "localhost")
PG_PORT = os.getenv("PGPORT", "5432")

RATINGS_DB_NAME = os.getenv("RATINGS_DB_NAME", "mlb_ratings")

RATINGS_DATABASE_URL = (
    f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}"
    f"@{PG_HOST}:{PG_PORT}/{RATINGS_DB_NAME}"
)

ratings_engine = create_engine(
    RATINGS_DATABASE_URL
)


# ============================================================
# RUN DATES
# ============================================================

SEASON_RUN_DATES_QUERY = text("""
SELECT DISTINCT run_date
FROM public.season_team_summary
ORDER BY run_date;
""")


# ============================================================
# TEAM SUMMARY
# ============================================================

LATEST_SEASON_TEAM_SUMMARY_QUERY = text("""
WITH latest_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_team_summary
)
SELECT s.*
FROM public.season_team_summary s
JOIN latest_run l
    ON s.run_date = l.run_date
ORDER BY
    s.division,
    s.average_wins DESC NULLS LAST;
""")


HISTORICAL_SEASON_TEAM_SUMMARY_QUERY = text("""
SELECT *
FROM public.season_team_summary
WHERE run_date = :run_date
ORDER BY
    division,
    average_wins DESC NULLS LAST;
""")


# ============================================================
# SEED PROBABILITIES
# ============================================================

LATEST_SEASON_SEEDS_QUERY = text("""
WITH latest_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_seed_probabilities
)
SELECT s.*
FROM public.season_seed_probabilities s
JOIN latest_run l
    ON s.run_date = l.run_date
ORDER BY
    s.league,
    s.playoff_pct DESC NULLS LAST;
""")


HISTORICAL_SEASON_SEEDS_QUERY = text("""
SELECT *
FROM public.season_seed_probabilities
WHERE run_date = :run_date
ORDER BY
    league,
    playoff_pct DESC NULLS LAST;
""")


# ============================================================
# PLAYOFF ROUND PROBABILITIES
# ============================================================

LATEST_SEASON_PLAYOFFS_QUERY = text("""
WITH latest_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_playoff_round_probabilities
)
SELECT s.*
FROM public.season_playoff_round_probabilities s
JOIN latest_run l
    ON s.run_date = l.run_date
ORDER BY
    s.league,
    s.win_world_series_pct DESC NULLS LAST;
""")


HISTORICAL_SEASON_PLAYOFFS_QUERY = text("""
SELECT *
FROM public.season_playoff_round_probabilities
WHERE run_date = :run_date
ORDER BY
    league,
    win_world_series_pct DESC NULLS LAST;
""")


# ============================================================
# DIVISION FIRST / SECOND COMBINATIONS
# ============================================================

LATEST_SEASON_DIVISION_COMBOS_QUERY = text("""
WITH latest_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_division_finish_combinations
)
SELECT s.*
FROM public.season_division_finish_combinations s
JOIN latest_run l
    ON s.run_date = l.run_date
ORDER BY
    s.division,
    s.percentage DESC NULLS LAST;
""")


HISTORICAL_SEASON_DIVISION_COMBOS_QUERY = text("""
SELECT *
FROM public.season_division_finish_combinations
WHERE run_date = :run_date
ORDER BY
    division,
    percentage DESC NULLS LAST;
""")


# ============================================================
# COMPONENT RATINGS
# ============================================================

# ============================================================
# COMPONENT RATINGS
# ============================================================

LATEST_SEASON_COMPONENT_RATINGS_QUERY = text("""
WITH latest_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_component_ratings
)
SELECT s.*
FROM public.season_component_ratings s
JOIN latest_run l
    ON s.run_date = l.run_date
ORDER BY
    s.run_diff_rank,
    s.team;
""")


HISTORICAL_SEASON_COMPONENT_RATINGS_QUERY = text("""
WITH ratings_run AS (
    SELECT MAX(run_date) AS run_date
    FROM public.season_component_ratings
    WHERE run_date <= :run_date
)
SELECT s.*
FROM public.season_component_ratings s
JOIN ratings_run r
    ON s.run_date = r.run_date
ORDER BY
    s.run_diff_rank,
    s.team;
""")

# ============================================================
# HELPERS
# ============================================================

def _fetch_rows(query, params=None):

    if params is None:
        params = {}

    with ratings_engine.connect() as connection:

        result = connection.execute(
            query,
            params,
        )

        return [
            dict(row._mapping)
            for row in result
        ]


def _select_query(
    latest_query,
    historical_query,
    run_date,
):

    if run_date is None:
        return latest_query, {}

    return (
        historical_query,
        {"run_date": run_date},
    )


# ============================================================
# PUBLIC FUNCTIONS
# ============================================================

def get_season_run_dates():

    with ratings_engine.connect() as connection:

        result = connection.execute(
            SEASON_RUN_DATES_QUERY
        )

        return [
            row.run_date
            for row in result
        ]


def get_season_team_summary(run_date=None):

    query, params = _select_query(
        LATEST_SEASON_TEAM_SUMMARY_QUERY,
        HISTORICAL_SEASON_TEAM_SUMMARY_QUERY,
        run_date,
    )

    return _fetch_rows(
        query,
        params,
    )


def get_season_seed_probabilities(run_date=None):

    query, params = _select_query(
        LATEST_SEASON_SEEDS_QUERY,
        HISTORICAL_SEASON_SEEDS_QUERY,
        run_date,
    )

    return _fetch_rows(
        query,
        params,
    )


def get_season_playoff_probabilities(run_date=None):

    query, params = _select_query(
        LATEST_SEASON_PLAYOFFS_QUERY,
        HISTORICAL_SEASON_PLAYOFFS_QUERY,
        run_date,
    )

    return _fetch_rows(
        query,
        params,
    )


def get_season_division_combinations(run_date=None):

    query, params = _select_query(
        LATEST_SEASON_DIVISION_COMBOS_QUERY,
        HISTORICAL_SEASON_DIVISION_COMBOS_QUERY,
        run_date,
    )

    return _fetch_rows(
        query,
        params,
    )


def get_season_component_ratings(run_date=None):

    query, params = _select_query(
        LATEST_SEASON_COMPONENT_RATINGS_QUERY,
        HISTORICAL_SEASON_COMPONENT_RATINGS_QUERY,
        run_date,
    )

    return _fetch_rows(
        query,
        params,
    )


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("SEASON DATABASE TEST")
    print("=" * 70)

    dates = get_season_run_dates()

    print()
    print("Available season run dates:")
    print(dates)

    print()
    print("-" * 70)

    team_summary = get_season_team_summary()
    seeds = get_season_seed_probabilities()
    playoffs = get_season_playoff_probabilities()
    combinations = get_season_division_combinations()
    components = get_season_component_ratings()

    print(f"Team summary rows:        {len(team_summary)}")
    print(f"Seed rows:                {len(seeds)}")
    print(f"Playoff rows:             {len(playoffs)}")
    print(f"Division combo rows:      {len(combinations)}")
    print(f"Component rating rows:    {len(components)}")

    if team_summary:

        print()
        print(
            "Latest simulation run:",
            team_summary[0]["run_date"]
        )

        print(
            "Ratings snapshot:",
            team_summary[0]["ratings_run_date"]
        )

        print()
        print("Top 5 projected wins:")
        print("-" * 70)

        top_teams = sorted(
            team_summary,
            key=lambda row: (
                row["average_wins"]
                if row["average_wins"] is not None
                else -999
            ),
            reverse=True,
        )[:5]

        for rank, row in enumerate(
            top_teams,
            start=1,
        ):

            print(
                f"{rank:>2}. "
                f"{row['short_name']:<5} "
                f"Avg Wins: {row['average_wins']:.2f}   "
                f"Playoff: {row['playoff_pct']:.2f}%   "
                f"Division: {row['division_pct']:.2f}%"
            )

    print()
    print("=" * 70)