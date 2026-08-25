from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
import statsapi
from sqlalchemy import create_engine, text


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Run the 2026 Basewinner season/playoff Monte Carlo simulation."
)

parser.add_argument(
    "--run-date",
    required=True,
    help="Ratings/simulation snapshot date in YYYY-MM-DD format. Example: 2026-08-21",
)

args = parser.parse_args()

try:
    RUN_DATE = datetime.strptime(args.run_date, "%Y-%m-%d").date()
except ValueError:
    raise SystemExit("ERROR: --run-date must be YYYY-MM-DD.")

RUN_DATE_STR = RUN_DATE.strftime("%Y-%m-%d")


# ============================================================
# USER SETTINGS
# ============================================================

SEASON_YEAR = 2026
START_DATE = "03/25/2026"
END_DATE = "10/04/2026"

BASE_DIR = Path(__file__).resolve().parent

# Optional market totals file remains file-based for now.
MARKET_TOTALS_PATH = BASE_DIR / "team_win_totals_2026.csv"

# Output folder
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Database
DB_NAME = "mlb_ratings"
DB_USER = "postgres"
DB_HOST = "localhost"
DB_PORT = "5432"

DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(DATABASE_URL)

# Simulation settings
NUMBER_OF_SIMS = 2_000
RNG_SEED = 42

# Regular-season run simulation
SCORE_DISPERSION_ALPHA = 0.20
HOME_FIELD_MULTIPLIER = 1.02

# Postseason format
WC_BO3 = [1, 1, 1]
LDS_BO5 = [1, 1, 0, 0, 1]
LCS_BO7 = [1, 1, 0, 0, 0, 1, 1]
WS_BO7 = [1, 1, 0, 0, 0, 1, 1]

EXPORT_SIMULATION_LEVEL_WINS = False

rng = np.random.default_rng(RNG_SEED)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)

print("=" * 72)
print("BASEWINNER 2026 SEASON + PLAYOFF MONTE CARLO")
print("=" * 72)
print(f"Run date:     {RUN_DATE_STR}")
print(f"Simulations:  {NUMBER_OF_SIMS:,}")
print(f"Output folder:{OUTPUT_DIR}")
print("=" * 72)


# ============================================================
# MLB STRUCTURE
# ============================================================

TEAM_DIVISIONS = {
    "Arizona Diamondbacks": "NL West",
    "Atlanta Braves": "NL East",
    "Baltimore Orioles": "AL East",
    "Boston Red Sox": "AL East",
    "Chicago Cubs": "NL Central",
    "Chicago White Sox": "AL Central",
    "Cincinnati Reds": "NL Central",
    "Cleveland Guardians": "AL Central",
    "Colorado Rockies": "NL West",
    "Detroit Tigers": "AL Central",
    "Houston Astros": "AL West",
    "Kansas City Royals": "AL Central",
    "Los Angeles Angels": "AL West",
    "Los Angeles Dodgers": "NL West",
    "Miami Marlins": "NL East",
    "Milwaukee Brewers": "NL Central",
    "Minnesota Twins": "AL Central",
    "New York Mets": "NL East",
    "New York Yankees": "AL East",
    "Athletics": "AL West",
    "Philadelphia Phillies": "NL East",
    "Pittsburgh Pirates": "NL Central",
    "San Diego Padres": "NL West",
    "San Francisco Giants": "NL West",
    "Seattle Mariners": "AL West",
    "St. Louis Cardinals": "NL Central",
    "Tampa Bay Rays": "AL East",
    "Texas Rangers": "AL West",
    "Toronto Blue Jays": "AL East",
    "Washington Nationals": "NL East",
}

LEAGUE_DIVISIONS = {
    "AL": ["AL East", "AL Central", "AL West"],
    "NL": ["NL East", "NL Central", "NL West"],
}

TEAM_LEAGUE = {
    team: ("AL" if division.startswith("AL") else "NL")
    for team, division in TEAM_DIVISIONS.items()
}

FINAL_STATUSES = {
    "Final",
    "Completed Early: Rain",
    "Completed Early: Wet Grounds",
    "Game Over",
}


# ============================================================
# HELPERS
# ============================================================

def find_column(df, candidates):
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def clean_team_token(value):
    if pd.isna(value):
        return ""
    return "".join(ch for ch in str(value).upper().strip() if ch.isalnum())


TEAM_ABBREVIATION_ALIASES = {
    "AZ": "ARI",
    "ARI": "ARI",
    "OAK": "ATH",
    "ATH": "ATH",
    "CHW": "CWS",
    "CWS": "CWS",
    "KC": "KCR",
    "KCR": "KCR",
    "LA": "LAD",
    "LAD": "LAD",
    "LAA": "LAA",
    "SD": "SDP",
    "SDP": "SDP",
    "SF": "SFG",
    "SFG": "SFG",
    "TB": "TBR",
    "TBR": "TBR",
    "WSH": "WAS",
    "WAS": "WAS",
    "WSN": "WAS",
}


def probability_to_american(probability):
    if pd.isna(probability):
        return np.nan

    probability = float(probability)

    if probability <= 0:
        return np.nan

    if probability >= 1:
        return -1_000_000

    if probability < 0.50:
        return round(100 * (1 - probability) / probability)

    return round(-100 * probability / (1 - probability))


# ============================================================
# LOAD DATED COMPONENT RATINGS FROM POSTGRESQL
# ============================================================

ratings_date_sql = text("""
    SELECT MAX(run_date)
    FROM public.season_component_ratings
    WHERE run_date <= :run_date
""")

with engine.connect() as conn:
    ratings_run_date = conn.execute(
        ratings_date_sql,
        {"run_date": RUN_DATE},
    ).scalar()

if ratings_run_date is None:
    raise SystemExit(
        f"ERROR: No season component ratings found on or before {RUN_DATE_STR}."
    )

ratings_sql = text("""
    SELECT
        team_name AS team,
        team AS short_name,
        team_id,
        rs_per_game,
        ra_per_game
    FROM public.season_component_ratings
    WHERE run_date = :ratings_run_date
    ORDER BY team_name
""")

with engine.connect() as conn:
    ratings_df = pd.read_sql(
        ratings_sql,
        conn,
        params={"ratings_run_date": ratings_run_date},
    )

if len(ratings_df) != 30:
    raise SystemExit(
        f"ERROR: Expected 30 ratings rows for {ratings_run_date}, "
        f"but found {len(ratings_df)}."
    )

print(f"Using component ratings snapshot: {ratings_run_date}")

ratings_df["team"] = ratings_df["team"].astype(str).str.strip()
ratings_df["short_name"] = (
    ratings_df["short_name"].astype(str).str.strip().str.upper()
)
ratings_df["team_id"] = pd.to_numeric(
    ratings_df["team_id"], errors="raise"
).astype(int)
ratings_df["rs_per_game"] = pd.to_numeric(
    ratings_df["rs_per_game"], errors="coerce"
)
ratings_df["ra_per_game"] = pd.to_numeric(
    ratings_df["ra_per_game"], errors="coerce"
)

if ratings_df[["rs_per_game", "ra_per_game"]].isna().any().any():
    raise SystemExit(
        f"ERROR: Missing RS/RA ratings for {RUN_DATE_STR}."
    )

unknown_teams = sorted(set(ratings_df["team"]) - set(TEAM_DIVISIONS))
if unknown_teams:
    raise ValueError(
        "These ratings-team names do not match TEAM_DIVISIONS: "
        + ", ".join(unknown_teams)
    )

missing_teams = sorted(set(TEAM_DIVISIONS) - set(ratings_df["team"]))
if missing_teams:
    raise ValueError(
        "Ratings are missing MLB teams: " + ", ".join(missing_teams)
    )

if ratings_df["short_name"].duplicated().any():
    duplicated = ratings_df.loc[
        ratings_df["short_name"].duplicated(keep=False), "short_name"
    ].tolist()
    raise ValueError(f"Duplicate short_name values: {duplicated}")

LEAGUE_RPG = float(
    pd.concat(
        [ratings_df["rs_per_game"], ratings_df["ra_per_game"]]
    ).mean()
)

TEAM_INFO = ratings_df.set_index("team")[
    ["short_name", "rs_per_game", "ra_per_game"]
].to_dict("index")

TEAM_ID_TO_NAME = ratings_df.set_index("team_id")["team"].to_dict()
TEAM_NAME_TO_ABBR = ratings_df.set_index("team")["short_name"].to_dict()
TEAM_ABBR_TO_NAME = ratings_df.set_index("short_name")["team"].to_dict()

TEAM_TOKEN_TO_NAME = {}

for row in ratings_df.itertuples(index=False):
    TEAM_TOKEN_TO_NAME[clean_team_token(row.team)] = row.team
    TEAM_TOKEN_TO_NAME[clean_team_token(row.short_name)] = row.team

for alias, canonical_abbr in TEAM_ABBREVIATION_ALIASES.items():
    if canonical_abbr in TEAM_ABBR_TO_NAME:
        TEAM_TOKEN_TO_NAME[
            clean_team_token(alias)
        ] = TEAM_ABBR_TO_NAME[canonical_abbr]


def normalize_team_name(value):
    return TEAM_TOKEN_TO_NAME.get(clean_team_token(value))


print(f"\nLoaded {len(ratings_df)} component-rating teams.")
print(f"League runs per team-game baseline: {LEAGUE_RPG:.3f}")


# ============================================================
# GET MLB REGULAR-SEASON SCHEDULE
# ============================================================

games = statsapi.schedule(
    start_date=START_DATE,
    end_date=END_DATE,
)

games = [
    game for game in games
    if game.get("status") not in {"Postponed", "Cancelled", "Canceled"}
    and game.get("game_type") == "R"
]

unique_games = {}
for game in games:
    game_id = game.get("game_id")
    if game_id is not None:
        unique_games[game_id] = game

games = list(unique_games.values())

schedule_rows = []

for game in games:
    schedule_rows.append({
        "game_id": game.get("game_id"),
        "game_datetime": game.get("game_datetime"),
        "game_date": game.get("game_date"),
        "game_type": game.get("game_type"),
        "status": game.get("status"),
        "away_name_api": game.get("away_name"),
        "home_name_api": game.get("home_name"),
        "away_id": game.get("away_id"),
        "home_id": game.get("home_id"),
        "winning_team": game.get("winning_team"),
    })

schedule_df = pd.DataFrame(schedule_rows)

schedule_df["home_name"] = schedule_df["home_id"].map(TEAM_ID_TO_NAME)
schedule_df["away_name"] = schedule_df["away_id"].map(TEAM_ID_TO_NAME)

unmatched = schedule_df[
    schedule_df["home_name"].isna()
    | schedule_df["away_name"].isna()
]

if not unmatched.empty:
    raise ValueError(
        "Some schedule team IDs did not match season_component_ratings."
    )

schedule_df["game_date"] = pd.to_datetime(
    schedule_df["game_date"], errors="coerce"
)

schedule_df = schedule_df.sort_values(
    ["game_date", "game_datetime", "game_id"]
).reset_index(drop=True)

print(f"Prepared {len(schedule_df):,} regular-season games.")


# ============================================================
# ADD TEAM RATINGS TO SCHEDULE
# ============================================================

ratings_by_id = ratings_df.set_index("team_id")

schedule_df["home_rspg"] = schedule_df["home_id"].map(
    ratings_by_id["rs_per_game"]
)
schedule_df["home_rapg"] = schedule_df["home_id"].map(
    ratings_by_id["ra_per_game"]
)
schedule_df["away_rspg"] = schedule_df["away_id"].map(
    ratings_by_id["rs_per_game"]
)
schedule_df["away_rapg"] = schedule_df["away_id"].map(
    ratings_by_id["ra_per_game"]
)

schedule_df["home_proj_score"] = (
    schedule_df["home_rspg"]
    * schedule_df["away_rapg"]
    / LEAGUE_RPG
) * HOME_FIELD_MULTIPLIER

schedule_df["away_proj_score"] = (
    schedule_df["away_rspg"]
    * schedule_df["home_rapg"]
    / LEAGUE_RPG
)

schedule_df["proj_total"] = (
    schedule_df["home_proj_score"]
    + schedule_df["away_proj_score"]
)

api_name_to_standard = {}

for _, row in schedule_df.iterrows():
    api_name_to_standard[row["home_name_api"]] = row["home_name"]
    api_name_to_standard[row["away_name_api"]] = row["away_name"]

schedule_df["actual_winner"] = schedule_df["winning_team"].map(
    api_name_to_standard
)

# Historical-run protection:
# a game only counts as final if it was completed on or before RUN_DATE.
schedule_df["is_final"] = (
    schedule_df["status"].isin(FINAL_STATUSES)
    & (schedule_df["game_date"].dt.date < RUN_DATE)
)

missing_final_winners = schedule_df[
    schedule_df["is_final"]
    & schedule_df["actual_winner"].isna()
]

if not missing_final_winners.empty:
    print(
        f"Warning: {len(missing_final_winners)} final games have no "
        "recognized winner. Those games will be simulated."
    )

schedule_export_cols = [
    "game_id",
    "game_datetime",
    "game_date",
    "status",
    "away_name",
    "home_name",
    "away_rspg",
    "away_rapg",
    "home_rspg",
    "home_rapg",
    "away_proj_score",
    "home_proj_score",
    "proj_total",
    "is_final",
    "actual_winner",
]

schedule_df[schedule_export_cols].to_csv(
    OUTPUT_DIR / f"{SEASON_YEAR}_schedule_with_team_ratings_{RUN_DATE_STR}.csv",
    index=False,
)

print("Completed games used:", int(schedule_df["is_final"].sum()))
print("Games to simulate:", int((~schedule_df["is_final"]).sum()))


# ============================================================
# GAME + POSTSEASON SIMULATION FUNCTIONS
# ============================================================

def draw_runs(mu, rng, dispersion_alpha=SCORE_DISPERSION_ALPHA):
    mu = max(0.01, float(mu))

    if dispersion_alpha <= 0:
        return int(rng.poisson(mu))

    shape = 1.0 / dispersion_alpha
    scale = mu / shape
    game_rate = rng.gamma(shape=shape, scale=scale)

    return int(rng.poisson(game_rate))


def simulate_run_game(
    home_team,
    away_team,
    home_mu,
    away_mu,
    rng,
):
    home_runs = draw_runs(home_mu, rng)
    away_runs = draw_runs(away_mu, rng)

    while home_runs == away_runs:
        home_runs += int(rng.poisson(0.35))
        away_runs += int(rng.poisson(0.35))

    return home_team if home_runs > away_runs else away_team


def expected_runs(team, opponent, is_home=False):
    mu = (
        TEAM_INFO[team]["rs_per_game"]
        * TEAM_INFO[opponent]["ra_per_game"]
        / LEAGUE_RPG
    )

    if is_home:
        mu *= HOME_FIELD_MULTIPLIER

    return float(mu)


def simulate_series(high_seed, low_seed, home_pattern, rng):
    wins_needed = len(home_pattern) // 2 + 1
    wins = {high_seed: 0, low_seed: 0}

    for high_is_home in home_pattern:
        home = high_seed if high_is_home else low_seed
        away = low_seed if high_is_home else high_seed

        winner = simulate_run_game(
            home_team=home,
            away_team=away,
            home_mu=expected_runs(home, away, is_home=True),
            away_mu=expected_runs(away, home, is_home=False),
            rng=rng,
        )

        wins[winner] += 1

        if wins[winner] == wins_needed:
            return winner

    raise RuntimeError("Series ended without a winner.")


def random_tiebreak_sort(team_win_pairs, rng):
    groups = defaultdict(list)

    for team, wins in team_win_pairs:
        groups[int(wins)].append(team)

    ordered = []

    for wins in sorted(groups, reverse=True):
        tied = groups[wins]
        rng.shuffle(tied)
        ordered.extend((team, wins) for team in tied)

    return ordered


def determine_league_seeds(wins, league, rng):
    division_winners = []
    non_winners = []

    for division in LEAGUE_DIVISIONS[league]:
        division_teams = [
            team
            for team, team_division in TEAM_DIVISIONS.items()
            if team_division == division
        ]

        ranked = random_tiebreak_sort(
            [(team, wins[team]) for team in division_teams],
            rng,
        )

        division_winners.append(ranked[0])
        non_winners.extend(ranked[1:])

    division_winners = random_tiebreak_sort(
        division_winners,
        rng,
    )

    wild_cards = random_tiebreak_sort(
        non_winners,
        rng,
    )[:3]

    return {
        1: division_winners[0][0],
        2: division_winners[1][0],
        3: division_winners[2][0],
        4: wild_cards[0][0],
        5: wild_cards[1][0],
        6: wild_cards[2][0],
    }


def simulate_postseason(
    al_seeds,
    nl_seeds,
    regular_season_wins,
    rng,
):
    round_winners = {
        "wild_card": [],
        "division_series": [],
        "league_championship": [],
        "world_series": [],
    }

    league_champions = {}

    for league, seeds in {
        "AL": al_seeds,
        "NL": nl_seeds,
    }.items():

        wc_3_6 = simulate_series(
            seeds[3],
            seeds[6],
            WC_BO3,
            rng,
        )

        wc_4_5 = simulate_series(
            seeds[4],
            seeds[5],
            WC_BO3,
            rng,
        )

        round_winners["wild_card"].extend(
            [wc_3_6, wc_4_5]
        )

        ds_1 = simulate_series(
            seeds[1],
            wc_4_5,
            LDS_BO5,
            rng,
        )

        ds_2 = simulate_series(
            seeds[2],
            wc_3_6,
            LDS_BO5,
            rng,
        )

        round_winners["division_series"].extend(
            [ds_1, ds_2]
        )

        if regular_season_wins[ds_1] > regular_season_wins[ds_2]:
            high, low = ds_1, ds_2

        elif regular_season_wins[ds_2] > regular_season_wins[ds_1]:
            high, low = ds_2, ds_1

        else:
            high, low = (
                (ds_1, ds_2)
                if rng.random() < 0.5
                else (ds_2, ds_1)
            )

        champion = simulate_series(
            high,
            low,
            LCS_BO7,
            rng,
        )

        league_champions[league] = champion
        round_winners["league_championship"].append(
            champion
        )

    al_champ = league_champions["AL"]
    nl_champ = league_champions["NL"]

    if regular_season_wins[al_champ] > regular_season_wins[nl_champ]:
        ws_high, ws_low = al_champ, nl_champ

    elif regular_season_wins[nl_champ] > regular_season_wins[al_champ]:
        ws_high, ws_low = nl_champ, al_champ

    else:
        ws_high, ws_low = (
            (al_champ, nl_champ)
            if rng.random() < 0.5
            else (nl_champ, al_champ)
        )

    champion = simulate_series(
        ws_high,
        ws_low,
        WS_BO7,
        rng,
    )

    round_winners["world_series"].append(champion)

    return round_winners


# ============================================================
# RUN MONTE CARLO
# ============================================================

teams = ratings_df["team"].tolist()

wins_samples = {
    team: np.zeros(NUMBER_OF_SIMS, dtype=np.int16)
    for team in teams
}

seed_counts = {
    team: Counter()
    for team in teams
}

division_title_counts = Counter()
playoff_counts = Counter()

round_counts = {
    "wild_card": Counter(),
    "division_series": Counter(),
    "league_championship": Counter(),
    "world_series": Counter(),
}

best_record_counts = Counter()
worst_record_counts = Counter()
division_top_two_counts = Counter()

simulation_rows = (
    []
    if EXPORT_SIMULATION_LEVEL_WINS
    else None
)

start_time = time.time()

for sim_index in range(NUMBER_OF_SIMS):

    wins = {
        team: 0
        for team in teams
    }

    for game in schedule_df.itertuples(index=False):

        if game.is_final and pd.notna(game.actual_winner):
            winner = game.actual_winner

        else:
            winner = simulate_run_game(
                home_team=game.home_name,
                away_team=game.away_name,
                home_mu=game.home_proj_score,
                away_mu=game.away_proj_score,
                rng=rng,
            )

        wins[winner] += 1

    max_wins = max(wins.values())
    min_wins = min(wins.values())

    best_record_counts[
        rng.choice(
            [t for t, w in wins.items() if w == max_wins]
        )
    ] += 1

    worst_record_counts[
        rng.choice(
            [t for t, w in wins.items() if w == min_wins]
        )
    ] += 1

    al_seeds = determine_league_seeds(
        wins,
        "AL",
        rng,
    )

    nl_seeds = determine_league_seeds(
        wins,
        "NL",
        rng,
    )

    for seeds in (al_seeds, nl_seeds):
        for seed, team in seeds.items():
            seed_counts[team][seed] += 1
            playoff_counts[team] += 1

            if seed <= 3:
                division_title_counts[team] += 1

    for division in sorted(
        set(TEAM_DIVISIONS.values())
    ):

        division_teams = [
            team
            for team, div in TEAM_DIVISIONS.items()
            if div == division
        ]

        ranked = random_tiebreak_sort(
            [
                (team, wins[team])
                for team in division_teams
            ],
            rng,
        )

        division_top_two_counts[
            (
                division,
                ranked[0][0],
                ranked[1][0],
            )
        ] += 1

    postseason = simulate_postseason(
        al_seeds=al_seeds,
        nl_seeds=nl_seeds,
        regular_season_wins=wins,
        rng=rng,
    )

    for round_name, winners in postseason.items():
        round_counts[round_name].update(winners)

    for team in teams:
        wins_samples[team][sim_index] = wins[team]

    if EXPORT_SIMULATION_LEVEL_WINS:
        row = {
            "simulation": sim_index + 1
        }
        row.update(wins)
        simulation_rows.append(row)

    completed = sim_index + 1

    if completed % 100 == 0 or completed == NUMBER_OF_SIMS:
        elapsed = time.time() - start_time

        print(
            f"{completed:,}/{NUMBER_OF_SIMS:,} simulations complete "
            f"({completed / NUMBER_OF_SIMS:.1%}) | "
            f"elapsed {elapsed / 60:.1f} minutes"
        )


# ============================================================
# OPTIONAL MARKET WIN TOTALS
# ============================================================

market_df = None

if MARKET_TOTALS_PATH.exists():

    market_df = pd.read_csv(
        MARKET_TOTALS_PATH
    )

    market_team_col = find_column(
        market_df,
        [
            "team",
            "Team",
            "short_name",
            "team_abbr",
            "abbreviation",
            "abbr",
        ],
    )

    market_total_col = find_column(
        market_df,
        [
            "win_total",
            "market_total",
            "total",
        ],
    )

    if market_team_col is None or market_total_col is None:
        raise ValueError(
            "Market totals CSV must contain a team/short_name "
            "column and a win_total column."
        )

    market_df = market_df[
        [
            market_team_col,
            market_total_col,
        ]
    ].copy()

    market_df.columns = [
        "team_input",
        "market_total",
    ]

    market_df["team"] = (
        market_df["team_input"]
        .map(normalize_team_name)
    )

    market_df["short_name"] = (
        market_df["team"]
        .map(TEAM_NAME_TO_ABBR)
    )

    market_df["market_total"] = pd.to_numeric(
        market_df["market_total"],
        errors="coerce",
    )

    unmatched_market_teams = (
        market_df.loc[
            market_df["team"].isna(),
            "team_input",
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if unmatched_market_teams:
        raise ValueError(
            "These market-total team values could not be normalized: "
            + ", ".join(
                sorted(unmatched_market_teams)
            )
        )

    duplicate_market_teams = (
        market_df.loc[
            market_df["team"].duplicated(
                keep=False
            ),
            [
                "team_input",
                "team",
            ],
        ]
    )

    if not duplicate_market_teams.empty:
        raise ValueError(
            "Market totals CSV contains duplicate teams "
            "after normalization:\n"
            + duplicate_market_teams.to_string(
                index=False
            )
        )

    market_total_map = (
        market_df
        .set_index("team")["market_total"]
        .to_dict()
    )

    market_df[
        [
            "team_input",
            "short_name",
            "team",
            "market_total",
        ]
    ].to_csv(
        OUTPUT_DIR
        / f"normalized_team_win_totals_{SEASON_YEAR}_{RUN_DATE_STR}.csv",
        index=False,
    )

else:

    market_total_map = {}

    print(
        f"Market totals file not found: "
        f"{MARKET_TOTALS_PATH}. "
        "Market-total columns will be blank."
    )


# ============================================================
# BUILD RESULT DATAFRAMES
# ============================================================

summary_rows = []
seed_rows = []
playoff_rows = []

for team in teams:

    samples = wins_samples[team]

    market_total = market_total_map.get(
        team,
        np.nan,
    )

    if pd.notna(market_total):

        over_probability = float(
            np.mean(samples > market_total)
        )

        under_probability = float(
            np.mean(samples < market_total)
        )

        push_probability = float(
            np.mean(samples == market_total)
        )

    else:

        over_probability = np.nan
        under_probability = np.nan
        push_probability = np.nan

    division_probability = (
        division_title_counts[team]
        / NUMBER_OF_SIMS
    )

    playoff_probability = (
        playoff_counts[team]
        / NUMBER_OF_SIMS
    )

    best_record_probability = (
        best_record_counts[team]
        / NUMBER_OF_SIMS
    )

    worst_record_probability = (
        worst_record_counts[team]
        / NUMBER_OF_SIMS
    )

    summary_rows.append({
        "run_date": RUN_DATE,
        "ratings_run_date": ratings_run_date,
        "division": TEAM_DIVISIONS[team],
        "league": TEAM_LEAGUE[team],
        "team": team,
        "short_name": TEAM_NAME_TO_ABBR[team],
        "rs_per_game": TEAM_INFO[team]["rs_per_game"],
        "ra_per_game": TEAM_INFO[team]["ra_per_game"],
        "average_wins": samples.mean(),
        "median_wins": np.median(samples),
        "wins_10th_pctile": np.percentile(samples, 10),
        "wins_90th_pctile": np.percentile(samples, 90),
        "market_total": market_total,
        "over_market_pct": (
            over_probability * 100
            if pd.notna(over_probability)
            else np.nan
        ),
        "over_market_odds": (
            probability_to_american(
                over_probability
            )
        ),
        "under_market_pct": (
            under_probability * 100
            if pd.notna(under_probability)
            else np.nan
        ),
        "under_market_odds": (
            probability_to_american(
                under_probability
            )
        ),
        "push_pct": (
            push_probability * 100
            if pd.notna(push_probability)
            else np.nan
        ),
        "division_pct": (
            division_probability * 100
        ),
        "division_odds": (
            probability_to_american(
                division_probability
            )
        ),
        "playoff_pct": (
            playoff_probability * 100
        ),
        "playoff_odds": (
            probability_to_american(
                playoff_probability
            )
        ),
        "best_record_pct": (
            best_record_probability * 100
        ),
        "best_record_odds": (
            probability_to_american(
                best_record_probability
            )
        ),
        "worst_record_pct": (
            worst_record_probability * 100
        ),
        "worst_record_odds": (
            probability_to_american(
                worst_record_probability
            )
        ),
    })

    seed_row = {
        "run_date": RUN_DATE,
        "ratings_run_date": ratings_run_date,
        "division": TEAM_DIVISIONS[team],
        "league": TEAM_LEAGUE[team],
        "team": team,
        "short_name": TEAM_NAME_TO_ABBR[team],
    }

    for seed in range(1, 7):

        seed_probability = (
            seed_counts[team][seed]
            / NUMBER_OF_SIMS
        )

        seed_row[
            f"seed_{seed}_pct"
        ] = seed_probability * 100

        seed_row[
            f"seed_{seed}_odds"
        ] = probability_to_american(
            seed_probability
        )

    seed_row["playoff_pct"] = (
        playoff_probability * 100
    )

    seed_row["playoff_odds"] = (
        probability_to_american(
            playoff_probability
        )
    )

    seed_rows.append(seed_row)

    wild_card_probability = (
        round_counts["wild_card"][team]
        / NUMBER_OF_SIMS
    )

    division_series_probability = (
        round_counts["division_series"][team]
        / NUMBER_OF_SIMS
    )

    league_championship_probability = (
        round_counts[
            "league_championship"
        ][team]
        / NUMBER_OF_SIMS
    )

    world_series_probability = (
        round_counts["world_series"][team]
        / NUMBER_OF_SIMS
    )

    playoff_rows.append({
        "run_date": RUN_DATE,
        "ratings_run_date": ratings_run_date,
        "division": TEAM_DIVISIONS[team],
        "league": TEAM_LEAGUE[team],
        "team": team,
        "short_name": TEAM_NAME_TO_ABBR[team],
        "win_wild_card_series_pct": (
            wild_card_probability * 100
        ),
        "win_wild_card_series_odds": (
            probability_to_american(
                wild_card_probability
            )
        ),
        "win_division_series_pct": (
            division_series_probability * 100
        ),
        "win_division_series_odds": (
            probability_to_american(
                division_series_probability
            )
        ),
        "win_league_championship_pct": (
            league_championship_probability
            * 100
        ),
        "win_league_championship_odds": (
            probability_to_american(
                league_championship_probability
            )
        ),
        "win_world_series_pct": (
            world_series_probability * 100
        ),
        "win_world_series_odds": (
            probability_to_american(
                world_series_probability
            )
        ),
    })


team_summary_df = pd.DataFrame(
    summary_rows
)

seed_probabilities_df = pd.DataFrame(
    seed_rows
)

playoff_probabilities_df = pd.DataFrame(
    playoff_rows
)


division_top_two_rows = []

for (
    division,
    first_place,
    second_place,
), count in division_top_two_counts.items():

    probability = (
        count / NUMBER_OF_SIMS
    )

    division_top_two_rows.append({
        "run_date": RUN_DATE,
        "ratings_run_date": ratings_run_date,
        "division": division,
        "first_place": first_place,
        "first_place_short_name": (
            TEAM_NAME_TO_ABBR[first_place]
        ),
        "second_place": second_place,
        "second_place_short_name": (
            TEAM_NAME_TO_ABBR[second_place]
        ),
        "percentage": (
            probability * 100
        ),
        "american_odds": (
            probability_to_american(
                probability
            )
        ),
    })


division_top_two_df = pd.DataFrame(
    division_top_two_rows
)


# ============================================================
# SORT + ROUND
# ============================================================

team_summary_df = (
    team_summary_df
    .sort_values(
        ["division", "average_wins"],
        ascending=[True, False],
    )
    .reset_index(drop=True)
)

seed_probabilities_df = (
    seed_probabilities_df
    .sort_values(
        ["league", "playoff_pct"],
        ascending=[True, False],
    )
    .reset_index(drop=True)
)

playoff_probabilities_df = (
    playoff_probabilities_df
    .sort_values(
        ["league", "win_world_series_pct"],
        ascending=[True, False],
    )
    .reset_index(drop=True)
)

division_top_two_df = (
    division_top_two_df
    .sort_values(
        ["division", "percentage"],
        ascending=[True, False],
    )
    .reset_index(drop=True)
)

percentage_columns = [
    column
    for column in team_summary_df.columns
    if column.endswith("_pct")
]

team_summary_df[
    percentage_columns
] = team_summary_df[
    percentage_columns
].round(2)

for column in [
    "average_wins",
    "median_wins",
    "wins_10th_pctile",
    "wins_90th_pctile",
    "market_total",
    "rs_per_game",
    "ra_per_game",
]:
    if column in team_summary_df.columns:
        team_summary_df[column] = (
            team_summary_df[column].round(2)
        )

for dataframe in [
    seed_probabilities_df,
    playoff_probabilities_df,
]:
    pct_columns = [
        column
        for column in dataframe.columns
        if column.endswith("_pct")
    ]

    dataframe[pct_columns] = (
        dataframe[pct_columns].round(2)
    )

division_top_two_df[
    "percentage"
] = division_top_two_df[
    "percentage"
].round(2)


# ============================================================
# CSV EXPORTS
# ============================================================

exports = {
    f"monte_carlo_team_summary_{RUN_DATE_STR}.csv":
        team_summary_df,

    f"monte_carlo_seed_probabilities_{RUN_DATE_STR}.csv":
        seed_probabilities_df,

    f"combined_playoff_probabilities_{RUN_DATE_STR}.csv":
        playoff_probabilities_df,

    f"division_first_second_combinations_{RUN_DATE_STR}.csv":
        division_top_two_df,
}

if EXPORT_SIMULATION_LEVEL_WINS:

    simulation_level_df = pd.DataFrame(
        simulation_rows
    )

    simulation_level_df.insert(
        0,
        "run_date",
        RUN_DATE,
    )

    exports[
        f"simulation_level_team_wins_{RUN_DATE_STR}.csv"
    ] = simulation_level_df


for filename, dataframe in exports.items():

    export_path = OUTPUT_DIR / filename

    dataframe.to_csv(
        export_path,
        index=False,
    )

    print(
        f"Saved CSV: {export_path} "
        f"({len(dataframe):,} rows)"
    )


# ============================================================
# WRITE RESULTS TO POSTGRESQL
# ============================================================

table_map = {
    "season_team_summary":
        team_summary_df,

    "season_seed_probabilities":
        seed_probabilities_df,

    "season_playoff_round_probabilities":
        playoff_probabilities_df,

    "season_division_finish_combinations":
        division_top_two_df,
}

with engine.begin() as conn:

    # Make the run safely repeatable.
    for table_name in table_map:
        conn.execute(
            text(
                f"""
                DELETE FROM public.{table_name}
                WHERE run_date = :run_date
                """
            ),
            {
                "run_date": RUN_DATE
            },
        )

    for table_name, dataframe in table_map.items():

        dataframe.to_sql(
            table_name,
            conn,
            schema="public",
            if_exists="append",
            index=False,
            method="multi",
        )

        db_count = conn.execute(
            text(
                f"""
                SELECT COUNT(*)
                FROM public.{table_name}
                WHERE run_date = :run_date
                """
            ),
            {
                "run_date": RUN_DATE
            },
        ).scalar()

        print(
            f"DB: {table_name} -> "
            f"{db_count:,} rows for {RUN_DATE_STR}"
        )


# ============================================================
# SANITY CHECKS
# ============================================================

sanity = pd.DataFrame({
    "metric": [
        "AL playoff-team probability sum",
        "NL playoff-team probability sum",
        "Wild Card winner probability sum",
        "Division Series winner probability sum",
        "League championship winner probability sum",
        "World Series winner probability sum",
    ],
    "expected_percent": [
        600,
        600,
        400,
        400,
        200,
        100,
    ],
    "actual_percent": [
        seed_probabilities_df.loc[
            seed_probabilities_df["league"] == "AL",
            "playoff_pct",
        ].sum(),

        seed_probabilities_df.loc[
            seed_probabilities_df["league"] == "NL",
            "playoff_pct",
        ].sum(),

        playoff_probabilities_df[
            "win_wild_card_series_pct"
        ].sum(),

        playoff_probabilities_df[
            "win_division_series_pct"
        ].sum(),

        playoff_probabilities_df[
            "win_league_championship_pct"
        ].sum(),

        playoff_probabilities_df[
            "win_world_series_pct"
        ].sum(),
    ],
})

sanity["difference"] = (
    sanity["actual_percent"]
    - sanity["expected_percent"]
).round(6)

print("\nSANITY CHECKS")
print(sanity.to_string(index=False))

print("\nTOP OF TEAM SUMMARY")
print(
    team_summary_df.head(15).to_string(
        index=False
    )
)

print()
print("=" * 72)
print(
    f"SUCCESS: Season Monte Carlo completed for {RUN_DATE_STR}."
)
print("=" * 72)
