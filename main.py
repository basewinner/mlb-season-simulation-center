from datetime import date
from typing import Any, Optional

from fastapi import FastAPI, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

from db import (
    get_season_run_dates,
    get_season_team_summary,
    get_season_seed_probabilities,
    get_season_playoff_probabilities,
    get_season_division_combinations,
    get_season_component_ratings,
)


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Basewinner Season Simulation API",
    version="1.0.0",
)

templates = Jinja2Templates(
    directory="templates"
)
# ============================================================
# ROOT
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
def season_board(
    request: Request
):
    return templates.TemplateResponse(
        request=request,
        name="season_simulation.html",
    )



# ============================================================
# RUN DATES
# ============================================================

@app.get("/api/season/dates")
def season_dates():

    dates = get_season_run_dates()

    return jsonable_encoder(
        {
            "dates": dates,
            "count": len(dates),
        }
    )


# ============================================================
# TEAM SUMMARY
# ============================================================

@app.get("/api/season/team-summary")
def season_team_summary(
    run_date: Optional[date] = Query(
        default=None
    )
) -> dict[str, Any]:

    rows = get_season_team_summary(
        run_date=run_date
    )

    if not rows:

        return {
            "run_date": run_date,
            "ratings_run_date": None,
            "team_count": 0,
            "teams": [],
        }

    payload = {
        "run_date":
            rows[0]["run_date"],

        "ratings_run_date":
            rows[0]["ratings_run_date"],

        "team_count":
            len(rows),

        "teams":
            rows,
    }

    return jsonable_encoder(payload)


# ============================================================
# SEED PROBABILITIES
# ============================================================

@app.get("/api/season/seeds")
def season_seeds(
    run_date: Optional[date] = Query(
        default=None
    )
) -> dict[str, Any]:

    rows = get_season_seed_probabilities(
        run_date=run_date
    )

    if not rows:

        return {
            "run_date": run_date,
            "ratings_run_date": None,
            "team_count": 0,
            "teams": [],
        }

    payload = {
        "run_date":
            rows[0]["run_date"],

        "ratings_run_date":
            rows[0]["ratings_run_date"],

        "team_count":
            len(rows),

        "teams":
            rows,
    }

    return jsonable_encoder(payload)


# ============================================================
# PLAYOFF ROUND PROBABILITIES
# ============================================================

@app.get("/api/season/playoffs")
def season_playoffs(
    run_date: Optional[date] = Query(
        default=None
    )
) -> dict[str, Any]:

    rows = get_season_playoff_probabilities(
        run_date=run_date
    )

    if not rows:

        return {
            "run_date": run_date,
            "ratings_run_date": None,
            "team_count": 0,
            "teams": [],
        }

    payload = {
        "run_date":
            rows[0]["run_date"],

        "ratings_run_date":
            rows[0]["ratings_run_date"],

        "team_count":
            len(rows),

        "teams":
            rows,
    }

    return jsonable_encoder(payload)


# ============================================================
# DIVISION FIRST / SECOND COMBINATIONS
# ============================================================

@app.get("/api/season/division-combinations")
def season_division_combinations(
    run_date: Optional[date] = Query(
        default=None
    )
) -> dict[str, Any]:

    rows = get_season_division_combinations(
        run_date=run_date
    )

    if not rows:

        return {
            "run_date": run_date,
            "ratings_run_date": None,
            "combination_count": 0,
            "combinations": [],
        }

    payload = {
        "run_date":
            rows[0]["run_date"],

        "ratings_run_date":
            rows[0]["ratings_run_date"],

        "combination_count":
            len(rows),

        "combinations":
            rows,
    }

    return jsonable_encoder(payload)


# ============================================================
# COMPONENT RATINGS
# ============================================================

@app.get("/api/season/component-ratings")
def season_component_ratings(
    run_date: Optional[date] = Query(
        default=None
    )
) -> dict[str, Any]:

    rows = get_season_component_ratings(
        run_date=run_date
    )

    if not rows:

        return {
            "run_date": run_date,
            "team_count": 0,
            "teams": [],
        }

    payload = {
        "run_date":
            rows[0]["run_date"],

        "team_count":
            len(rows),

        "teams":
            rows,
    }

    return jsonable_encoder(payload)