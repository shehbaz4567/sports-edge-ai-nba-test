"""Leakage-safe NBA rest and back-to-back features from game dates."""
from __future__ import annotations

import pandas as pd


def add_team_rest_features(games: pd.DataFrame) -> pd.DataFrame:
    """Add each team's rest days and back-to-back flags using prior games only.

    Rest days are calendar days since the team's previous game minus one,
    floored at zero and capped at seven. A back-to-back means games on
    consecutive calendar dates. The first observed game has unknown rest,
    represented as seven days and not back-to-back (a conservative neutral
    placeholder; callers should retain the known-history indicator).
    """
    required = {"date", "home_team", "away_team"}
    missing = required.difference(games.columns)
    if missing:
        raise ValueError("Missing required schedule columns: " + ", ".join(sorted(missing)))

    data = games.copy()
    dates = pd.to_datetime(data["date"], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError("All games must have valid dates to calculate rest features.")
    data["_date"] = dates.dt.floor("D")
    data["_original_order"] = range(len(data))
    data = data.sort_values(["_date", "_original_order"], kind="stable")

    last_game: dict[str, pd.Timestamp] = {}
    home_rest: dict[int, int] = {}
    away_rest: dict[int, int] = {}
    home_b2b: dict[int, bool] = {}
    away_b2b: dict[int, bool] = {}
    home_known: dict[int, bool] = {}
    away_known: dict[int, bool] = {}

    # All games on a calendar date share the same pre-date schedule snapshot.
    for game_date, day_games in data.groupby("_date", sort=True):
        day_updates: set[str] = set()
        for _, row in day_games.iterrows():
            idx = int(row["_original_order"])
            home = str(row["home_team"])
            away = str(row["away_team"])
            if home == away:
                raise ValueError("A team cannot play itself.")
            for team, rest_map, b2b_map, known_map in (
                (home, home_rest, home_b2b, home_known),
                (away, away_rest, away_b2b, away_known),
            ):
                previous = last_game.get(team)
                known = previous is not None
                days_since = 7 if previous is None else max(0, (game_date - previous).days)
                rest_map[idx] = min(7, max(0, days_since - 1)) if known else 7
                b2b_map[idx] = bool(known and days_since == 1)
                known_map[idx] = known
            day_updates.update((home, away))
        # No same-day game can become another game's prior game.
        for team in day_updates:
            last_game[team] = game_date

    data["home_rest_days"] = data["_original_order"].map(home_rest)
    data["away_rest_days"] = data["_original_order"].map(away_rest)
    data["home_back_to_back"] = data["_original_order"].map(home_b2b)
    data["away_back_to_back"] = data["_original_order"].map(away_b2b)
    data["home_rest_history_known"] = data["_original_order"].map(home_known)
    data["away_rest_history_known"] = data["_original_order"].map(away_known)
    return data.sort_values("_original_order").drop(columns=["_date", "_original_order"])


def rest_adjustment_elo(
    home_rest_days: int,
    away_rest_days: int,
    home_back_to_back: bool,
    away_back_to_back: bool,
    elo_points_per_rest_day: float = 0.0,
    back_to_back_penalty_elo: float = 0.0,
) -> float:
    """Experimental Elo-point adjustment; coefficients default to neutral.

    Positive return values favor the home team. Coefficients are hypotheses,
    not fitted NBA parameters; tune only on training seasons and evaluate on
    a separate untouched season.
    """
    import math

    values = (elo_points_per_rest_day, back_to_back_penalty_elo)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Rest adjustment coefficients must be finite.")
    if elo_points_per_rest_day < 0 or back_to_back_penalty_elo < 0:
        raise ValueError("Rest adjustment coefficients cannot be negative.")
    home_rest = max(0, min(7, int(home_rest_days)))
    away_rest = max(0, min(7, int(away_rest_days)))
    return (
        elo_points_per_rest_day * (home_rest - away_rest)
        - back_to_back_penalty_elo * bool(home_back_to_back)
        + back_to_back_penalty_elo * bool(away_back_to_back)
    )
