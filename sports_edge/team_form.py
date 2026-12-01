"""Leakage-safe recent team form features for NBA historical games."""
from __future__ import annotations

from collections import defaultdict, deque

import pandas as pd


def add_team_form_features(games: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Attach prior-N game win rate and point differential for each team.

    Every row is computed before its result is recorded. Games are processed
    chronologically, and the returned frame preserves the caller's row order.
    The history count makes early-season/sparse samples explicit.
    """
    required = {"date", "home_team", "away_team", "home_score", "away_score"}
    missing = required.difference(games.columns)
    if missing:
        raise ValueError("Missing required form columns: " + ", ".join(sorted(missing)))
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer.")

    data = games.copy()
    dates = pd.to_datetime(data["date"], errors="coerce", utc=True, format="mixed")
    home_scores = pd.to_numeric(data["home_score"], errors="coerce")
    away_scores = pd.to_numeric(data["away_score"], errors="coerce")
    finite_scores = home_scores.map(__import__("math").isfinite) & away_scores.map(__import__("math").isfinite)
    if (
        dates.isna().any()
        or home_scores.isna().any()
        or away_scores.isna().any()
        or not finite_scores.all()
        or home_scores.lt(0).any()
        or away_scores.lt(0).any()
    ):
        raise ValueError("Dates and scores must be finite, nonnegative and valid to calculate team form.")
    data["_form_date"] = dates.dt.floor("D")
    data["_form_home_score"] = home_scores
    data["_form_away_score"] = away_scores
    data["_form_order"] = range(len(data))
    data = data.sort_values(["_form_date", "_form_order"], kind="stable")

    history: dict[str, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=window))
    output: dict[tuple[int, str], tuple[float, float, int]] = {}
    # Treat each calendar date as one information batch. Without tip-off
    # timestamps, no result from that date may influence another same-day game.
    for _, day_games in data.groupby("_form_date", sort=True):
        updates: list[tuple[str, str, float, float]] = []
        for _, row in day_games.iterrows():
            idx = int(row["_form_order"])
            home, away = str(row["home_team"]), str(row["away_team"])
            if home == away:
                raise ValueError("A team cannot play itself.")
            for team in (home, away):
                prior = list(history[team])
                count = len(prior)
                wins = sum(item[0] for item in prior)
                point_diff = sum(item[1] for item in prior) / count if count else 0.0
                output[(idx, team)] = (wins / count if count else 0.5, point_diff, count)

            hs, aws = float(row["_form_home_score"]), float(row["_form_away_score"])
            home_win = 1.0 if hs > aws else (0.5 if hs == aws else 0.0)
            updates.append((home, away, home_win, hs - aws))

        # Only after all predictions for this date are captured do results enter history.
        for home, away, home_win, point_diff in updates:
            history[home].append((home_win, point_diff))
            history[away].append((1.0 - home_win, -point_diff))

    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        data[f"{side}_recent_win_rate"] = [
            output[(int(idx), str(team))][0]
            for idx, team in zip(data["_form_order"], data[team_col])
        ]
        data[f"{side}_recent_point_diff"] = [
            output[(int(idx), str(team))][1]
            for idx, team in zip(data["_form_order"], data[team_col])
        ]
        data[f"{side}_recent_games"] = [
            output[(int(idx), str(team))][2]
            for idx, team in zip(data["_form_order"], data[team_col])
        ]

    return data.sort_values("_form_order").drop(
        columns=["_form_date", "_form_home_score", "_form_away_score", "_form_order"]
    )
