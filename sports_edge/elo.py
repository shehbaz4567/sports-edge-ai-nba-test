"""Transparent pre-game NBA Elo baseline and chronological backtest.

Input data must contain one row per completed game with:
date, home_team, away_team, home_score, away_score.
Games on the same calendar date share one pre-date rating snapshot; results
from that date are applied only after every prediction for the date is recorded.
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from sports_edge.schedule import add_team_rest_features
from sports_edge.team_form import add_team_form_features

DEFAULT_RATING = 1500.0
DEFAULT_K = 20.0
DEFAULT_HOME_ADVANTAGE = 65.0
ELO_SCALE = 400.0


def _validate_elo_parameters(k_factor: float, home_advantage: float,
                              offseason_carryover: float) -> None:
    """Reject non-finite or out-of-range Elo configuration values."""
    for name, value in (("k_factor", k_factor), ("home_advantage", home_advantage),
                        ("offseason_carryover", offseason_carryover)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if k_factor <= 0:
        raise ValueError("k_factor must be positive.")
    if home_advantage < 0:
        raise ValueError("home_advantage cannot be negative.")
    if not 0.0 <= offseason_carryover <= 1.0:
        raise ValueError("offseason_carryover must be between 0 and 1.")


def win_probability(home_rating: float, away_rating: float,
                    home_advantage: float = DEFAULT_HOME_ADVANTAGE,
                    neutral_site: bool = False) -> float:
    """Return the estimated home-team win probability."""
    for name, value in (("home_rating", home_rating), ("away_rating", away_rating),
                        ("home_advantage", home_advantage)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
    if home_advantage < 0:
        raise ValueError("home_advantage cannot be negative.")
    effective_home_advantage = 0.0 if neutral_site else home_advantage
    rating_diff = home_rating + effective_home_advantage - away_rating
    return 1.0 / (1.0 + 10.0 ** (-rating_diff / ELO_SCALE))


def update_ratings(home_rating: float, away_rating: float,
                   home_score: float, away_score: float,
                   k_factor: float = DEFAULT_K,
                   home_advantage: float = DEFAULT_HOME_ADVANTAGE) -> tuple[float, float]:
    """Update both Elo ratings after a completed game."""
    if home_score == away_score:
        actual_home = 0.5
    else:
        actual_home = 1.0 if home_score > away_score else 0.0
    expected_home = win_probability(home_rating, away_rating, home_advantage)
    change = k_factor * (actual_home - expected_home)
    return home_rating + change, away_rating - change


def predict_matchup(home_team: str, away_team: str,
                    ratings: dict[str, float] | None = None,
                    home_advantage: float = DEFAULT_HOME_ADVANTAGE,
                    neutral_site: bool = False) -> dict[str, Any]:
    """Predict a matchup from ratings already learned from past games only."""
    ratings = ratings or {}
    home_rating = float(ratings.get(home_team, DEFAULT_RATING))
    away_rating = float(ratings.get(away_team, DEFAULT_RATING))
    probability = win_probability(home_rating, away_rating, home_advantage, neutral_site)
    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_rating": round(home_rating, 1),
        "away_rating": round(away_rating, 1),
        "home_win_probability": probability,
        "away_win_probability": 1.0 - probability,
    }



def _apply_batch_updates(games: pd.DataFrame, ratings: dict[str, float],
                         k_factor: float, home_advantage: float) -> None:
    """Apply a calendar-day batch using one shared pre-day rating snapshot."""
    deltas: dict[str, float] = {}
    for game in games.itertuples(index=False):
        home, away = str(game.home_team), str(game.away_team)
        hs, aws = float(game.home_score), float(game.away_score)
        neutral = bool(getattr(game, "neutral", False))
        rh = ratings.get(home, DEFAULT_RATING)
        ra = ratings.get(away, DEFAULT_RATING)
        expected = win_probability(rh, ra, home_advantage, neutral)
        actual = 0.5 if hs == aws else (1.0 if hs > aws else 0.0)
        change = k_factor * (actual - expected)
        deltas[home] = deltas.get(home, 0.0) + change
        deltas[away] = deltas.get(away, 0.0) - change
    for team, delta in deltas.items():
        ratings[team] = ratings.get(team, DEFAULT_RATING) + delta

def backtest_games(games: pd.DataFrame, k_factor: float = DEFAULT_K,
                   home_advantage: float = DEFAULT_HOME_ADVANTAGE,
                   offseason_carryover: float = 0.75) -> dict[str, Any]:
    """Run a chronological, pre-game Elo backtest on historical results.

    Required columns: date, home_team, away_team, home_score, away_score.
    Returns per-game pre-result predictions and summary metrics.
    """
    _validate_elo_parameters(k_factor, home_advantage, offseason_carryover)
    required = {"date", "home_team", "away_team", "home_score", "away_score"}
    missing = required.difference(games.columns)
    if missing:
        raise ValueError("Missing required game columns: " + ", ".join(sorted(missing)))

    data = games.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True)
    data["home_score"] = pd.to_numeric(data["home_score"], errors="coerce")
    data["away_score"] = pd.to_numeric(data["away_score"], errors="coerce")
    data = data.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    finite_scores = data["home_score"].map(math.isfinite) & data["away_score"].map(math.isfinite)
    nonnegative_scores = data["home_score"].ge(0) & data["away_score"].ge(0)
    data = data[finite_scores & nonnegative_scores]
    data = data[data["home_team"] != data["away_team"]].sort_values("date", kind="stable")
    data = add_team_rest_features(data)
    data = add_team_form_features(data)
    if data.empty:
        raise ValueError("No valid completed games found in the supplied data.")

    if "season" in data.columns:
        data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["_elo_day"] = data["date"].dt.floor("D")
    ratings: dict[str, float] = {}
    previous_season = None
    rows: list[dict[str, Any]] = []
    group_columns = ["_elo_day"] + (["season"] if "season" in data.columns else [])
    for _, day_games in data.groupby(group_columns, sort=True, dropna=False):
        season_value = day_games["season"].iloc[0] if "season" in day_games.columns else None
        season = int(season_value) if season_value is not None and pd.notna(season_value) else None
        if season is not None:
            if previous_season is not None and season != previous_season:
                ratings = regress_ratings_to_mean(ratings, offseason_carryover)
            previous_season = season
        for game in day_games.itertuples(index=False):
            home = str(game.home_team)
            away = str(game.away_team)
            hs, aws = float(game.home_score), float(game.away_score)
            neutral = bool(getattr(game, "neutral", False))
            prediction = predict_matchup(home, away, ratings, home_advantage, neutral)
            p = prediction["home_win_probability"]
            actual = 1.0 if hs > aws else (0.0 if hs < aws else 0.5)
            rows.append({
                **({"season": season} if season is not None else {}),
                "date": game.date,
                "home_team": home,
                "away_team": away,
                "home_score": hs,
                "away_score": aws,
                "neutral": neutral,
                "home_rest_days": int(game.home_rest_days),
                "away_rest_days": int(game.away_rest_days),
                "home_back_to_back": bool(game.home_back_to_back),
                "away_back_to_back": bool(game.away_back_to_back),
                "home_rest_history_known": bool(game.home_rest_history_known),
                "away_rest_history_known": bool(game.away_rest_history_known),
                "home_recent_win_rate": float(game.home_recent_win_rate),
                "away_recent_win_rate": float(game.away_recent_win_rate),
                "home_recent_point_diff": float(game.home_recent_point_diff),
                "away_recent_point_diff": float(game.away_recent_point_diff),
                "home_recent_games": int(game.home_recent_games),
                "away_recent_games": int(game.away_recent_games),
                "home_win_probability": p,
                "actual_home_win": actual,
                "predicted_home_win": int(p >= 0.5),
                "home_rating_pre_game": prediction["home_rating"],
                "away_rating_pre_game": prediction["away_rating"],
            })
        _apply_batch_updates(day_games, ratings, k_factor, home_advantage)

    predictions = pd.DataFrame(rows)
    decisive = predictions[predictions["actual_home_win"].isin([0.0, 1.0])]
    if decisive.empty:
        accuracy = None
    else:
        accuracy = float((decisive["predicted_home_win"] == decisive["actual_home_win"]).mean())
    eps = 1e-15
    probs = predictions["home_win_probability"].clip(eps, 1.0 - eps)
    actuals = predictions["actual_home_win"]
    brier = float(((probs - actuals) ** 2).mean())
    log_loss = float((-(actuals * probs.map(math.log) +
                        (1.0 - actuals) * (1.0 - probs).map(math.log))).mean())
    return {
        "games_tested": int(len(predictions)),
        "accuracy": accuracy,
        "brier_score": brier,
        "log_loss": log_loss,
        "predictions": predictions,
        "final_ratings": dict(sorted(ratings.items(), key=lambda item: item[1], reverse=True)),
    }


def backtest_holdout(games: pd.DataFrame, test_season: int,
                     k_factor: float = DEFAULT_K,
                     home_advantage: float = DEFAULT_HOME_ADVANTAGE,
                     offseason_carryover: float = 0.75) -> dict[str, Any]:
    """Train on seasons before test_season, then evaluate that season sequentially.

    Ratings are initialized from earlier seasons. For each held-out game, the
    prediction is recorded before the result updates ratings for later games.
    """
    _validate_elo_parameters(k_factor, home_advantage, offseason_carryover)
    required = {"season", "date", "home_team", "away_team", "home_score", "away_score"}
    missing = required.difference(games.columns)
    if missing:
        raise ValueError("Missing required holdout columns: " + ", ".join(sorted(missing)))

    data = games.copy()
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True)
    data["home_score"] = pd.to_numeric(data["home_score"], errors="coerce")
    data["away_score"] = pd.to_numeric(data["away_score"], errors="coerce")
    data = data.dropna(subset=["season", "date", "home_team", "away_team", "home_score", "away_score"])
    data = data[data["home_team"] != data["away_team"]].sort_values("date", kind="stable")
    data = add_team_rest_features(data)
    data = add_team_form_features(data)
    training = data[data["season"] < test_season].copy()
    testing = data[data["season"] == test_season].copy()
    if training.empty or testing.empty:
        raise ValueError(f"Need both earlier training seasons and season {test_season} test games.")

    training["_elo_day"] = training["date"].dt.floor("D")
    testing["_elo_day"] = testing["date"].dt.floor("D")
    ratings: dict[str, float] = {}
    previous_season = None
    for _, day_games in training.groupby(["_elo_day", "season"], sort=True):
        season = int(day_games["season"].iloc[0])
        if previous_season is not None and season != previous_season:
            ratings = regress_ratings_to_mean(ratings, offseason_carryover)
        previous_season = season
        _apply_batch_updates(day_games, ratings, k_factor, home_advantage)

    # Apply one offseason regression between the final training season and test season.
    if previous_season is not None and int(test_season) != previous_season:
        ratings = regress_ratings_to_mean(ratings, offseason_carryover)
    rows: list[dict[str, Any]] = []
    for _, day_games in testing.groupby("_elo_day", sort=True):
        # Every held-out game on a calendar date sees the same pre-date ratings.
        for game in day_games.itertuples(index=False):
            home, away = str(game.home_team), str(game.away_team)
            hs, aws = float(game.home_score), float(game.away_score)
            neutral = bool(getattr(game, "neutral", False))
            rh, ra = ratings.get(home, DEFAULT_RATING), ratings.get(away, DEFAULT_RATING)
            p = win_probability(rh, ra, home_advantage, neutral)
            actual = 1.0 if hs > aws else (0.0 if hs < aws else 0.5)
            rows.append({
                "date": game.date, "home_team": home, "away_team": away,
                "home_score": hs, "away_score": aws, "neutral": neutral,
                "home_rest_days": int(game.home_rest_days),
                "away_rest_days": int(game.away_rest_days),
                "home_back_to_back": bool(game.home_back_to_back),
                "away_back_to_back": bool(game.away_back_to_back),
                "home_rest_history_known": bool(game.home_rest_history_known),
                "away_rest_history_known": bool(game.away_rest_history_known),
                "home_recent_win_rate": float(game.home_recent_win_rate),
                "away_recent_win_rate": float(game.away_recent_win_rate),
                "home_recent_point_diff": float(game.home_recent_point_diff),
                "away_recent_point_diff": float(game.away_recent_point_diff),
                "home_recent_games": int(game.home_recent_games),
                "away_recent_games": int(game.away_recent_games),
                "home_win_probability": p, "actual_home_win": actual,
                "predicted_home_win": int(p >= 0.5),
            })
        _apply_batch_updates(day_games, ratings, k_factor, home_advantage)

    predictions = pd.DataFrame(rows)
    probs = predictions["home_win_probability"].clip(1e-15, 1.0 - 1e-15)
    actuals = predictions["actual_home_win"]
    decisive = predictions[actuals.isin([0.0, 1.0])]
    baseline_probs = pd.Series(
        [0.5 if neutral else 0.56 for neutral in predictions["neutral"]],
        index=predictions.index,
    )
    if decisive.empty:
        accuracy = None
        baseline_accuracy = None
    else:
        accuracy = float(
            (decisive["predicted_home_win"] == decisive["actual_home_win"]).mean()
        )
        baseline_accuracy = float(
            ((baseline_probs.loc[decisive.index] >= 0.5).astype(int)
             == decisive["actual_home_win"]).mean()
        )
    return {
        "training_games": int(len(training)),
        "games_tested": int(len(predictions)),
        "test_season": int(test_season),
        "test_start": predictions["date"].min(),
        "test_end": predictions["date"].max(),
        "accuracy": accuracy,
        "brier_score": float(((probs - actuals) ** 2).mean()),
        "log_loss": float((-(actuals * probs.map(math.log) +
                            (1.0 - actuals) * (1.0 - probs).map(math.log))).mean()),
        "baseline_accuracy": baseline_accuracy,
        "baseline_brier_score": float(((baseline_probs - actuals) ** 2).mean()),
        "baseline_log_loss": float((-(actuals * baseline_probs.map(math.log) +
                                      (1.0 - actuals) * (1.0 - baseline_probs).map(math.log))).mean()),
        "predictions": predictions,
        "final_ratings": dict(sorted(ratings.items(), key=lambda item: item[1], reverse=True)),
        "offseason_carryover": offseason_carryover,
    }


def regress_ratings_to_mean(ratings: dict[str, float], carryover: float = 0.75) -> dict[str, float]:
    """Apply an explicit offseason regression toward league-average Elo.

    carryover=0.75 retains 75% of each team's previous-season rating deviation.
    This is a configurable baseline assumption, not a fitted NBA parameter.
    """
    if (
        isinstance(carryover, bool)
        or not isinstance(carryover, (int, float))
        or not math.isfinite(carryover)
        or not 0.0 <= carryover <= 1.0
    ):
        raise ValueError("carryover must be a finite number between 0 and 1.")
    adjusted = {}
    for team, rating in ratings.items():
        if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not math.isfinite(rating):
            raise ValueError(f"Rating for {team} must be a finite number.")
        adjusted[team] = DEFAULT_RATING + (float(rating) - DEFAULT_RATING) * carryover
    return adjusted
