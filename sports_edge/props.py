"""Transparent player-prop evaluation from user-provided game logs and sportsbook prices.

This is a descriptive baseline, not a trained or calibrated prediction model.
"""
from __future__ import annotations

import math
import pandas as pd

REQUIRED_COLUMNS = {"player", "stat", "value"}


def validate_game_logs(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - {str(c).strip().lower() for c in frame.columns}
    if missing:
        raise ValueError("CSV must contain columns: player, stat, value.")
    data = frame.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]
    data["player"] = data["player"].astype(str).str.strip()
    data["stat"] = data["stat"].astype(str).str.strip().str.lower()
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    if "game_date" in data.columns:
        data["game_date"] = pd.to_datetime(data["game_date"], errors="coerce", utc=True)
        data = data.dropna(subset=["game_date"]).sort_values("game_date")
    data = data.dropna(subset=["value"])
    data = data[(data["player"] != "") & (data["stat"] != "")]
    if data.empty:
        raise ValueError("No valid player game-log rows were found.")
    if not data["value"].map(math.isfinite).all():
        raise ValueError("Game-log values must be finite.")
    return data


def project_prop(
    game_logs: pd.DataFrame,
    player: str,
    stat: str,
    expected_minutes: float | None = None,
    min_games: int = 8,
) -> dict:
    """Create a transparent weighted projection; optional minutes normalize per-minute production."""
    data = validate_game_logs(game_logs)
    rows = data[
        data["player"].str.casefold().eq(player.strip().casefold())
        & data["stat"].str.casefold().eq(stat.strip().casefold())
    ].copy()
    if len(rows) < min_games:
        raise ValueError(f"Only {len(rows)} game logs found; at least {min_games} are required.")
    values = rows["value"].astype(float)
    weights = pd.Series(
        [0.85 ** (len(values) - 1 - i) for i in range(len(values))],
        index=values.index,
        dtype=float,
    )
    minutes_adjusted = False
    if expected_minutes is not None:
        expected_minutes = float(expected_minutes)
        if not math.isfinite(expected_minutes) or expected_minutes <= 0:
            raise ValueError("Expected minutes must be a positive finite number.")
        if "minutes" not in rows.columns:
            raise ValueError("To adjust a projection for expected minutes, CSV must include a minutes column.")
        minutes = pd.to_numeric(rows["minutes"], errors="coerce")
        valid = minutes.notna() & (minutes > 0)
        rows = rows.loc[valid]
        values = values.loc[valid]
        weights = weights.loc[valid]
        minutes = minutes.loc[valid]
        if len(values) < min_games:
            raise ValueError(f"Only {len(values)} valid minute records found; at least {min_games} are required.")
        rates = values / minutes
        projection = float((rates * weights).sum() / weights.sum() * expected_minutes)
        minutes_adjusted = True
    else:
        projection = float((values * weights).sum() / weights.sum())
    return {
        "projection": projection,
        "games": int(len(values)),
        "minutes_adjusted": minutes_adjusted,
        "expected_minutes": expected_minutes,
        "method": "Recency-weighted per-minute rate × expected minutes" if minutes_adjusted else "Recency-weighted game-log average",
        "warning": "Exploratory projection only; not a calibrated probability. It does not model opponent, usage, injuries, starting role, pace, blowout risk or uncertainty in playing time.",
    }


def opponent_adjusted_projection(
    game_logs: pd.DataFrame,
    player: str,
    stat: str,
    base_projection: float,
    opponent: str,
    min_opponent_games: int = 3,
) -> dict:
    """Apply a deliberately conservative, sample-shrunk player-vs-opponent adjustment."""
    data = validate_game_logs(game_logs)
    if "opponent" not in data.columns:
        raise ValueError("Opponent adjustment requires an opponent column in the CSV.")
    rows = data[
        data["player"].str.casefold().eq(player.strip().casefold())
        & data["stat"].str.casefold().eq(stat.strip().casefold())
    ]
    matchup = rows[rows["opponent"].astype(str).str.strip().str.casefold().eq(opponent.strip().casefold())]
    if len(matchup) < min_opponent_games:
        return {
            "projection": float(base_projection),
            "opponent_games": int(len(matchup)),
            "adjustment": 0.0,
            "applied": False,
            "note": f"Only {len(matchup)} games versus {opponent}; at least {min_opponent_games} required. Base projection unchanged.",
        }
    matchup_mean = float(matchup["value"].mean())
    sample_weight = len(matchup) / (len(matchup) + 8)
    adjustment = (matchup_mean - float(rows["value"].mean())) * sample_weight * 0.35
    return {
        "projection": float(base_projection) + adjustment,
        "opponent_games": int(len(matchup)),
        "adjustment": adjustment,
        "applied": True,
        "note": "Small, sample-shrunk historical opponent adjustment (35% maximum blend); not a causal matchup model.",
    }


def estimate_prop_probability(
    game_logs: pd.DataFrame,
    player: str,
    stat: str,
    line: float,
    projection: float | None = None,
    min_games: int = 8,
) -> dict:
    """Experimental normal-approximation probability, conditional on no push."""
    data = validate_game_logs(game_logs)
    rows = data[
        data["player"].str.casefold().eq(player.strip().casefold())
        & data["stat"].str.casefold().eq(stat.strip().casefold())
    ]
    if len(rows) < min_games:
        raise ValueError(f"Only {len(rows)} game logs found; at least {min_games} are required.")
    values = rows["value"].astype(float)
    mean = float(values.mean()) if projection is None else float(projection)
    std_dev = float(values.std(ddof=1))
    line = float(line)
    if not all(math.isfinite(x) for x in (mean, std_dev, line)):
        raise ValueError("Projection, line and standard deviation must be finite.")
    if std_dev <= 0:
        raise ValueError("A positive historical standard deviation is required to estimate probability.")

    def cdf(x):
        return 0.5 * (1 + math.erf((x - mean) / (std_dev * math.sqrt(2))))

    # Integer lines can push; apply a half-unit continuity correction.
    if line.is_integer():
        under_raw = cdf(line - 0.5)
        over_raw = 1 - cdf(line + 0.5)
        push_raw = max(0.0, 1 - under_raw - over_raw)
    else:
        over_raw = 1 - cdf(line)
        under_raw = cdf(line)
        push_raw = 0.0
    decided = over_raw + under_raw
    over_probability = over_raw / decided if decided else None
    under_probability = under_raw / decided if decided else None
    return {
        "over_probability": over_probability,
        "under_probability": under_probability,
        "push_probability": push_raw,
        "projection": mean,
        "standard_deviation": std_dev,
        "games": int(len(values)),
        "over_fair_odds": None if not over_probability else 1 / over_probability,
        "under_fair_odds": None if not under_probability else 1 / under_probability,
        "method": "Normal approximation using historical sample standard deviation; integer lines use a half-unit continuity correction.",
        "warning": "Experimental, uncalibrated estimate. Assumes a normal distribution and stable player role/variance; it does not model injuries, minutes uncertainty, opponent defense or game context. Do not treat estimated EV as proven edge.",
    }


def walk_forward_backtest(
    game_logs: pd.DataFrame,
    player: str,
    stat: str,
    line: float,
    min_train_games: int = 8,
) -> dict:
    """Chronological expanding-window test; each prediction uses prior games only."""
    data = validate_game_logs(game_logs)
    if "game_date" not in data.columns:
        raise ValueError("Walk-forward backtesting requires a game_date column.")
    rows = data[
        data["player"].str.casefold().eq(player.strip().casefold())
        & data["stat"].str.casefold().eq(stat.strip().casefold())
    ].sort_values("game_date")
    if len(rows) <= min_train_games:
        raise ValueError(f"Need more than {min_train_games} dated games for walk-forward testing.")
    line = float(line)
    if not math.isfinite(line):
        raise ValueError("Prop line must be finite.")
    predictions = []
    for index in range(min_train_games, len(rows)):
        train = rows.iloc[:index]["value"].astype(float)
        actual = float(rows.iloc[index]["value"])
        std_dev = float(train.std(ddof=1))
        if std_dev <= 0 or not math.isfinite(std_dev):
            continue
        mean = float(train.mean())

        def cdf(x):
            return 0.5 * (1 + math.erf((x - mean) / (std_dev * math.sqrt(2))))

        if line.is_integer():
            over_raw = 1 - cdf(line + 0.5)
            under_raw = cdf(line - 0.5)
        else:
            over_raw = 1 - cdf(line)
            under_raw = cdf(line)
        total = over_raw + under_raw
        if total <= 0:
            continue
        over_probability = over_raw / total
        if actual == line:
            outcome = "PUSH"
            brier = None
        else:
            outcome = "OVER" if actual > line else "UNDER"
            observed = 1.0 if outcome == "OVER" else 0.0
            brier = (over_probability - observed) ** 2
        predictions.append({
            "game_date": rows.iloc[index]["game_date"].isoformat(),
            "actual": actual,
            "training_games": int(index),
            "projection": mean,
            "over_probability": over_probability,
            "outcome": outcome,
            "brier": brier,
        })
    decided = [row for row in predictions if row["outcome"] != "PUSH"]
    if not decided:
        raise ValueError("No usable non-push predictions could be generated.")
    return {
        "predictions": predictions,
        "tested_games": len(predictions),
        "decided_games": len(decided),
        "pushes": sum(row["outcome"] == "PUSH" for row in predictions),
        "brier_score": sum(row["brier"] for row in decided) / len(decided),
        "accuracy": sum(
            (row["over_probability"] >= 0.5) == (row["outcome"] == "OVER")
            for row in decided
        ) / len(decided),
        "warning": "Small-sample historical walk-forward diagnostic, not proof of future performance. Uses a fixed line and a normal approximation; it does not include historical sportsbook prices or closing-line value.",
    }


def evaluate_prop(
    game_logs: pd.DataFrame,
    player: str,
    stat: str,
    line: float,
    over_odds: float | None = None,
    under_odds: float | None = None,
    min_games: int = 8,
) -> dict:
    """Return historical over/under frequencies and transparent price math."""
    data = validate_game_logs(game_logs)
    rows = data[
        data["player"].str.casefold().eq(player.strip().casefold())
        & data["stat"].str.casefold().eq(stat.strip().casefold())
    ]
    if len(rows) < min_games:
        raise ValueError(f"Only {len(rows)} game logs found; at least {min_games} are required.")
    line = float(line)
    if not math.isfinite(line):
        raise ValueError("Prop line must be finite.")
    values = rows["value"].astype(float)
    over_n = int((values > line).sum())
    under_n = int((values < line).sum())
    push_n = int((values == line).sum())
    n = len(values)
    recent5 = values.tail(5)
    recent10 = values.tail(10)
    # Recency-weighted descriptive average; newest game receives the highest weight.
    weights = [0.85 ** (len(values) - 1 - i) for i in range(len(values))]
    weighted_mean = float((values.to_numpy() * weights).sum() / sum(weights))
    # Exclude pushes from the binary hit-rate denominator.
    decided = over_n + under_n
    over_rate = over_n / decided if decided else None
    under_rate = under_n / decided if decided else None

    def price_result(odds, probability):
        if odds is None or probability is None:
            return None
        odds = float(odds)
        if not math.isfinite(odds) or odds <= 1:
            raise ValueError("Decimal odds must be greater than 1.")
        return {
            "odds": odds,
            "breakeven": 1 / odds,
            "historical_ev": probability * odds - 1,
        }

    return {
        "games": n,
        "over_count": over_n,
        "under_count": under_n,
        "push_count": push_n,
        "over_rate": over_rate,
        "under_rate": under_rate,
        "mean": float(values.mean()),
        "median": float(values.median()),
        "last_5_mean": float(recent5.mean()),
        "last_10_mean": float(recent10.mean()),
        "recency_weighted_mean": weighted_mean,
        "recent_vs_season": float(recent5.mean() - values.mean()),
        "std_dev": float(values.std(ddof=1)) if n > 1 else 0.0,
        "over_price": price_result(over_odds, over_rate),
        "under_price": price_result(under_odds, under_rate),
        "warning": "Historical averages and hit rates are descriptive, not calibrated forecasts. They do not adjust for expected minutes, role, injuries, opponent, pace or line movement. Provide game_date to ensure recent-form calculations use chronological order.",
    }
