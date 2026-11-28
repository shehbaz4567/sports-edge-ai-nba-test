import pandas as pd
import pytest

from sports_edge.props import evaluate_prop, validate_game_logs


def sample_logs():
    return pd.DataFrame({
        "player": ["Player A"] * 10,
        "stat": ["points"] * 10,
        "value": [20, 22, 25, 18, 27, 24, 21, 26, 19, 23],
    })


def test_prop_hit_rates_exclude_pushes_and_compare_prices():
    logs = sample_logs()
    logs.loc[len(logs)] = ["Player A", "points", 24]
    result = evaluate_prop(logs, "Player A", "points", 24, 1.9, 1.95)
    assert result["games"] == 11
    assert result["over_count"] == 3
    assert result["under_count"] == 6
    assert result["push_count"] == 2
    assert result["over_rate"] == pytest.approx(1 / 3)
    assert result["over_price"]["breakeven"] == pytest.approx(1 / 1.9)


def test_prop_requires_minimum_sample():
    with pytest.raises(ValueError, match="at least 8"):
        evaluate_prop(sample_logs().head(5), "Player A", "points", 20)


def test_prop_rejects_invalid_odds():
    with pytest.raises(ValueError, match="greater than 1"):
        evaluate_prop(sample_logs(), "Player A", "points", 20, 1.0)


def test_csv_validation_requires_expected_columns():
    with pytest.raises(ValueError, match="player, stat, value"):
        validate_game_logs(pd.DataFrame({"name": ["A"], "points": [20]}))



def test_recent_form_metrics_use_latest_games_when_dates_provided():
    logs = pd.DataFrame({
        "player": ["Player A"] * 9,
        "stat": ["points"] * 9,
        "value": [10, 10, 10, 10, 10, 10, 20, 20, 20],
        "game_date": [
            "2026-01-01", "2026-01-02", "2026-01-03",
            "2026-01-04", "2026-01-05", "2026-01-06",
            "2026-01-07", "2026-01-08", "2026-01-09",
        ],
    })
    result = evaluate_prop(logs, "Player A", "points", 15)
    assert result["last_5_mean"] == pytest.approx(16.0)
    assert result["last_10_mean"] == pytest.approx(13.333333)
    assert result["recency_weighted_mean"] > result["mean"]


def test_game_dates_are_sorted_chronologically():
    logs = pd.DataFrame({
        "player": ["Player A"] * 8,
        "stat": ["points"] * 8,
        "value": [20, 20, 20, 20, 20, 20, 20, 40],
        "game_date": [
            "2026-01-08", "2026-01-07", "2026-01-06", "2026-01-05",
            "2026-01-04", "2026-01-03", "2026-01-02", "2026-01-01",
        ],
    })
    result = evaluate_prop(logs, "Player A", "points", 25)
    assert result["last_5_mean"] == pytest.approx(20.0)



def test_minutes_adjusted_projection_uses_per_minute_rates():
    from sports_edge.props import project_prop

    logs = pd.DataFrame({
        "player": ["Player A"] * 8,
        "stat": ["points"] * 8,
        "value": [20, 20, 20, 20, 20, 20, 20, 20],
        "minutes": [20, 20, 20, 20, 20, 20, 20, 20],
    })
    result = project_prop(logs, "Player A", "points", expected_minutes=30)
    assert result["projection"] == pytest.approx(30.0)
    assert result["minutes_adjusted"] is True


def test_projection_requires_minutes_column_for_minutes_adjustment():
    from sports_edge.props import project_prop

    with pytest.raises(ValueError, match="minutes column"):
        project_prop(sample_logs(), "Player A", "points", expected_minutes=30)


def test_projection_rejects_nonpositive_expected_minutes():
    from sports_edge.props import project_prop

    logs = sample_logs().assign(minutes=[30] * 10)
    with pytest.raises(ValueError, match="positive finite"):
        project_prop(logs, "Player A", "points", expected_minutes=0)



def test_opponent_adjustment_is_shrunk_toward_overall_average():
    from sports_edge.props import opponent_adjusted_projection

    logs = pd.DataFrame({
        "player": ["Player A"] * 12,
        "stat": ["points"] * 12,
        "value": [20] * 9 + [30] * 3,
        "opponent": ["OTHER"] * 9 + ["BOS"] * 3,
    })
    result = opponent_adjusted_projection(logs, "Player A", "points", 20, "BOS")
    assert result["applied"] is True
    assert result["projection"] > 20
    assert result["projection"] < 30
    assert result["opponent_games"] == 3


def test_opponent_adjustment_does_not_apply_with_too_few_games():
    from sports_edge.props import opponent_adjusted_projection

    logs = pd.DataFrame({
        "player": ["Player A"] * 9,
        "stat": ["points"] * 9,
        "value": [20] * 8 + [30],
        "opponent": ["OTHER"] * 8 + ["BOS"],
    })
    result = opponent_adjusted_projection(logs, "Player A", "points", 20, "BOS")
    assert result["applied"] is False
    assert result["projection"] == 20


def test_opponent_adjustment_requires_opponent_column():
    from sports_edge.props import opponent_adjusted_projection

    with pytest.raises(ValueError, match="opponent column"):
        opponent_adjusted_projection(sample_logs(), "Player A", "points", 20, "BOS")



def test_probability_estimate_sums_over_and_under_conditional_on_no_push():
    from sports_edge.props import estimate_prop_probability

    result = estimate_prop_probability(sample_logs(), "Player A", "points", 22.5)
    assert result["over_probability"] + result["under_probability"] == pytest.approx(1.0)
    assert 0 < result["over_probability"] < 1
    assert result["push_probability"] == 0


def test_integer_line_probability_reports_push_mass():
    from sports_edge.props import estimate_prop_probability

    result = estimate_prop_probability(sample_logs(), "Player A", "points", 22)
    assert result["push_probability"] > 0
    assert result["over_probability"] + result["under_probability"] == pytest.approx(1.0)


def test_probability_estimate_requires_nonzero_variance():
    from sports_edge.props import estimate_prop_probability

    logs = pd.DataFrame({"player": ["A"] * 8, "stat": ["points"] * 8, "value": [20] * 8})
    with pytest.raises(ValueError, match="standard deviation"):
        estimate_prop_probability(logs, "A", "points", 20.5)



def test_walk_forward_uses_only_prior_games_and_returns_metrics():
    from sports_edge.props import walk_forward_backtest

    logs = pd.DataFrame({
        "player": ["A"] * 12,
        "stat": ["points"] * 12,
        "value": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
        "game_date": pd.date_range("2026-01-01", periods=12).astype(str),
    })
    result = walk_forward_backtest(logs, "A", "points", 15, min_train_games=8)
    assert result["tested_games"] == 4
    assert result["predictions"][0]["training_games"] == 8
    assert result["predictions"][0]["actual"] == 18
    assert 0 <= result["brier_score"] <= 1


def test_walk_forward_requires_dates():
    from sports_edge.props import walk_forward_backtest

    with pytest.raises(ValueError, match="game_date"):
        walk_forward_backtest(sample_logs(), "Player A", "points", 20)


def test_walk_forward_requires_more_games_than_training_window():
    from sports_edge.props import walk_forward_backtest

    logs = sample_logs().assign(game_date=pd.date_range("2026-01-01", periods=10).astype(str))
    with pytest.raises(ValueError, match="more than"):
        walk_forward_backtest(logs, "Player A", "points", 20, min_train_games=10)
