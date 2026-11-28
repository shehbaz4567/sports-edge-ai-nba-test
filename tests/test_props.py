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
