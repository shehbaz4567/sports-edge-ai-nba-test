import pandas as pd
import pytest

from sports_edge.schedule import add_team_rest_features, rest_adjustment_elo


def test_first_observed_game_has_neutral_unknown_rest():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B"},
    ])
    result = add_team_rest_features(games)
    row = result.iloc[0]
    assert row["home_rest_days"] == 7
    assert row["away_rest_days"] == 7
    assert not row["home_back_to_back"]
    assert not row["home_rest_history_known"]


def test_consecutive_calendar_games_are_back_to_back():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B"},
        {"date": "2025-01-02", "home_team": "C", "away_team": "A"},
    ])
    result = add_team_rest_features(games)
    second = result.iloc[1]
    assert second["away_back_to_back"]
    assert second["away_rest_days"] == 0
    assert second["away_rest_history_known"]


def test_rest_features_use_only_earlier_games_and_restore_input_order():
    games = pd.DataFrame([
        {"date": "2025-01-03", "home_team": "C", "away_team": "A", "tag": "later"},
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "tag": "earlier"},
    ])
    result = add_team_rest_features(games)
    assert list(result["tag"]) == ["later", "earlier"]
    assert result.iloc[0]["away_rest_history_known"]
    assert not result.iloc[1]["home_rest_history_known"]


def test_rest_adjustment_sign_and_back_to_back_penalty():
    value = rest_adjustment_elo(3, 1, False, True, 2.0, 15.0)
    assert value == 19.0
    assert rest_adjustment_elo(1, 3, True, False, 2.0, 15.0) == -19.0


def test_rest_adjustment_defaults_to_no_change():
    assert rest_adjustment_elo(0, 7, True, False) == 0.0


def test_rejects_invalid_schedule_and_coefficients():
    with pytest.raises(ValueError):
        add_team_rest_features(pd.DataFrame([{"date": "bad", "home_team": "A", "away_team": "B"}]))
    with pytest.raises(ValueError):
        rest_adjustment_elo(1, 2, False, False, float("nan"), 0)



def test_same_day_games_share_the_same_prior_schedule_snapshot():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B"},
        {"date": "2025-01-01", "home_team": "C", "away_team": "A"},
        {"date": "2025-01-02", "home_team": "A", "away_team": "D"},
    ])
    result = add_team_rest_features(games)
    # The second Jan 1 row must not treat the first Jan 1 row as prior history.
    assert not result.iloc[1]["home_rest_history_known"]  # C
    assert not result.iloc[1]["away_rest_history_known"]  # A
    # The Jan 2 game sees Jan 1 as the previous calendar date.
    assert result.iloc[2]["home_back_to_back"]
    assert result.iloc[2]["home_rest_days"] == 0
