import pandas as pd
import pytest

from sports_edge.team_form import add_team_form_features


def test_first_game_form_is_neutral_and_history_count_zero():
    games = pd.DataFrame([
        {"date": "2025-01-01T18:00:00Z", "home_team": "A", "away_team": "B", "home_score": 110, "away_score": 100},
    ])
    result = add_team_form_features(games)
    row = result.iloc[0]
    assert row["home_recent_win_rate"] == 0.5
    assert row["home_recent_point_diff"] == 0.0
    assert row["home_recent_games"] == 0


def test_form_uses_only_prior_games_and_updates_both_teams():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 110, "away_score": 100},
        {"date": "2025-01-02", "home_team": "C", "away_team": "A", "home_score": 90, "away_score": 100},
    ])
    result = add_team_form_features(games)
    second = result.iloc[1]
    assert second["away_recent_games"] == 1
    assert second["away_recent_win_rate"] == 1.0
    assert second["away_recent_point_diff"] == 10.0
    assert second["home_recent_games"] == 0


def test_form_window_caps_history_and_restores_input_order():
    games = pd.DataFrame([
        {"date": f"2025-01-0{i}", "home_team": "A", "away_team": f"B{i}", "home_score": 100+i, "away_score": 90}
        for i in range(1, 5)
    ])
    games = games.iloc[::-1].reset_index(drop=True)
    result = add_team_form_features(games, window=2)
    assert list(result["date"]) == list(games["date"])
    # Latest date for A has three earlier games, but only last two are retained.
    latest_idx = 0  # first input row is the latest game chronologically
    assert result.loc[latest_idx, "home_recent_games"] == 2
    assert result.loc[latest_idx, "home_recent_win_rate"] == 1.0


def test_rejects_invalid_window_and_bad_scores():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": "x", "away_score": 90},
    ])
    with pytest.raises(ValueError):
        add_team_form_features(games)
    games["home_score"] = 100
    with pytest.raises(ValueError):
        add_team_form_features(games, window=0)


def test_same_day_results_do_not_leak_between_games():
    games = pd.DataFrame([
        {"date": "2025-01-01T18:00:00Z", "home_team": "A", "away_team": "B", "home_score": 110, "away_score": 100},
        {"date": "2025-01-01T22:00:00Z", "home_team": "C", "away_team": "A", "home_score": 90, "away_score": 100},
        {"date": "2025-01-02", "home_team": "A", "away_team": "D", "home_score": 100, "away_score": 95},
    ])
    result = add_team_form_features(games)
    assert result.iloc[1]["away_recent_games"] == 0
    assert result.iloc[2]["home_recent_games"] == 2
    assert result.iloc[2]["home_recent_win_rate"] == 1.0



@pytest.mark.parametrize("bad_score", [float("inf"), float("-inf"), float("nan"), -1])
def test_rejects_nonfinite_or_negative_team_scores(bad_score):
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B",
         "home_score": bad_score, "away_score": 90},
    ])
    with pytest.raises(ValueError, match="finite, nonnegative"):
        add_team_form_features(games)


def test_rejects_boolean_window():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B",
         "home_score": 100, "away_score": 90},
    ])
    with pytest.raises(ValueError, match="positive integer"):
        add_team_form_features(games, window=True)
