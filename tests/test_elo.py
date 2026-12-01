import pytest
import pandas as pd

from sports_edge.elo import backtest_games, predict_matchup, update_ratings, win_probability


def test_equal_teams_home_advantage_gives_home_edge():
    assert win_probability(1500, 1500) > 0.5


def test_neutral_site_removes_home_advantage():
    assert win_probability(1500, 1500, neutral_site=True) == 0.5


def test_update_moves_winner_up_and_loser_down():
    home, away = update_ratings(1500, 1500, 110, 100)
    assert home > 1500
    assert away < 1500


def test_prediction_uses_supplied_ratings():
    p = predict_matchup("A", "B", {"A": 1600, "B": 1400})
    assert p["home_win_probability"] > 0.8


def test_backtest_predicts_before_updating_and_uses_neutral_flag():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90, "neutral": True},
        {"date": "2025-01-02", "home_team": "B", "away_team": "A", "home_score": 90, "away_score": 100, "neutral": False},
    ])
    result = backtest_games(games)
    assert result["games_tested"] == 2
    assert result["predictions"].iloc[0]["home_rating_pre_game"] == 1500
    assert result["predictions"].iloc[0]["home_win_probability"] == 0.5
    assert result["brier_score"] >= 0


def test_holdout_keeps_test_predictions_chronological():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90, "neutral": False},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90, "neutral": False},
        {"season": 2025, "date": "2025-01-02", "home_team": "B", "away_team": "A", "home_score": 90, "away_score": 100, "neutral": False},
    ])
    result = backtest_holdout(games, test_season=2025)
    assert result["training_games"] == 1
    assert result["games_tested"] == 2
    assert result["predictions"].iloc[0]["home_win_probability"] > 0.5


def test_dataset_loader_keeps_season_for_holdout_split(monkeypatch):
    from sports_edge import datasets

    class FakeResponse:
        content = (
            b"date,season,home_team,away_team,home_pts,away_pts,neutral\n"
            b"2024-01-01,2024,A,B,100,90,0\n"
        )

        def raise_for_status(self):
            return None

    monkeypatch.setattr(datasets.requests, "get", lambda *args, **kwargs: FakeResponse())
    games = datasets.load_nba_history()
    assert "season" in games.columns
    assert int(games.iloc[0]["season"]) == 2024


def test_offseason_regression_shrinks_ratings_toward_average():
    from sports_edge.elo import regress_ratings_to_mean

    adjusted = regress_ratings_to_mean({"strong": 1700, "weak": 1300}, carryover=0.75)
    assert adjusted["strong"] == 1650
    assert adjusted["weak"] == 1350
    assert regress_ratings_to_mean({"average": 1500})["average"] == 1500


def test_holdout_applies_offseason_regression_before_test_season():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-01-01", "home_team": "A", "away_team": "B", "home_score": 120, "away_score": 80, "neutral": False},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90, "neutral": False},
    ])
    regressed = backtest_holdout(games, test_season=2025, offseason_carryover=0.0)
    retained = backtest_holdout(games, test_season=2025, offseason_carryover=1.0)
    p_regressed = regressed["predictions"].iloc[0]["home_win_probability"]
    p_retained = retained["predictions"].iloc[0]["home_win_probability"]
    assert p_regressed < p_retained
    assert regressed["offseason_carryover"] == 0.0



def test_full_backtest_applies_regression_between_seasons():
    games = pd.DataFrame([
        {"season": 2024, "date": "2024-01-01", "home_team": "A", "away_team": "B", "home_score": 120, "away_score": 80, "neutral": False},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90, "neutral": False},
    ])
    regressed = backtest_games(games, offseason_carryover=0.0)
    retained = backtest_games(games, offseason_carryover=1.0)
    assert regressed["predictions"].iloc[1]["home_rating_pre_game"] < retained["predictions"].iloc[1]["home_rating_pre_game"]

def test_offseason_regression_rejects_invalid_carryover():
    import pytest
    from sports_edge.elo import regress_ratings_to_mean

    with pytest.raises(ValueError):
        regress_ratings_to_mean({"team": 1600}, carryover=1.2)


def test_nba_odds_team_names_match_historical_dataset_codes():
    from sports_edge.datasets import nba_team_code

    expected = {
        "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
        "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
        "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
        "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
        "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL",
        "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
        "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
        "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
        "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
        "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
        "Washington Wizards": "WSH",
    }
    for team_name, code in expected.items():
        assert nba_team_code(team_name) == code
    assert nba_team_code(" Unknown Team ") is None


def test_backtest_records_pre_game_rest_features_without_changing_baseline():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90},
        {"date": "2025-01-02", "home_team": "C", "away_team": "A", "home_score": 90, "away_score": 100},
    ])
    result = backtest_games(games)
    first = result["predictions"].iloc[0]
    second = result["predictions"].iloc[1]
    assert not first["home_rest_history_known"]
    assert second["away_rest_history_known"]
    assert second["away_back_to_back"]
    assert second["away_rest_days"] == 0
    # Rest data is observational context only; the baseline Elo probability is unchanged.
    assert 0.0 < second["home_win_probability"] < 1.0


def test_holdout_rest_features_carry_forward_from_training_games():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-12-30", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90},
        {"season": 2025, "date": "2024-12-31", "home_team": "C", "away_team": "A", "home_score": 90, "away_score": 100},
    ])
    result = backtest_holdout(games, test_season=2025)
    row = result["predictions"].iloc[0]
    assert row["away_rest_history_known"]
    assert row["away_back_to_back"]
    assert row["away_recent_games"] == 1
    assert row["away_recent_win_rate"] == 1.0


def test_same_day_results_do_not_leak_into_later_elo_predictions():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 110, "away_score": 90},
        {"date": "2025-01-01", "home_team": "A", "away_team": "C", "home_score": 100, "away_score": 95},
        {"date": "2025-01-02", "home_team": "A", "away_team": "D", "home_score": 100, "away_score": 95},
    ])
    changed = games.copy()
    changed.loc[0, ["home_score", "away_score"]] = [90, 110]

    original = backtest_games(games)["predictions"]
    altered = backtest_games(changed)["predictions"]
    # Both games on Jan 1 must use the same start-of-day Elo ratings.
    assert original.iloc[1]["home_win_probability"] == altered.iloc[1]["home_win_probability"]
    # The Jan 2 prediction may incorporate Jan 1 results.
    assert original.iloc[2]["home_win_probability"] != altered.iloc[2]["home_win_probability"]


def test_holdout_batches_same_day_test_games_before_rating_updates():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-12-30", "home_team": "A", "away_team": "B", "home_score": 100, "away_score": 90},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B", "home_score": 110, "away_score": 90},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "C", "home_score": 100, "away_score": 95},
        {"season": 2025, "date": "2025-01-02", "home_team": "A", "away_team": "D", "home_score": 100, "away_score": 95},
    ])
    changed = games.copy()
    changed.loc[1, ["home_score", "away_score"]] = [90, 110]

    original = backtest_holdout(games, test_season=2025)["predictions"]
    altered = backtest_holdout(changed, test_season=2025)["predictions"]
    assert original.iloc[1]["home_win_probability"] == altered.iloc[1]["home_win_probability"]
    assert original.iloc[2]["home_win_probability"] != altered.iloc[2]["home_win_probability"]



def test_holdout_accuracy_excludes_tied_games():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-01-01", "home_team": "A", "away_team": "B",
         "home_score": 100, "away_score": 90, "neutral": False},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B",
         "home_score": 100, "away_score": 100, "neutral": False},
        {"season": 2025, "date": "2025-01-02", "home_team": "C", "away_team": "D",
         "home_score": 90, "away_score": 100, "neutral": False},
    ])
    result = backtest_holdout(games, test_season=2025)
    decisive = result["predictions"].query("actual_home_win in [0.0, 1.0]")
    expected = (
        decisive["predicted_home_win"] == decisive["actual_home_win"]
    ).mean()
    assert result["accuracy"] == expected
    assert result["accuracy"] in (0.0, 1.0)



def test_backtest_discards_nonfinite_and_negative_scores():
    games = pd.DataFrame([
        {"date": "2025-01-01", "home_team": "A", "away_team": "B",
         "home_score": float("inf"), "away_score": 90},
        {"date": "2025-01-02", "home_team": "C", "away_team": "D",
         "home_score": -1, "away_score": 90},
        {"date": "2025-01-03", "home_team": "E", "away_team": "F",
         "home_score": 100, "away_score": 90},
    ])
    result = backtest_games(games)
    assert result["games_tested"] == 1
    assert result["predictions"].iloc[0]["home_team"] == "E"



def test_backtests_reject_invalid_elo_configuration():
    from sports_edge.elo import backtest_holdout

    games = pd.DataFrame([
        {"season": 2024, "date": "2024-01-01", "home_team": "A", "away_team": "B",
         "home_score": 100, "away_score": 90},
        {"season": 2025, "date": "2025-01-01", "home_team": "A", "away_team": "B",
         "home_score": 100, "away_score": 90},
    ])
    for kwargs in (
        {"k_factor": float("nan")},
        {"k_factor": 0},
        {"home_advantage": float("inf")},
        {"home_advantage": -1},
        {"offseason_carryover": float("nan")},
        {"offseason_carryover": 1.1},
    ):
        with pytest.raises(ValueError):
            backtest_games(games, **kwargs)
        with pytest.raises(ValueError):
            backtest_holdout(games, test_season=2025, **kwargs)



def test_win_probability_rejects_nonfinite_ratings_and_invalid_home_advantage():
    for args in (
        (float("inf"), 1500, 65),
        (1500, float("nan"), 65),
        (1500, 1500, float("inf")),
        (1500, 1500, -1),
        (True, 1500, 65),
    ):
        with pytest.raises(ValueError):
            win_probability(*args)



def test_offseason_regression_rejects_invalid_ratings_and_carryover():
    from sports_edge.elo import regress_ratings_to_mean

    for carryover in (True, float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError):
            regress_ratings_to_mean({"A": 1600.0}, carryover)
    for rating in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            regress_ratings_to_mean({"A": rating}, 0.75)
