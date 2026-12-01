import pandas as pd

from sports_edge.feature_eval import evaluate_feature_model


def _games():
    rows = []
    teams = ["A", "B", "C", "D"]
    for i in range(260):
        home = teams[i % len(teams)]
        away = teams[(i + 1 + (i // 4)) % len(teams)]
        if home == away:
            away = teams[(i + 2) % len(teams)]
        home_win = (i * 7 + i // 3) % 5 < 3
        if i >= 180:
            home_win = (i * 11 + i // 2) % 7 < 3
        rows.append({
            "season": 2024 if i < 180 else 2025,
            "date": (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)).date().isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": 110 if home_win else 95,
            "away_score": 95 if home_win else 110,
        })
    return pd.DataFrame(rows)


def test_feature_evaluation_trains_only_on_earlier_seasons():
    games = _games()
    result = evaluate_feature_model(games, test_season=2025)
    assert result["training_games"] >= 100
    assert result["test_games"] > 0
    assert set(result["baseline"]) == {"accuracy", "brier_score", "log_loss"}
    assert set(result["feature_model"]) == {"accuracy", "brier_score", "log_loss"}
    assert len(result["predictions"]) == result["test_games"]
    assert result["method"].startswith("Coefficients and scaling fit on earlier seasons only")


def test_heldout_results_do_not_change_fitted_coefficients():
    games = _games()
    original = evaluate_feature_model(games, test_season=2025)
    changed = games.copy()
    heldout = changed["season"] == 2025
    changed.loc[heldout, ["home_score", "away_score"]] = changed.loc[
        heldout, ["away_score", "home_score"]
    ].to_numpy()
    altered = evaluate_feature_model(changed, test_season=2025)
    assert original["coefficients"] == altered["coefficients"]


def test_feature_evaluation_requires_season_and_prior_training_games():
    games = _games().drop(columns=["season"])
    try:
        evaluate_feature_model(games, test_season=2025)
    except ValueError as exc:
        assert "season column" in str(exc)
    else:
        raise AssertionError("Expected missing season to be rejected")
