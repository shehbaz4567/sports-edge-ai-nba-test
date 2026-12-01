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
    assert set(result["baseline"]) == {"accuracy", "brier_score", "log_loss", "expected_calibration_error"}
    assert set(result["feature_model"]) == {"accuracy", "brier_score", "log_loss", "expected_calibration_error"}
    assert set(result["calibration"]["model"]) == {"Elo", "Feature model"}
    assert result["calibration"]["games"].sum() == result["test_games"] * 2
    assert len(result["predictions"]) == result["test_games"]
    assert set(result["calibration"]["model"]) == {"Elo", "Feature model"}
    assert result["calibration"]["games"].sum() == result["test_games"] * 2
    assert 0.0 <= result["feature_model"]["expected_calibration_error"] <= 1.0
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


def _three_season_games():
    rows = []
    teams = ["A", "B", "C", "D"]
    for i in range(390):
        season_index = i // 130
        local_i = i % 130
        home = teams[i % len(teams)]
        away = teams[(i + 1 + (i // 4)) % len(teams)]
        if home == away:
            away = teams[(i + 2) % len(teams)]
        home_win = ((i * 7 + i // 3 + season_index * 5) % 9) < (4 + season_index % 2)
        rows.append({
            "season": 2024 + season_index,
            "date": (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)).date().isoformat(),
            "home_team": home,
            "away_team": away,
            "home_score": 110 if home_win else 95,
            "away_score": 95 if home_win else 110,
        })
    return pd.DataFrame(rows)


def test_walk_forward_evaluates_multiple_seasons_separately():
    from sports_edge.feature_eval import evaluate_walk_forward

    result = evaluate_walk_forward(_three_season_games())
    assert result["seasons_tested"] == 2
    assert result["first_test_season"] == 2025
    assert result["last_test_season"] == 2026
    assert result["test_games"] == 260
    assert list(result["season_results"]["season"]) == [2025, 2026]
    assert set(result["baseline"]) == {"accuracy", "brier_score", "log_loss", "expected_calibration_error"}
    assert set(result["feature_model"]) == {"accuracy", "brier_score", "log_loss", "expected_calibration_error"}


def test_walk_forward_does_not_use_future_season_results_for_earlier_fit():
    from sports_edge.feature_eval import evaluate_walk_forward

    games = _three_season_games()
    original = evaluate_walk_forward(games)
    changed = games.copy()
    future = changed["season"] == 2026
    changed.loc[future, ["home_score", "away_score"]] = changed.loc[
        future, ["away_score", "home_score"]
    ].to_numpy()
    altered = evaluate_walk_forward(changed)
    original_2025 = original["predictions"].query("test_season == 2025")
    altered_2025 = altered["predictions"].query("test_season == 2025")
    pd.testing.assert_frame_equal(
        original_2025.reset_index(drop=True),
        altered_2025.reset_index(drop=True),
    )



def test_walk_forward_skips_seasons_with_no_decisive_test_games():
    from sports_edge.feature_eval import evaluate_walk_forward

    games = _three_season_games()
    middle = games["season"] == 2025
    games.loc[middle, ["home_score", "away_score"]] = 100
    result = evaluate_walk_forward(games)
    assert result["seasons_tested"] == 1
    assert result["first_test_season"] == 2026
    assert result["last_test_season"] == 2026
    assert result["test_games"] == int((games["season"] == 2026).sum())



def test_logistic_fit_rejects_invalid_regularization_and_iteration_limits():
    import numpy as np
    import pytest

    from sports_edge.feature_eval import _fit_logistic

    x = np.array([[0.0], [1.0], [-1.0], [2.0]])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    for ridge in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="ridge must be"):
            _fit_logistic(x, y, ridge=ridge)
    for max_iter in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_iter must be"):
            _fit_logistic(x, y, max_iter=max_iter)



def test_metrics_reject_invalid_probabilities_and_actual_outcomes():
    import pytest

    from sports_edge.feature_eval import _metrics

    valid = pd.Series([0.2, 0.8])
    actuals = pd.Series([0.0, 1.0])
    for probabilities in (
        pd.Series([float("nan"), 0.8]),
        pd.Series([float("inf"), 0.8]),
        pd.Series([-0.1, 0.8]),
        pd.Series([0.2, 1.1]),
        pd.Series([True, 0.8], dtype=object),
    ):
        with pytest.raises(ValueError):
            _metrics(probabilities, actuals)
    for outcomes in (
        pd.Series([0.0, float("nan")]),
        pd.Series([0.0, 2.0]),
        pd.Series([0.0, float("inf")]),
        pd.Series([0.0, True], dtype=object),
    ):
        with pytest.raises(ValueError):
            _metrics(valid, outcomes)
    with pytest.raises(ValueError):
        _metrics(pd.Series([], dtype=float), pd.Series([], dtype=float))
    with pytest.raises(ValueError):
        _metrics(valid, pd.Series([0.0]))


def test_calibration_table_rejects_invalid_bin_count():
    import pytest

    from sports_edge.feature_eval import _calibration_table

    probabilities = pd.Series([0.2, 0.8])
    actuals = pd.Series([0.0, 1.0])
    for bins in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="bins must be"):
            _calibration_table(probabilities, actuals, bins=bins)



def test_logistic_fit_rejects_invalid_feature_matrices_and_labels():
    import numpy as np
    import pytest

    from sports_edge.feature_eval import _fit_logistic

    valid_x = np.array([[0.0], [1.0], [-1.0], [2.0]])
    valid_y = np.array([0.0, 1.0, 0.0, 1.0])
    invalid_cases = (
        (np.array([[0.0], [float("nan")], [1.0], [2.0]]), valid_y),
        (np.array([[0.0], [float("inf")], [1.0], [2.0]]), valid_y),
        (np.array([[True], [False], [True], [False]]), valid_y),
        (np.array([[True], [0.0], [1.0], [2.0]], dtype=object), valid_y),
        (valid_x, np.array([0.0, 1.0, 0.0])),
        (valid_x, np.array([0.0, 1.0, 2.0, 1.0])),
        (valid_x, np.array([0.0, 0.0, 0.0, 0.0])),
        (np.empty((0, 1)), np.array([])),
        (np.empty((4, 0)), valid_y),
    )
    for x, y in invalid_cases:
        with pytest.raises(ValueError):
            _fit_logistic(x, y)



def test_walk_forward_reports_paired_date_bootstrap_intervals():
    from sports_edge.feature_eval import _paired_date_bootstrap

    predictions = pd.DataFrame({
        "date": [f"2025-01-{day:02d}" for day in range(1, 11)],
        "actual_home_win": [0, 1] * 5,
        "baseline_probability": [0.5] * 10,
        "feature_model_probability": [0.55, 0.45] * 5,
    })
    result = _paired_date_bootstrap(predictions, iterations=200, seed=7)
    assert set(result) == {"brier_score", "log_loss", "accuracy"}
    for interval in result.values():
        assert interval["ci_95_low"] <= interval["feature_minus_elo"]
        assert interval["feature_minus_elo"] <= interval["ci_95_high"]


def test_date_bootstrap_rejects_insufficient_dates_and_invalid_data():
    import pytest

    from sports_edge.feature_eval import _paired_date_bootstrap

    one_date = pd.DataFrame({
        "date": ["2025-01-01", "2025-01-01"],
        "actual_home_win": [0, 1],
        "baseline_probability": [0.4, 0.6],
        "feature_model_probability": [0.5, 0.5],
    })
    with pytest.raises(ValueError, match="two distinct"):
        _paired_date_bootstrap(one_date)
    invalid = one_date.copy()
    invalid["date"] = ["2025-01-01", "2025-01-02"]
    invalid.loc[0, "baseline_probability"] = float("nan")
    with pytest.raises(ValueError, match="finite binary"):
        _paired_date_bootstrap(invalid)
    with pytest.raises(ValueError, match="at least 100"):
        _paired_date_bootstrap(one_date, iterations=99)



def test_feature_evaluation_rejects_non_finite_features(monkeypatch):
    import pytest
    import sports_edge.feature_eval as feature_eval

    original = feature_eval.backtest_games

    def corrupted_backtest(games):
        result = original(games)
        result["predictions"] = result["predictions"].copy()
        result["predictions"]["home_rest_days"] = result["predictions"]["home_rest_days"].astype(float)
        result["predictions"].loc[:, "home_rest_days"] = float("nan")
        return result

    monkeypatch.setattr(feature_eval, "backtest_games", corrupted_backtest)
    with pytest.raises(ValueError, match="missing or non-finite"):
        evaluate_feature_model(_games(), test_season=2025)



def test_date_bootstrap_normalizes_same_calendar_day_and_validates_seed():
    import pytest

    from sports_edge.feature_eval import _paired_date_bootstrap

    predictions = pd.DataFrame({
        "date": [
            "2025-01-01", pd.Timestamp("2025-01-01 18:00:00", tz="UTC"),
            "2025-01-01", pd.Timestamp("2025-01-01 18:00:00", tz="UTC"),
        ],
        "actual_home_win": [0, 1, 0, 1],
        "baseline_probability": [0.4, 0.6, 0.4, 0.6],
        "feature_model_probability": [0.45, 0.55, 0.45, 0.55],
    })
    with pytest.raises(ValueError, match="two distinct"):
        _paired_date_bootstrap(predictions)
    predictions.loc[3, "date"] = "2025-01-02"
    with pytest.raises(ValueError, match="non-negative integer"):
        _paired_date_bootstrap(predictions, seed=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        _paired_date_bootstrap(predictions, seed=True)



def test_feature_evaluation_rejects_invalid_season_selectors():
    import pytest

    from sports_edge.feature_eval import evaluate_walk_forward

    for value in (True, 2025.5, "2025", 0, -1):
        with pytest.raises(ValueError, match="positive integer season"):
            evaluate_feature_model(_games(), test_season=value)
    for value in (True, 2025.5, "2025", 0, -1):
        with pytest.raises(ValueError, match="positive integer season"):
            evaluate_walk_forward(_games(), first_test_season=value)



def test_date_bootstrap_rejects_invalid_calendar_dates():
    import pytest

    from sports_edge.feature_eval import _paired_date_bootstrap

    predictions = pd.DataFrame({
        "date": ["2025-01-01", "not-a-date"],
        "actual_home_win": [0, 1],
        "baseline_probability": [0.4, 0.6],
        "feature_model_probability": [0.45, 0.55],
    })
    with pytest.raises(ValueError, match="valid calendar dates"):
        _paired_date_bootstrap(predictions)



def test_date_bootstrap_is_reproducible_for_fixed_seed():
    from sports_edge.feature_eval import _paired_date_bootstrap

    predictions = pd.DataFrame({
        "date": [f"2025-02-{day:02d}" for day in range(1, 16)],
        "actual_home_win": [0, 1, 1, 0, 1] * 3,
        "baseline_probability": [0.42, 0.58, 0.53, 0.47, 0.61] * 3,
        "feature_model_probability": [0.48, 0.62, 0.49, 0.51, 0.57] * 3,
    })
    first = _paired_date_bootstrap(predictions, iterations=300, seed=123)
    second = _paired_date_bootstrap(predictions, iterations=300, seed=123)
    assert first == second
