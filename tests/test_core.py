import pytest

from sports_edge.core import evaluate_candidate, kelly_fraction


def test_evaluate_candidate_calculates_break_even_and_expected_value():
    result = evaluate_candidate(decimal_odds=2.0, probability=0.55, min_edge=0.03)

    assert result["breakeven"] == pytest.approx(0.5)
    assert result["ev"] == pytest.approx(0.10)
    assert result["edge"] == pytest.approx(0.05)
    assert result["qualifies"] is True


def test_evaluate_candidate_rejects_negative_expected_value():
    result = evaluate_candidate(decimal_odds=1.8, probability=0.5, min_edge=0.03)

    assert result["ev"] < 0
    assert result["qualifies"] is False


@pytest.mark.parametrize(
    ("odds", "probability"),
    [(1.0, 0.5), (2.0, 0.0), (2.0, 1.0)],
)
def test_evaluate_candidate_rejects_invalid_inputs(odds, probability):
    with pytest.raises(ValueError):
        evaluate_candidate(odds, probability)


def test_kelly_fraction_is_zero_when_there_is_no_edge():
    assert kelly_fraction(2.0, 0.5) == pytest.approx(0.0)


def test_kelly_fraction_is_positive_for_positive_edge():
    assert kelly_fraction(2.0, 0.6) == pytest.approx(0.2)


from sports_edge.core import paper_stake_error


def test_paper_stake_allows_stake_within_all_limits():
    assert paper_stake_error(1.0, 2.0, 10.0, 3.0) is None


def test_paper_stake_blocks_when_risk_stop_is_active():
    assert "Risk stop" in paper_stake_error(1.0, 2.0, 10.0, 3.0, halted=True)


def test_paper_stake_blocks_above_per_bet_limit():
    assert "per-bet limit" in paper_stake_error(2.5, 2.0, 10.0, 3.0)


def test_paper_stake_blocks_above_available_bankroll():
    assert "available paper bankroll" in paper_stake_error(2.0, 3.0, 1.0, 3.0)


def test_paper_stake_blocks_above_remaining_daily_cap():
    assert "daily exposure cap" in paper_stake_error(2.0, 3.0, 5.0, 1.0)


def test_paper_stake_blocks_zero_and_non_finite_values():
    assert "greater than zero" in paper_stake_error(0.0, 3.0, 5.0, 5.0)
    assert "finite numbers" in paper_stake_error(float("nan"), 3.0, 5.0, 5.0)


def test_paper_stake_rejects_infinite_limits():
    assert "finite numbers" in paper_stake_error(1.0, float("inf"), 5.0, 5.0)


@pytest.mark.parametrize(
    ("odds", "probability", "min_edge"),
    [
        (float("nan"), 0.5, 0.03),
        (2.0, float("inf"), 0.03),
        (2.0, 0.5, float("nan")),
        (2.0, 0.5, -0.01),
    ],
)
def test_evaluate_candidate_rejects_non_finite_or_negative_thresholds(odds, probability, min_edge):
    with pytest.raises(ValueError):
        evaluate_candidate(odds, probability, min_edge)


@pytest.mark.parametrize(
    ("odds", "probability"),
    [(float("nan"), 0.5), (2.0, float("inf")), (1.0, 0.5), (2.0, 1.0)],
)
def test_kelly_fraction_rejects_invalid_inputs(odds, probability):
    with pytest.raises(ValueError):
        kelly_fraction(odds, probability)


def test_paper_stake_can_skip_daily_exposure_limit():
    assert paper_stake_error(1.0, 2.0, 10.0, None) is None


def test_minimum_edge_threshold_uses_probability_edge_not_expected_value():
    # At 3.00 odds and 36% probability, EV is +8%, but probability edge is only +2.67%.
    result = evaluate_candidate(decimal_odds=3.0, probability=0.36, min_edge=0.03)
    assert result["ev"] == pytest.approx(0.08)
    assert result["edge"] == pytest.approx(0.0266666667)
    assert result["qualifies"] is False


def test_minimum_edge_threshold_is_inclusive():
    result = evaluate_candidate(decimal_odds=2.0, probability=0.53, min_edge=0.03)
    assert result["edge"] == pytest.approx(0.03)
    assert result["qualifies"] is True
