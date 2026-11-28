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
