def evaluate_candidate(decimal_odds: float, probability: float, min_edge: float = 0.03):
    """Evaluate decimal odds against a probability estimate using finite inputs."""
    import math

    decimal_odds = float(decimal_odds)
    probability = float(probability)
    min_edge = float(min_edge)
    if not all(math.isfinite(value) for value in (decimal_odds, probability, min_edge)):
        raise ValueError("Odds, probability and minimum edge must be finite numbers.")
    if decimal_odds <= 1:
        raise ValueError("Decimal odds must be greater than 1.")
    if not 0 < probability < 1:
        raise ValueError("Probability must be between 0 and 1.")
    if min_edge < 0:
        raise ValueError("Minimum edge cannot be negative.")
    breakeven = 1 / decimal_odds
    ev = probability * decimal_odds - 1
    edge = probability - breakeven
    return {
        "breakeven": breakeven,
        "ev": ev,
        "edge": edge,
        "qualifies": ev >= min_edge and edge > 0,
    }


def kelly_fraction(decimal_odds: float, probability: float):
    """Return full Kelly fraction; use fractional Kelly only with validated probabilities."""
    import math

    decimal_odds = float(decimal_odds)
    probability = float(probability)
    if not math.isfinite(decimal_odds) or not math.isfinite(probability):
        raise ValueError("Odds and probability must be finite numbers.")
    if decimal_odds <= 1 or not 0 < probability < 1:
        raise ValueError("Odds must be greater than 1 and probability between 0 and 1.")
    b = decimal_odds - 1
    q = 1 - probability
    return max(0.0, (b * probability - q) / b)
def paper_stake_error(
    stake: float,
    max_stake: float,
    available_bankroll: float,
    remaining_daily_exposure: float,
    halted: bool = False,
):
    """Return a reason a simulated stake must be blocked, or None if it is allowed."""
    import math

    values = (stake, max_stake, available_bankroll)
    if remaining_daily_exposure is not None:
        values += (remaining_daily_exposure,)
    if not all(math.isfinite(float(value)) for value in values):
        return "Stake limits and amounts must be valid finite numbers."
    if halted:
        return "Risk stop is active; no new paper bet can be recorded."
    if stake <= 0:
        return "Stake must be greater than zero."
    if stake > max_stake:
        return "Stake exceeds the configured per-bet limit."
    if stake > max(0.0, available_bankroll):
        return "Stake would exceed the available paper bankroll."
    if remaining_daily_exposure is not None and stake > max(0.0, remaining_daily_exposure):
        return "Stake would exceed the remaining daily exposure cap."
    return None
