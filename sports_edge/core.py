def evaluate_candidate(decimal_odds: float, probability: float, min_edge: float = 0.03):
    if decimal_odds <= 1 or not 0 < probability < 1:
        raise ValueError("Odds must be > 1 and probability must be between 0 and 1.")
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
    """Full Kelly fraction; use fractional Kelly only after validated probabilities."""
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

    values = (stake, max_stake, available_bankroll, remaining_daily_exposure)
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
    if stake > max(0.0, remaining_daily_exposure):
        return "Stake would exceed the remaining daily exposure cap."
    return None
