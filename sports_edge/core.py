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
