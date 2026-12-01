"""Validated two-outcome market math for model-versus-odds comparisons."""
from __future__ import annotations

import math
from typing import Any, Iterable


def _valid_probability(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("Probability must be finite and strictly between 0 and 1.")
    return value


def _valid_decimal_odds(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 1.0:
        raise ValueError("Decimal odds must be finite and greater than 1.")
    return value


def two_way_market(
    outcomes: Iterable[dict[str, Any]],
    first_name: str,
    second_name: str,
) -> dict[str, float]:
    """Return raw implied probabilities, overround and normalized no-vig shares.

    Outcome names are matched exactly. Duplicate, missing, invalid, or incomplete
    two-way prices are rejected instead of silently producing misleading values.
    """
    if not first_name or not second_name or first_name == second_name:
        raise ValueError("Two distinct outcome names are required.")

    prices: dict[str, float] = {}
    for outcome in outcomes:
        name = outcome.get("name")
        if name not in (first_name, second_name):
            continue
        if name in prices:
            raise ValueError(f"Duplicate price for outcome: {name}.")
        prices[name] = _valid_decimal_odds(outcome.get("price"))

    if set(prices) != {first_name, second_name}:
        raise ValueError("Both outcomes must have valid prices.")

    raw_first = 1.0 / prices[first_name]
    raw_second = 1.0 / prices[second_name]
    overround = raw_first + raw_second
    if not math.isfinite(overround) or overround <= 0:
        raise ValueError("Market overround is invalid.")

    return {
        "first_odds": prices[first_name],
        "second_odds": prices[second_name],
        "raw_first_probability": raw_first,
        "raw_second_probability": raw_second,
        "overround": overround,
        "vig_percent": (overround - 1.0) * 100.0,
        "no_vig_first_probability": raw_first / overround,
        "no_vig_second_probability": raw_second / overround,
    }


def compare_model_to_market(
    model_probability: float,
    market_probability: float,
    decimal_odds: float,
) -> dict[str, float]:
    """Compare a supplied model probability with a no-vig market probability."""
    model_probability = _valid_probability(model_probability)
    market_probability = _valid_probability(market_probability)
    decimal_odds = _valid_decimal_odds(decimal_odds)
    return {
        "model_probability": model_probability,
        "market_probability": market_probability,
        "model_market_gap": model_probability - market_probability,
        "break_even_probability": 1.0 / decimal_odds,
        "expected_value_per_unit": model_probability * decimal_odds - 1.0,
    }


def summarize_book_quotes(quotes: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    """Summarize independent two-way bookmaker quotes for one event.

    The median no-vig probability is a robust descriptive consensus. Best prices
    are reported separately; they are not combined into a synthetic market.
    """
    rows = list(quotes)
    if not rows:
        raise ValueError("At least one valid bookmaker quote is required.")

    probabilities = []
    first_prices = []
    second_prices = []
    bookmakers = set()
    for row in rows:
        probabilities.append(_valid_probability(row["no_vig_first_probability"]))
        first_prices.append(_valid_decimal_odds(row["first_odds"]))
        second_prices.append(_valid_decimal_odds(row["second_odds"]))
        name = row.get("bookmaker")
        if name:
            bookmakers.add(str(name))

    probabilities.sort()
    middle = len(probabilities) // 2
    if len(probabilities) % 2:
        median_probability = probabilities[middle]
    else:
        median_probability = (probabilities[middle - 1] + probabilities[middle]) / 2.0

    return {
        "book_count": len(bookmakers),
        "quote_count": len(rows),
        "median_no_vig_first_probability": median_probability,
        "min_no_vig_first_probability": probabilities[0],
        "max_no_vig_first_probability": probabilities[-1],
        "best_first_odds": max(first_prices),
        "best_second_odds": max(second_prices),
    }
