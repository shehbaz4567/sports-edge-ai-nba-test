"""Starter adapter for The Odds API. Does not guarantee FanDuel Canada markets."""
import os
import math
from datetime import datetime
import requests

BASE = "https://api.the-odds-api.com/v4"

def quote_freshness(last_update, now=None, max_age_minutes=15):
    """Classify a bookmaker quote timestamp without treating unknown data as fresh."""
    if (
        isinstance(max_age_minutes, bool)
        or not isinstance(max_age_minutes, (int, float))
        or not math.isfinite(max_age_minutes)
        or max_age_minutes <= 0
    ):
        raise ValueError("max_age_minutes must be a finite positive number.")
    try:
        updated = datetime.fromisoformat(str(last_update).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return "Unknown", None
    if updated.tzinfo is None or updated.utcoffset() is None:
        return "Unknown", None
    reference = now or datetime.now(updated.tzinfo)
    if reference.tzinfo is None or reference.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    age_minutes = (reference - updated).total_seconds() / 60
    if age_minutes < 0:
        return "Future timestamp", round(age_minutes, 1)
    if age_minutes <= max_age_minutes:
        return f"Fresh (≤{max_age_minutes:g} min)", round(age_minutes, 1)
    return f"Stale (>{max_age_minutes:g} min)", round(age_minutes, 1)


SPORT_KEYS = {
    "NBA Basketball": ["basketball_nba"],
    "NHL Hockey": ["icehockey_nhl"],
    "NFL Football": ["americanfootball_nfl"],
    "Soccer": ["soccer_epl", "soccer_uefa_champs_league"],
    "MLB Baseball": ["baseball_mlb"],
    "UFC / MMA": ["mma_mixed_martial_arts"],
}

def fetch_odds(sport_key, regions="us", markets="h2h", api_key=None):
    key = (api_key or os.getenv("ODDS_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Set ODDS_API_KEY before requesting odds.")
    supported_sports = {item for values in SPORT_KEYS.values() for item in values}
    if sport_key not in supported_sports:
        raise ValueError("Unsupported sport key.")
    if regions not in {"us", "us2", "uk", "eu", "au", "ca"}:
        raise ValueError("Unsupported odds region.")
    if markets != "h2h":
        raise ValueError("Only head-to-head markets are supported by this MVP.")
    url = f"{BASE}/sports/{sport_key}/odds"
    try:
        response = requests.get(url, params={
            "apiKey": key, "regions": regions, "markets": markets,
            "oddsFormat": "decimal", "dateFormat": "iso"
        }, timeout=20)
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError("Odds provider returned invalid JSON. Check provider status and try again.") from None
        if not isinstance(payload, list):
            raise RuntimeError("Odds provider returned an unexpected response format. Check the API key, sport and plan.")
        if any(not isinstance(event, dict) for event in payload):
            raise RuntimeError("Odds provider returned malformed event data.")
        for event in payload:
            if not all(isinstance(event.get(field), str) and event[field].strip() for field in ("id", "home_team", "away_team", "commence_time")):
                raise RuntimeError("Odds provider returned an event with missing or invalid identifiers.")
            if event["home_team"].strip().casefold() == event["away_team"].strip().casefold():
                raise RuntimeError("Odds provider returned an event with duplicate teams.")
            try:
                start_time = datetime.fromisoformat(event["commence_time"].replace("Z", "+00:00"))
            except ValueError:
                raise RuntimeError("Odds provider returned an event with an invalid start time.") from None
            if start_time.tzinfo is None or start_time.utcoffset() is None:
                raise RuntimeError("Odds provider returned an event with a timezone-free start time.")
            bookmakers = event.get("bookmakers", [])
            if not isinstance(bookmakers, list):
                raise RuntimeError("Odds provider returned malformed bookmaker data.")
            for bookmaker in bookmakers:
                if (
                    not isinstance(bookmaker, dict)
                    or not isinstance(bookmaker.get("markets", []), list)
                    or not isinstance(bookmaker.get("key"), str)
                    or not bookmaker["key"].strip()
                    or not isinstance(bookmaker.get("title"), str)
                    or not bookmaker["title"].strip()
                ):
                    raise RuntimeError("Odds provider returned malformed bookmaker data.")
                for market in bookmaker.get("markets", []):
                    if (
                        not isinstance(market, dict)
                        or not isinstance(market.get("outcomes", []), list)
                        or not isinstance(market.get("key"), str)
                        or not market["key"].strip()
                    ):
                        raise RuntimeError("Odds provider returned malformed market data.")
                    outcomes = market.get("outcomes", [])
                    outcome_names = set()
                    for outcome in outcomes:
                        if not isinstance(outcome, dict):
                            raise RuntimeError("Odds provider returned malformed outcome data.")
                        name, price = outcome.get("name"), outcome.get("price")
                        if isinstance(name, str) and name.strip().casefold() in outcome_names:
                            raise RuntimeError("Odds provider returned duplicate market outcomes.")
                        if isinstance(name, str) and name.strip():
                            outcome_names.add(name.strip().casefold())
                        if not isinstance(name, str) or not name.strip() or isinstance(price, bool):
                            raise RuntimeError("Odds provider returned malformed outcome data.")
                        try:
                            numeric_price = float(price)
                        except (TypeError, ValueError):
                            raise RuntimeError("Odds provider returned malformed outcome data.") from None
                        if not math.isfinite(numeric_price) or numeric_price <= 1.0:
                            raise RuntimeError("Odds provider returned malformed outcome data.")
                    if len(outcomes) < 2:
                        raise RuntimeError("Odds provider returned an incomplete market.")
        return payload
    except requests.RequestException as exc:
        # Request exceptions can include the full request URL, including the API key.
        # Expose only a safe status/connection message to the Streamlit UI.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            raise RuntimeError(f"Odds provider request failed (HTTP {status}). Check the provider status and API plan.") from None
        raise RuntimeError("Could not connect to the odds provider. Check your connection and try again.") from None
