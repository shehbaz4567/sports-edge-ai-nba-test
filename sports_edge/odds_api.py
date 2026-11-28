"""Starter adapter for The Odds API. Does not guarantee FanDuel Canada markets."""
import os
import requests

BASE = "https://api.the-odds-api.com/v4"

SPORT_KEYS = {
    "NBA Basketball": ["basketball_nba"],
    "NHL Hockey": ["icehockey_nhl"],
    "NFL Football": ["americanfootball_nfl"],
    "Soccer": ["soccer_epl", "soccer_uefa_champs_league"],
    "MLB Baseball": ["baseball_mlb"],
    "UFC / MMA": ["mma_mixed_martial_arts"],
}

def fetch_odds(sport_key, regions="us", markets="h2h", api_key=None):
    key = api_key or os.getenv("ODDS_API_KEY")
    if not key:
        raise RuntimeError("Set ODDS_API_KEY before requesting odds.")
    url = f"{BASE}/sports/{sport_key}/odds"
    response = requests.get(url, params={
        "apiKey": key, "regions": regions, "markets": markets,
        "oddsFormat": "decimal", "dateFormat": "iso"
    }, timeout=20)
    response.raise_for_status()
    return response.json()
