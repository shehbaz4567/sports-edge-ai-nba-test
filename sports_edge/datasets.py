"""Load the public historical NBA results dataset used by the Elo lab."""
from __future__ import annotations

from io import BytesIO

import pandas as pd
import requests

NBA_HISTORY_URL = (
    "https://raw.githubusercontent.com/MrBridgeHQ/mrbridge-datasets/"
    "main/nba-home-court-2017-2026/nba-home-court-2017-2026.csv"
)


def load_nba_history() -> pd.DataFrame:
    """Download and normalize completed NBA game results from the public CSV."""
    response = requests.get(NBA_HISTORY_URL, timeout=30)
    response.raise_for_status()
    raw = pd.read_csv(BytesIO(response.content))
    required = {"date", "season", "home_team", "away_team", "home_pts", "away_pts", "neutral"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError("Historical dataset is missing columns: " + ", ".join(sorted(missing)))
    games = raw.rename(columns={"home_pts": "home_score", "away_pts": "away_score"})
    games = games[["date", "season", "home_team", "away_team", "home_score", "away_score", "neutral"]].copy()
    games["neutral"] = pd.to_numeric(games["neutral"], errors="coerce").fillna(0).astype(bool)
    games["home_team"] = games["home_team"].astype(str).str.strip()
    games["away_team"] = games["away_team"].astype(str).str.strip()
    return games


NBA_TEAM_ALIASES = {
    "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
    "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO", "New York Knicks": "NY",
    "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL", "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR", "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SA", "Toronto Raptors": "TOR", "Utah Jazz": "UTAH",
    "Washington Wizards": "WSH",
}


def nba_team_code(team_name: str) -> str | None:
    """Map an Odds API NBA team name to the historical dataset abbreviation."""
    return NBA_TEAM_ALIASES.get(str(team_name).strip())
