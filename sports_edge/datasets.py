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
