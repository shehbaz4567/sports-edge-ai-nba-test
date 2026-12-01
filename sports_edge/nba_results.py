"""Optional current-season NBA results adapter using API Ninjas Basketball API."""
from __future__ import annotations

import os
import math
import requests
import pandas as pd

BASE_URL = "https://api.api-ninjas.com/v1/basketballgames"
PAGE_SIZE = 50


def fetch_current_nba_results(api_key=None, season=2026, max_pages=30, session=None):
    """Fetch completed NBA games for a season and normalize them for the Elo pipeline.

    API Ninjas documents 50 games per default page on the free plan; offsets
    paginate the current season. Only final games with numeric scores are used.
    """
    key = (api_key or os.getenv("NBA_DATA_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("Set NBA_DATA_API_KEY to load current-season NBA results.")
    if isinstance(season, bool) or not isinstance(season, int) or season < 1946:
        raise ValueError("NBA season must be a valid four-digit start year.")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer.")

    client = session or requests
    rows = []
    seen_ids = set()
    for page in range(max_pages):
        try:
            response = client.get(
                BASE_URL,
                params={"league": "nba", "season": season, "offset": page * PAGE_SIZE},
                headers={"X-Api-Key": key},
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None:
                raise RuntimeError(f"NBA data provider request failed (HTTP {status}).") from None
            raise RuntimeError("Could not connect to the NBA data provider.") from None
        except ValueError as exc:
            raise RuntimeError("NBA data provider returned invalid JSON.") from exc

        if not isinstance(payload, list):
            raise RuntimeError("NBA data provider returned an unexpected response format.")
        for game in payload:
            if not isinstance(game, dict):
                continue
            if game.get("league") not in (None, "nba"):
                continue
            if game.get("season") is not None and str(game.get("season")) != str(season):
                continue
            game_id = game.get("game_id")
            if not isinstance(game_id, (str, int)) or isinstance(game_id, bool):
                game_id = None
            else:
                game_id = str(game_id).strip() or None
            if game_id and game_id in seen_ids:
                continue
            if game.get("status") != "final":
                continue
            # The historical Elo baseline is built from regular-season and
            # postseason games, not preseason exhibitions.
            if game.get("season_type") == "preseason":
                continue
            home = game.get("home_team")
            away = game.get("away_team")
            if not isinstance(home, dict) or not isinstance(away, dict):
                continue
            home_name = str(home.get("name") or "").strip()
            away_name = str(away.get("name") or "").strip()
            home_code = _team_code(home_name, home.get("abbreviation"))
            away_code = _team_code(away_name, away.get("abbreviation"))
            try:
                home_score = float(game["home_score"])
                away_score = float(game["away_score"])
                date = pd.to_datetime(game["date"], errors="raise", utc=True)
            except (KeyError, TypeError, ValueError):
                continue
            if (
                not home_code or not away_code or home_code == away_code
                or pd.isna(date)
                or not math.isfinite(home_score) or not math.isfinite(away_score)
                or home_score < 0 or away_score < 0
                or home_score == away_score
            ):
                continue
            if game_id:
                seen_ids.add(game_id)
            rows.append({
                "date": date,
                "home_team": home_code,
                "away_team": away_code,
                "home_score": home_score,
                "away_score": away_score,
                "neutral": bool(game.get("neutral_site", False)),
                "provider_game_id": game_id,
            })
        if len(payload) < PAGE_SIZE:
            break
    else:
        raise RuntimeError(
            f"NBA results exceeded the {max_pages * PAGE_SIZE}-game safety limit; "
            "increase max_pages after checking provider pagination."
        )

    if not rows:
        raise RuntimeError(
            f"No completed NBA games with usable team names and scores were returned for season {season}."
        )
    frame = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
    if frame["provider_game_id"].notna().any():
        frame = frame.drop_duplicates(subset=["provider_game_id"], keep="last")
    return frame.drop(columns=["provider_game_id"])


def _team_code(name, abbreviation=None):
    """Map provider team names/codes to the historical Elo dataset's abbreviations."""
    aliases = {
        "GSW": "GS", "NYK": "NY", "NOP": "NO",
        "SAS": "SA", "UTA": "UTAH", "WAS": "WSH",
    }
    canonical_codes = {
        "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET",
        "GS", "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN",
        "NO", "NY", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SA",
        "TOR", "UTAH", "WSH",
    }
    raw_code = str(abbreviation or "").strip().upper()
    if raw_code in canonical_codes:
        return raw_code
    code = aliases.get(raw_code)
    if code:
        return code
    full_names = {
        "Atlanta Hawks": "ATL", "Boston Celtics": "BOS", "Brooklyn Nets": "BKN",
        "Charlotte Hornets": "CHA", "Chicago Bulls": "CHI", "Cleveland Cavaliers": "CLE",
        "Dallas Mavericks": "DAL", "Denver Nuggets": "DEN", "Detroit Pistons": "DET",
        "Golden State Warriors": "GS", "Houston Rockets": "HOU", "Indiana Pacers": "IND",
        "Los Angeles Clippers": "LAC", "LA Clippers": "LAC", "Los Angeles Lakers": "LAL",
        "Memphis Grizzlies": "MEM", "Miami Heat": "MIA", "Milwaukee Bucks": "MIL",
        "Minnesota Timberwolves": "MIN", "New Orleans Pelicans": "NO",
        "New York Knicks": "NY", "Oklahoma City Thunder": "OKC", "Orlando Magic": "ORL",
        "Philadelphia 76ers": "PHI", "Phoenix Suns": "PHX", "Portland Trail Blazers": "POR",
        "Sacramento Kings": "SAC", "San Antonio Spurs": "SA", "Toronto Raptors": "TOR",
        "Utah Jazz": "UTAH", "Washington Wizards": "WSH",
    }
    return full_names.get(name)
