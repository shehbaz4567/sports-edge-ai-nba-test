import pytest

from sports_edge.nba_results import fetch_current_nba_results, _team_code


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url, params, headers, timeout):
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        offset = params["offset"]
        return FakeResponse(self.pages.get(offset, []))


def game(game_id, status="final", home="Boston Celtics", away="New York Knicks",
         home_abbr="BOS", away_abbr="NYK", home_score=110, away_score=102):
    return {
        "game_id": game_id,
        "status": status,
        "date": "2026-11-20",
        "home_team": {"name": home, "abbreviation": home_abbr},
        "away_team": {"name": away, "abbreviation": away_abbr},
        "home_score": home_score,
        "away_score": away_score,
        "neutral_site": False,
    }


def test_fetch_current_season_normalizes_final_games_and_filters_unfinished():
    session = FakeSession({0: [
        game("one"),
        game("two", status="scheduled"),
        game("three", home="Golden State Warriors", away="Utah Jazz",
             home_abbr="GSW", away_abbr="UTA", home_score=99, away_score=100),
    ]})
    result = fetch_current_nba_results("test-key", season=2026, session=session)
    assert len(result) == 2
    assert result.iloc[0]["home_team"] == "BOS"
    assert result.iloc[0]["away_team"] == "NY"
    assert result.iloc[1]["home_team"] == "GS"
    assert result.iloc[1]["away_team"] == "UTAH"
    assert result.iloc[0]["home_score"] == 110
    assert session.calls[0]["headers"] == {"X-Api-Key": "test-key"}


def test_fetch_current_season_paginates_in_50_game_pages():
    first_page = [game(f"game-{i}") for i in range(50)]
    second_page = [game("game-50")]
    session = FakeSession({0: first_page, 50: second_page})
    result = fetch_current_nba_results("test-key", session=session)
    assert len(result) == 51
    assert [call["params"]["offset"] for call in session.calls] == [0, 50]


def test_fetch_requires_key_and_validates_season_and_page_limit():
    with pytest.raises(RuntimeError, match="NBA_DATA_API_KEY"):
        fetch_current_nba_results("")
    with pytest.raises(ValueError, match="season"):
        fetch_current_nba_results("key", season=20)
    with pytest.raises(ValueError, match="max_pages"):
        fetch_current_nba_results("key", max_pages=0)


def test_fetch_rejects_unexpected_or_empty_provider_data():
    with pytest.raises(RuntimeError, match="unexpected response"):
        fetch_current_nba_results("key", session=FakeSession({0: {"games": []}}))
    with pytest.raises(RuntimeError, match="No completed NBA games"):
        fetch_current_nba_results("key", session=FakeSession({0: [game("scheduled", status="scheduled")]}))


def test_fetch_deduplicates_provider_game_ids():
    session = FakeSession({0: [game("same"), game("same")]})
    result = fetch_current_nba_results("key", session=session)
    assert len(result) == 1


def test_team_code_accepts_canonical_provider_abbreviations():
    assert _team_code("Boston Celtics", "BOS") == "BOS"
    assert _team_code("Golden State Warriors", "GSW") == "GS"
    assert _team_code("New York Knicks", "NYK") == "NY"


def test_fetch_accepts_provider_team_objects_with_abbreviations_only():
    item = game("minimal")
    item["home_team"] = {"team_id": "nba-bos", "abbreviation": "BOS"}
    item["away_team"] = {"team_id": "nba-nyk", "abbreviation": "NYK"}
    result = fetch_current_nba_results("key", session=FakeSession({0: [item]}))
    assert result.iloc[0]["home_team"] == "BOS"
    assert result.iloc[0]["away_team"] == "NY"


def test_fetch_excludes_preseason_games_from_elo_dataset():
    regular = game("regular")
    preseason = game("preseason")
    preseason["season_type"] = "preseason"
    result = fetch_current_nba_results("key", session=FakeSession({0: [preseason, regular]}))
    assert len(result) == 1
    assert result.iloc[0]["home_team"] == "BOS"


def test_fetch_ignores_non_nba_or_wrong_season_records():
    other_league = game("wnba")
    other_league["league"] = "wnba"
    wrong_season = game("old-season")
    wrong_season["season"] = 2025
    current = game("current-season")
    current["league"] = "nba"
    current["season"] = 2026
    result = fetch_current_nba_results("key", season=2026, session=FakeSession({0: [other_league, wrong_season, current]}))
    assert len(result) == 1
    assert result.iloc[0]["home_team"] == "BOS"


def test_fetch_skips_non_finite_negative_tied_scores_and_invalid_dates():
    invalid = [
        game("nan-score", home_score=float("nan")),
        game("infinite-score", away_score=float("inf")),
        game("negative-score", home_score=-1),
        game("tied-final", home_score=100, away_score=100),
        game("invalid-date"),
    ]
    invalid[-1]["date"] = "not-a-date"
    result = fetch_current_nba_results(
        "key", session=FakeSession({0: invalid + [game("valid")]})
    )
    assert len(result) == 1
    assert result.iloc[0]["home_score"] == 110


def test_invalid_duplicate_does_not_hide_later_valid_game():
    scheduled_duplicate = game("same", status="scheduled")
    final_duplicate = game("same", status="final")
    result = fetch_current_nba_results(
        "key", session=FakeSession({0: [scheduled_duplicate, final_duplicate]})
    )
    assert len(result) == 1
    assert result.iloc[0]["home_team"] == "BOS"


def test_fetch_skips_malformed_team_objects_and_unhashable_game_ids():
    malformed = game("bad-team")
    malformed["home_team"] = ["not", "an", "object"]
    unhashable_id = game(["not", "a", "scalar", "id"])
    valid = game("valid")
    result = fetch_current_nba_results(
        "key", session=FakeSession({0: [malformed, unhashable_id, valid]})
    )
    assert len(result) == 2


def test_fetch_rejects_boolean_season_and_page_limit():
    with pytest.raises(ValueError, match="season"):
        fetch_current_nba_results("key", season=True)
    with pytest.raises(ValueError, match="max_pages"):
        fetch_current_nba_results("key", max_pages=True)


def test_provider_connection_errors_do_not_expose_api_key():
    import requests

    class BrokenSession:
        def get(self, *args, **kwargs):
            raise requests.ConnectionError("request failed with secret-key-in-url")

    with pytest.raises(RuntimeError) as error:
        fetch_current_nba_results("secret-key", session=BrokenSession())
    assert "secret-key" not in str(error.value)


def test_provider_invalid_json_is_reported_safely():
    class InvalidJsonResponse(FakeResponse):
        def json(self):
            raise ValueError("invalid JSON body")

    class InvalidJsonSession:
        def get(self, *args, **kwargs):
            return InvalidJsonResponse(None)

    with pytest.raises(RuntimeError, match="invalid JSON"):
        fetch_current_nba_results("key", session=InvalidJsonSession())
