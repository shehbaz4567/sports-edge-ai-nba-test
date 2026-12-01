import requests
import pytest

from datetime import datetime, timedelta, timezone

from sports_edge.odds_api import fetch_odds, quote_freshness


def test_http_error_does_not_expose_api_key(monkeypatch):
    secret = "test-secret-key"
    response = requests.Response()
    response.status_code = 401

    def fake_get(*args, **kwargs):
        error = requests.HTTPError(
            f"401 Client Error: Unauthorized for url: https://example.test/?apiKey={secret}",
            response=response,
        )
        raise error

    monkeypatch.setattr("sports_edge.odds_api.requests.get", fake_get)

    with pytest.raises(RuntimeError) as exc:
        fetch_odds("basketball_nba", api_key=secret)

    assert "401" in str(exc.value)
    assert secret not in str(exc.value)


def test_connection_error_does_not_expose_request_url(monkeypatch):
    secret = "test-secret-key"

    def fake_get(*args, **kwargs):
        raise requests.ConnectionError(
            f"Failed to connect to https://example.test/?apiKey={secret}"
        )

    monkeypatch.setattr("sports_edge.odds_api.requests.get", fake_get)

    with pytest.raises(RuntimeError) as exc:
        fetch_odds("basketball_nba", api_key=secret)

    assert "Could not connect" in str(exc.value)
    assert secret not in str(exc.value)


def test_rejects_unsupported_sport_region_and_market_before_request(monkeypatch):
    def unexpected_request(*args, **kwargs):
        raise AssertionError('request should not be sent')

    monkeypatch.setattr('sports_edge.odds_api.requests.get', unexpected_request)
    with pytest.raises(ValueError, match='sport'):
        fetch_odds('basketball_unknown', api_key='key')
    with pytest.raises(ValueError, match='region'):
        fetch_odds('basketball_nba', regions='mars', api_key='key')
    with pytest.raises(ValueError, match='head-to-head'):
        fetch_odds('basketball_nba', markets='spreads', api_key='key')


@pytest.mark.parametrize('payload', [{'message': 'invalid key'}, 'bad', [None]])
def test_rejects_non_event_odds_payload(monkeypatch, payload):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    monkeypatch.setattr('sports_edge.odds_api.requests.get', lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match='response format|malformed event'):
        fetch_odds('basketball_nba', api_key='key')


def test_invalid_json_response_is_reported_without_provider_details(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("decoder details")

    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="invalid JSON") as exc:
        fetch_odds("basketball_nba", api_key="key")
    assert "decoder details" not in str(exc.value)


def test_rejects_malformed_nested_odds_event(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"key": "book", "title": "Book", "markets": "not-a-list"}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="bookmaker data"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_event_missing_identity_fields(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"home_team": "Home", "away_team": "Away"}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="identifiers"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_invalid_nested_outcome_price(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"key": "book", "title": "Book", "markets": [{"key": "h2h", "outcomes": [{"name": "Home", "price": float("nan")}]}]}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="outcome data"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_malformed_nested_outcome(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"key": "book", "title": "Book", "markets": [{"key": "h2h", "outcomes": ["Home"]}]}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="outcome data"):
        fetch_odds("basketball_nba", api_key="key")

 
def test_rejects_bookmaker_missing_identity(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"markets": []}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="bookmaker data"):
        fetch_odds("basketball_nba", api_key="key")

 
def test_rejects_invalid_event_start_time(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "not-a-date"}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="invalid start time"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_timezone_free_event_start_time(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00"}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="timezone-free"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_event_with_same_home_and_away_team(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Same", "away_team": "same", "commence_time": "2026-12-01T00:00:00Z"}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="duplicate teams"):
        fetch_odds("basketball_nba", api_key="key")

 
def test_rejects_market_with_fewer_than_two_outcomes(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"key": "book", "title": "Book", "markets": [{"key": "h2h", "outcomes": [{"name": "Home", "price": 1.9}]}]}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="incomplete market"):
        fetch_odds("basketball_nba", api_key="key")


def test_rejects_duplicate_market_outcome_names(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return [{"id": "event-1", "home_team": "Home", "away_team": "Away", "commence_time": "2026-12-01T00:00:00Z", "bookmakers": [{"key": "book", "title": "Book", "markets": [{"key": "h2h", "outcomes": [{"name": "Home", "price": 1.9}, {"name": "home", "price": 2.0}]}]}]}]
    monkeypatch.setattr("sports_edge.odds_api.requests.get", lambda *args, **kwargs: FakeResponse())
    with pytest.raises(RuntimeError, match="duplicate market outcomes"):
        fetch_odds("basketball_nba", api_key="key")



def test_quote_freshness_classifies_fresh_stale_and_future_timestamps():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    fresh = (now - timedelta(minutes=8)).isoformat()
    stale = (now - timedelta(minutes=16)).isoformat()
    future = (now + timedelta(minutes=2)).isoformat()

    assert quote_freshness(fresh, now=now) == ("Fresh (≤15 min)", 8.0)
    assert quote_freshness(stale, now=now) == ("Stale (>15 min)", 16.0)
    assert quote_freshness(future, now=now) == ("Future timestamp", -2.0)


@pytest.mark.parametrize("value", [None, "", "not-a-date", "2026-12-01T12:00:00"])
def test_quote_freshness_does_not_treat_missing_or_timezone_free_data_as_fresh(value):
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert quote_freshness(value, now=now) == ("Unknown", None)


def test_quote_freshness_requires_valid_threshold_and_aware_reference_time():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    for threshold in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="finite positive number"):
            quote_freshness(now.isoformat(), now=now, max_age_minutes=threshold)
    with pytest.raises(ValueError, match="timezone-aware"):
        quote_freshness(now.isoformat(), now=datetime(2026, 12, 1, 12, 0))
