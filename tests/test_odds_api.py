import requests
import pytest

from sports_edge.odds_api import fetch_odds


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
