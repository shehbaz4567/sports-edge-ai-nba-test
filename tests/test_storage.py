from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sports_edge import storage


def test_daily_risk_uses_alberta_calendar_day(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "risk-test.db")
    storage.init_db()

    alberta = ZoneInfo("America/Edmonton")
    today = datetime.now(alberta).date()
    included = datetime.combine(today, datetime.min.time(), tzinfo=alberta) + timedelta(minutes=30)
    excluded = included - timedelta(days=1)

    with storage.conn() as conn:
        conn.execute(
            "INSERT INTO bets (created_at, stake, result, pnl) VALUES (?, ?, ?, ?)",
            (included.astimezone(ZoneInfo("UTC")).isoformat(), 1.0, "LOSS", -1.0),
        )
        conn.execute(
            "INSERT INTO bets (created_at, stake, result, pnl) VALUES (?, ?, ?, ?)",
            (excluded.astimezone(ZoneInfo("UTC")).isoformat(), 2.0, "LOSS", -2.0),
        )

    status = storage.risk_status(100.0, 3.0, 3.0, 20.0)
    assert status["today_exposure"] == 1.0
    assert status["today_pnl"] == -1.0
    assert status["total_pnl"] == -3.0


def test_paper_bet_can_only_be_settled_once(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "settlement-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.6,
        "verified": True,
    }
    storage.add_bet(candidate, 1.0)
    bet_id = int(storage.load_bets().iloc[0]["id"])

    assert storage.update_result(bet_id, "WIN") is True
    assert storage.update_result(bet_id, "LOSS") is False
    settled = storage.load_bets().iloc[0]
    assert settled["result"] == "WIN"
    assert settled["pnl"] == 1.0


def test_settlement_rejects_unknown_result(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "invalid-settlement-test.db")
    storage.init_db()
    with pytest.raises(ValueError):
        storage.update_result(999, "MAYBE")


def test_zero_loss_and_drawdown_stops_disable_those_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "disabled-stops.db")
    storage.init_db()
    status = storage.risk_status(100.0, 3.0, 0.0, 0.0)
    assert status["halted"] is False
    assert status["reason"] == ""
