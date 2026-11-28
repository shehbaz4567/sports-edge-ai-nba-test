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
