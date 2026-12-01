from datetime import datetime, timedelta

import pytest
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


def test_loss_and_push_settlements_calculate_correct_profit_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "outcomes-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.5,
        "probability": 0.4,
    }
    storage.add_bet(candidate, 2.0)
    loss_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(candidate, 2.0)
    push_id = int(storage.load_bets().iloc[0]["id"])

    assert storage.update_result(loss_id, "LOSS") is True
    assert storage.update_result(push_id, "PUSH") is True
    settled = storage.load_bets().set_index("id")
    assert settled.loc[loss_id, "pnl"] == -2.0
    assert settled.loc[push_id, "pnl"] == 0.0


def test_daily_and_overall_loss_stops_trigger_at_configured_thresholds(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "loss-stops-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.5,
    }
    storage.add_bet(candidate, 2.0)
    bet_id = int(storage.load_bets().iloc[0]["id"])
    storage.update_result(bet_id, "LOSS")

    daily = storage.risk_status(100.0, 10.0, 2.0, 20.0)
    assert daily["halted"] is True
    assert daily["reason"] == "daily loss stop reached"

    overall = storage.risk_status(100.0, 10.0, 10.0, 2.0)
    assert overall["halted"] is True
    assert overall["reason"] == "overall drawdown stop reached"


def test_add_bet_rejects_invalid_financial_inputs(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "invalid-bet.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.5,
    }
    for bad_stake in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            storage.add_bet(candidate, bad_stake)

    bad_odds = {**candidate, "odds": float("nan")}
    with pytest.raises(ValueError):
        storage.add_bet(bad_odds, 1.0)
    bad_probability = {**candidate, "probability": 1.0}
    with pytest.raises(ValueError):
        storage.add_bet(bad_probability, 1.0)


def test_add_bet_rejects_missing_event_details(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "missing-details.db")
    storage.init_db()
    with pytest.raises(ValueError):
        storage.add_bet({"sport": "NBA Basketball", "event": "", "market": "Moneyline",
                         "odds": 2.0, "probability": 0.5}, 1.0)


def test_zero_daily_exposure_cap_disables_only_that_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "zero-daily-cap.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.5,
    }
    storage.add_bet(candidate, 1.0)
    status = storage.risk_status(100.0, 0.0, 0.0, 0.0)
    assert status["halted"] is False


def test_app_settings_persist_and_return_default(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "settings-test.db")
    storage.init_db()
    assert storage.get_setting("starting_bankroll", "100.0") == "100.0"
    storage.set_setting("starting_bankroll", 250.0)
    assert storage.get_setting("starting_bankroll") == "250.0"
    storage.set_setting("starting_bankroll", 300.0)
    assert storage.get_setting("starting_bankroll") == "300.0"


def test_full_backup_contains_bets_and_settings(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(storage, "DB", tmp_path / "backup-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.55,
        "verified": True,
        "note": "test entry",
    }
    storage.add_bet(candidate, 1.0)
    storage.set_setting("starting_bankroll", 100.0)
    storage.set_setting("daily_cap", 3.0)

    backup = json.loads(storage.export_backup())
    assert backup["schema_version"] == 1
    assert backup["currency"] == "CAD"
    assert len(backup["bets"]) == 1
    assert backup["bets"][0]["event"] == "Team A vs Team B"
    assert backup["settings"]["starting_bankroll"] == "100.0"
    assert backup["settings"]["daily_cap"] == "3.0"


def test_restore_backup_only_into_empty_database(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(storage, "DB", tmp_path / "restore-test.db")
    storage.init_db()
    payload = {
        "schema_version": 1,
        "currency": "CAD",
        "bets": [{
            "id": 7, "created_at": "2026-01-01T00:00:00+00:00",
            "sport": "NBA Basketball", "event": "A vs B", "market": "Moneyline",
            "odds": 2.0, "probability": 0.55, "stake": 1.0, "verified": 1,
            "note": "backup test", "result": "OPEN", "pnl": 0.0, "settled_at": None,
        }],
        "settings": {"starting_bankroll": "100.0", "daily_cap": "3.0"},
    }
    restored = storage.restore_backup(json.dumps(payload))
    assert restored == {"bets": 1, "settings": 2}
    bets = storage.load_bets()
    assert int(bets.iloc[0]["id"]) == 7
    assert bets.iloc[0]["event"] == "A vs B"
    assert storage.get_setting("daily_cap") == "3.0"


def test_exported_backup_round_trips_bets_and_settings(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(storage, "DB", tmp_path / "roundtrip-source.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Lakers vs Celtics",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.55,
        "verified": True,
        "note": "round-trip check",
    }
    storage.add_bet(candidate, 1.0)
    storage.set_setting("starting_bankroll", 100.0)
    storage.set_setting("max_stake", 2.0)
    backup = storage.export_backup()

    monkeypatch.setattr(storage, "DB", tmp_path / "roundtrip-target.db")
    storage.init_db()
    result = storage.restore_backup(backup)
    assert result == {"bets": 1, "settings": 2}
    restored = storage.load_bets().iloc[0]
    assert restored["event"] == "Lakers vs Celtics"
    assert float(restored["stake"]) == 1.0
    assert storage.get_setting("starting_bankroll") == "100.0"
    assert storage.get_setting("max_stake") == "2.0"


def test_restore_refuses_nonempty_database_without_changing_it(tmp_path, monkeypatch):
    import json
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "restore-nonempty.db")
    storage.init_db()
    storage.set_setting("starting_bankroll", "100.0")
    payload = {"schema_version": 1, "currency": "CAD", "bets": [], "settings": {}}
    with pytest.raises(ValueError, match="completely empty"):
        storage.restore_backup(json.dumps(payload))
    assert storage.get_setting("starting_bankroll") == "100.0"


def test_restore_rejects_duplicate_bet_ids(tmp_path, monkeypatch):
    import json
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "restore-duplicates.db")
    storage.init_db()
    bet = {
        "id": 1, "created_at": "2026-01-01T00:00:00+00:00",
        "sport": "NBA", "event": "A vs B", "market": "Moneyline",
        "odds": 2.0, "probability": 0.5, "stake": 1.0, "result": "OPEN",
    }
    payload = {"schema_version": 1, "currency": "CAD", "bets": [bet, bet], "settings": {}}
    with pytest.raises(ValueError, match="duplicate bet IDs"):
        storage.restore_backup(json.dumps(payload))
    assert storage.load_bets().empty


def test_restore_rejects_nonfinite_and_out_of_range_values(tmp_path, monkeypatch):
    import json
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "restore-values.db")
    storage.init_db()
    bet = {
        "id": 1, "created_at": "2026-01-01T00:00:00+00:00",
        "sport": "NBA", "event": "A vs B", "market": "Moneyline",
        "odds": 2.0, "probability": 1.5, "stake": 1.0, "result": "OPEN",
    }
    payload = {"schema_version": 1, "currency": "CAD", "bets": [bet], "settings": {}}
    with pytest.raises(ValueError, match="out-of-range"):
        storage.restore_backup(json.dumps(payload))
    assert storage.load_bets().empty


def test_restore_rejects_invalid_backup(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(storage, "DB", tmp_path / "restore-invalid.db")
    storage.init_db()
    with pytest.raises(ValueError, match="valid JSON"):
        storage.restore_backup("not json")
    with pytest.raises(ValueError, match="schema version"):
        storage.restore_backup('{"schema_version": 99, "bets": [], "settings": {}}')


def test_settlement_records_timestamp_and_existing_database_migrates(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "legacy-ledger.db")
    # Simulate a database created before the settled_at column existed.
    import sqlite3
    with sqlite3.connect(storage.DB) as conn:
        conn.execute("""CREATE TABLE bets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            sport TEXT, event TEXT, market TEXT,
            odds REAL, probability REAL, stake REAL,
            verified INTEGER DEFAULT 0, note TEXT,
            result TEXT DEFAULT 'OPEN', pnl REAL DEFAULT 0
        )""")
        conn.execute("""INSERT INTO bets
            (created_at, sport, event, market, odds, probability, stake)
            VALUES ('2026-01-01T00:00:00+00:00', 'NBA', 'A vs B', 'Moneyline', 2.0, 0.5, 1.0)
        """)

    storage.init_db()
    assert "settled_at" in {row["name"] for row in storage.conn().execute("PRAGMA table_info(bets)")}

    bet_id = int(storage.load_bets().iloc[0]["id"])
    assert storage.update_result(bet_id, "WIN") is True
    settled = storage.load_bets().iloc[0]
    assert settled["settled_at"]
    assert settled["result"] == "WIN"


def test_performance_summary_excludes_open_bets_and_pushes_from_win_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "performance-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball",
        "event": "Team A vs Team B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.55,
    }
    storage.add_bet(candidate, 2.0)
    win_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(candidate, 3.0)
    push_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(candidate, 4.0)  # remains open and is excluded
    open_id = int(storage.load_bets().iloc[0]["id"])

    assert storage.update_result(win_id, "WIN") is True
    assert storage.update_result(push_id, "PUSH") is True

    summary = storage.performance_summary()
    assert summary["wins"] == 1
    assert summary["losses"] == 0
    assert summary["pushes"] == 1
    assert summary["decisive"] == 1
    assert summary["win_rate"] == 1.0
    assert summary["settled_stakes"] == 5.0
    assert summary["net_pnl"] == 2.0
    assert summary["roi"] == 0.4


def test_performance_by_sport_groups_only_settled_bets(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "sport-performance.db")
    storage.init_db()
    nba = {"sport": "NBA", "event": "A vs B", "market": "Moneyline", "odds": 2.0, "probability": 0.5}
    nhl = {"sport": "NHL", "event": "C vs D", "market": "Moneyline", "odds": 2.0, "probability": 0.5}
    storage.add_bet(nba, 2.0)
    nba_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(nba, 2.0)
    nba_loss_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(nhl, 5.0)
    nhl_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(nhl, 3.0)  # open bet excluded
    assert storage.update_result(nba_id, "WIN")
    assert storage.update_result(nba_loss_id, "LOSS")
    assert storage.update_result(nhl_id, "PUSH")

    rows = storage.performance_by_sport()
    assert [row["Sport"] for row in rows] == ["NBA", "NHL"]
    assert rows[0]["Decided bets"] == 2
    assert rows[0]["Wins"] == 1 and rows[0]["Losses"] == 1
    assert rows[0]["Win rate"] == 0.5
    assert rows[0]["Net P/L (CAD)"] == 0.0
    assert rows[0]["ROI"] == 0.0
    assert rows[1]["Decided bets"] == 0
    assert rows[1]["Pushes"] == 1
    assert rows[1]["Win rate"] is None
    assert rows[1]["ROI"] == 0.0


def test_max_drawdown_tracks_peak_to_trough_settled_pnl(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "drawdown-test.db")
    storage.init_db()
    candidate = {
        "sport": "NBA",
        "event": "A vs B",
        "market": "Moneyline",
        "odds": 2.0,
        "probability": 0.5,
    }
    ids = []
    for stake in (2.0, 3.0, 1.0):
        storage.add_bet(candidate, stake)
        ids.append(int(storage.load_bets().iloc[0]["id"]))

    assert storage.update_result(ids[0], "WIN")  # +2
    assert storage.update_result(ids[1], "LOSS")  # -3; drawdown from +2 is 3
    assert storage.update_result(ids[2], "WIN")  # +1; recovers part of drawdown

    summary = storage.performance_summary()
    assert summary["net_pnl"] == 0.0
    assert summary["max_drawdown"] == 3.0
    by_sport = storage.performance_by_sport()
    assert by_sport[0]["Max drawdown (CAD)"] == 3.0


def test_brier_score_measures_probability_error_for_settled_binary_bets(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "brier-test.db")
    storage.init_db()
    win = {"sport": "NBA", "event": "A vs B", "market": "Moneyline", "odds": 2.0, "probability": 0.8}
    loss = {"sport": "NBA", "event": "C vs D", "market": "Moneyline", "odds": 2.0, "probability": 0.3}
    push = {"sport": "NBA", "event": "E vs F", "market": "Moneyline", "odds": 2.0, "probability": 0.99}
    storage.add_bet(win, 1.0)
    win_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(loss, 1.0)
    loss_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet(push, 1.0)
    push_id = int(storage.load_bets().iloc[0]["id"])
    storage.add_bet({**win, "event": "Open"}, 1.0)

    assert storage.update_result(win_id, "WIN")
    assert storage.update_result(loss_id, "LOSS")
    assert storage.update_result(push_id, "PUSH")

    summary = storage.performance_summary()
    assert summary["brier_score"] == pytest.approx((0.2**2 + 0.3**2) / 2)
    assert summary["calibration_bets"] == 2
    by_sport = storage.performance_by_sport()
    assert by_sport[0]["Brier score"] == pytest.approx(0.065)
    assert by_sport[0]["Calibration bets"] == 2


def test_brier_score_is_none_without_decided_binary_bets(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "empty-brier-test.db")
    storage.init_db()
    assert storage.performance_summary()["brier_score"] is None
    assert storage.performance_summary()["calibration_bets"] == 0
    assert storage.performance_by_sport() == []


def test_probability_calibration_bands_use_settled_wins_and_losses_only(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "calibration-bands.db")
    storage.init_db()
    entries = [
        (0.10, "LOSS"),
        (0.20, "WIN"),
        (0.45, "WIN"),
        (0.55, "LOSS"),
        (0.80, "WIN"),
        (0.90, "LOSS"),
    ]
    for index, (probability, outcome) in enumerate(entries):
        candidate = {"sport": "NBA", "event": f"Game {index}", "market": "Moneyline",
                     "odds": 2.0, "probability": probability}
        storage.add_bet(candidate, 1.0)
        bet_id = int(storage.load_bets().iloc[0]["id"])
        assert storage.update_result(bet_id, outcome)

    open_candidate = {"sport": "NBA", "event": "Still open", "market": "Moneyline",
                      "odds": 2.0, "probability": 0.99}
    storage.add_bet(open_candidate, 1.0)

    bands = storage.calibration_by_probability()
    assert [row["Probability band"] for row in bands] == ["0–20%", "20–40%", "40–60%", "80–100%"]
    assert bands[0]["Bets"] == 1
    assert bands[0]["Observed win rate"] == 0.0
    assert bands[1]["Bets"] == 1
    assert bands[1]["Observed win rate"] == 1.0
    assert bands[2]["Average predicted win rate"] == pytest.approx(0.5)
    assert bands[2]["Observed win rate"] == 0.5
    assert bands[3]["Bets"] == 2
    assert bands[3]["Observed win rate"] == 0.5


def test_probability_calibration_bands_empty_without_settled_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "empty-calibration-bands.db")
    storage.init_db()
    assert storage.calibration_by_probability() == []



def test_postgres_placeholder_translation():
    assert storage._postgres_sql("SELECT * FROM bets WHERE id=? AND result=?") == (
        "SELECT * FROM bets WHERE id=%s AND result=%s"
    )


def test_postgres_connection_adapter_translates_placeholders():
    class FakeConnection:
        def __init__(self):
            self.sql = None
            self.parameters = None

        def execute(self, sql, parameters=()):
            self.sql = sql
            self.parameters = parameters
            return "cursor"

    raw = FakeConnection()
    adapter = storage._PostgresConnection(raw)
    result = adapter.execute("SELECT * FROM bets WHERE id=?", (7,))
    assert result == "cursor"
    assert raw.sql == "SELECT * FROM bets WHERE id=%s"
    assert raw.parameters == (7,)



def test_database_url_reads_streamlit_secret_when_env_is_unset(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "streamlit",
        SimpleNamespace(secrets={"DATABASE_URL": "postgresql://secret-host/db"}),
    )
    assert storage._database_url() == "postgresql://secret-host/db"


def test_database_url_environment_variable_takes_precedence(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setenv("DATABASE_URL", "postgresql://env-host/db")
    monkeypatch.setitem(
        sys.modules,
        "streamlit",
        SimpleNamespace(secrets={"DATABASE_URL": "postgresql://secret-host/db"}),
    )
    assert storage._database_url() == "postgresql://env-host/db"



def test_database_backend_reports_sqlite_by_default(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert storage.database_backend() == "SQLite"


def test_database_backend_reports_postgres_without_exposing_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@host/db")
    assert storage.database_backend() == "PostgreSQL"



def test_conn_uses_postgres_driver_when_database_url_is_configured(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = {}
    class FakeConnection:
        pass

    def fake_connect(url, row_factory=None):
        calls["url"] = url
        calls["row_factory"] = row_factory
        return FakeConnection()

    fake_psycopg = SimpleNamespace(connect=fake_connect)
    fake_rows = SimpleNamespace(dict_row=object())
    monkeypatch.setenv("DATABASE_URL", "postgresql://example/db")
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    connection = storage.conn()

    assert isinstance(connection, storage._PostgresConnection)
    assert calls["url"] == "postgresql://example/db"
    assert calls["row_factory"] is fake_rows.dict_row


def test_add_bet_rejects_boolean_stake(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB", tmp_path / "boolean-stake.db")
    storage.init_db()
    candidate = {
        "sport": "NBA Basketball", "event": "Team A vs Team B",
        "market": "Moneyline", "odds": 2.0, "probability": 0.5,
    }
    with pytest.raises(ValueError, match="boolean"):
        storage.add_bet(candidate, True)
    assert storage.load_bets().empty


@pytest.mark.parametrize("bet_id", [True, False, 0, -1, "1", 1.5])
def test_settlement_rejects_invalid_bet_ids(tmp_path, monkeypatch, bet_id):
    monkeypatch.setattr(storage, "DB", tmp_path / "invalid-bet-id.db")
    storage.init_db()
    with pytest.raises(ValueError, match="positive integer"):
        storage.update_result(bet_id, "WIN")


@pytest.mark.parametrize("result", [None, [], {}, "UNKNOWN"])
def test_settlement_rejects_malformed_results(tmp_path, monkeypatch, result):
    monkeypatch.setattr(storage, "DB", tmp_path / "invalid-result.db")
    storage.init_db()
    with pytest.raises(ValueError, match="WIN, LOSS or PUSH"):
        storage.update_result(1, result)
