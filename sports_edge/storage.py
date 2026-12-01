import sqlite3
import math
import os
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd

DB = Path("data/sports_edge.db")
DB.parent.mkdir(parents=True, exist_ok=True)


def _database_url():
    """Read the optional PostgreSQL URL from env vars or Streamlit secrets."""
    value = os.getenv("DATABASE_URL", "").strip()
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get("DATABASE_URL", "")).strip()
    except Exception:
        # Streamlit secrets are unavailable during local tests or SQLite-only use.
        return ""


def database_backend():
    """Return the configured storage backend name without exposing credentials."""
    return "PostgreSQL" if _database_url() else "SQLite"


def _postgres_sql(sql):
    """Translate this module's SQLite-style placeholders for psycopg."""
    return sql.replace("?", "%s")


class _PostgresConnection:
    """Small DB-API adapter so existing storage queries work on PostgreSQL."""
    def __init__(self, connection):
        self._connection = connection

    def __enter__(self):
        self._connection.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self._connection.__exit__(exc_type, exc_value, traceback)

    def execute(self, sql, parameters=()):
        return self._connection.execute(_postgres_sql(sql), parameters)


def conn():
    database_url = _database_url()
    if database_url:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "DATABASE_URL is configured, but psycopg is not installed. "
                "Install the project requirements and restart the app."
            ) from exc
        connection = psycopg.connect(database_url, row_factory=dict_row)
        return _PostgresConnection(connection)

    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with conn() as c:
        if _database_url():
            c.execute("""CREATE TABLE IF NOT EXISTS bets (
                id BIGSERIAL PRIMARY KEY,
                created_at TEXT NOT NULL,
                sport TEXT, event TEXT, market TEXT,
                odds DOUBLE PRECISION, probability DOUBLE PRECISION, stake DOUBLE PRECISION,
                verified INTEGER DEFAULT 0, note TEXT,
                result TEXT DEFAULT 'OPEN', pnl DOUBLE PRECISION DEFAULT 0,
                settled_at TEXT
            )""")
            c.execute("""CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""")
            bet_columns = {
                row["column_name"]
                for row in c.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name='bets' AND table_schema=current_schema()"
                ).fetchall()
            }
        else:
            c.execute("""CREATE TABLE IF NOT EXISTS bets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                sport TEXT, event TEXT, market TEXT,
                odds REAL, probability REAL, stake REAL,
                verified INTEGER DEFAULT 0, note TEXT,
                result TEXT DEFAULT 'OPEN', pnl REAL DEFAULT 0
            )""")
            c.execute("""CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""")
            bet_columns = {
                row["name"] for row in c.execute("PRAGMA table_info(bets)").fetchall()
            }

        # Safe additive migration for databases created by earlier app versions.
        if "settled_at" not in bet_columns:
            c.execute("ALTER TABLE bets ADD COLUMN settled_at TEXT")

def get_setting(key, default=None):
    """Read a small persistent app setting from the SQLite database."""
    with conn() as c:
        row = c.execute("SELECT value FROM app_settings WHERE key=?", (key,)).fetchone()
    if row is None:
        return default
    return row["value"]


def set_setting(key, value):
    """Save a small persistent app setting in the SQLite database."""
    with conn() as c:
        c.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(key), str(value)),
        )


def add_bet(candidate, stake):
    """Record a validated paper bet; never accept malformed financial inputs."""
    if isinstance(stake, bool):
        raise ValueError("Paper stake must be a numeric amount, not a boolean.")
    try:
        odds = float(candidate["odds"])
        probability = float(candidate["probability"])
        stake = float(stake)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("A paper bet needs valid odds, probability and stake values.") from exc
    if not all(math.isfinite(value) for value in (odds, probability, stake)):
        raise ValueError("Odds, probability and stake must be finite numbers.")
    if odds <= 1:
        raise ValueError("Decimal odds must be greater than 1.")
    if not 0 < probability < 1:
        raise ValueError("Probability must be between 0 and 1.")
    if stake <= 0:
        raise ValueError("Paper stake must be greater than zero.")
    for field in ("sport", "event", "market"):
        if not str(candidate.get(field, "")).strip():
            raise ValueError(f"{field.title()} is required for a paper bet.")
    with conn() as c:
        c.execute("""INSERT INTO bets
        (created_at,sport,event,market,odds,probability,stake,verified,note)
        VALUES (?,?,?,?,?,?,?,?,?)""",
        (datetime.now(timezone.utc).isoformat(), str(candidate["sport"]).strip(),
         str(candidate["event"]).strip(), str(candidate["market"]).strip(),
         odds, probability, stake, int(candidate.get("verified", False)),
         str(candidate.get("note", ""))))

def load_bets():
    with conn() as c:
        rows = c.execute("SELECT * FROM bets ORDER BY id DESC").fetchall()
    return pd.DataFrame([dict(row) for row in rows])

def update_result(bet_id, result):
    """Settle an open paper bet once; refuse invalid or repeat settlements."""
    if not isinstance(bet_id, int) or isinstance(bet_id, bool) or bet_id < 1:
        raise ValueError("Bet ID must be a positive integer.")
    if not isinstance(result, str) or result not in {"WIN", "LOSS", "PUSH"}:
        raise ValueError("Result must be WIN, LOSS or PUSH.")
    with conn() as c:
        row = c.execute(
            "SELECT odds,stake FROM bets WHERE id=? AND result='OPEN'",
            (bet_id,),
        ).fetchone()
        if not row:
            return False
        pnl = row["stake"] * (row["odds"] - 1) if result == "WIN" else (
            -row["stake"] if result == "LOSS" else 0.0
        )
        cursor = c.execute(
            "UPDATE bets SET result=?,pnl=?,settled_at=? WHERE id=? AND result='OPEN'",
            (result, pnl, datetime.now(timezone.utc).isoformat(), bet_id),
        )
        return cursor.rowcount == 1

def bankroll_summary(starting_bankroll):
    with conn() as c:
        row = c.execute("""SELECT
            COALESCE(SUM(CASE WHEN result!='OPEN' THEN pnl ELSE 0 END),0) pnl,
            COALESCE(SUM(CASE WHEN result='OPEN' THEN stake ELSE 0 END),0) open_stakes,
            SUM(CASE WHEN result!='OPEN' THEN 1 ELSE 0 END) settled
            FROM bets""").fetchone()
    pnl = float(row["pnl"])
    return {"bankroll": starting_bankroll+pnl, "pnl": pnl,
            "open_stakes": float(row["open_stakes"]), "settled": int(row["settled"] or 0)}


def risk_status(starting_bankroll, daily_cap, daily_stop, drawdown_limit):
    # Daily limits follow the user's Alberta calendar day, not the cloud server's UTC day.
    local_today = datetime.now(ZoneInfo("America/Edmonton")).date()
    with conn() as c:
        rows = c.execute(
            "SELECT created_at, stake, result, pnl FROM bets"
        ).fetchall()

    exposure = 0.0
    today_pnl = 0.0
    total_pnl = 0.0
    for row in rows:
        result = str(row["result"])
        pnl = float(row["pnl"] or 0.0)
        if result != "OPEN":
            total_pnl += pnl
        created = datetime.fromisoformat(row["created_at"])
        if created.astimezone(ZoneInfo("America/Edmonton")).date() == local_today:
            exposure += float(row["stake"] or 0.0)
            if result != "OPEN":
                today_pnl += pnl

    halted, reason = False, ""
    if daily_cap > 0 and exposure >= daily_cap:
        halted, reason = True, "daily exposure cap reached"
    elif daily_stop > 0 and today_pnl <= -abs(daily_stop):
        halted, reason = True, "daily loss stop reached"
    elif drawdown_limit > 0 and total_pnl <= -abs(drawdown_limit):
        halted, reason = True, "overall drawdown stop reached"
    elif starting_bankroll + total_pnl <= 0:
        halted, reason = True, "simulated bankroll depleted"
    return {"today_exposure": exposure, "today_pnl": today_pnl,
            "total_pnl": total_pnl, "halted": halted, "reason": reason}


def export_backup():
    """Return a portable JSON backup of the paper ledger and app settings."""
    import json

    with conn() as c:
        bets = [dict(row) for row in c.execute("SELECT * FROM bets ORDER BY id").fetchall()]
        settings = {
            row["key"]: row["value"]
            for row in c.execute("SELECT key, value FROM app_settings ORDER BY key").fetchall()
        }
    payload = {
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "currency": "CAD",
        "bets": bets,
        "settings": settings,
    }
    return json.dumps(payload, indent=2, allow_nan=False)



def restore_backup(backup_text):
    """Restore a version-1 JSON backup only into a completely empty database."""
    import json

    try:
        payload = json.loads(backup_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The selected file is not valid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported backup format. Expected Sports Edge backup schema version 1.")
    if payload.get("currency") != "CAD":
        raise ValueError("The backup currency must be CAD.")
    bets = payload.get("bets")
    settings = payload.get("settings")
    if not isinstance(bets, list) or not isinstance(settings, dict):
        raise ValueError("The backup must contain a bets list and settings object.")

    bet_columns = {
        "id", "created_at", "sport", "event", "market", "odds",
        "probability", "stake", "verified", "note", "result", "pnl", "settled_at",
    }
    prepared = []
    for item in bets:
        if not isinstance(item, dict) or not {
            "id", "created_at", "sport", "event", "market", "odds",
            "probability", "stake", "result",
        }.issubset(item):
            raise ValueError("A backup bet is missing required fields.")
        if set(item) - bet_columns:
            raise ValueError("A backup bet contains unknown fields.")
        try:
            bet_id = int(item["id"])
            odds = float(item["odds"])
            probability = float(item["probability"])
            stake = float(item["stake"])
            pnl = float(item.get("pnl") or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError("A backup bet contains invalid numeric values.") from exc
        if bet_id < 1 or not all(math.isfinite(v) for v in (odds, probability, stake, pnl)):
            raise ValueError("A backup bet contains invalid numeric values.")
        if odds <= 1 or not 0 <= probability <= 1 or stake <= 0:
            raise ValueError("A backup bet contains out-of-range odds, probability or stake.")
        if item["result"] not in ("OPEN", "WIN", "LOSS", "PUSH"):
            raise ValueError("A backup bet contains an unsupported result.")
        if not isinstance(item["created_at"], str) or not item["created_at"]:
            raise ValueError("A backup bet is missing its creation timestamp.")
        prepared.append((
            bet_id, item["created_at"], item.get("sport"), item.get("event"),
            item.get("market"), odds, probability, stake,
            int(bool(item.get("verified", 0))), item.get("note"),
            item["result"], pnl, item.get("settled_at"),
        ))
    if len({row[0] for row in prepared}) != len(prepared):
        raise ValueError("The backup contains duplicate bet IDs.")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in settings.items()):
        raise ValueError("Backup setting names and values must be text.")

    with conn() as c:
        bet_count = c.execute("SELECT COUNT(*) AS count FROM bets").fetchone()["count"]
        setting_count = c.execute("SELECT COUNT(*) AS count FROM app_settings").fetchone()["count"]
        if bet_count or setting_count:
            raise ValueError("Restore is allowed only into a completely empty database. No data was changed.")
        for row in prepared:
            c.execute(
                "INSERT INTO bets (id, created_at, sport, event, market, odds, probability, "
                "stake, verified, note, result, pnl, settled_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
        for key, value in settings.items():
            c.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?)",
                (key, value),
            )
        # PostgreSQL does not advance BIGSERIAL sequences when explicit IDs
        # are inserted during restore. Move the sequence to the restored max ID
        # so the next ordinary add_bet() cannot collide with an existing row.
        if _database_url():
            c.execute(
                "SELECT setval(pg_get_serial_sequence('bets', 'id'), "
                "COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM bets"
            )
    return {"bets": len(prepared), "settings": len(settings)}


def _max_drawdown(rows):
    """Return the largest peak-to-trough decline in cumulative settled P/L."""
    cumulative = 0.0
    peak = 0.0
    largest = 0.0
    for row in rows:
        cumulative += float(row["pnl"] or 0.0)
        peak = max(peak, cumulative)
        largest = max(largest, peak - cumulative)
    return largest


def _brier_score(rows):
    """Mean squared probability error for settled binary outcomes (wins/losses only)."""
    scores = []
    for row in rows:
        if row["result"] not in ("WIN", "LOSS"):
            continue
        probability = float(row["probability"])
        outcome = 1.0 if row["result"] == "WIN" else 0.0
        scores.append((probability - outcome) ** 2)
    return (sum(scores) / len(scores)) if scores else None

def calibration_by_probability():
    """Group settled wins/losses into probability bands for a simple calibration check."""
    with conn() as c:
        rows = c.execute(
            "SELECT probability, result FROM bets WHERE result IN ('WIN', 'LOSS')"
        ).fetchall()
    bands = [
        {"Probability band": label, "_predicted": [], "_wins": 0}
        for label in ("0–20%", "20–40%", "40–60%", "60–80%", "80–100%")
    ]
    for row in rows:
        probability = float(row["probability"])
        index = min(4, max(0, int(probability * 5)))
        bands[index]["_predicted"].append(probability)
        bands[index]["_wins"] += int(row["result"] == "WIN")
    result = []
    for band in bands:
        count = len(band["_predicted"])
        if count:
            result.append({
                "Probability band": band["Probability band"],
                "Bets": count,
                "Average predicted win rate": sum(band["_predicted"]) / count,
                "Observed win rate": band["_wins"] / count,
            })
    return result


def performance_summary():
    """Summarize settled paper results; pushes are excluded from win rate."""
    with conn() as c:
        row = c.execute("""SELECT
            COUNT(CASE WHEN result IN ('WIN', 'LOSS') THEN 1 END) decisive,
            COUNT(CASE WHEN result='WIN' THEN 1 END) wins,
            COUNT(CASE WHEN result='LOSS' THEN 1 END) losses,
            COUNT(CASE WHEN result='PUSH' THEN 1 END) pushes,
            COALESCE(SUM(CASE WHEN result!='OPEN' THEN stake ELSE 0 END), 0) settled_stakes,
            COALESCE(SUM(CASE WHEN result!='OPEN' THEN pnl ELSE 0 END), 0) net_pnl
            FROM bets""").fetchone()
    decisive = int(row["decisive"] or 0)
    settled_stakes = float(row["settled_stakes"] or 0.0)
    net_pnl = float(row["net_pnl"] or 0.0)
    with conn() as c:
        history = c.execute("SELECT pnl FROM bets WHERE result!='OPEN' ORDER BY settled_at, id").fetchall()
        probability_rows = c.execute("SELECT probability, result FROM bets WHERE result IN ('WIN', 'LOSS')").fetchall()
    max_drawdown = _max_drawdown(history)
    return {
        "wins": int(row["wins"] or 0),
        "losses": int(row["losses"] or 0),
        "pushes": int(row["pushes"] or 0),
        "decisive": decisive,
        "win_rate": (int(row["wins"] or 0) / decisive) if decisive else None,
        "settled_stakes": settled_stakes,
        "net_pnl": net_pnl,
        "roi": (net_pnl / settled_stakes) if settled_stakes else None,
        "max_drawdown": max_drawdown,
        "brier_score": _brier_score(probability_rows),
        "calibration_bets": len(probability_rows),
    }


def performance_by_sport():
    """Return settled performance grouped by sport, with pushes excluded from win rate."""
    with conn() as c:
        rows = c.execute("""SELECT sport,
            COUNT(CASE WHEN result IN ('WIN', 'LOSS') THEN 1 END) decisive,
            COUNT(CASE WHEN result='WIN' THEN 1 END) wins,
            COUNT(CASE WHEN result='LOSS' THEN 1 END) losses,
            COUNT(CASE WHEN result='PUSH' THEN 1 END) pushes,
            COALESCE(SUM(CASE WHEN result!='OPEN' THEN stake ELSE 0 END), 0) settled_stakes,
            COALESCE(SUM(CASE WHEN result!='OPEN' THEN pnl ELSE 0 END), 0) net_pnl
            FROM bets WHERE result!='OPEN' GROUP BY sport ORDER BY sport""").fetchall()
    with conn() as c:
        history = c.execute("SELECT sport, pnl FROM bets WHERE result!='OPEN' ORDER BY settled_at, id").fetchall()
        probability_rows = c.execute("SELECT sport, probability, result FROM bets WHERE result IN ('WIN', 'LOSS')").fetchall()
    pnl_by_sport = {}
    probabilities_by_sport = {}
    for item in probability_rows:
        probabilities_by_sport.setdefault(item["sport"], []).append(item)
    for item in history:
        pnl_by_sport.setdefault(item["sport"], []).append(item)
    result = []
    for row in rows:
        decisive = int(row["decisive"] or 0)
        stakes = float(row["settled_stakes"] or 0.0)
        pnl = float(row["net_pnl"] or 0.0)
        result.append({
            "Sport": row["sport"],
            "Decided bets": decisive,
            "Wins": int(row["wins"] or 0),
            "Losses": int(row["losses"] or 0),
            "Pushes": int(row["pushes"] or 0),
            "Win rate": (int(row["wins"] or 0) / decisive) if decisive else None,
            "Net P/L (CAD)": pnl,
            "ROI": (pnl / stakes) if stakes else None,
            "Max drawdown (CAD)": _max_drawdown(pnl_by_sport.get(row["sport"], [])),
            "Brier score": _brier_score(probabilities_by_sport.get(row["sport"], [])),
            "Calibration bets": len(probabilities_by_sport.get(row["sport"], [])),
        })
    return result
