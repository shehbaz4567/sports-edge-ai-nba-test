from datetime import date

from sports_edge.freshness import model_age_days, model_is_fresh


def test_model_snapshot_age_is_calculated_in_calendar_days():
    assert model_age_days("2026-11-29", today=date(2026, 11, 30)) == 1


def test_model_snapshot_is_fresh_at_boundary():
    assert model_is_fresh("2026-10-31", today=date(2026, 11, 30), max_age_days=30)


def test_model_snapshot_is_stale_after_boundary():
    assert not model_is_fresh("2026-10-30", today=date(2026, 11, 30), max_age_days=30)


def test_missing_future_and_invalid_snapshots_are_not_fresh():
    assert not model_is_fresh(None, today=date(2026, 11, 30))
    assert not model_is_fresh("not-a-date", today=date(2026, 11, 30))
    assert not model_is_fresh("2026-12-01", today=date(2026, 11, 30))


def test_datetime_snapshot_is_supported():
    from datetime import datetime, timezone

    assert model_age_days(datetime(2026, 11, 29, 23, 0, tzinfo=timezone.utc), today=date(2026, 11, 30)) == 1
