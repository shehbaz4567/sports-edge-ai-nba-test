"""Freshness checks for time-sensitive model snapshots."""
from datetime import date, datetime


def model_age_days(as_of, today=None):
    """Return the age in days of a model snapshot; None for invalid/missing dates."""
    if not as_of:
        return None
    try:
        if isinstance(as_of, datetime):
            snapshot = as_of.date()
        elif isinstance(as_of, date):
            snapshot = as_of
        else:
            snapshot = date.fromisoformat(str(as_of)[:10])
        current = today or date.today()
        if isinstance(current, datetime):
            current = current.date()
        return (current - snapshot).days
    except (TypeError, ValueError):
        return None


def model_is_fresh(as_of, today=None, max_age_days=30):
    """A model is usable for live comparisons only while its snapshot is recent."""
    age = model_age_days(as_of, today=today)
    return age is not None and 0 <= age <= max_age_days
