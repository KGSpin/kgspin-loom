"""Strict temporal hoisting for the tri-temporal substrate.

Hoisting enforces strict ISO-8601, timezone-aware
datetimes. A date that won't parse is recorded as ``None`` and LOGGED — NEVER
best-effort-guessed. Best-effort temporal poisons the tri-temporal model, so this module fails
to ``None`` loudly rather than inventing a value.

Sources speak several ISO-8601 dialects:
  * EDGAR filingDate / reportDate: ``YYYY-MM-DD`` (date only)
  * EDGAR acceptanceDateTime: ``YYYY-MM-DDTHH:MM:SS.sssZ`` (offset-aware)
  * CT.gov startDateStruct.date: ``YYYY-MM`` or ``YYYY-MM-DD``

A date-only or year-month value has no clock/zone of its own; we anchor it to
UTC midnight (documented), which is a *representation* choice, not a guess about
the source's intent — the source-faithful string is always kept in the VARIANT
``metadata`` bag alongside the hoisted column.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

logger = logging.getLogger("kgspin_loom.temporal")

_DATE_ONLY = "%Y-%m-%d"
_YEAR_MONTH = "%Y-%m"
_YEAR_ONLY = "%Y"


def parse_iso_utc(value: object, *, field: str = "") -> datetime | None:
    """Parse an ISO-8601 value into a timezone-aware UTC ``datetime``, or ``None``.

    Strict: anything that does not parse as ISO-8601 (date, year-month, year, or
    full datetime) returns ``None`` and logs a warning. Naive datetimes/dates are
    anchored to UTC midnight; offset-aware datetimes are converted to UTC. Never
    guesses.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        logger.warning("temporal: non-string value for %r: %r — recorded null", field, value)
        return None
    raw = value.strip()
    if not raw:
        return None

    # Full ISO-8601 datetime (handle a trailing Z which fromisoformat rejects on
    # older Pythons).
    iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    for fmt, anchor_full in ((_DATE_ONLY, True), (_YEAR_MONTH, True), (_YEAR_ONLY, True)):
        try:
            d = datetime.strptime(raw, fmt)
            return d.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    logger.warning(
        "temporal: unparseable ISO-8601 for %r: %r — recorded null (NOT guessed)",
        field, value,
    )
    return None
