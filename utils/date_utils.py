"""
GEOSTOCKS — Date Utilities
Helpers for date range generation and trading day calculations.
"""

from datetime import date, timedelta
from typing import Generator


def date_range(start: date, end: date) -> Generator[date, None, None]:
    """
    Yield every calendar date from start to end (inclusive).

    Args:
        start: Start date.
        end: End date.

    Yields:
        date: Each calendar date in the range.
    """
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def gdelt_timestamp_to_date(sqldate: int) -> date:
    """
    Convert GDELT SQLDATE integer (YYYYMMDD) to a Python date.

    Args:
        sqldate: Integer in YYYYMMDD format (e.g., 20250312).

    Returns:
        Corresponding date object.

    Raises:
        ValueError: If the integer is not a valid date.
    """
    s = str(int(sqldate))
    if len(s) != 8:
        raise ValueError(f"Invalid SQLDATE: {sqldate}. Expected YYYYMMDD format.")
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def gdelt_file_timestamp_to_date(timestamp: int) -> date:
    """
    Convert a GDELT DATEADDED timestamp (YYYYMMDDHHMMSS) to a date.

    Args:
        timestamp: Integer like 20260312184500.

    Returns:
        Corresponding date.
    """
    s = str(int(timestamp))
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def is_weekday(d: date) -> bool:
    """Return True if the date is a weekday (Mon–Fri)."""
    return d.weekday() < 5


def trading_days_in_range(start: date, end: date) -> list[date]:
    """
    Return a list of weekdays (approximate trading days) between start and end.
    Does not account for market holidays.

    Args:
        start: Start date.
        end: End date.

    Returns:
        List of weekday dates.
    """
    return [d for d in date_range(start, end) if is_weekday(d)]
