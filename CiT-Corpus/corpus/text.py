"""Text pieces shared by the generators."""
from __future__ import annotations

import datetime as _dt

PLACEHOLDER = "<ts_bos><ts_eos>"        # where a series goes in a template; "<ts>" in the release

FREQ_WORD = {"15min": "every 15 minutes", "hourly": "hourly",
             "daily": "daily", "weekly": "weekly"}
FREQ_DELTA = {"15min": _dt.timedelta(minutes=15), "hourly": _dt.timedelta(hours=1),
              "daily": _dt.timedelta(days=1), "weekly": _dt.timedelta(weeks=1)}


def index_line(idx_vals) -> str:
    """Enumerated index: the i-th entry labels the i-th value of the series."""
    return "Index: " + ", ".join(str(v) for v in idx_vals)


def index_line_compressed(start: str, freq: str) -> str:
    """Compressed index for long series: start stamp and a frequency word."""
    return f"Index: from {start}, {FREQ_WORD[freq]}"


def fmt_stamp(ts: _dt.datetime, freq: str) -> str:
    """Timestamp text: date only for daily/weekly, date and HH:MM otherwise."""
    return ts.strftime("%Y-%m-%d") if freq in ("daily", "weekly") \
        else ts.strftime("%Y-%m-%d %H:%M")
