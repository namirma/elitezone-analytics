"""
Pure, Streamlit-free analytics helpers for EliteZone Analytics.
===============================================================
Safe numeric conversion, Persian/Jalali formatting, CSV formula neutralization,
HTML escaping, OLS forecasting with prediction intervals, cohort/bucket math,
SQL identifier validation, and safe SQLAlchemy URL construction.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import html
import math
import re
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sqlalchemy.engine import URL

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════
_FA = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
FA_DIGITS = _FA

WEEK = ["شنبه", "یک‌شنبه", "دوشنبه", "سه‌شنبه", "چهارشنبه", "پنج‌شنبه", "جمعه"]
# MySQL DAYOFWEEK: 1=Sun..7=Sat -> Persian order index (0=Sat..6=Fri)
DOW2IDX = {7: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}

J_MONTHS = [
    "فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
    "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند",
]

# PHP writes timestamps in UTC; Iran dropped DST in 1401 so +03:30 is fixed.
TEHRAN_OFFSET = "+03:30"
TEHRAN_TZ = timezone(timedelta(hours=3, minutes=30))
TEHRAN_DELTA = pd.Timedelta(hours=3, minutes=30)

# Raw searches are pruned after `intelligence.searches.retention_days` (default 90).
SEARCH_RETENTION_DAYS = 90

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

# Two-tailed 95% Student-t critical values (p = 0.975) for df = 1..30.
_T95_TABLE = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469,  7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Safe numeric conversion & formatting
# ═══════════════════════════════════════════════════════════════════════════════
def to_float(val, default: float = 0.0) -> float:
    """Convert int/float/Decimal/numpy/numeric-str to a finite float, else default."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, Decimal):
        if not val.is_finite():
            return default
        try:
            f = float(val)
        except (OverflowError, ValueError):
            return default
        return f if math.isfinite(f) else default
    try:
        f = float(val)
    except (TypeError, ValueError, InvalidOperation, OverflowError):
        return default
    return f if math.isfinite(f) else default


def to_int(val, default: int = 0) -> int:
    """Convert int/float/Decimal/numpy/numeric-str to int safely, preserving large ints."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, Decimal):
        if not val.is_finite():
            return default
        try:
            return int(val)
        except (OverflowError, ValueError):
            return default
    f = to_float(val, default=math.nan)
    if not math.isfinite(f):
        return default
    return int(f)


def to_float_series(s: pd.Series, fillna: float | None = 0.0) -> pd.Series:
    """Convert a pandas Series (including object dtype with Decimal/None) to float64."""
    out = pd.to_numeric(s, errors="coerce").astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    if fillna is not None:
        out = out.fillna(fillna)
    return out


def fa(x, sep: bool = True) -> str:
    """Format a number using Persian digits and thousands separators safely."""
    if x is None or isinstance(x, bool):
        return "—"
    if isinstance(x, Decimal):
        if not x.is_finite():
            return "—"
        if x == x.to_integral_value():
            val: int | float = int(x)
        else:
            val = float(x)
    elif isinstance(x, np.integer):
        val = int(x)
    elif isinstance(x, int):
        val = x
    else:
        f = to_float(x, default=math.nan)
        if not math.isfinite(f):
            return "—"
        val = f

    if isinstance(val, float):
        if val == 0.0:
            val = 0.0
        if val.is_integer():
            s = f"{int(val):,}" if sep else f"{int(val)}"
        else:
            s = f"{val:,.1f}" if sep else f"{val:.1f}"
    else:
        s = f"{val:,}" if sep else f"{val}"
    return s.replace(",", "٬").translate(_FA)


def fa_money(rial, unit: bool = True) -> str:
    """Convert Rial (DB unit) to compact Persian Toman text with clean rollover rounding."""
    if rial is None or isinstance(rial, bool):
        return "—"
    f = to_float(rial, default=math.nan)
    if not math.isfinite(f):
        return "—"

    t = f / 10.0
    neg = t < 0
    a = abs(t)

    if a >= 1_000_000_000:
        label = f"{fa(round(a / 1_000_000_000, 1))} میلیارد"
    elif a >= 1_000_000:
        v = round(a / 1_000_000, 1)
        if v >= 1000.0:
            label = f"{fa(round(a / 1_000_000_000, 1))} میلیارد"
        else:
            label = f"{fa(v)} میلیون"
    elif a >= 1_000:
        v = round(a / 1_000, 1)
        if v >= 1000.0:
            label = f"{fa(round(a / 1_000_000, 1))} میلیون"
        else:
            label = f"{fa(v)} هزار"
    else:
        v_int = int(round(a))
        if v_int >= 1000:
            label = f"{fa(1)} هزار"
        else:
            label = fa(v_int)

    sign = "-" if neg and label != "۰" else ""
    body = f"{sign}{label}"
    return f"{body} تومان" if unit else body


def split_money(rial) -> tuple[str, str]:
    """Split compact Persian Toman text into (numeral, unit) for uniform KPI cards."""
    text = fa_money(rial)
    if text == "—":
        return "—", ""
    num, sep, rest = text.partition(" ")
    return num, rest if sep else ""


def pct(cur, prev) -> float | None:
    """Percentage change using abs(prev) so negative denominators keep intuitive direction."""
    if cur is None or prev is None:
        return None
    c = to_float(cur, default=math.nan)
    p = to_float(prev, default=math.nan)
    if not (math.isfinite(c) and math.isfinite(p)) or p == 0.0:
        return None
    val = round((c - p) / abs(p) * 100.0, 1)
    if not math.isfinite(val):
        return None
    return 0.0 if val == 0.0 else val


def trend_html(t) -> str:
    """Render a KPI trend pill; None/NaN/inf renders neutrally."""
    if t is None or isinstance(t, bool):
        return '<span class="kpi-trend flat">—</span>'
    val = to_float(t, default=math.nan)
    if not math.isfinite(val):
        return '<span class="kpi-trend flat">—</span>'
    if val >= 0:
        return f'<span class="kpi-trend up">▲ {fa(abs(val), sep=False)}٪</span>'
    return f'<span class="kpi-trend down">▼ {fa(abs(val), sep=False)}٪</span>'


def nice_ticks(vmax, n: int = 5, allow_neg: bool = False) -> list[float]:
    """Generate readable axis ticks, handling NaN/<=0, tiny values, and symmetric negatives."""
    v = to_float(vmax, default=math.nan)
    if not math.isfinite(v) or v <= 0.0:
        return [0.0]

    n_safe = max(int(n), 1)
    if allow_neg:
        rough = v / max(n_safe // 2, 1)
    else:
        rough = v / n_safe

    mag = 10.0 ** math.floor(math.log10(rough))
    step = next((m * mag for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * mag >= rough), 10.0 * mag)
    ndigits = max(0, -math.floor(math.log10(step)) + 1)

    pos: list[float] = []
    k = 0
    while k * step <= v + step * 0.5 + 1e-15:
        val = round(k * step, ndigits)
        pos.append(0.0 if val == 0.0 else val)
        k += 1
    if len(pos) < 2:
        pos.append(round(step, ndigits))

    if allow_neg:
        neg = [-t for t in reversed(pos[1:])]
        return neg + pos
    return pos


def format_tick(val: float, step: float) -> str:
    """Format an axis tick value in Persian digits with precision matching tick step."""
    f = to_float(val, default=math.nan)
    if not math.isfinite(f):
        return "—"
    if abs(f) < 1e-12:
        f = 0.0
    if step <= 0 or step >= 1:
        rounded = round(f, 1)
        return fa(int(round(rounded)) if abs(rounded - round(rounded)) < 1e-9 else rounded)
    ndigits = max(1, -math.floor(math.log10(step)) + 1)
    s = f"{f:,.{ndigits}f}".rstrip("0").rstrip(".")
    return s.replace(",", "٬").translate(_FA)


def sanitize_csv_cell(val):
    """Neutralize Excel/spreadsheet formula injection on string cells; keep numbers numeric."""
    if isinstance(val, str) and val.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + val
    return val


def df_csv(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to formula-sanitized UTF-8-BOM CSV bytes for Excel."""
    safe = df.copy()
    safe.columns = [sanitize_csv_cell(c) for c in safe.columns]
    for col in safe.columns:
        dtype = safe[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            safe[col] = safe[col].map(sanitize_csv_cell)
    return safe.to_csv(index=False).encode("utf-8-sig")


def escape_html(val) -> str:
    """Escape any value for safe HTML text/attribute interpolation."""
    return html.escape("" if val is None else str(val), quote=True)


def sanitize_error(exc: Exception) -> str:
    """Return a browser-safe error summary without SQL text, DSNs, or credentials."""
    etype = type(exc).__name__
    orig = getattr(exc, "orig", None)
    args = getattr(orig, "args", None)
    if isinstance(args, tuple) and len(args) >= 1 and isinstance(args[0], int):
        return f"{etype} (code {args[0]})"
    return etype


# ═══════════════════════════════════════════════════════════════════════════════
# Jalali calendar & Tehran timezone helpers
# ═══════════════════════════════════════════════════════════════════════════════
def gre_to_jal(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    """Gregorian (gy, gm, gd) -> Solar Hijri (jy, jm, jd), pure Python."""
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    if gy > 1600:
        jy = 979
        gy -= 1600
    else:
        jy = 0
        gy -= 621
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        (365 * gy)
        + ((gy2 + 3) // 4)
        - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400)
        - 80
        + gd
        + g_d_m[gm - 1]
    )
    jy += 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        return jy, 1 + days // 31, 1 + days % 31
    return jy, 7 + (days - 186) // 30, 1 + (days - 186) % 30


def jal_to_gre(jy: int, jm: int, jd: int) -> date:
    """Solar Hijri (jy, jm, jd) -> Gregorian date, exact inverse of gre_to_jal."""
    if jy > 979:
        gy = 1600
        jy -= 979
    else:
        gy = 621
    days = (
        (365 * jy)
        + ((jy // 33) * 8)
        + (((jy % 33) + 3) // 4)
        + 78
        + jd
        + ((jm - 1) * 31 if jm < 7 else ((jm - 7) * 30) + 186)
    )
    gy += 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    is_leap = (gy % 4 == 0 and gy % 100 != 0) or (gy % 400 == 0)
    sal_a = [0, 31, 29 if is_leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > sal_a[gm]:
        gd -= sal_a[gm]
        gm += 1
    return date(gy, gm, gd)


def current_jalali_year_start(today: date | None = None) -> date:
    """Return 1 Farvardin of the Jalali year containing `today` as a Gregorian date."""
    ref = tehran_today() if today is None else today
    jy, _, _ = gre_to_jal(ref.year, ref.month, ref.day)
    return jal_to_gre(jy, 1, 1)


def j_label(d, fmt: str = "short") -> str:
    """Format a Gregorian date/datetime as Persian Jalali text."""
    jy, jm, jd = gre_to_jal(d.year, d.month, d.day)
    if fmt == "date":
        return f"{jy}/{jm:02d}/{jd:02d}".translate(_FA)
    if fmt == "month":
        return f"{J_MONTHS[jm - 1]} {fa(jy, sep=False)}"
    if fmt == "full":
        return f"{fa(jd, sep=False)} {J_MONTHS[jm - 1]}"
    return f"{fa(jd, sep=False)}/{fa(jm, sep=False)}"


def jalali_x_ticks(date_series, n: int = 6) -> tuple[list, list[str]]:
    """Keep Gregorian x-values for Plotly while displaying Persian Jalali tick labels."""
    dates = list(date_series)
    if len(dates) == 0:
        return [], []
    step = max(1, len(dates) // max(int(n), 1))
    vals = dates[::step]
    if dates[-1] not in vals:
        vals.append(dates[-1])
    txts = [j_label(pd.Timestamp(v).date()) for v in vals]
    return vals, txts


def jalali_months(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily (d, revenue, orders) rows into true Jalali months."""
    if daily.empty:
        return pd.DataFrame(columns=["month", "revenue", "orders"])
    work = daily.copy()
    work["revenue"] = to_float_series(work["revenue"])
    work["orders"] = to_float_series(work["orders"])
    dt_idx = pd.to_datetime(work["d"])
    jal = [gre_to_jal(t.year, t.month, t.day) for t in dt_idx]
    g = (
        work.assign(jy=[j[0] for j in jal], jm=[j[1] for j in jal])
        .groupby(["jy", "jm"], as_index=False, sort=True)[["revenue", "orders"]]
        .sum()
    )
    g["month"] = [f"{J_MONTHS[m - 1]} {fa(y, sep=False)}" for y, m in zip(g["jy"], g["jm"])]
    return g[["month", "revenue", "orders"]]


def teh(col: str) -> str:
    """Wrap a validated SQL timestamp column identifier in UTC -> Asia/Tehran CONVERT_TZ."""
    if not isinstance(col, str) or not _SQL_IDENT_RE.fullmatch(col):
        raise ValueError(f"Invalid SQL column identifier: {col!r}")
    return f"CONVERT_TZ({col},'+00:00','{TEHRAN_OFFSET}')"


def tehran_today() -> date:
    return datetime.now(TEHRAN_TZ).date()


def search_window(start: date, end: date) -> tuple[date, date, bool]:
    """Clamp search queries to the 90-day retention window: (effective_start, end, clipped)."""
    floor = tehran_today() - timedelta(days=SEARCH_RETENTION_DAYS - 1)
    return max(start, floor), end, start < floor


# ═══════════════════════════════════════════════════════════════════════════════
# Statistical & domain transforms
# ═══════════════════════════════════════════════════════════════════════════════
def _t95_critical(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    return 1.959964 + 2.372 / df + 2.822 / (df * df)


def forecast_series(dates, values, horizon: int = 7, fill_missing: bool = True) -> dict | None:
    """Linear OLS trend forecast with 95% prediction interval over daily dates."""
    if horizon <= 0:
        return None
    d_list = list(dates)
    v_list = list(values)
    if len(d_list) == 0 or len(d_list) != len(v_list):
        return None

    frame = pd.DataFrame({
        "d": pd.to_datetime(pd.Series(d_list), errors="coerce").dt.normalize(),
        "y": to_float_series(pd.Series(v_list), fillna=np.nan),
    }).dropna(subset=["d", "y"])
    if frame.empty:
        return None

    if fill_missing:
        daily = frame.groupby("d", sort=True)["y"].sum()
        full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_idx, fill_value=0.0)
        ys = daily.to_numpy(dtype=float)
        last = daily.index[-1]
    else:
        frame = frame.sort_values("d")
        ys = frame["y"].to_numpy(dtype=float)
        last = frame["d"].iloc[-1]

    n = len(ys)
    if n < 7:
        return None

    xs = np.arange(n, dtype=float)
    xbar = float(np.mean(xs))
    ybar = float(np.mean(ys))
    sxx = float(np.sum((xs - xbar) ** 2))
    slope = float(np.sum((xs - xbar) * (ys - ybar)) / sxx) if sxx > 0 else 0.0
    intercept = ybar - slope * xbar
    resid = ys - (slope * xs + intercept)

    scale = max(float(np.max(np.abs(ys))), 1.0)
    s = math.sqrt(float(np.sum(resid ** 2)) / (n - 2)) if n > 2 else 0.0
    if s < 1e-9 * scale:
        s = 0.0

    fx = np.arange(n, n + horizon, dtype=float)
    fy = np.clip(slope * fx + intercept, 0.0, None)
    if s > 0.0 and sxx > 0.0:
        t_crit = _t95_critical(n - 2)
        margin = t_crit * s * np.sqrt(1.0 + 1.0 / n + ((fx - xbar) ** 2) / sxx)
    else:
        margin = np.zeros(horizon, dtype=float)

    fdates = [last + pd.Timedelta(days=i + 1) for i in range(horizon)]
    return {
        "dates": fdates,
        "yhat": fy,
        "lo": np.clip(fy - margin, 0.0, None),
        "hi": fy + margin,
    }


def spark_svg(values: Iterable, color: str = "#4f46e5", h: int = 34) -> str:
    """Build an inline SVG sparkline, filtering non-finite and non-numeric values."""
    vals: list[float] = []
    for v in values:
        f = to_float(v, default=math.nan)
        if math.isfinite(f):
            vals.append(f)
    if len(vals) < 2:
        return ""
    w, pad = 100.0, 2.0
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    n = len(vals)
    pts = [
        (pad + (w - 2 * pad) * i / (n - 1), pad + (h - 2 * pad) * (1 - (v - lo) / rng))
        for i, v in enumerate(vals)
    ]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{pad:.1f},{h - pad:.1f} " + line + f" {w - pad:.1f},{h - pad:.1f}"
    return (
        f'<svg viewBox="0 0 {w:.0f} {h}" width="100%" height="{h}" preserveAspectRatio="none" '
        f'style="display:block;margin-top:.6rem;overflow:visible">'
        f'<polygon points="{area}" fill="{color}" opacity="0.10"/>'
        f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
        f'vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>'
        f'</svg>'
    )


def compute_cohort_matrix(
    df: pd.DataFrame, bucket_max: int | None = None
) -> tuple[pd.DataFrame, list[int]]:
    """Pivot (cohort, midx, users) into retention %, guarding missing or zero M0."""
    if df.empty:
        return pd.DataFrame(), []
    work = df.copy()
    work["midx"] = pd.to_numeric(work["midx"], errors="coerce")
    work["users"] = to_float_series(work["users"], fillna=0.0)
    work = work.dropna(subset=["cohort", "midx"])
    work["midx"] = work["midx"].astype(int)
    work = work[work["midx"] >= 0]
    if bucket_max is not None:
        work = work[work["midx"] <= int(bucket_max)]
    if work.empty:
        return pd.DataFrame(), []

    piv = (
        work.pivot_table(index="cohort", columns="midx", values="users", aggfunc="sum")
        .sort_index()
        .sort_index(axis=1)
    )
    if 0 not in piv.columns:
        sizes = [0] * len(piv.index)
        base = pd.Series(np.nan, index=piv.index, dtype=float)
    else:
        raw_base = to_float_series(piv[0], fillna=0.0)
        sizes = [int(round(v)) for v in raw_base.tolist()]
        base = raw_base.replace(0.0, np.nan)

    ret = piv.divide(base, axis=0) * 100.0
    ret = ret.replace([np.inf, -np.inf], np.nan).round(1)
    ret.columns = [f"ماه {fa(int(c), sep=False)}" for c in ret.columns]
    return ret, sizes


def bucket_counts(series: Iterable, bins: Sequence[float]) -> list[int]:
    """Count values into len(bins)+1 buckets: (<=e0), (e0,e1], ..., (>e_{k-1}).

    Handles 0, negative clock-skew (lands in first bucket), non-finite values
    (ignored), and arbitrarily large upper-tail values (lands in last bucket).
    """
    edges = [float(b) for b in bins]
    if not edges:
        raise ValueError("bins must be non-empty")
    for a, b in zip(edges, edges[1:]):
        if not a < b:
            raise ValueError(f"bins must be strictly ascending: {edges!r}")

    vals = pd.to_numeric(pd.Series(list(series)), errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    counts = [0] * (len(edges) + 1)
    for v in vals:
        placed = False
        for idx, edge in enumerate(edges):
            if v <= edge:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


# ═══════════════════════════════════════════════════════════════════════════════
# Database URL builder
# ═══════════════════════════════════════════════════════════════════════════════
def build_db_url(cfg: Mapping) -> URL:
    """Build a SQLAlchemy MySQL URL safely escaping special characters in credentials."""
    raw_port = cfg.get("port", 3306)
    port = int(raw_port) if raw_port is not None and str(raw_port).strip() != "" else 3306
    return URL.create(
        drivername="mysql+pymysql",
        username=str(cfg["user"]),
        password=str(cfg["password"]),
        host=str(cfg["host"]),
        port=port,
        database=str(cfg["name"]),
        query={"charset": str(cfg.get("charset", "utf8mb4"))},
    )
