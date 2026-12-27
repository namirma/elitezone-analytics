"""
EliteZone Analytics — Professional Data Panel
=============================================
• حالت «داده نمونه» (Demo) داده‌های مصنوعی واقع‌گرایانه می‌سازد تا بدون دست‌زدن
  به دیتابیس بتوان ظاهر و رفتار پنل را دید.
• حالت «داده واقعی» مستقیم از MySQL لاراول می‌خواند.
فونت: Estedad (لوکال، از طریق static serving)
"""

import logging
import math

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sqlalchemy import create_engine, text
from datetime import date, timedelta

from analytics_core import (
    DOW2IDX,
    FA_DIGITS as _FA,
    J_MONTHS,
    SEARCH_RETENTION_DAYS,
    TEHRAN_DELTA,
    WEEK,
    bucket_counts,
    build_db_url,
    compute_cohort_matrix,
    current_jalali_year_start,
    df_csv,
    escape_html,
    fa,
    fa_money,
    forecast_series,
    format_tick,
    j_label,
    jalali_months,
    jalali_x_ticks,
    nice_ticks,
    pct,
    sanitize_error,
    search_window,
    spark_svg,
    teh,
    tehran_today,
    to_float,
    to_float_series,
    to_int,
    trend_html,
)

logger = logging.getLogger("elitezone.analytics")

# ═══════════════════════════════════════════════════════════════════════════════
# Page config
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="EliteZone Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FONT = "Estedad, EstedadLatin, system-ui, sans-serif"

# ═══════════════════════════════════════════════════════════════════════════════
# Global CSS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
:root{
  --bg:#f4f5f8; --card:#ffffff; --ink:#0b1220; --muted:#6b7280;
  --soft:#9aa3b2; --line:#edeef2; --primary:#4f46e5;
}
html,body,.stApp,[class*="css"],input,textarea,button,select{
  font-family:'Estedad','EstedadLatin',system-ui,sans-serif !important;
  direction:rtl !important;
}
.stApp{background:
   radial-gradient(1200px 500px at 85% -10%, #eef0ff 0%, rgba(238,240,255,0) 55%),
   radial-gradient(1000px 450px at 0% 0%, #eafff6 0%, rgba(234,255,246,0) 50%),
   var(--bg) !important;
}
#MainMenu,header,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],
[data-testid="stStatusWidget"],.stDeployButton{display:none !important;}
.block-container{padding:1.3rem 2.4rem 4rem !important; max-width:1520px !important;}

/* ── top bar ── */
.topbar-wrap{
  display:flex;align-items:center;justify-content:space-between;
  padding:.55rem 0 .45rem;
}
.topbar{display:flex;align-items:center;gap:.9rem;}
.brand-logo{
  width:44px;height:44px;border-radius:14px;flex:none;
  background:linear-gradient(135deg,#4f46e5,#7c3aed);
  display:flex;align-items:center;justify-content:center;font-size:1.4rem;
  box-shadow:0 8px 20px rgba(79,70,229,.38);
}
.brand-txt h1{font-size:1.32rem;font-weight:800;margin:0;line-height:1.15;color:var(--ink);
  white-space:nowrap;}
.brand-txt p{font-size:.76rem;color:var(--muted);margin:4px 0 0;font-weight:500;}
.brand-title-row{display:flex;align-items:center;gap:10px;}
/* mode badge */
.flag{
  display:inline-flex;align-items:center;gap:5px;font-size:.73rem;font-weight:700;
  padding:5px 12px;border-radius:999px;white-space:nowrap;letter-spacing:.2px;
}
.flag.demo{color:#9a3412;background:#fff1e6;border:1px solid #ffd9b8;}
.flag.live{color:#136c34;background:#e7f9ee;border:1px solid #b6ecc8;}
/* toggle label fix */
.stToggle label p{font-size:.78rem !important;font-weight:600 !important;color:var(--muted) !important;}
[data-testid="stToggle"]{gap:8px !important;}
.app-divider{border:none;border-top:1px solid var(--line);margin:.7rem 0 1.2rem;}

/* ── alert box ── */
.alert-danger{
  background:#fff1f2;border:1px solid #fecdd3;border-radius:16px;
  padding:.9rem 1.2rem;color:#be123c;font-size:.86rem;font-weight:700;
  display:flex;align-items:center;gap:10px;margin-bottom:1rem;
}
.alert-warn{
  background:#fffbeb;border:1px solid #fde68a;border-radius:16px;
  padding:.9rem 1.2rem;color:#b45309;font-size:.86rem;font-weight:700;
  display:flex;align-items:center;gap:10px;margin-bottom:1rem;
}
/* download button style */
[data-testid="stDownloadButton"] button{
  font-size:.78rem !important;padding:5px 14px !important;border-radius:10px !important;
  border:1px solid var(--line) !important;background:var(--card) !important;
  color:var(--muted) !important;font-weight:600 !important;
  transition:all .15s ease !important;
}
[data-testid="stDownloadButton"] button:hover{
  border-color:#4f46e5 !important;color:#4f46e5 !important;
}

/* ── section label ── */
.sec{font-size:.82rem;font-weight:700;color:var(--soft);letter-spacing:.4px;
     margin:.4rem 0 .7rem;display:flex;align-items:center;gap:7px;}

/* ── KPI grid ── */
.kpi-grid{display:grid;grid-template-columns:repeat(6,1fr);gap:15px;margin-bottom:1.6rem;}
.kpi{
  position:relative;overflow:hidden;background:var(--card);
  border:1px solid var(--line);border-radius:18px;padding:1.15rem 1.15rem 1.05rem;
  box-shadow:0 1px 2px rgba(11,18,32,.04);
  transition:transform .2s cubic-bezier(.2,.7,.3,1), box-shadow .2s ease;
}
.kpi:hover{transform:translateY(-4px);box-shadow:0 16px 34px rgba(11,18,32,.1);}
.kpi-accent{position:absolute;top:0;right:0;left:0;height:3px;}
.kpi-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:.9rem;}
.kpi-ic{
  width:42px;height:42px;border-radius:13px;display:flex;align-items:center;
  justify-content:center;font-size:1.2rem;color:#fff;
}
.kpi-trend{font-size:.7rem;font-weight:800;padding:4px 10px;border-radius:999px;white-space:nowrap;}
.kpi-trend.up{color:#15803d;background:#dcfce7;}
.kpi-trend.down{color:#be123c;background:#ffe4e6;}
.kpi-trend.flat{color:#64748b;background:#f1f5f9;}
.kpi-val{font-size:1.62rem;font-weight:800;line-height:1.05;letter-spacing:-.5px;color:var(--ink);}
.kpi-lbl{font-size:.77rem;color:var(--muted);margin-top:.4rem;font-weight:600;}

/* ── cards (st.container border) ── */
[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--card)!important;border:1px solid var(--line)!important;
  border-radius:20px!important;box-shadow:0 1px 2px rgba(11,18,32,.04)!important;
}
.card-h{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:.5rem;}
.card-t{font-size:1rem;font-weight:700;color:var(--ink);display:flex;align-items:center;gap:8px;}
.card-s{font-size:.72rem;color:var(--soft);font-weight:600;}

/* ── stat block ── */
.stat{display:flex;align-items:baseline;gap:.45rem;margin-top:.2rem;}
.stat b{font-size:1.95rem;font-weight:800;letter-spacing:-.5px;}
.stat span{font-size:.85rem;color:var(--soft);font-weight:600;}

/* ── recent orders table ── */
.tbl{width:100%;border-collapse:collapse;font-size:.85rem;}
.tbl th{text-align:right;color:var(--soft);font-weight:700;font-size:.74rem;
        padding:.6rem .75rem;border-bottom:1px solid var(--line);}
.tbl td{padding:.66rem .75rem;border-bottom:1px solid #f5f6f8;color:#334155;font-weight:600;
        direction:rtl;}
.tbl td.num{direction:rtl;unicode-bidi:plaintext;text-align:right;font-variant-numeric:tabular-nums;}
.tbl tr:last-child td{border-bottom:none;}
.tbl tr:hover td{background:#fafbff;}
.pill{font-size:.72rem;font-weight:800;padding:4px 12px;border-radius:999px;
      display:inline-block;direction:rtl;unicode-bidi:plaintext;}
/* ── mixed Persian/number fix ── */
.num-val{direction:ltr;display:inline-block;unicode-bidi:embed;}
.kpi-val{direction:rtl !important;unicode-bidi:plaintext;text-align:right;}

/* ── native widgets ── */
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{border-radius:12px!important;}
.stDateInput label{font-weight:700!important;color:#475569!important;font-size:.78rem!important;}
[data-testid="stExpander"]{border:1px solid var(--line)!important;border-radius:16px!important;background:var(--card)!important;}
div[role="radiogroup"]{gap:.3rem;}
::-webkit-scrollbar{width:7px;height:7px;}
::-webkit-scrollbar-thumb{background:#cdd2dc;border-radius:5px;}
::-webkit-scrollbar-thumb:hover{background:#aeb5c2;}

/* ── segmented controls = nav + mode switch + date presets (one clean style) ── */
div[data-testid="stButtonGroup"]{display:flex;gap:6px;flex-wrap:wrap;}
div[data-testid="stButtonGroup"] button{
  border-radius:11px !important;border:1px solid var(--line) !important;
  background:var(--card) !important;color:var(--muted) !important;
  font-weight:700 !important;font-size:.85rem !important;
  padding:.44rem 1.05rem !important;transition:all .15s ease !important;
  box-shadow:none !important;
}
div[data-testid="stButtonGroup"] button:hover{
  border-color:#c7d2fe !important;color:#4f46e5 !important;background:#f7f8ff !important;
}
/* active state — scoped with the SAME descendant depth so it beats the base rule */
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]{
  background:linear-gradient(135deg,#4f46e5,#6366f1) !important;
  border-color:#4f46e5 !important;color:#fff !important;
  box-shadow:0 8px 18px rgba(79,70,229,.30) !important;
}
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]:hover{
  background:linear-gradient(135deg,#4338ca,#4f46e5) !important;color:#fff !important;
}

/* ── native action buttons (refresh ↻) ── */
[data-testid="stButton"] button{
  border-radius:11px !important;border:1px solid var(--line) !important;
  background:var(--card) !important;color:var(--muted) !important;
  font-weight:800 !important;font-size:1.05rem !important;
  box-shadow:0 1px 2px rgba(11,18,32,.04) !important;
  transition:all .15s ease !important;min-height:40px !important;
}
[data-testid="stButton"] button:hover{
  border-color:#4f46e5 !important;color:#4f46e5 !important;
  box-shadow:0 6px 16px rgba(79,70,229,.16) !important;transform:translateY(-1px);
}

/* ── CRITICAL: force Plotly charts LTR so axis tick labels are not clipped ── */
[data-testid="stPlotlyChart"], [data-testid="stPlotlyChart"] *,
.js-plotly-plot, .js-plotly-plot *, .plot-container, .plot-container *{
  direction:ltr !important;
}

/* ── info box ── */
.infobox{background:#f3f5ff;border:1px solid #e0e7ff;border-radius:16px;
  padding:1rem 1.2rem;font-size:.86rem;color:#3730a3;line-height:2;margin-bottom:1.1rem;
  direction:rtl;text-align:right;}
.infobox b{color:#1e1b4b;}

/* ── segment guide: header & rows share ONE grid so columns align ── */
.guide-tbl{direction:rtl;width:100%;}
.guide-head,.guide-row{
  display:grid;
  grid-template-columns:18px minmax(120px,150px) minmax(0,1fr) minmax(220px,300px);
  gap:14px;align-items:center;
}
.guide-head{
  padding:.45rem .5rem .55rem;border-bottom:2px solid #e9eaef;
  font-size:.73rem;font-weight:700;color:#9aa3b2;letter-spacing:.2px;
}
.guide-head span{text-align:right;}
.guide-row{padding:.7rem .5rem;border-bottom:1px solid #f3f4f7;}
.guide-row:last-child{border-bottom:none;}
.guide-row:hover{background:#fafbff;border-radius:10px;}
.guide-dot{width:13px;height:13px;border-radius:5px;}
.guide-name{font-weight:800;font-size:.88rem;color:#0b1220;text-align:right;}
.guide-mean{color:#6b7280;font-size:.81rem;line-height:1.65;text-align:right;}
.guide-act{color:#1e293b;font-size:.81rem;font-weight:600;line-height:1.65;text-align:right;
  unicode-bidi:plaintext;}

/* ── conversion funnel (HTML — stable, no reflow) ── */
.funnel{direction:rtl;padding:.45rem .15rem .2rem;}
.fn-stage{margin-bottom:.1rem;}
.fn-row{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;gap:10px;}
.fn-label{font-weight:800;font-size:.9rem;color:#0b1220;display:flex;align-items:center;gap:8px;}
.fn-dot{width:11px;height:11px;border-radius:4px;flex:none;}
.fn-vals{display:inline-flex;align-items:baseline;gap:8px;font-size:.78rem;
  color:#94a3b8;font-weight:700;white-space:nowrap;}
.fn-vals b{color:#0b1220;font-size:1.02rem;}
.fn-pct{color:#94a3b8;}
.fn-track{height:30px;background:#f1f2f6;border-radius:9px;overflow:hidden;}
.fn-fill{height:100%;border-radius:9px;min-width:6px;transition:width .4s ease;}
.fn-drop{display:flex;align-items:center;gap:7px;justify-content:center;
  font-size:.75rem;color:#94a3b8;font-weight:700;padding:7px 0;}
.fn-drop b{color:#4f46e5;font-size:.86rem;}
.fn-drop .ar{color:#cbd5e1;font-size:1rem;line-height:1;}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UI Helpers (pure numeric/date/stats helpers live in analytics_core.py)
# ═══════════════════════════════════════════════════════════════════════════════
def _safe_text(val, default: str = "—") -> str:
    if val is None or (isinstance(val, (float, np.floating)) and math.isnan(float(val))):
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    s = str(val)
    return s if s.strip() != "" else default


def kpi_html(icon, grad, shadow, value, label, trend, spark="") -> str:
    return (
        f'<div class="kpi"><div class="kpi-accent" style="background:{grad}"></div>'
        f'<div class="kpi-head">'
        f'<div class="kpi-ic" style="background:{grad};box-shadow:0 8px 18px {shadow}">{icon}</div>'
        f'{trend_html(trend)}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-lbl">{label}</div>'
        f'{spark}</div>'
    )


# order status → (label, fg, bg) — full lifecycle per Order::STATUS_* constants
STATUS = {
    "pending":                    ("در انتظار",         "#b45309", "#fef3c7"),
    "reserved":                   ("رزرو‌شده",          "#1d4ed8", "#dbeafe"),
    "processing":                 ("در حال آماده‌سازی",  "#6d28d9", "#ede9fe"),
    "awaiting_weight_correction": ("در انتظار اصلاح وزن", "#a16207", "#fef9c3"),
    "shipped":                    ("در حال حمل",        "#0d9488", "#ccfbf1"),
    "partially_delivered":        ("تحویل جزئی",         "#0891b2", "#cffafe"),
    "delivered":                  ("تحویل‌شده",         "#15803d", "#dcfce7"),
    "returned_to_origin":         ("عودت به مبدأ",       "#9f1239", "#ffe4e6"),
    "cancelled":                  ("لغو‌شده",           "#be123c", "#ffe4e6"),
}

# RFM segment → Persian (per CustomerStat::SEGMENT_* constants)
SEGMENT_FA = {
    "champion":    "قهرمانان",
    "loyal":       "وفادار",
    "potential":   "مستعد وفاداری",
    "at_risk":     "در معرض ریزش",
    "hibernating": "خواب‌رفته",
    "lost":        "ازدست‌رفته",
    "new":         "تازه‌وارد",
}

# «فروش موفق» — باید با CalculateCustomerRfm::statsQuery() یکی بماند.
# `completed` در بازطراحی حذف شد و `partially_delivered` اضافه؛ این ثابت در شش
# کوئریِ درآمد/KPI/RFM درون‌ریزی می‌شود، پس واگراییِ آن با بک‌اند یعنی عددهای
# بی‌صدا غلط، نه خطا.
# عمداً آینه‌ی CalculateCustomerRfm::statsQuery است، نه payment_status — فقط همراهِ بک‌اند عوضش کن.
SUCCESS_SQL = "('delivered','partially_delivered','shipped')"


def status_pill(s) -> str:
    lbl, fg, bg = STATUS.get(s, (escape_html(_safe_text(s)), "#475569", "#f1f5f9"))
    return f'<span class="pill" style="color:{fg};background:{bg}">{lbl}</span>'


def unit_of(vmax):
    """واحد خوانا برای محور عمودی مبالغ (تومان)."""
    v = to_float(vmax, default=0.0)
    if v >= 1e9:
        return 1e9, "میلیارد تومان"
    if v >= 1e6:
        return 1e6, "میلیون تومان"
    if v >= 1e3:
        return 1e3, "هزار تومان"
    return 1, "تومان"


def fa_axis(fig, vmax, axis="y", allow_neg=False):
    """محور عددی را با ارقام فارسیِ خوانا برچسب‌گذاری می‌کند (ضد بریدگی)."""
    ticks = nice_ticks(vmax, allow_neg=allow_neg)
    step = abs(ticks[1] - ticks[0]) if len(ticks) >= 2 else 0.0
    txt = [format_tick(t, step) for t in ticks]
    if axis == "y":
        fig.update_yaxes(tickmode="array", tickvals=ticks, ticktext=txt)
    else:
        fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=txt)
    return fig


def style_fig(fig, h=240, legend=False, lm=60, bm=48, tm=16):
    # حاشیهٔ صریح: automargin با فونت سفارشی + RTL برچسب محور را می‌بُرد
    # (lm = حاشیهٔ چپ برای محور عمودی؛ برای نمودار میله‌ای افقی بزرگ‌تر می‌شود)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#6b7280", size=12),
        margin=dict(l=lm, r=18, t=tm, b=bm), height=h, showlegend=legend,
        hoverlabel=dict(bgcolor="#0b1220", font=dict(color="#fff", family=FONT), bordercolor="#0b1220"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#6b7280", size=11)),
    )
    fig.update_xaxes(automargin=False, gridcolor="#f1f2f6", linecolor="#e9eaef",
                     zeroline=False, tickfont=dict(family=FONT, size=11))
    fig.update_yaxes(automargin=False, gridcolor="#f1f2f6", linecolor="#e9eaef",
                     zeroline=False, tickfont=dict(family=FONT, size=11))
    return fig


def card_title(title, sub=""):
    st.markdown(
        f'<div class="card-h"><span class="card-t">{title}</span>'
        f'<span class="card-s">{sub}</span></div>',
        unsafe_allow_html=True,
    )


def empty_state(msg, icon="📭"):
    """حالت خالیِ برندشده و یکدست — جایگزین st.info/st.warningِ خام برای «داده‌ای نیست»."""
    st.markdown(
        '<div style="text-align:center;padding:2rem 1rem 2.2rem">'
        f'<div style="font-size:2.1rem;line-height:1;opacity:.5;margin-bottom:.55rem">{icon}</div>'
        '<div style="font-size:.85rem;font-weight:600;color:#9aa3b2;direction:rtl;'
        f'line-height:1.9;max-width:32rem;margin:0 auto">{msg}</div></div>',
        unsafe_allow_html=True,
    )


def funnel_html(stages) -> str:
    """قیف تبدیل به‌صورت HTML: هر مرحله یک ردیف کامل با عدد و درصد همیشه‌نمایان.
    stages = [(label, value, color), ...] — مرحله اول = ۱۰۰٪ مبنا."""
    total = stages[0][1] or 1
    mx = max((v for _, v, _ in stages), default=1) or 1
    out = ['<div class="funnel">']
    for i, (label, val, color) in enumerate(stages):
        pct_total = val / total * 100
        width = max(val / mx * 100, 4)        # کف ۴٪ تا میلهٔ کوچک هم دیده شود
        out.append(
            f'<div class="fn-stage"><div class="fn-row">'
            f'<span class="fn-label"><span class="fn-dot" style="background:{color}"></span>{label}</span>'
            f'<span class="fn-vals"><b>{fa(val)}</b>'
            f'<span class="fn-pct">{fa(round(pct_total, 1))}٪ از کل</span></span>'
            f'</div><div class="fn-track">'
            f'<div class="fn-fill" style="width:{width:.1f}%;background:{color}"></div>'
            f'</div></div>'
        )
        if i < len(stages) - 1:
            nxt = stages[i + 1][1]
            conv = nxt / val * 100 if val else 0
            out.append(
                f'<div class="fn-drop"><span class="ar">▼</span>'
                f'نرخ تبدیل به مرحلهٔ بعد: <b>{fa(round(conv, 1))}٪</b></div>'
            )
    out.append("</div>")
    return "".join(out)


PAL = ["#4f46e5", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899", "#14b8a6"]
PLOT_CFG = {"displayModeBar": False}


# ═══════════════════════════════════════════════════════════════════════════════
# Database
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_engine():
    cfg = st.secrets["db"]
    url = build_db_url(cfg)
    connect_args: dict = {
        "connect_timeout": 8,
        "read_timeout": 20,
        "write_timeout": 20,
        "init_command": "SET SESSION TRANSACTION READ ONLY",
    }
    ssl_cfg = cfg.get("ssl")
    ssl_ca = cfg.get("ssl_ca")
    if ssl_cfg:
        if hasattr(ssl_cfg, "items"):
            connect_args["ssl"] = dict(ssl_cfg)
        elif isinstance(ssl_cfg, str):
            connect_args["ssl"] = {"ca": ssl_cfg}
        elif ssl_cfg is True:
            connect_args["ssl"] = {"check_hostname": True}
    elif ssl_ca:
        connect_args["ssl"] = {"ca": str(ssl_ca)}
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args=connect_args,
    )


def query(sql: str, params: dict | None = None) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


# ── Tolerant data loading ────────────────────────────────────────────────────
# پاسخ هر لودر «داده واقعی» تا CACHE_TTL ثانیه کش می‌شود و خطاهای غیرمرگبار
# همراه داده به‌صورت (data, errors) برگردانده می‌شوند — هیچ لیست سراسری‌ای
# بین نشست‌ها به اشتراک گذاشته نمی‌شود و کش شدن بنر تشخیصی را مخفی نمی‌کند.
CACHE_TTL = 300


def _record_error(errors: list[tuple[str, str]], where: str, exc: Exception) -> None:
    """لاگ کامل سمت سرور و ثبت خلاصه‌ی امن برای بنر تشخیصی مرورگر."""
    logger.warning("Analytics query failed in %s", where, exc_info=exc)
    errors.append((where, sanitize_error(exc)))


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def data_freshness() -> tuple[pd.Timestamp | None, list[tuple[str, str]]]:
    """زمان آخرین سفارش در دیتابیس — نشان می‌دهد این اعداد تا چه لحظه‌ای به‌روزند."""
    errors: list[tuple[str, str]] = []
    try:
        ts = query("SELECT MAX(created_at) AS m FROM orders").iloc[0, 0]
        # ستون UTC است؛ چیپ ساعتِ تهران را نشان می‌دهد.
        val = pd.Timestamp(ts) + TEHRAN_DELTA if ts is not None and pd.notna(ts) else None
        return val, errors
    except Exception as exc:
        _record_error(errors, "هدر · تازگی داده", exc)
        return None, errors


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO data
# ═══════════════════════════════════════════════════════════════════════════════
PRODUCTS = [
    "میلگرد آجدار A3", "میلگرد ساده A1", "تیرآهن IPE", "نبشی فولادی",
    "ورق گالوانیزه", "آجر سفال", "آجر نسوز", "سیمان پرتلند",
    "پروفیل صنعتی", "ناودانی", "قوطی مربع", "سنگ‌دانه شکسته",
]


def _rng(seed):
    return np.random.default_rng(seed)


def demo_dashboard(start: date, end: date) -> dict:
    days = pd.date_range(start, end)
    n = len(days)
    r = _rng(7)

    trend = np.linspace(0.82, 1.3, n)
    weekly = 1 + 0.17 * np.sin(np.arange(n) * 2 * np.pi / 7)
    noise = r.normal(1, 0.1, n)
    rev_rial = (560_000_000 * trend * weekly * noise).clip(min=40_000_000)
    ord_daily = (rev_rial / r.normal(8_500_000, 6e5, n)).round().clip(min=1)
    rev_series = pd.DataFrame({"d": days, "total": rev_rial.round(), "orders": ord_daily})

    total_rev = int(rev_rial.sum())
    total_orders = int(ord_daily.sum())

    customers, churned = 1247, 318
    active = customers - churned

    kpis = {
        "revenue":    (total_rev, 12.4),
        "orders":     (total_orders, 8.1),
        "customers":  (customers, 5.7),
        "active":     (active, 6.9),
        "churned":    (churned, -3.2),
        "churn_rate": (round(churned / customers * 100, 1), -1.4),
    }

    funnel = {"searches": 12480, "carts": 3420, "orders": 905}

    rfm = pd.DataFrame({
        "segment": [
            "قهرمانان", "وفادار", "مستعد وفاداری", "تازه‌وارد",
            "در معرض ریزش", "خواب‌رفته", "ازدست‌رفته",
        ],
        "count": [168, 251, 134, 62, 173, 141, 318],
    })

    tp = _rng(3)
    top = pd.DataFrame({
        "محصول": PRODUCTS[:6],
        "وزن": tp.integers(420, 1850, 6) * 1000,          # کیلوگرم، مثل order_items.weight
    }).sort_values("وزن", ascending=False).reset_index(drop=True)

    # فقط وضعیت‌های زنده‌ی `Order::STATUS_*` — `completed` و `pending` در
    # بازطراحی حذف شدند (مهاجرت remap_deleted_order_statuses).
    order_status = pd.DataFrame({
        "status": ["delivered", "shipped", "processing", "partially_delivered",
                   "reserved", "awaiting_weight_correction", "returned_to_origin", "cancelled"],
        "count":  [905, 142, 88, 37, 64, 21, 9, 51],
    })

    wd = _rng(5)
    wmul = np.array([1.05, 0.98, 1.08, 1.12, 1.18, 0.72, 0.46]) * wd.normal(1, 0.04, 7)
    weekday = pd.DataFrame({"day": WEEK, "total": (total_rev / 7 * wmul).round()})

    ro = _rng(11)
    statuses = ["delivered", "shipped", "processing", "reserved", "partially_delivered", "cancelled"]
    recent = pd.DataFrame({
        "id": [f"#{m}" for m in range(10472, 10462, -1)],
        "amount": (ro.integers(3, 55, 10) * 1_000_000),
        "status": ro.choice(statuses, 10, p=[.40, .16, .12, .1, .13, .09]),
        "date": [j_label(end - timedelta(days=int(i)), "date") for i in range(10)],
        "customer": [f"۰۹{fa(ro.integers(100000000, 399999999), sep=False)}" for _ in range(10)],
    })

    return {
        "kpis": kpis, "revenue_series": rev_series, "funnel": funnel, "rfm": rfm,
        "top_products": top, "order_status": order_status, "weekday": weekday,
        "recent": recent, "avg_clv": 184_000_000, "avg_orders": 4.7,
        "aov": int(total_rev / max(total_orders, 1)),
        "conversion": round(funnel["orders"] / funnel["searches"] * 100, 1),
    }


def demo_inventory() -> pd.DataFrame:
    r = _rng(21)
    pri = ["critical", "critical", "high", "high", "high", "normal",
           "normal", "normal", "low", "low", "normal", "high"]
    reasons = {"critical": "اتمام موجودی طی ۲ روز", "high": "موجودی پایین",
               "normal": "روند عادی", "low": "موجودی کافی"}
    df = pd.DataFrame({
        "محصول": PRODUCTS,
        "واریانت": [f"سایز {s}" for s in r.choice([12, 14, 16, 18, 20, 22], 12)],
        "SKU": [f"EZ-{1000 + i}" for i in range(12)],
        "موجودی_فعلی": r.integers(5, 320, 12),
        "سرعت_فروش": r.integers(3, 45, 12),
        "تقاضای_۷_روز": r.integers(20, 260, 12),
        "پیشنهاد_شارژ": r.integers(50, 500, 12),
        "priority": pri,
        "وضعیت": [reasons[p] for p in pri],
    })
    order = {"critical": 0, "high": 1, "normal": 2, "low": 3}
    return df.sort_values(by="priority", key=lambda c: c.map(order)).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# REAL data
# ═══════════════════════════════════════════════════════════════════════════════
def _rev_orders(start: str, end: str) -> tuple[int, int]:
    df = query(f"""
        SELECT COALESCE(SUM(final_amount),0) AS rev, COUNT(*) AS cnt
        FROM orders WHERE status IN {SUCCESS_SQL} AND DATE({teh('created_at')}) BETWEEN :s AND :e
    """, {"s": start, "e": end})
    return to_int(df.iloc[0]["rev"]), to_int(df.iloc[0]["cnt"])


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_dashboard(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    s, e = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    try:
        rev, orders = _rev_orders(s, e)
    except Exception as exc:
        _record_error(errors, "داشبورد · درآمد و سفارش‌ها", exc)
        rev, orders = 0, 0

    span = (end - start).days + 1
    ps = (start - timedelta(days=span)).strftime("%Y-%m-%d")
    pe = (start - timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        prev_rev, prev_orders = _rev_orders(ps, pe)
    except Exception as exc:
        _record_error(errors, "داشبورد · مقایسه دوره قبل", exc)
        prev_rev, prev_orders = 0, 0

    c_total = c_churn = c_active = 0
    avg_clv = 0
    avg_orders = churn_rate = 0.0
    try:
        cust = query("""
            SELECT COUNT(*) AS total, ROUND(AVG(monetary_total)) AS avg_clv,
                   ROUND(AVG(frequency_count),2) AS avg_orders,
                   SUM(segment='lost' OR recency_days>180) AS churned
            FROM customer_stats
        """)
        if not cust.empty and to_int(cust.iloc[0]["total"]) > 0:
            cr = cust.iloc[0]
            c_total = to_int(cr["total"])
            c_churn = to_int(cr["churned"])
            c_active = c_total - c_churn
            avg_clv = to_int(cr["avg_clv"])
            avg_orders = to_float(cr["avg_orders"])
            churn_rate = round(c_churn / c_total * 100, 1) if c_total else 0.0
    except Exception as exc:
        _record_error(errors, "داشبورد · آمار مشتریان", exc)

    try:
        rev_series = query(f"""
            SELECT DATE({teh('created_at')}) AS d, SUM(final_amount) AS total, COUNT(*) AS orders
            FROM orders WHERE status IN {SUCCESS_SQL} AND DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY d ORDER BY d
        """, {"s": s, "e": e})
        if not rev_series.empty:
            rev_series["total"] = to_float_series(rev_series["total"])
            rev_series["orders"] = to_float_series(rev_series["orders"])
    except Exception as exc:
        _record_error(errors, "داشبورد · روند فروش", exc)
        rev_series = pd.DataFrame(columns=["d", "total", "orders"])

    wvals = [0.0] * 7
    try:
        wk = query(f"""
            SELECT DAYOFWEEK({teh('created_at')}) AS dow, SUM(final_amount) AS total
            FROM orders WHERE status IN {SUCCESS_SQL} AND DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY dow
        """, {"s": s, "e": e})
        for _, row in wk.iterrows():
            dow = to_int(row["dow"], default=-1)
            if dow in DOW2IDX:
                wvals[DOW2IDX[dow]] = to_float(row["total"])
    except Exception as exc:
        _record_error(errors, "داشبورد · فروش روز هفته", exc)
    weekday = pd.DataFrame({"day": WEEK, "total": wvals})

    # هر سه مرحله روی پنجره‌ی نگه‌داریِ جستجو؛ وگرنه نرخِ تبدیل جستجوی بریده را با
    # سبد/سفارشِ کاملِ بازه تقسیم می‌کرد. سبدِ مهمان با session_id شمرده می‌شود و
    # سفارشِ لغوشده خرید نیست — همان تعریفِ تبِ «رفتار».
    search_since = None
    try:
        fs, fe, _clip = search_window(start, end)
        _fp = {"s": fs.strftime("%Y-%m-%d"), "e": fe.strftime("%Y-%m-%d")}
        sr = query(f"SELECT COUNT(*) n FROM searches WHERE DATE({teh('created_at')}) BETWEEN :s AND :e", _fp).iloc[0, 0]
        ca = query(f"SELECT COUNT(DISTINCT COALESCE(user_id,session_id)) n FROM cart_events WHERE action_type='add' AND DATE({teh('created_at')}) BETWEEN :s AND :e", _fp).iloc[0, 0]
        oo = query(f"SELECT COUNT(DISTINCT placer_user_id) n FROM orders WHERE status <> 'cancelled' AND DATE({teh('created_at')}) BETWEEN :s AND :e", _fp).iloc[0, 0]
        funnel = {"searches": to_int(sr), "carts": to_int(ca), "orders": to_int(oo)}
        search_since = fs if _clip else None
    except Exception as exc:
        _record_error(errors, "داشبورد · قیف فروش", exc)
        funnel = {"searches": 0, "carts": 0, "orders": 0}

    try:
        rfm = query("SELECT segment, COUNT(*) AS count FROM customer_stats GROUP BY segment ORDER BY count DESC")
        if not rfm.empty:
            rfm["segment"] = rfm["segment"].map(lambda x: SEGMENT_FA.get(x, str(x)))
            rfm["count"] = to_float_series(rfm["count"])
    except Exception as exc:
        _record_error(errors, "داشبورد · سگمنت RFM", exc)
        rfm = pd.DataFrame(columns=["segment", "count"])

    # وزن (کیلوگرم) نه quantity: واحدِ quantity در هر سطر فرق دارد و جمعش بی‌معناست.
    # LEFT JOIN چون product_variant_id حالا nullable است؛ نامِ snapshotِ سطر فالبک است.
    try:
        top = query(f"""
            SELECT COALESCE(p.name, oi.product_name) AS محصول, COALESCE(SUM(oi.weight),0) AS وزن
            FROM order_items oi
            JOIN orders o               ON oi.order_id = o.id
            LEFT JOIN product_variants pv ON oi.product_variant_id = pv.id
            LEFT JOIN products p          ON pv.product_id = p.id
            WHERE o.status IN {SUCCESS_SQL}
            GROUP BY محصول ORDER BY وزن DESC LIMIT 6
        """)
        if not top.empty:
            top["وزن"] = to_float_series(top["وزن"])
    except Exception as exc:
        _record_error(errors, "داشبورد · محصولات پرفروش", exc)
        top = pd.DataFrame(columns=["محصول", "وزن"])

    try:
        order_status = query("SELECT status, COUNT(*) AS count FROM orders GROUP BY status ORDER BY count DESC")
        if not order_status.empty:
            order_status["count"] = to_float_series(order_status["count"])
    except Exception as exc:
        _record_error(errors, "داشبورد · وضعیت سفارش‌ها", exc)
        order_status = pd.DataFrame(columns=["status", "count"])

    try:
        recent = query("""
            SELECT COALESCE(o.order_number, CONCAT('#', o.id)) AS id,
                   o.final_amount AS amount, o.status, o.created_at,
                   COALESCE(u.mobile,'—') AS customer
            FROM orders o LEFT JOIN users u ON o.placer_user_id=u.id
            ORDER BY o.created_at DESC, o.id DESC LIMIT 10
        """)
        # تاریخِ شمسیِ روزِ تهران (ستون UTC است)
        recent["date"] = [
            j_label((pd.Timestamp(t) + TEHRAN_DELTA).date(), "date") if pd.notna(t) else "—"
            for t in recent["created_at"]
        ]
        recent["amount"] = to_float_series(recent["amount"])
        recent = recent[["id", "amount", "status", "date", "customer"]]
    except Exception as exc:
        _record_error(errors, "داشبورد · سفارش‌های اخیر", exc)
        recent = pd.DataFrame(columns=["id", "amount", "status", "date", "customer"])

    data = {
        "kpis": {
            "revenue":    (rev, pct(rev, prev_rev)),
            "orders":     (orders, pct(orders, prev_orders)),
            "customers":  (c_total, None),
            "active":     (c_active, None),
            "churned":    (c_churn, None),
            "churn_rate": (churn_rate, None),
        },
        "revenue_series": rev_series, "funnel": funnel, "rfm": rfm,
        "top_products": top, "order_status": order_status, "weekday": weekday,
        "recent": recent, "avg_clv": avg_clv, "avg_orders": avg_orders,
        "aov": int(rev / orders) if orders else 0,
        "conversion": round(funnel["orders"] / funnel["searches"] * 100, 1) if funnel["searches"] else 0.0,
        "search_since": search_since,
    }
    return data, errors


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_inventory() -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    cols = [
        "محصول", "واریانت", "SKU", "موجودی_فعلی", "سرعت_فروش",
        "تقاضای_۷_روز", "پیشنهاد_شارژ", "priority", "وضعیت",
    ]
    try:
        df = query("""
            SELECT p.name AS محصول, pv.name AS واریانت, pv.sku AS SKU,
                   ip.current_stock AS موجودی_فعلی, ip.sales_velocity_30d AS سرعت_فروش,
                   ROUND(ip.predicted_demand_next_7d) AS تقاضای_۷_روز,
                   ip.recommended_restock_amount AS پیشنهاد_شارژ,
                   ip.priority AS priority, ip.reason AS وضعیت
            FROM inventory_predictions ip
            JOIN product_variants pv ON ip.product_variant_id=pv.id
            JOIN products p ON pv.product_id=p.id
            WHERE ip.calculated_at=(SELECT MAX(calculated_at) FROM inventory_predictions)
            ORDER BY FIELD(ip.priority,'critical','high','normal','low'),
                     ip.predicted_demand_next_7d DESC
        """)
        if not df.empty:
            for col in ("موجودی_فعلی", "سرعت_فروش", "تقاضای_۷_روز", "پیشنهاد_شارژ"):
                df[col] = to_float_series(df[col])
        return df, errors
    except Exception as exc:
        _record_error(errors, "موجودی انبار · پیش‌بینی", exc)
        return pd.DataFrame(columns=cols), errors


# ═══════════════════════════════════════════════════════════════════════════════
# Behavior & Search — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
def demo_behavior(start: date, end: date) -> dict:
    r = _rng(31)
    qs = ["میلگرد ۱۴", "سیمان پاکتی", "تیرآهن ۱۸", "آجر سفال", "ورق سیاه",
          "میلگرد ۱۶", "نبشی ۵", "پروفیل ۴۰", "ناودانی ۱۰", "سیمان فله"]
    top = pd.DataFrame({"q": qs, "count": sorted(r.integers(140, 1450, 10), reverse=True)})
    zq = ["لوله مانیسمان", "شیرآلات بهداشتی", "کاشی دیواری", "گچ سفیدکاری",
          "رنگ نسوز", "عایق رطوبتی", "موزاییک حیاطی"]
    zero = pd.DataFrame({"q": zq, "count": sorted(r.integers(30, 280, 7), reverse=True)})
    days = pd.date_range(start, end)
    trend = pd.DataFrame({"d": days, "count": r.normal(430, 70, len(days)).clip(min=60).round()})
    return {
        "searches_total": int(trend["count"].sum()),
        "zero_rate": 14.2, "abandon_rate": 68.5, "view_purchase": 4.8,
        "top": top, "zero": zero, "trend": trend,
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_behavior(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    s, e = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    p = {"s": s, "e": e}
    # آمارِ جستجو فقط روی پنجره‌ی نگه‌داری؛ سبد/سفارش/بازدید کلِ بازه را می‌گیرند.
    fs, _, clipped = search_window(start, end)
    sp = {"s": fs.strftime("%Y-%m-%d"), "e": e}

    def scalar(sql, params, default=0):
        try:
            return to_int(query(sql, params).iloc[0, 0], default=default)
        except Exception as exc:
            _record_error(errors, "رفتار · شمارنده‌ها", exc)
            return default

    total = scalar(f"SELECT COUNT(*) FROM searches WHERE DATE({teh('created_at')}) BETWEEN :s AND :e", sp)
    zero_n = scalar(f"SELECT COUNT(*) FROM searches WHERE results_count=0 AND DATE({teh('created_at')}) BETWEEN :s AND :e", sp)
    carts = scalar(f"SELECT COUNT(DISTINCT COALESCE(user_id,session_id)) FROM cart_events WHERE action_type='add' AND DATE({teh('created_at')}) BETWEEN :s AND :e", p)
    buyers = scalar(f"SELECT COUNT(DISTINCT placer_user_id) FROM orders WHERE status <> 'cancelled' AND DATE({teh('created_at')}) BETWEEN :s AND :e", p)
    # خامِ `product_views` پس از ۹۰ روز پاک می‌شود و `product_view_daily` ماندگار است؛
    # روزهایی که هنوز rollup نشده‌اند (دست‌کم امروز) از خام اضافه می‌شوند. `view_date`
    # همان DATE(viewed_at) به UTC است (RollupProductViewsJob)، پس اینجا روزِ تهران ممکن نیست.
    views = scalar("""
        SELECT (SELECT COALESCE(SUM(views),0) FROM product_view_daily WHERE view_date BETWEEN :s AND :e)
             + (SELECT COUNT(*) FROM product_views
                 WHERE DATE(viewed_at) BETWEEN :s AND :e
                   AND DATE(viewed_at) > COALESCE((SELECT MAX(view_date) FROM product_view_daily), '1000-01-01'))
    """, p)

    try:
        top = query(f"SELECT query AS q, COUNT(*) AS count FROM searches WHERE DATE({teh('created_at')}) BETWEEN :s AND :e GROUP BY query ORDER BY count DESC LIMIT 10", sp)
        if not top.empty:
            top["count"] = to_float_series(top["count"])
    except Exception as exc:
        _record_error(errors, "رفتار · پرتکرارترین جستجوها", exc)
        top = pd.DataFrame(columns=["q", "count"])
    try:
        zero = query(f"SELECT query AS q, COUNT(*) AS count FROM searches WHERE results_count=0 AND DATE({teh('created_at')}) BETWEEN :s AND :e GROUP BY query ORDER BY count DESC LIMIT 8", sp)
        if not zero.empty:
            zero["count"] = to_float_series(zero["count"])
    except Exception as exc:
        _record_error(errors, "رفتار · جستجوهای بدون‌نتیجه", exc)
        zero = pd.DataFrame(columns=["q", "count"])
    try:
        trend = query(f"SELECT DATE({teh('created_at')}) AS d, COUNT(*) AS count FROM searches WHERE DATE({teh('created_at')}) BETWEEN :s AND :e GROUP BY d ORDER BY d", sp)
        if not trend.empty:
            trend["count"] = to_float_series(trend["count"])
    except Exception as exc:
        _record_error(errors, "رفتار · روند جستجو", exc)
        trend = pd.DataFrame(columns=["d", "count"])

    data = {
        "searches_total": total,
        "zero_rate": round(zero_n / total * 100, 1) if total else 0.0,
        "abandon_rate": round((1 - buyers / carts) * 100, 1) if carts else 0.0,
        "view_purchase": round(buyers / views * 100, 1) if views else 0.0,
        "top": top, "zero": zero, "trend": trend,
        "search_since": fs if clipped else None,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Cohort Retention — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
def demo_cohort():
    cohorts = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور"]
    sizes = [320, 285, 410, 360, 300, 250]
    n = len(cohorts)
    r = _rng(41)
    z = []
    for i in range(n):
        avail = n - i
        row = []
        for j in range(n):
            if j == 0:
                row.append(100.0)
            elif j < avail:
                row.append(round(100 * (0.5 ** (j * 0.55)) * r.normal(1, 0.05), 1))
            else:
                row.append(None)
        z.append(row)
    cols = [f"ماه {fa(j, sep=False)}" for j in range(n)]
    return pd.DataFrame(z, index=cohorts, columns=cols), sizes


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_cohort() -> tuple[pd.DataFrame, list[int], list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    try:
        df = query(f"""
            WITH firstp AS (
              SELECT placer_user_id uid, DATE_FORMAT(MIN({teh('created_at')}),'%Y-%m') cohort
              FROM orders WHERE status IN {SUCCESS_SQL} GROUP BY placer_user_id
            ),
            acts AS (
              SELECT placer_user_id uid, DATE_FORMAT({teh('created_at')},'%Y-%m') m
              FROM orders WHERE status IN {SUCCESS_SQL}
              GROUP BY placer_user_id, DATE_FORMAT({teh('created_at')},'%Y-%m')
            )
            SELECT f.cohort AS cohort,
                   PERIOD_DIFF(CAST(REPLACE(a.m,'-','') AS UNSIGNED),
                               CAST(REPLACE(f.cohort,'-','') AS UNSIGNED)) AS midx,
                   COUNT(DISTINCT a.uid) AS users
            FROM firstp f JOIN acts a ON f.uid = a.uid
            GROUP BY f.cohort, midx ORDER BY f.cohort, midx
        """)
    except Exception as exc:
        _record_error(errors, "نگه‌داشت · ماتریس کوهورت", exc)
        return pd.DataFrame(), [], errors
    ret, sizes = compute_cohort_matrix(df)
    return ret, sizes, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Financial — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
# کلیدها باید دقیقاً `WalletTransaction::TYPE_*` باشند. نسخه‌ی قبلی نام‌های
# اختراعی داشت (`withdrawal`, `payment`, `refund`, `hold`, `fee`) که هیچ‌کدام در
# دیتابیس وجود ندارند — پس KPI «برداشت» همیشه صفر بود و نمودار ترکیب تراکنش‌ها
# برچسبِ خامِ انگلیسی نشان می‌داد، بی‌آنکه خطایی بدهد.
_TX_TYPES = {
    "deposit":      ("واریز",              "#10b981", "#dcfce7"),
    "withdraw":     ("برداشت",             "#ef4444", "#ffe4e6"),
    "fee_hold":     ("توقیف بابت کارمزد",  "#f59e0b", "#fef3c7"),
    "fee_release":  ("آزادسازی کارمزد",    "#8b5cf6", "#ede9fe"),
    "hold_release": ("آزادسازی وجه امانی", "#06b6d4", "#cffafe"),
}

# فقط این دو نوع، جابه‌جاییِ **نقدِ واقعی** کیف‌پول‌اند. بقیه انتقال بین
# `balance` و `balance_hold` همان کاربرند و در جریان نقدی نباید شمرده شوند.
_CASH_TYPES = ("deposit", "withdraw")

# «پولِ واقعی» = پایان‌یافته و بدونِ `meta.code`. هر پرداختِ سفارش ردیف‌های دفترِ داخلی
# (WO → WSSG → WS …، `WalletTransactionEngine`) با `meta.code` می‌نویسد که جابه‌جایی بین
# کیف‌پول‌هاست، نه ورود/خروجِ پول؛ درخواستِ برداشتِ بانکی هم تا تسویه `pending` است و
# ممکن است `rejected` شود.
_CASH_WHERE = "status = 'confirmed' AND JSON_EXTRACT(meta,'$.code') IS NULL"

# نمودارِ ترکیب همان فیلترِ دفتر را دارد ولی `hold` را هم می‌پذیرد: `fee_hold` همیشه با
# وضعیتِ `hold` نوشته می‌شود و با `confirmed` تنها، کلِ آن برش ناپدید می‌شد.
_TX_MIX_WHERE = "status IN ('confirmed','hold') AND JSON_EXTRACT(meta,'$.code') IS NULL"


def system_wallet_user_ids() -> dict:
    """صاحبانِ کیف‌پول‌های سیستمی — آینه‌ی `config/financial.php` بک‌اند.
    `system_user_id` (env FINANCIAL_SYSTEM_USER_ID، پیش‌فرض ۱) صاحبِ WSSG و `vat_user_id`
    (env FINANCIAL_VAT_USER_ID، پیش‌فرض همان system) صاحبِ WVAT. مقدارِ هر محیط را در
    secrets.toml زیر [financial] بگذار؛ این اعداد فقط پیش‌فرض‌های خودِ بک‌اندند."""
    cfg = st.secrets.get("financial", {})
    sys_id = int(cfg.get("system_user_id", 1))
    return {"sys": sys_id, "vat": int(cfg.get("vat_user_id", sys_id))}


def demo_financial(start: date, end: date) -> dict:
    r = _rng(61)
    days = pd.date_range(start, end)
    n = len(days)
    trend = np.linspace(0.85, 1.35, n)
    daily_rev = (r.normal(600_000_000, 90_000_000, n) * trend).clip(min=80_000_000).round()
    daily_ord = (daily_rev / r.normal(85_000_000, 5e6, n)).round().clip(min=1).astype(int)
    rev_df = jalali_months(pd.DataFrame({"d": days, "revenue": daily_rev, "orders": daily_ord}))
    types = list(_TX_TYPES)
    tx_cnt = r.integers(120, 800, len(types))
    tx_vol = r.integers(5_000_000_000, 85_000_000_000, len(types))
    tx_df = pd.DataFrame({"type": types, "count": tx_cnt, "volume": tx_vol})
    dep = r.normal(900_000_000, 220_000_000, n).clip(min=0)
    wd = r.normal(640_000_000, 180_000_000, n).clip(min=0)
    wallet_trend = pd.DataFrame({"d": days, "net": (dep - wd).round()})
    return {
        "kpis": {
            "total_rev":     int(rev_df["revenue"].sum()),
            "total_dep":     int(dep.sum()),
            "total_with":    int(wd.sum()),
            "wallet_bal":    24_800_000_000,
            "wallet_hold":   6_150_000_000,
        },
        "monthly": rev_df,
        "tx_types": tx_df,
        "wallet_trend": wallet_trend,
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_financial(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    s, e = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    try:
        # جمعِ روزانه (روزِ تهران) و گروه‌بندیِ شمسی در pandas. ستون‌ها باید دقیقاً
        # month/revenue/orders بمانند: جدولِ خروجی سه نامِ ستون می‌گذارد و ستونِ اضافه‌ی
        # قبلی (`mon`) آنجا ValueError می‌داد.
        monthly = jalali_months(query(f"""
            SELECT DATE({teh('created_at')}) AS d,
                   SUM(final_amount) AS revenue,
                   COUNT(*) AS orders
            FROM orders WHERE status IN {SUCCESS_SQL}
              AND DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY d ORDER BY d
        """, {"s": s, "e": e}))
    except Exception as exc:
        _record_error(errors, "مالی · درآمد ماهانه", exc)
        monthly = pd.DataFrame(columns=["month", "revenue", "orders"])

    try:
        tx = query(f"""
            SELECT type, COUNT(*) AS count, COALESCE(SUM(ABS(amount)),0) AS volume
            FROM wallet_transactions
            WHERE {_TX_MIX_WHERE}
            GROUP BY type ORDER BY volume DESC
        """)
        if not tx.empty:
            tx["count"] = to_float_series(tx["count"])
            tx["volume"] = to_float_series(tx["volume"])
    except Exception as exc:
        _record_error(errors, "مالی · ترکیب تراکنش‌ها", exc)
        tx = pd.DataFrame(columns=["type", "count", "volume"])

    # جریان نقدیِ **خالصِ روزانه**، نه «موجودی».
    _cash = "'" + "','".join(_CASH_TYPES) + "'"
    try:
        wt = query(f"""
            SELECT DATE({teh('created_at')}) AS d,
                   COALESCE(SUM(CASE WHEN type='deposit'  THEN ABS(amount) ELSE 0 END),0) AS dep,
                   COALESCE(SUM(CASE WHEN type='withdraw' THEN ABS(amount) ELSE 0 END),0) AS wd
            FROM wallet_transactions
            WHERE type IN ({_cash}) AND {_CASH_WHERE} AND DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY d ORDER BY d
        """, {"s": s, "e": e})
        if not wt.empty:
            wt["net"] = to_float_series(wt["dep"]) - to_float_series(wt["wd"])
            wallet_trend = wt[["d", "net"]]
        else:
            wallet_trend = pd.DataFrame(columns=["d", "net"])
    except Exception as exc:
        _record_error(errors, "مالی · جریان نقدی کیف‌پول", exc)
        wallet_trend = pd.DataFrame(columns=["d", "net"])

    def cash_sum(kind):
        """جمع واریز/برداشت در همان بازه‌ی فیلتر."""
        try:
            return to_int(query(
                "SELECT COALESCE(SUM(ABS(amount)),0) v FROM wallet_transactions "
                f"WHERE type = :t AND {_CASH_WHERE} AND DATE({teh('created_at')}) BETWEEN :s AND :e",
                {"t": kind, "s": s, "e": e},
            ).iloc[0, 0])
        except Exception as exc:
            _record_error(errors, f"مالی · جمع تراکنش ({kind})", exc)
            return 0

    try:
        _w = query(
            "SELECT COALESCE(SUM(CASE WHEN user_id NOT IN (:sys, :vat) THEN balance ELSE 0 END),0) b, "
            "COALESCE(SUM(balance_hold),0) h FROM wallets",
            system_wallet_user_ids(),
        )
        wallet_bal, wallet_hold = to_int(_w.iloc[0]["b"]), to_int(_w.iloc[0]["h"])
    except Exception as exc:
        _record_error(errors, "مالی · موجودی کیف‌پول‌ها", exc)
        wallet_bal = wallet_hold = 0

    data = {
        "kpis": {
            "total_rev":   to_int(to_float_series(monthly["revenue"]).sum()) if not monthly.empty else 0,
            "total_dep":   cash_sum("deposit"),
            "total_with":  cash_sum("withdraw"),
            "wallet_bal":  wallet_bal,
            "wallet_hold": wallet_hold,
        },
        "monthly": monthly,
        "tx_types": tx,
        "wallet_trend": wallet_trend,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Win-Back (بازگشت مشتری) — راهنما، demo و real
# ═══════════════════════════════════════════════════════════════════════════════
SEG_GUIDE = [
    {
        "seg": "champion",    "fa": "قهرمانان",       "color": "#4f46e5",
        "desc": "بهترین مشتریان — خرید اخیر، دفعات بالا، مبلغ بالا",
        "action": "پاداش VIP، دسترسی زودهنگام به محصولات جدید، تشکر شخصی",
    },
    {
        "seg": "loyal",       "fa": "وفادار",         "color": "#10b981",
        "desc": "خرید منظم با ارزش بالا — ستون اصلی درآمد پایدار",
        "action": "برنامه امتیاز وفاداری، تخفیف تجمعی، اولویت در پشتیبانی",
    },
    {
        "seg": "potential",   "fa": "مستعد وفاداری",  "color": "#06b6d4",
        "desc": "مشتریان جدیدتر با پتانسیل — چند خرید موفق داشته‌اند",
        "action": "پیشنهاد محصول مکمل، کوپن خرید بعدی، معرفی خدمات",
    },
    {
        "seg": "new",         "fa": "تازه‌وارد",      "color": "#8b5cf6",
        "desc": "اولین یا دومین خرید — هنوز وفاداری جدی شکل نگرفته",
        "action": "خوش‌آمدگویی، راهنمای محصول، تخفیف خرید دوم",
    },
    {
        "seg": "at_risk",     "fa": "در معرض ریزش",   "color": "#f59e0b",
        "desc": "قبلاً خرید خوبی داشتند؛ مدتی است غایب — هنوز قابل بازگشت",
        "action": "🔴 پیامک «دلتنگتیم» + کد تخفیف ۱۰٪ دوماهه (SendWinBackOffer)",
    },
    {
        "seg": "hibernating", "fa": "خواب‌رفته",      "color": "#ef4444",
        "desc": "غیرفعال برای مدت طولانی؛ تلاش بیشتری برای بازگشت نیاز دارد",
        "action": "🔴 کمپین بازگشت قوی‌تر: تخفیف استثنایی، تماس مستقیم فروش",
    },
    {
        "seg": "lost",        "fa": "ازدست‌رفته",     "color": "#9f1239",
        "desc": "بیش از ۱۸۰ روز غیرفعال — ارزیابی اقتصادی‌بودن بازگشت ضروری است",
        "action": "ارزیابی هزینه-فایده؛ اگر CLV بالاست، کمپین اختصاصی طراحی کن",
    },
]

WINBACK_SEGS = {
    "at_risk":     ("در معرض ریزش",  "#b45309", "#fef3c7"),
    "hibernating": ("خواب‌رفته",     "#be123c", "#ffe4e6"),
    "lost":        ("ازدست‌رفته",    "#9f1239", "#fff1f2"),
}


def demo_winback() -> dict:
    r = _rng(51)
    n_at, n_hi, n_lo = 11, 10, 7
    n = n_at + n_hi + n_lo
    mobiles = [f"۰۹{fa(r.integers(100000000, 399999999), sep=False)}" for _ in range(n)]
    segs = ["at_risk"] * n_at + ["hibernating"] * n_hi + ["lost"] * n_lo
    rec = list(r.integers(55, 119, n_at)) + list(r.integers(120, 179, n_hi)) + list(r.integers(180, 400, n_lo))
    freq = list(r.integers(2, 15, n))
    mon = list(r.integers(12_000_000, 980_000_000, n))
    df = pd.DataFrame({
        "mobile": mobiles, "segment": segs,
        "recency_days": rec, "frequency": freq, "monetary_total": mon,
    }).sort_values("recency_days").reset_index(drop=True)
    counts = {s: int((df["segment"] == s).sum()) for s in WINBACK_SEGS}
    return {"customers": df, "counts": counts, "total_value": int(df["monetary_total"].sum())}


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_winback() -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    try:
        df = query("""
            SELECT COALESCE(u.mobile,'—') AS mobile,
                   cs.segment, cs.recency_days,
                   cs.frequency_count AS frequency, cs.monetary_total
            FROM customer_stats cs
            LEFT JOIN users u ON cs.user_id = u.id
            WHERE cs.segment IN ('at_risk','hibernating','lost')
            ORDER BY cs.recency_days ASC
            LIMIT 200
        """)
        if not df.empty:
            df["recency_days"] = to_float_series(df["recency_days"])
            df["frequency"] = to_float_series(df["frequency"])
            df["monetary_total"] = to_float_series(df["monetary_total"])
    except Exception as exc:
        _record_error(errors, "بازگشت مشتری · فهرست", exc)
        df = pd.DataFrame(columns=["mobile", "segment", "recency_days", "frequency", "monetary_total"])
    counts = {s: 0 for s in WINBACK_SEGS}
    total = 0
    try:
        agg = query("""
            SELECT segment, COUNT(*) AS n, COALESCE(SUM(monetary_total),0) AS value
            FROM customer_stats
            WHERE segment IN ('at_risk','hibernating','lost')
            GROUP BY segment
        """)
        for _, row in agg.iterrows():
            counts[row["segment"]] = to_int(row["n"])
            total += to_int(row["value"])
    except Exception as exc:
        _record_error(errors, "بازگشت مشتری · شمارنده‌ها", exc)
    return {"customers": df, "counts": counts, "total_value": total}, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Cart Abandonment (رهاسازی سبد) — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
# منبع داده: جدول `abandoned_carts` — اسنپ‌شاتی که `CartParkService::snapshot()`
# **پیش از حذفِ** سبدِ منقضی می‌نویسد (بند ۳.۱ و ۴.۲ سند بازطراحی).
#
# نسخه‌ی قبلی این تب یک heuristic روی خودِ `carts` می‌زد و سه ایراد داشت:
#   ۱. سبدِ منقضی اصلاً حذف می‌شود، پس هرگز آن را نمی‌دید — فقط سبدهای زنده را
#      می‌شمرد و «رهاشده» می‌نامید.
#   ۲. شرطِ `o.placer_user_id = c.user_id` برای سبدِ مهمان (`user_id IS NULL`)
#      هیچ‌وقت match نمی‌شد، پس هر سبدِ مهمان خودبه‌خود رهاشده حساب می‌شد.
#   ۳. سبدِ پارک‌شده (`parked_until` در آینده) عمداً بی‌حرکت است، نه رهاشده.
# جدولِ اسنپ‌شات هر سه را حل می‌کند: `user_id` در آن NOT NULL است و ردیف فقط
# وقتی نوشته می‌شود که مهلت واقعاً تمام شده باشد.
RECOVERY_RATE = 0.10        # سهم قابل‌بازگشت با کوپن (محتاطانه)


def demo_abandonment() -> dict:
    r = _rng(71)
    n = 26
    mobiles = [f"۰۹{fa(r.integers(100000000, 399999999), sep=False)}" for _ in range(n)]
    hours = r.integers(2, 480, n)
    items = r.integers(1, 7, n)
    value = (r.integers(8, 220, n) * 1_000_000).astype(int)
    df = pd.DataFrame({
        "mobile": mobiles, "hours_since": hours, "items": items, "cart_value": value,
    }).sort_values("cart_value", ascending=False).reset_index(drop=True)
    abandoned = len(df)
    placed = 118                            # سفارش‌های ثبت‌شده در همان بازه
    return {
        "carts": df,
        "total_carts": abandoned + placed,
        "placed": placed,
        "abandoned": abandoned,
        "abandon_rate": round(abandoned / (abandoned + placed) * 100, 1),
        "lost_value": int(df["cart_value"].sum()),
        "recoverable": int(df["cart_value"].sum() * RECOVERY_RATE),
        "avg_value": int(df["cart_value"].mean()),
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_abandonment(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    s, e = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    p = {"s": s, "e": e}
    empty = pd.DataFrame(columns=["mobile", "hours_since", "items", "cart_value"])
    try:
        df = query(f"""
            SELECT COALESCE(u.mobile,'—') AS mobile,
                   TIMESTAMPDIFF(HOUR, ac.expired_at, UTC_TIMESTAMP()) AS hours_since,
                   COALESCE(JSON_LENGTH(ac.items),0) AS items,
                   ac.total_amount AS cart_value
            FROM abandoned_carts ac
            LEFT JOIN users u ON ac.user_id = u.id
            WHERE DATE({teh('ac.expired_at')}) BETWEEN :s AND :e
            ORDER BY ac.total_amount DESC
            LIMIT 200
        """, p)
        if not df.empty:
            df["hours_since"] = to_float_series(df["hours_since"])
            df["items"] = to_float_series(df["items"])
            df["cart_value"] = to_float_series(df["cart_value"])
    except Exception as exc:
        _record_error(errors, "رهاسازی سبد · فهرست", exc)
        df = empty

    def scalar(sql):
        try:
            return to_int(query(sql, p).iloc[0, 0])
        except Exception as exc:
            _record_error(errors, "رهاسازی سبد · شمارنده", exc)
            return 0

    abandoned = scalar(f"SELECT COUNT(*) FROM abandoned_carts WHERE DATE({teh('expired_at')}) BETWEEN :s AND :e")
    lost = scalar(f"SELECT COALESCE(SUM(total_amount),0) FROM abandoned_carts WHERE DATE({teh('expired_at')}) BETWEEN :s AND :e")
    placed = scalar(f"SELECT COUNT(*) FROM orders WHERE status <> 'cancelled' AND DATE({teh('created_at')}) BETWEEN :s AND :e")
    total = abandoned + placed
    data = {
        "carts": df,
        "total_carts": total,
        "placed": placed,
        "abandoned": abandoned,
        "abandon_rate": round(abandoned / total * 100, 1) if total else 0.0,
        "lost_value": lost,
        "recoverable": int(lost * RECOVERY_RATE),
        "avg_value": int(lost / abandoned) if abandoned else 0,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Delivery operations (تحویل و حمل) — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
# چرخه‌ی محموله پس از بازطراحی (فاز ۱۰): ثبت بارنامه → اعلام رسیدنِ راننده →
# تأیید تحویل توسط پرداخت‌کننده، با یک مهلتِ اسنپ‌شات‌شده (`delivery_deadline`).
# اگر مهلت بگذرد و تأییدی نیاید، `shipments:expire-delivery` محموله را از حالت
# «رسیده» خارج می‌کند — **بدون هیچ لِگ مالی**. عودت به مبدأ مسیر جداگانه است.
ARRIVAL_SRC = {
    "driver_link": ("لینک راننده", "#4f46e5"),
    "backoffice":  ("ثبت بک‌آفیس", "#f59e0b"),
}


def demo_delivery(start: date, end: date) -> dict:
    r = _rng(81)
    registered, arrived, delivered = 486, 431, 388
    days = pd.date_range(start, end)
    trend = pd.DataFrame({
        "d": days,
        "delivered": r.normal(delivered / max(len(days), 1), 2.2, len(days)).clip(min=0).round(),
    })
    return {
        "funnel": {"registered": registered, "arrived": arrived, "delivered": delivered},
        "on_time": 341, "late": 47, "expired": 26, "returned": 17,
        "avg_to_arrive": 38.4, "avg_to_confirm": 3.1,
        "sources": pd.DataFrame({"arrival_source": ["driver_link", "backoffice"], "count": [352, 79]}),
        "trend": trend,
        "pending": pd.DataFrame({
            "order": [f"EZ-۱۴۰۴{i:04d}".translate(_FA) for i in range(1, 13)],
            "hours_left": r.integers(-40, 5, 12),
            "weight": r.integers(3, 26, 12) * 1000,
        }).sort_values("hours_left").reset_index(drop=True),
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_delivery(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    p = {"s": start.strftime("%Y-%m-%d"), "e": end.strftime("%Y-%m-%d")}

    def scalar(sql, default=0):
        try:
            v = query(sql, p).iloc[0, 0]
            return default if v is None else v
        except Exception as exc:
            _record_error(errors, "تحویل · شمارنده‌ها", exc)
            return default

    win = f"registered_at IS NOT NULL AND DATE({teh('registered_at')}) BETWEEN :s AND :e"
    registered = to_int(scalar(f"SELECT COUNT(*) FROM shipments WHERE {win}"))
    arrived = to_int(scalar(f"SELECT COUNT(*) FROM shipments WHERE {win} AND arrived_at IS NOT NULL"))
    delivered = to_int(scalar(f"SELECT COUNT(*) FROM shipments WHERE {win} AND delivered_at IS NOT NULL"))
    returned = to_int(scalar(f"SELECT COUNT(*) FROM shipments WHERE {win} AND returned_at IS NOT NULL"))
    on_time = to_int(scalar(
        f"SELECT COUNT(*) FROM shipments WHERE {win} AND delivered_at IS NOT NULL "
        "AND (delivery_deadline IS NULL OR delivered_at <= delivery_deadline)"))
    late = max(delivered - on_time, 0)
    expired = to_int(scalar(
        f"SELECT COUNT(*) FROM shipments WHERE {win} AND arrived_at IS NOT NULL "
        "AND delivered_at IS NULL AND returned_at IS NULL "
        "AND delivery_deadline IS NOT NULL AND delivery_deadline < UTC_TIMESTAMP()"))

    avg_to_arrive = to_float(scalar(
        f"SELECT AVG(TIMESTAMPDIFF(HOUR, registered_at, arrived_at)) FROM shipments "
        f"WHERE {win} AND arrived_at IS NOT NULL", 0.0))
    avg_to_confirm = to_float(scalar(
        f"SELECT AVG(TIMESTAMPDIFF(HOUR, arrived_at, delivered_at)) FROM shipments "
        f"WHERE {win} AND delivered_at IS NOT NULL AND arrived_at IS NOT NULL", 0.0))

    try:
        sources = query(
            f"SELECT arrival_source, COUNT(*) AS count FROM shipments "
            f"WHERE {win} AND arrival_source IS NOT NULL GROUP BY arrival_source", p)
        if not sources.empty:
            sources["count"] = to_float_series(sources["count"])
    except Exception as exc:
        _record_error(errors, "تحویل · منبع اعلام رسیدن", exc)
        sources = pd.DataFrame(columns=["arrival_source", "count"])

    try:
        trend = query(
            f"SELECT DATE({teh('delivered_at')}) AS d, COUNT(*) AS delivered FROM shipments "
            f"WHERE delivered_at IS NOT NULL AND DATE({teh('delivered_at')}) BETWEEN :s AND :e "
            "GROUP BY d ORDER BY d", p)
        if not trend.empty:
            trend["delivered"] = to_float_series(trend["delivered"])
    except Exception as exc:
        _record_error(errors, "تحویل · روند تحویل", exc)
        trend = pd.DataFrame(columns=["d", "delivered"])

    # محموله‌های منتظر تأیید — منفی یعنی مهلت گذشته است؛ NULL یعنی بدون مهلت.
    try:
        pending = query("""
            SELECT COALESCE(o.order_number, CONCAT('#', o.id)) AS `order`,
                   TIMESTAMPDIFF(HOUR, UTC_TIMESTAMP(), s.delivery_deadline) AS hours_left,
                   COALESCE(s.actual_weight, s.weight, 0) AS weight
            FROM shipments s
            JOIN orders o ON s.order_id = o.id
            WHERE s.arrived_at IS NOT NULL AND s.delivered_at IS NULL
              AND s.returned_at IS NULL
            ORDER BY s.delivery_deadline IS NULL, s.delivery_deadline ASC
            LIMIT 100
        """)
        if not pending.empty:
            pending["weight"] = to_float_series(pending["weight"])
    except Exception as exc:
        _record_error(errors, "تحویل · منتظر تأیید", exc)
        pending = pd.DataFrame(columns=["order", "hours_left", "weight"])

    data = {
        "funnel": {"registered": registered, "arrived": arrived, "delivered": delivered},
        "on_time": on_time, "late": late, "expired": expired, "returned": returned,
        "avg_to_arrive": round(avg_to_arrive, 1), "avg_to_confirm": round(avg_to_confirm, 1),
        "sources": sources, "trend": trend, "pending": pending,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Debt & settlement (بدهی و تسویه) — demo + real
# ═══════════════════════════════════════════════════════════════════════════════
# فاز ۹ یک دفترِ بدهیِ append-only ساخت (`debt_entries`) و تنها نویسنده‌ی
# `users.debt_balance` را `DebtEngine` کرد. فاز ۱۱ چرخه‌ی خسارتِ عودت را اضافه
# کرد که تنها جای **ساختِ** بدهی از مسیر تأیید خریدار است.
DEBT_TYPES = {
    "overweight":          ("اضافه‌بار باسکول",   "#f59e0b"),
    "return_damage":       ("خسارت عودت",         "#ef4444"),
    "weighbridge_deficit": ("کسری باسکول",        "#8b5cf6"),
    "repayment":           ("بازپرداخت",          "#10b981"),
    "adjustment":          ("اصلاح دستی",         "#6b7280"),
}

RD_STATES = {
    "pending_backoffice": ("در انتظار بک‌آفیس", "#f59e0b"),
    "pending_buyer":      ("در انتظار خریدار",  "#0891b2"),
    "approved":           ("تأییدشده",           "#4f46e5"),
    "settled":            ("تسویه‌شده",          "#10b981"),
    "rejected":           ("ردشده",              "#9f1239"),
}


def demo_debt(start: date, end: date) -> dict:
    r = _rng(91)
    n = 14
    entries = pd.DataFrame({
        "type": list(DEBT_TYPES) * 3 + ["overweight", "return_damage"],
        "count": r.integers(3, 48, 17),
        "amount": r.integers(40_000_000, 1_900_000_000, 17),
    }).groupby("type", as_index=False).sum()
    debtors = pd.DataFrame({
        "mobile": [f"۰۹{fa(r.integers(100000000, 399999999), sep=False)}" for _ in range(n)],
        "debt_balance": sorted(r.integers(12_000_000, 940_000_000, n), reverse=True),
        "credit_limit": r.choice([0, 200_000_000, 500_000_000, 1_000_000_000], n),
    })
    days = pd.date_range(start, end)
    return {
        "total_debt": int(debtors["debt_balance"].sum()),
        "debtors_count": n,
        "over_limit": int((debtors["debt_balance"] > debtors["credit_limit"]).sum()),
        "entries": entries,
        "debtors": debtors,
        "trend": pd.DataFrame({
            "d": days,
            "incurred": r.integers(0, 190_000_000, len(days)),
            "repaid": r.integers(0, 160_000_000, len(days)),
        }),
        "damages": pd.DataFrame({
            "state": list(RD_STATES),
            "count": [6, 4, 3, 21, 5],
            "amount": [180_000_000, 96_000_000, 71_000_000, 640_000_000, 112_000_000],
        }),
        "holds": {"supplier_debt": 3_100_000_000, "supplier_vat": 880_000_000,
                  "buyer_refund": 460_000_000},
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_debt(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    p = {"s": start.strftime("%Y-%m-%d"), "e": end.strftime("%Y-%m-%d")}

    def scalar(sql, params=None, default=0):
        try:
            v = query(sql, params).iloc[0, 0]
            return default if v is None else v
        except Exception as exc:
            _record_error(errors, "بدهی · شمارنده‌ها", exc)
            return default

    total_debt = to_int(scalar("SELECT COALESCE(SUM(debt_balance),0) FROM users WHERE debt_balance > 0"))
    debtors_count = to_int(scalar("SELECT COUNT(*) FROM users WHERE debt_balance > 0"))
    # `credit_limit = 0` یا `NULL` یعنی بدون سقف اعتبار.
    over_limit = to_int(scalar(
        "SELECT COUNT(*) FROM users WHERE debt_balance > COALESCE(credit_limit, 0)"))

    try:
        entries = query(f"""
            SELECT type, COUNT(*) AS count, COALESCE(SUM(ABS(amount)),0) AS amount
            FROM debt_entries
            WHERE DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY type ORDER BY amount DESC
        """, p)
        if not entries.empty:
            entries["count"] = to_float_series(entries["count"])
            entries["amount"] = to_float_series(entries["amount"])
    except Exception as exc:
        _record_error(errors, "بدهی · دفتر بدهی", exc)
        entries = pd.DataFrame(columns=["type", "count", "amount"])

    try:
        debtors = query("""
            SELECT COALESCE(u.mobile,'—') AS mobile, u.debt_balance, COALESCE(u.credit_limit, 0) AS credit_limit
            FROM users u WHERE u.debt_balance > 0
            ORDER BY u.debt_balance DESC LIMIT 100
        """)
        if not debtors.empty:
            debtors["debt_balance"] = to_float_series(debtors["debt_balance"])
            debtors["credit_limit"] = to_float_series(debtors["credit_limit"])
    except Exception as exc:
        _record_error(errors, "بدهی · بدهکاران", exc)
        debtors = pd.DataFrame(columns=["mobile", "debt_balance", "credit_limit"])

    try:
        trend = query(f"""
            SELECT DATE({teh('created_at')}) AS d,
                   COALESCE(SUM(IF(amount > 0, amount, 0)),0) AS incurred,
                   COALESCE(SUM(IF(amount < 0, -amount, 0)),0) AS repaid
            FROM debt_entries WHERE DATE({teh('created_at')}) BETWEEN :s AND :e
            GROUP BY d ORDER BY d
        """, p)
        if not trend.empty:
            trend["incurred"] = to_float_series(trend["incurred"])
            trend["repaid"] = to_float_series(trend["repaid"])
    except Exception as exc:
        _record_error(errors, "بدهی · روند بدهی", exc)
        trend = pd.DataFrame(columns=["d", "incurred", "repaid"])

    try:
        damages = query("""
            SELECT CASE
                     WHEN rejected_at            IS NOT NULL THEN 'rejected'
                     WHEN settled_at             IS NOT NULL THEN 'settled'
                     WHEN buyer_approved_at      IS NOT NULL THEN 'approved'
                     WHEN backoffice_approved_at IS NOT NULL THEN 'pending_buyer'
                     ELSE 'pending_backoffice'
                   END AS state,
                   COUNT(*) AS count, COALESCE(SUM(amount),0) AS amount
            FROM return_damages
            GROUP BY state
        """)
        if not damages.empty:
            damages["count"] = to_float_series(damages["count"])
            damages["amount"] = to_float_series(damages["amount"])
    except Exception as exc:
        _record_error(errors, "بدهی · خسارت عودت", exc)
        damages = pd.DataFrame(columns=["state", "count", "amount"])

    holds = {
        "supplier_debt": to_int(scalar(
            "SELECT COALESCE(SUM(supplier_debt_amount),0) FROM orders WHERE supplier_debt_pending = 1")),
        "supplier_vat": to_int(scalar(
            "SELECT COALESCE(SUM(supplier_vat_pending_amount),0) FROM orders")),
        "buyer_refund": to_int(scalar(
            "SELECT COALESCE(SUM(buyer_refund_pending_amount),0) FROM orders")),
    }

    data = {
        "total_debt": total_debt, "debtors_count": debtors_count, "over_limit": over_limit,
        "entries": entries, "debtors": debtors, "trend": trend,
        "damages": damages, "holds": holds,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Supplier (تأمین‌کننده) — راهنما، demo و real
# ═══════════════════════════════════════════════════════════════════════════════
# کلِ زیرسیستمِ تأمین‌کننده بعد از ساختِ این پنل اضافه شد، پس تا امروز هیچ‌کدام
# از پنج جدولش خوانده نمی‌شد: پنل سمتِ خریدار را کامل می‌دید و سمتِ عرضه را
# اصلاً نه.
#
# ⚠️ `orders` هیچ ستونِ `supplier_user_id` ندارد — تأمین‌کننده روی **سطرهای**
# سفارش می‌نشیند (`order_items.supplier_user_id`). پس پیوستِ مستقیمِ
# `orders → order_items` مبلغِ تسویه را به تعدادِ سطرهای سفارش **چند برابر**
# می‌کند؛ یک سفارشِ دوقلمی دو برابر پرداختی نشان می‌دهد و هیچ خطایی هم نمی‌دهد.
# این زیرکوئری هر سفارش را به یک تأمین‌کننده تقلیل می‌دهد. قاعده‌ی «یک سفارش =
# یک تأمین‌کننده» را `PlaceOrderAction::assertSingleSupplier()` تضمین می‌کند،
# پس `MIN()` انتخابِ دلخواه نیست — تنها مقدارِ موجود است.
_ORDER_SUPPLIER = """
    (SELECT order_id, MIN(supplier_user_id) AS supplier_user_id
       FROM order_items
      WHERE supplier_user_id IS NOT NULL
      GROUP BY order_id)
"""

# نامِ نمایشی: `users` ستونِ `name` ندارد (همان باگی که در بک‌اند سه جا نامِ خالی
# می‌داد) — نام در `user_profiles` است و برای شرکت‌ها `supplier_profiles.company`
# گویاتر است. موبایل آخرین فالبک است تا هیچ ردیفی بی‌نام نماند.
_SUPPLIER_NAME = """
    COALESCE(
        NULLIF(TRIM(CONCAT(COALESCE(up.name,''),' ',COALESCE(up.family,''))), ''),
        NULLIF(TRIM(sp.company), ''),
        u.mobile
    )
"""

SUP_STATUS = {
    "approved": ("تأییدشده", "#10b981", "#e7f8f1"),
    "pending":  ("در صف بررسی", "#d97706", "#fef3c7"),
    "rejected": ("ردشده", "#9f1239", "#fff1f2"),
}

SUP_REQ_TYPES = {
    "order_cancellation": ("لغو سفارش", "#ef4444"),
    "catalog_addition":   ("افزودن به کاتالوگ", "#0891b2"),
    "price_change":       ("تغییر قیمت", "#7c3aed"),
}


def demo_supplier(start: date, end: date) -> dict:
    r = _rng(73)
    names = ["فولاد آریا", "نورد سپاهان", "میلگرد کویر", "آجر اصفهان",
             "پروفیل تبریز", "فولاد غرب", "وال‌مش پارس", "نورد یزد"]
    payout = np.sort(r.integers(4_000, 90_000, len(names)))[::-1] * 1_000_000
    top = pd.DataFrame({
        "supplier": names,
        "orders": r.integers(2, 40, len(names)),
        "net_payout": payout,
        "weight": r.integers(8_000, 210_000, len(names)),
    })

    days = pd.date_range(start, end)
    trend = pd.DataFrame({
        "d": days,
        "payout": (r.normal(7.2e8, 2.4e8, len(days)).clip(0)).round(-6),
    })

    reqs = pd.DataFrame({
        "type": r.choice(list(SUP_REQ_TYPES), 9, p=[0.4, 0.45, 0.15]),
        "supplier": r.choice(names, 9),
        "age_hours": r.integers(1, 190, 9),
        "reason": ["کارخانه تعطیلات دارد و بار آماده نمی‌شود."] * 9,
    })

    aging = pd.DataFrame({
        "supplier": r.choice(names, 6),
        "order_number": [f"ORD-{r.integers(10000,99999)}" for _ in range(6)],
        "days_open": np.sort(r.integers(1, 41, 6))[::-1],
        "vat_held": r.integers(20, 400, 6) * 1_000_000,
    })

    return {
        "kpis": {
            "approved": 34, "pending": 6, "rejected": 3,
            "payout": int(trend["payout"].sum()),
            "debt": 1_840_000_000, "vat_pending": 610_000_000,
            "awaiting_doc_o": 6, "open_requests": 9,
        },
        "top": top, "trend": trend, "requests": reqs, "aging": aging,
        "funnel": {"approved": 34, "pending": 6, "rejected": 3},
    }


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def real_supplier(start: date, end: date) -> tuple[dict, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    p = {"s": start.strftime("%Y-%m-%d"), "e": end.strftime("%Y-%m-%d")}

    def scalar(where, sql, params=None, default=0):
        try:
            v = query(sql, params).iloc[0, 0]
            return default if v is None else v
        except Exception as exc:
            _record_error(errors, where, exc)
            return default

    funnel = {"approved": 0, "pending": 0, "rejected": 0}
    try:
        _f = query("SELECT status, COUNT(*) c FROM supplier_profiles GROUP BY status")
        for _, row in _f.iterrows():
            if row["status"] in funnel:
                funnel[row["status"]] = to_int(row["c"])
    except Exception as exc:
        _record_error(errors, "تأمین‌کننده · وضعیت پروفایل‌ها", exc)

    payout = to_int(scalar(
        "تأمین‌کننده · مبلغ تسویه",
        "SELECT COALESCE(SUM(payment_to_supplier),0) FROM orders "
        "WHERE weighing_completed_at IS NOT NULL "
        f"  AND DATE({teh('weighing_completed_at')}) BETWEEN :s AND :e", p))

    debt = to_int(scalar(
        "تأمین‌کننده · بدهی باز",
        "SELECT COALESCE(SUM(supplier_debt_amount),0) FROM orders WHERE supplier_debt_pending = 1"))

    vat_pending = to_int(scalar(
        "تأمین‌کننده · مالیات معلق",
        "SELECT COALESCE(SUM(supplier_vat_pending_amount),0) FROM orders "
        "WHERE supplier_vat_pending_amount > 0"))

    awaiting_doc_o = to_int(scalar(
        "تأمین‌کننده · منتظر سند O",
        "SELECT COUNT(*) FROM orders "
        "WHERE weighing_completed_at IS NOT NULL AND supplier_moadian_ref IS NULL"))

    open_requests = to_int(scalar(
        "تأمین‌کننده · درخواست‌های باز",
        "SELECT COUNT(*) FROM supplier_requests WHERE status = 'pending'"))

    try:
        trend = query(f"""
            SELECT DATE({teh('weighing_completed_at')}) AS d,
                   COALESCE(SUM(payment_to_supplier),0) AS payout
            FROM orders
            WHERE weighing_completed_at IS NOT NULL
              AND DATE({teh('weighing_completed_at')}) BETWEEN :s AND :e
            GROUP BY d ORDER BY d
        """, p)
        if not trend.empty:
            trend["payout"] = to_float_series(trend["payout"])
    except Exception as exc:
        _record_error(errors, "تأمین‌کننده · روند پرداختی", exc)
        trend = pd.DataFrame(columns=["d", "payout"])

    try:
        top = query(f"""
            SELECT {_SUPPLIER_NAME} AS supplier,
                   COUNT(*)                                  AS orders,
                   COALESCE(SUM(o.payment_to_supplier),0)    AS net_payout,
                   COALESCE(SUM(o.weight_after_scale),0)     AS weight
            FROM orders o
            JOIN {_ORDER_SUPPLIER} os ON os.order_id = o.id
            JOIN users u              ON u.id  = os.supplier_user_id
            LEFT JOIN user_profiles up      ON up.user_id = u.id
            LEFT JOIN supplier_profiles sp  ON sp.user_id = u.id
            WHERE o.weighing_completed_at IS NOT NULL
              AND DATE({teh('o.weighing_completed_at')}) BETWEEN :s AND :e
            GROUP BY os.supplier_user_id, supplier
            ORDER BY net_payout DESC
            LIMIT 12
        """, p)
        if not top.empty:
            top["orders"] = to_float_series(top["orders"])
            top["net_payout"] = to_float_series(top["net_payout"])
            top["weight"] = to_float_series(top["weight"])
    except Exception as exc:
        _record_error(errors, "تأمین‌کننده · برترین‌ها", exc)
        top = pd.DataFrame(columns=["supplier", "orders", "net_payout", "weight"])

    try:
        reqs = query(f"""
            SELECT r.type,
                   {_SUPPLIER_NAME} AS supplier,
                   TIMESTAMPDIFF(HOUR, r.created_at, UTC_TIMESTAMP()) AS age_hours,
                   r.reason
            FROM supplier_requests r
            JOIN users u              ON u.id  = r.supplier_user_id
            LEFT JOIN user_profiles up      ON up.user_id = u.id
            LEFT JOIN supplier_profiles sp  ON sp.user_id = u.id
            WHERE r.status = 'pending'
            ORDER BY r.created_at
            LIMIT 60
        """)
        if not reqs.empty:
            reqs["age_hours"] = to_float_series(reqs["age_hours"])
    except Exception as exc:
        _record_error(errors, "تأمین‌کننده · صف درخواست‌ها", exc)
        reqs = pd.DataFrame(columns=["type", "supplier", "age_hours", "reason"])

    try:
        aging = query(f"""
            SELECT {_SUPPLIER_NAME} AS supplier,
                   o.order_number,
                   DATEDIFF(UTC_TIMESTAMP(), o.weighing_completed_at) AS days_open,
                   COALESCE(o.supplier_vat_pending_amount, 0)    AS vat_held
            FROM orders o
            JOIN {_ORDER_SUPPLIER} os ON os.order_id = o.id
            JOIN users u              ON u.id  = os.supplier_user_id
            LEFT JOIN user_profiles up      ON up.user_id = u.id
            LEFT JOIN supplier_profiles sp  ON sp.user_id = u.id
            WHERE o.weighing_completed_at IS NOT NULL
              AND o.supplier_moadian_ref IS NULL
            ORDER BY days_open DESC
            LIMIT 40
        """)
        if not aging.empty:
            aging["days_open"] = to_float_series(aging["days_open"])
            aging["vat_held"] = to_float_series(aging["vat_held"])
    except Exception as exc:
        _record_error(errors, "تأمین‌کننده · سفارش‌های بدون سند O", exc)
        aging = pd.DataFrame(columns=["supplier", "order_number", "days_open", "vat_held"])

    data = {
        "kpis": {
            "approved": funnel["approved"], "pending": funnel["pending"],
            "rejected": funnel["rejected"], "payout": payout, "debt": debt,
            "vat_pending": vat_pending, "awaiting_doc_o": awaiting_doc_o,
            "open_requests": open_requests,
        },
        "top": top, "trend": trend, "requests": reqs, "aging": aging, "funnel": funnel,
    }
    return data, errors


# ═══════════════════════════════════════════════════════════════════════════════
# Top bar
# ═══════════════════════════════════════════════════════════════════════════════
if "demo" not in st.session_state:
    st.session_state.demo = True

_ERRORS: list[tuple[str, str]] = []

# ── data-freshness chip: how current are these numbers? (data recency, not session) ──
_chip = ("display:inline-flex;align-items:center;gap:5px;font-size:.72rem;font-weight:700;"
         "padding:3px 11px;border-radius:999px;margin-top:8px;")
if st.session_state.demo:
    _fresh = (f'<span style="{_chip}color:#9a3412;background:#fff1e6;border:1px solid #ffd9b8">'
              '<span style="font-size:.6rem">●</span> داده‌ی نمونه — بدون اتصال به دیتابیس</span>')
else:
    _ts, _fresh_errs = data_freshness()
    _ERRORS.extend(_fresh_errs)
    _live = f'{_chip}color:#136c34;background:#e7f9ee;border:1px solid #b6ecc8'
    if _ts is not None:
        _when = f'{j_label(_ts.date(), "full")} · {_ts.strftime("%H:%M").translate(_FA)}'
        _fresh = (f'<span style="{_live}"><span style="font-size:.6rem">●</span> '
                  f'آخرین سفارش در داده: {_when}</span>')
    else:
        _fresh = (f'<span style="{_live}"><span style="font-size:.6rem">●</span> '
                  'متصل به داده‌ی واقعی</span>')

_brand_col, _mode_col, _ref_col = st.columns([2.5, 1.15, 0.42], vertical_alignment="center")
with _brand_col:
    st.markdown(
        '<div class="topbar">'
        '<div class="brand-logo">⚡</div>'
        '<div class="brand-txt">'
        '<h1>EliteZone Analytics</h1>'
        '<p>پنل هوش تجاری · فروش · مشتری · تأمین · موجودی</p>'
        f'{_fresh}'
        '</div></div>',
        unsafe_allow_html=True,
    )
with _mode_col:
    _mode = st.segmented_control(
        "حالت داده", ["داده نمونه", "داده واقعی"],
        default="داده نمونه" if st.session_state.demo else "داده واقعی",
        key="mode", label_visibility="collapsed",
    )
    if _mode is not None:
        _want_demo = (_mode == "داده نمونه")
        if _want_demo != st.session_state.demo:
            st.session_state.demo = _want_demo
            st.rerun()
with _ref_col:
    if st.button("↻", help="پاک کردن کش و بازخوانی داده‌ها", use_container_width=True, key="topbar_refresh"):
        st.cache_data.clear()
        st.rerun()

st.markdown('<hr class="app-divider">', unsafe_allow_html=True)

tab = st.segmented_control(
    "بخش",
    ["داشبورد", "مالی", "تحویل و حمل", "بدهی و تسویه", "تأمین‌کننده", "رفتار و جستجو",
     "نگه‌داشت مشتری", "موجودی انبار", "بازگشت مشتری", "رهاسازی سبد"],
    default="داشبورد", key="nav", label_visibility="collapsed",
) or "داشبورد"
DEMO = st.session_state.demo

# ═══════════════════════════════════════════════════════════════════════════════
# Global date filter (sidebar) — one source of truth for all date-aware tabs
# (داشبورد، مالی، رفتار). تب‌های وضعیت‌محور (کوهورت/موجودی/بازگشت/سبد) بازه‌ی خود را دارند.
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div style="font-size:1rem;font-weight:800;color:#0b1220;margin:.2rem 0 .15rem;'
        'display:flex;align-items:center;gap:7px">📅 فیلتر سراسری</div>'
        '<div style="font-size:.74rem;color:#9aa3b2;margin-bottom:1rem;line-height:1.7">'
        'این بازه روی داشبورد، مالی، تحویل، بدهی، تأمین‌کننده، رفتار و رهاسازی سبد اعمال می‌شود.</div>',
        unsafe_allow_html=True,
    )
    _today = tehran_today()                     # «امروزِ» تهران، نه ساعتِ میزبانِ پنل
    _gp = st.selectbox(
        "بازه زمانی",
        ["۷ روز اخیر", "۳۰ روز اخیر", "۹۰ روز اخیر", "۶ ماه اخیر", "۱ سال اخیر", "امسال", "دلخواه"],
        index=2, key="g_preset",
    )
    if _gp == "۷ روز اخیر":
        G_START, G_END = _today - timedelta(days=6), _today
    elif _gp == "۳۰ روز اخیر":
        G_START, G_END = _today - timedelta(days=29), _today
    elif _gp == "۹۰ روز اخیر":
        G_START, G_END = _today - timedelta(days=89), _today
    elif _gp == "۶ ماه اخیر":
        G_START, G_END = _today - timedelta(days=181), _today
    elif _gp == "۱ سال اخیر":
        G_START, G_END = _today - timedelta(days=364), _today
    elif _gp == "امسال":
        G_START, G_END = current_jalali_year_start(_today), _today
    else:
        G_START = st.date_input("از تاریخ", value=_today - timedelta(days=89), key="g_sd")
        G_END = st.date_input("تا تاریخ", value=_today, key="g_ed")
    if G_START > G_END:                         # backwards custom range → swap defensively
        G_START, G_END = G_END, G_START
    st.markdown(
        '<div style="margin-top:.9rem;padding:.6rem .8rem;background:#f3f5ff;border:1px solid #e0e7ff;'
        'border-radius:12px;font-size:.78rem;color:#3730a3;font-weight:700;text-align:center;'
        f'direction:rtl">{j_label(G_START, "full")} تا {j_label(G_END, "full")}</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
if tab == "داشبورد":
    start_date, end_date = G_START, G_END

    with st.spinner("در حال بارگذاری داده‌ها..."):
        if DEMO:
            D = demo_dashboard(start_date, end_date)
        else:
            D, _e = real_dashboard(start_date, end_date)
            _ERRORS.extend(_e)

    # ── KPI cards ──
    k = D["kpis"]
    G = {
        "indigo": ("linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.38)"),
        "green":  ("linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.34)"),
        "cyan":   ("linear-gradient(135deg,#0891b2,#06b6d4)", "rgba(8,145,178,.34)"),
        "violet": ("linear-gradient(135deg,#7c3aed,#8b5cf6)", "rgba(124,58,237,.34)"),
        "rose":   ("linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.32)"),
        "amber":  ("linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)"),
    }
    # mini sparklines for the two flow metrics (state metrics stay clean)
    _rs = D["revenue_series"]
    _spk_rev = spark_svg((to_float_series(_rs["total"]) / 10.0).tolist(), "#4f46e5") if not _rs.empty else ""
    _spk_ord = spark_svg(to_float_series(_rs["orders"]).tolist(), "#10b981") if (not _rs.empty and "orders" in _rs.columns) else ""
    cards = (
        kpi_html("💰", *G["indigo"], fa_money(k["revenue"][0]),    "درآمد",            k["revenue"][1], _spk_rev) +
        kpi_html("📦", *G["green"],  fa(k["orders"][0]),           "سفارش تکمیل‌شده",  k["orders"][1], _spk_ord) +
        kpi_html("👥", *G["cyan"],   fa(k["customers"][0]),        "کل مشتریان",        k["customers"][1]) +
        kpi_html("✅", *G["violet"], fa(k["active"][0]),           "مشتریان فعال",      k["active"][1]) +
        kpi_html("⚠️", *G["rose"],   fa(k["churned"][0]),          "ریزش مشتری",        k["churned"][1]) +
        kpi_html("📉", *G["amber"],  fa(k["churn_rate"][0]) + "٪", "نرخ ریزش",          k["churn_rate"][1])
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

    # ── KPI alerts ──
    _cr = k["churn_rate"][0]
    if _cr >= 25:
        st.markdown(
            f'<div class="alert-danger">🚨 نرخ ریزش مشتری به <b>{fa(_cr)}٪</b> رسیده! '
            f'فوری به تب «بازگشت مشتری» بروید و کمپین win-back راه‌اندازی کنید.</div>',
            unsafe_allow_html=True,
        )
    elif _cr >= 15:
        st.markdown(
            f'<div class="alert-warn">⚠️ نرخ ریزش <b>{fa(_cr)}٪</b> — '
            f'در آستانه هشدار است. بررسی سگمنت‌های at_risk توصیه می‌شود.</div>',
            unsafe_allow_html=True,
        )

    # ── Row A: revenue (wide) + order status ──
    a1, a2 = st.columns([2, 1])
    with a1:
        with st.container(border=True):
            df_rev = D["revenue_series"]
            if df_rev.empty:
                card_title("📈 روند فروش")
                empty_state("داده‌ای برای این بازه وجود ندارد.")
            else:
                yt = to_float_series(df_rev["total"]) / 10.0     # toman
                div, unit = unit_of(float(yt.max()))
                y_act = yt / div
                fc = forecast_series(df_rev["d"], y_act.tolist(), horizon=7)
                card_title("📈 روند فروش",
                           f"{unit} · روزانه" + ("  ·  ۷ روز پیش‌بینی" if fc else ""))
                fig = go.Figure(go.Scatter(
                    x=df_rev["d"], y=y_act, mode="lines",
                    fill="tozeroy", fillcolor="rgba(79,70,229,.10)",
                    line=dict(color="#4f46e5", width=3, shape="spline"),
                    hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y:,.1f} " + unit + "<extra></extra>",
                ))
                _axis_max = float(y_act.max())
                _tick_dates = list(df_rev["d"])
                if fc:
                    _bx = [df_rev["d"].iloc[-1], *fc["dates"]]
                    _by = [float(y_act.iloc[-1]), *[float(v) for v in fc["yhat"]]]
                    _hi = [float(y_act.iloc[-1]), *[float(v) for v in fc["hi"]]]
                    _lo = [float(y_act.iloc[-1]), *[float(v) for v in fc["lo"]]]
                    fig.add_trace(go.Scatter(x=_bx, y=_hi, mode="lines",
                        line=dict(width=0), hoverinfo="skip", showlegend=False))
                    fig.add_trace(go.Scatter(x=_bx, y=_lo, mode="lines", fill="tonexty",
                        fillcolor="rgba(124,58,237,.13)", line=dict(width=0),
                        hoverinfo="skip", showlegend=False))
                    fig.add_trace(go.Scatter(x=_bx, y=_by, mode="lines",
                        line=dict(color="#7c3aed", width=2.5, dash="dash"),
                        hovertemplate="<b>%{x|%Y/%m/%d}</b><br>پیش‌بینی: %{y:,.1f} " + unit + "<extra></extra>"))
                    _axis_max = max(_axis_max, float(max(fc["hi"])))
                    _tick_dates += list(fc["dates"])
                _jx_vals, _jx_txt = jalali_x_ticks(_tick_dates)
                fig.update_xaxes(tickmode="array", tickvals=_jx_vals, ticktext=_jx_txt)
                fa_axis(fig, _axis_max, "y")
                st.plotly_chart(style_fig(fig, 250), width="stretch", config=PLOT_CFG)
    with a2:
        with st.container(border=True):
            card_title("🧾 وضعیت سفارش‌ها", "کل تاریخ" if not DEMO else "")
            os_df = D["order_status"]
            if os_df.empty:
                empty_state("سفارشی ثبت نشده.")
            else:
                _os_vals = to_float_series(os_df["count"])
                labels = [STATUS.get(s, (str(s),))[0] for s in os_df["status"]]
                colors = [STATUS.get(s, (s, "#475569", "#e5e7eb"))[1] for s in os_df["status"]]
                fig = go.Figure(go.Pie(
                    labels=labels, values=_os_vals, hole=.62,
                    marker=dict(colors=colors, line=dict(color="#fff", width=2)),
                    textinfo="percent", textfont=dict(family=FONT, size=11),
                    hovertemplate="<b>%{label}</b>: %{value}<extra></extra>",
                ))
                fig.update_layout(annotations=[dict(
                    text=fa(int(_os_vals.sum())), x=.5, y=.5,
                    font=dict(size=20, color="#0b1220", family=FONT), showarrow=False)])
                st.plotly_chart(style_fig(fig, 250, legend=True, lm=12), width="stretch", config=PLOT_CFG)

    # ── Row B: weekday + funnel + RFM ──
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.container(border=True):
            wd = D["weekday"]
            _wd_vals = to_float_series(wd["total"]) if not wd.empty else pd.Series(dtype=float)
            if wd.empty or _wd_vals.sum() == 0:
                card_title("📅 فروش بر اساس روز هفته")
                empty_state("داده‌ای موجود نیست.")
            else:
                yt = _wd_vals / 10.0
                div, unit = unit_of(float(yt.max()))
                card_title("📅 فروش بر اساس روز هفته", unit)
                ymax = int(_wd_vals.idxmax())
                colors = ["#c7d2fe"] * len(wd)
                if 0 <= ymax < len(colors):
                    colors[ymax] = "#4f46e5"
                fig = go.Figure(go.Bar(
                    x=wd["day"], y=yt / div,
                    marker=dict(color=colors),
                    hovertemplate="<b>%{x}</b><br>%{y:,.1f} " + unit + "<extra></extra>",
                ))
                fig.update_layout(barcornerradius=7)
                fa_axis(fig, (yt / div).max(), "y")
                st.plotly_chart(style_fig(fig, 250), width="stretch", config=PLOT_CFG)
    with b2:
        with st.container(border=True):
            _since = D.get("search_since")
            card_title("🎯 قیف فروش",
                       f"از {j_label(_since, 'full')} — جستجو فقط {fa(SEARCH_RETENTION_DAYS)} روز نگه‌داری می‌شود"
                       if _since else "بازه‌ی انتخابی")
            fn = D["funnel"]
            if fn["searches"] <= 0:
                empty_state("داده کافی برای قیف وجود ندارد.")
            else:
                st.markdown(
                    funnel_html([
                        ("جستجو",     int(fn["searches"]), "#4f46e5"),
                        ("سبد خرید",  int(fn["carts"]),    "#06b6d4"),
                        ("ثبت سفارش", int(fn["orders"]),   "#10b981"),
                    ]),
                    unsafe_allow_html=True,
                )
    with b3:
        with st.container(border=True):
            card_title("👥 سگمنت‌بندی RFM")
            rfm = D["rfm"]
            if rfm.empty:
                empty_state("داده RFM محاسبه نشده.")
            else:
                fig = go.Figure(go.Pie(
                    labels=rfm["segment"], values=rfm["count"], hole=.62,
                    marker=dict(colors=PAL, line=dict(color="#fff", width=2)),
                    textinfo="percent", textfont=dict(family=FONT, size=10),
                    hovertemplate="<b>%{label}</b>: %{value}<extra></extra>",
                ))
                fig.update_layout(annotations=[dict(text="RFM", x=.5, y=.5,
                    font=dict(size=16, color="#0b1220", family=FONT), showarrow=False)])
                st.plotly_chart(style_fig(fig, 250, legend=True, lm=12), width="stretch", config=PLOT_CFG)

    # ── Row C: top products (wide) + CLV/avg ──
    c1, c2 = st.columns([2, 1])
    with c1:
        with st.container(border=True):
            card_title("🏆 محصولات پرفروش",
                       "کل تاریخ · بر اساس وزن فروخته‌شده (تن)" if not DEMO else "بر اساس وزن فروخته‌شده (تن)")
            tp = D["top_products"].copy()
            tp["وزن"] = to_float_series(tp["وزن"]) / 1000.0   # کیلوگرم → تن
            if tp.empty or tp["وزن"].sum() == 0:
                empty_state("هنوز فروش ثبت‌شده‌ای برای محصولات نیست.")
            else:
                tp = tp.sort_values("وزن")
                fig = go.Figure(go.Bar(
                    x=tp["وزن"], y=tp["محصول"], orientation="h",
                    text=[fa(round(float(v), 1)) for v in tp["وزن"]], textposition="auto",
                    textfont=dict(color="#fff", size=12, family=FONT),
                    marker=dict(color="#4f46e5"),
                    hovertemplate="<b>%{y}</b><br>%{x:,.1f} تن<extra></extra>",
                ))
                fig.update_layout(barcornerradius=7)
                fa_axis(fig, tp["وزن"].max(), "x")
                st.plotly_chart(style_fig(fig, 250, lm=155), width="stretch", config=PLOT_CFG)
    with c2:
        with st.container(border=True):
            card_title("📌 شاخص‌های کلیدی")

            def mini(label, value, color):
                st.markdown(
                    '<div style="display:flex;justify-content:space-between;align-items:baseline;'
                    'padding:.6rem 0;border-bottom:1px solid #f1f2f6">'
                    f'<span style="color:#6b7280;font-size:.82rem;font-weight:600">{label}</span>'
                    f'<b style="color:{color};font-size:1.18rem">{value}</b></div>',
                    unsafe_allow_html=True)

            mini("میانگین ارزش طول عمر (CLV)", fa_money(D["avg_clv"]), "#7c3aed")
            mini("میانگین ارزش هر سفارش (AOV)", fa_money(D["aov"]), "#4f46e5")
            mini("وفاداری (سفارش/مشتری)", fa(D["avg_orders"]), "#06b6d4")
            mini("نرخ تبدیل (جستجو→خرید)", fa(D["conversion"]) + "٪", "#16a34a")

    # ── Row D: recent orders ──
    with st.container(border=True):
        _rh1, _rh2 = st.columns([4, 1])
        with _rh1:
            card_title("🧾 سفارش‌های اخیر", "۱۰ مورد آخر")
        ro = D["recent"]
        if ro.empty:
            empty_state("سفارشی ثبت نشده.")
        else:
            with _rh2:
                st.download_button(
                    "⬇ CSV", df_csv(ro), "orders.csv", "text/csv",
                    key="dl_orders", use_container_width=True,
                )
            rows = ""
            for _, x in ro.iterrows():
                rid = escape_html(_safe_text(x["id"]).translate(_FA))
                cust = escape_html(_safe_text(x["customer"] if "customer" in x else None))
                dt_txt = escape_html(_safe_text(x["date"]))
                rows += (
                    f"<tr><td>{rid}</td><td>{cust}</td>"
                    f"<td class='num'>{fa(to_int(x['amount']) // 10)} تومان</td>"
                    f"<td>{status_pill(x['status'])}</td><td>{dt_txt}</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>شناسه</th><th>مشتری</th><th>مبلغ</th><th>وضعیت</th><th>تاریخ</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — مالی (Financial)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "مالی":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'درآمد ماهانه، گردش کیف‌پول و ترکیب تراکنش‌های مالی</p>',
        unsafe_allow_html=True,
    )
    _fs, _fe = G_START, G_END

    with st.spinner("بارگذاری داده مالی..."):
        if DEMO:
            F = demo_financial(_fs, _fe)
        else:
            F, _e = real_financial(_fs, _fe)
            _ERRORS.extend(_e)

    # ── KPI ──
    fk = F["kpis"]
    _fcards = (
        kpi_html("💰", "linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.36)",
                 fa_money(fk["total_rev"]), "درآمد فروش موفق", None) +
        kpi_html("⬇", "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.34)",
                 fa_money(fk["total_dep"]), "واریز به کیف‌پول", None) +
        kpi_html("⬆", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.30)",
                 fa_money(fk["total_with"]), "برداشت از کیف‌پول", None) +
        kpi_html("💼", "linear-gradient(135deg,#0891b2,#06b6d4)", "rgba(8,145,178,.30)",
                 fa_money(fk["wallet_bal"]), "موجودی آزاد کیف‌پول‌ها", None) +
        kpi_html("🔒", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.30)",
                 fa_money(fk["wallet_hold"]), "وجه امانی (hold)", None)
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(5,1fr)">{_fcards}</div>',
        unsafe_allow_html=True,
    )

    # ── Monthly revenue ──
    _ma, _mb = st.columns([3, 2])
    with _ma:
        with st.container(border=True):
            _mdf = F["monthly"]
            _mrev = to_float_series(_mdf["revenue"]) if not _mdf.empty else pd.Series(dtype=float)
            if _mdf.empty or _mrev.sum() == 0:
                card_title("📅 درآمد ماهانه")
                empty_state("داده‌ای موجود نیست.")
            else:
                _yt = _mrev / 10.0
                _div, _unit = unit_of(float(_yt.max()))
                card_title("📅 درآمد ماهانه", _unit)
                _colors_bar = [PAL[i % len(PAL)] for i in range(len(_mdf))]
                fig = go.Figure(go.Bar(
                    x=_mdf["month"], y=_yt / _div,
                    marker=dict(color=_colors_bar, line=dict(width=0)),
                    text=[fa(round(float(v), 1)) for v in _yt / _div],
                    textposition="auto",
                    textfont=dict(color="#fff", size=11, family=FONT),
                    hovertemplate="<b>%{x}</b><br>%{y:,.1f} " + _unit + "<extra></extra>",
                ))
                fig.update_layout(barcornerradius=8)
                fa_axis(fig, float((_yt / _div).max()), "y")
                st.plotly_chart(style_fig(fig, 280, bm=60), width="stretch", config=PLOT_CFG)
    with _mb:
        with st.container(border=True):
            card_title("🔄 ترکیب تراکنش‌ها", "کل تاریخ · حجم ریالی" if not DEMO else "حجم ریالی")
            _tx = F["tx_types"]
            if _tx.empty:
                empty_state("تراکنشی ثبت نشده.")
            else:
                _tx_lbls = [_TX_TYPES.get(str(t), (str(t),))[0] for t in _tx["type"]]
                _tx_clrs = [_TX_TYPES.get(str(t), (str(t), "#6b7280", "#f1f5f9"))[1] for t in _tx["type"]]
                fig = go.Figure(go.Pie(
                    labels=_tx_lbls, values=to_float_series(_tx["volume"]), hole=.58,
                    marker=dict(colors=_tx_clrs, line=dict(color="#fff", width=2)),
                    textinfo="percent+label", textfont=dict(family=FONT, size=11),
                    hovertemplate="<b>%{label}</b>: %{value:,}<extra></extra>",
                ))
                st.plotly_chart(style_fig(fig, 280, legend=False, lm=12), width="stretch", config=PLOT_CFG)

    # ── Wallet balance trend ──
    with st.container(border=True):
        _wt = F["wallet_trend"]
        _wnet = to_float_series(_wt["net"]) if not _wt.empty else pd.Series(dtype=float)
        if _wt.empty or _wnet.abs().sum() == 0:
            card_title("💹 جریان نقدی کیف‌پول")
            empty_state("واریز یا برداشتی در این بازه ثبت نشده.")
        else:
            _wb = _wnet / 10.0
            _wd, _wu = unit_of(float(_wb.abs().max()))
            card_title("💹 جریان نقدی خالص روزانه", f"{_wu} · واریز منهای برداشت")
            _jx2, _jt2 = jalali_x_ticks(_wt["d"])
            _y = _wb / _wd
            fig = go.Figure(go.Bar(
                x=_wt["d"], y=_y,
                marker=dict(color=["#10b981" if v >= 0 else "#ef4444" for v in _y],
                            line=dict(width=0)),
                hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y:,.1f} " + _wu + "<extra></extra>",
            ))
            fig.update_layout(barcornerradius=4)
            fig.update_xaxes(tickmode="array", tickvals=_jx2, ticktext=_jt2)
            fa_axis(fig, float(_y.abs().max()), "y", allow_neg=bool((_y < 0).any()))
            st.plotly_chart(style_fig(fig, 220), width="stretch", config=PLOT_CFG)

    # ── Monthly table + export ──
    if not _mdf.empty:
        with st.container(border=True):
            _mh1, _mh2 = st.columns([4, 1])
            with _mh1:
                card_title("📋 جدول درآمد ماهانه")
            with _mh2:
                _exp_fin = _mdf.copy()
                _exp_fin.columns = ["ماه", "درآمد (ریال)", "تعداد سفارش"]
                st.download_button(
                    "⬇ CSV", df_csv(_exp_fin), "monthly_revenue.csv", "text/csv",
                    key="dl_fin", use_container_width=True,
                )
            _rows_fin = ""
            for _, _r in _mdf.iterrows():
                _rows_fin += (
                    f"<tr><td>{escape_html(_safe_text(_r['month']))}</td>"
                    f"<td class='num'>{fa_money(to_float(_r['revenue']))}</td>"
                    f"<td class='num'>{fa(to_int(_r['orders']))}</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>ماه</th><th>درآمد</th><th>تعداد سفارش</th>'
                f'</tr></thead><tbody>{_rows_fin}</tbody></table>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — تحویل و حمل (Delivery operations)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "تحویل و حمل":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'چرخه‌ی محموله از ثبت بارنامه تا تأیید تحویل — مهلت‌ها، تأخیرها و عودت به مبدأ</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری داده تحویل..."):
        if DEMO:
            DL = demo_delivery(G_START, G_END)
        else:
            DL, _e = real_delivery(G_START, G_END)
            _ERRORS.extend(_e)

    _fn = DL["funnel"]
    _dl_delivered = _fn["delivered"] or 1
    _dl_cards = (
        kpi_html("🚚", "linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.36)",
                 fa(_fn["registered"]), "بارنامه ثبت‌شده", None) +
        kpi_html("✅", "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.34)",
                 fa(_fn["delivered"]), "تحویل تأییدشده", None) +
        kpi_html("⏰", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)",
                 fa(round(DL["on_time"] / _dl_delivered * 100, 1)) + "٪", "تحویل در مهلت", None) +
        kpi_html("⌛", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.30)",
                 fa(DL["expired"]), "مهلت گذشته بدون تأیید", None) +
        kpi_html("↩️", "linear-gradient(135deg,#9f1239,#e11d48)", "rgba(159,18,57,.30)",
                 fa(DL["returned"]), "عودت به مبدأ", None)
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(5,1fr)">{_dl_cards}</div>',
        unsafe_allow_html=True,
    )

    if DL["expired"] > 0:
        st.markdown(
            f'<div class="alert-warn">⌛ <b>{fa(DL["expired"])}</b> محموله رسیده ولی مهلت تأییدشان '
            'گذشته و نه تحویل خورده‌اند نه عودت — این‌ها در برزخ‌اند و تسویه‌شان راه نمی‌افتد.</div>',
            unsafe_allow_html=True,
        )

    _d1, _d2 = st.columns([3, 2])
    with _d1:
        with st.container(border=True):
            card_title("🔀 قیف چرخه‌ی حمل", "ثبت بارنامه ← رسیدن راننده ← تأیید تحویل")
            st.markdown(funnel_html([
                ("بارنامه ثبت‌شده", _fn["registered"], "#4f46e5"),
                ("راننده رسیده",    _fn["arrived"],    "#0891b2"),
                ("تحویل تأییدشده",  _fn["delivered"],  "#10b981"),
            ]), unsafe_allow_html=True)
    with _d2:
        with st.container(border=True):
            card_title("⏱️ میانگین زمان هر مرحله", "ساعت")

            def _dl_mini(label, value, color):
                st.markdown(
                    '<div style="display:flex;justify-content:space-between;align-items:baseline;'
                    'padding:.7rem 0;border-bottom:1px solid #f1f2f6">'
                    f'<span style="color:#6b7280;font-size:.82rem;font-weight:600">{label}</span>'
                    f'<b style="color:{color};font-size:1.15rem">{value}</b></div>',
                    unsafe_allow_html=True)

            _dl_mini("ثبت بارنامه تا رسیدن راننده", f'{fa(DL["avg_to_arrive"])} ساعت', "#4f46e5")
            _dl_mini("رسیدن تا تأیید خریدار", f'{fa(DL["avg_to_confirm"])} ساعت', "#0891b2")
            _dl_mini("تحویل در مهلت", fa(DL["on_time"]), "#16a34a")
            _dl_mini("تحویل با تأخیر", fa(DL["late"]), "#e11d48")

    _d3, _d4 = st.columns([2, 1])
    with _d3:
        with st.container(border=True):
            _tr = DL["trend"]
            if _tr.empty or _tr["delivered"].sum() == 0:
                card_title("📈 روند تحویل روزانه")
                empty_state("تحویلی در این بازه ثبت نشده.")
            else:
                card_title("📈 روند تحویل روزانه", "تعداد محموله")
                _jx3, _jt3 = jalali_x_ticks(_tr["d"])
                fig = go.Figure(go.Scatter(
                    x=_tr["d"], y=_tr["delivered"], mode="lines",
                    fill="tozeroy", fillcolor="rgba(16,185,129,.12)",
                    line=dict(color="#10b981", width=2.5, shape="spline"),
                    hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y} محموله<extra></extra>",
                ))
                fig.update_xaxes(tickmode="array", tickvals=_jx3, ticktext=_jt3)
                fa_axis(fig, float(_tr["delivered"].max()), "y")
                st.plotly_chart(style_fig(fig, 250), width="stretch", config=PLOT_CFG)
    with _d4:
        with st.container(border=True):
            card_title("📲 اعلام رسیدن از کجا آمد؟")
            _src = DL["sources"]
            if _src.empty:
                empty_state("اعلام رسیدنی ثبت نشده.")
            else:
                _sl = [ARRIVAL_SRC.get(str(x), (str(x), "#6b7280"))[0] for x in _src["arrival_source"]]
                _sc = [ARRIVAL_SRC.get(str(x), (str(x), "#6b7280"))[1] for x in _src["arrival_source"]]
                fig = go.Figure(go.Pie(
                    labels=_sl, values=_src["count"], hole=.58,
                    marker=dict(colors=_sc, line=dict(color="#fff", width=2)),
                    textinfo="percent+label", textfont=dict(family=FONT, size=11),
                    hovertemplate="<b>%{label}</b>: %{value}<extra></extra>",
                ))
                st.plotly_chart(style_fig(fig, 250, lm=12), width="stretch", config=PLOT_CFG)

    _pend = DL["pending"]
    if not _pend.empty:
        with st.container(border=True):
            _ph1, _ph2 = st.columns([4, 1])
            with _ph1:
                card_title("⏳ محموله‌های منتظر تأیید تحویل",
                           "مرتب بر اساس نزدیک‌ترین مهلت — منفی یعنی مهلت گذشته")
            with _ph2:
                st.download_button("⬇ CSV", df_csv(_pend), "pending_deliveries.csv", "text/csv",
                                   key="dl_pending", use_container_width=True)
            _prows = ""
            for _, _x in _pend.head(50).iterrows():
                _hl_raw = _x["hours_left"]
                if _hl_raw is None or pd.isna(_hl_raw):
                    _badge = '<span style="color:#64748b;font-weight:700">بدون مهلت</span>'
                else:
                    _hl = to_int(_hl_raw)
                    if _hl < 0:
                        _badge = f'<span style="color:#be123c;font-weight:800">{fa(abs(_hl))} ساعت گذشته</span>'
                    elif _hl <= 2:
                        _badge = f'<span style="color:#b45309;font-weight:800">{fa(_hl)} ساعت مانده</span>'
                    else:
                        _badge = f'<span style="color:#15803d;font-weight:700">{fa(_hl)} ساعت مانده</span>'
                _prows += (
                    f"<tr><td>{escape_html(_safe_text(_x['order']).translate(_FA))}</td>"
                    f"<td class='num'>{fa(round(to_float(_x['weight']) / 1000.0, 1))} تن</td>"
                    f"<td>{_badge}</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>سفارش</th><th>وزن</th><th>مهلت تأیید</th>'
                f'</tr></thead><tbody>{_prows}</tbody></table>',
                unsafe_allow_html=True,
            )
            if len(_pend) > 50 or (not DEMO and len(_pend) >= 100):
                st.caption(
                    f"نمایش {fa(min(len(_pend), 50))} مورد از {fa(len(_pend))} "
                    "(کوئری حداکثر ۱۰۰ محموله‌ی نزدیک‌تر به مهلت را می‌آورد)."
                )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — بدهی و تسویه (Debt & settlement)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "بدهی و تسویه":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'دفتر بدهی، سقف اعتبار، چرخه‌ی خسارت عودت و وجوه معلقِ تسویه</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری داده بدهی..."):
        if DEMO:
            DB = demo_debt(G_START, G_END)
        else:
            DB, _e = real_debt(G_START, G_END)
            _ERRORS.extend(_e)

    _hl = DB["holds"]
    _db_cards = (
        kpi_html("🧾", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.32)",
                 fa_money(DB["total_debt"]), "کل بدهی جاری", None) +
        kpi_html("👤", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)",
                 fa(DB["debtors_count"]), "کاربر بدهکار", None) +
        kpi_html("🚫", "linear-gradient(135deg,#9f1239,#be123c)", "rgba(159,18,57,.30)",
                 fa(DB["over_limit"]), "عبور از سقف اعتبار", None) +
        kpi_html("🏭", "linear-gradient(135deg,#7c3aed,#8b5cf6)", "rgba(124,58,237,.30)",
                 fa_money(_hl["supplier_debt"]), "بدهی معلق تأمین‌کننده", None) +
        kpi_html("💠", "linear-gradient(135deg,#0891b2,#06b6d4)", "rgba(8,145,178,.30)",
                 fa_money(_hl["supplier_vat"]), "مالیات امانی معلق", None) +
        kpi_html("↩️", "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.32)",
                 fa_money(_hl["buyer_refund"]), "استرداد معلق خریدار", None)
    )
    st.markdown(f'<div class="kpi-grid">{_db_cards}</div>', unsafe_allow_html=True)

    if DB["over_limit"] > 0:
        st.markdown(
            f'<div class="alert-danger">🚫 <b>{fa(DB["over_limit"])}</b> کاربر از سقف اعتبارش عبور کرده — '
            'ثبت سفارش و درخواست برداشت برایشان مسدود است تا بدهی تسویه شود.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="infobox">'
        '<b>🧾 بدهی از کجا می‌آید؟</b><br>'
        '<b>اضافه‌بار باسکول</b> وقتی وزن واقعی از وزن سفارش بیشتر درآید و خریدار مابه‌التفاوت '
        'را نپردازد؛ <b>خسارت عودت</b> فقط پس از تأیید خریدار ساخته می‌شود (تأیید بک‌آفیس '
        'به‌تنهایی بدهی نمی‌سازد)؛ <b>کسری باسکول</b> از سمت تأمین‌کننده. '
        'تنها نویسنده‌ی <b>debt_balance</b> سرویس <b>DebtEngine</b> است و هر تغییر یک ردیفِ '
        'تغییرناپذیر در <b>debt_entries</b> می‌گذارد — پس جمعِ دفتر همیشه باید با موجودیِ '
        'بدهی بخواند.'
        '</div>',
        unsafe_allow_html=True,
    )

    _b1, _b2 = st.columns([3, 2])
    with _b1:
        with st.container(border=True):
            _tr = DB["trend"]
            _t_inc = to_float_series(_tr["incurred"]) if not _tr.empty else pd.Series(dtype=float)
            _t_rep = to_float_series(_tr["repaid"]) if not _tr.empty else pd.Series(dtype=float)
            if _tr.empty or (_t_inc.sum() + _t_rep.sum()) == 0:
                card_title("📉 بدهی ایجادشده در برابر بازپرداخت")
                empty_state("در این بازه ردیفی در دفتر بدهی ثبت نشده.")
            else:
                _inc = _t_inc / 10.0
                _rep = _t_rep / 10.0
                _t_max = float(max(_inc.max(), _rep.max()))
                _dv, _du = unit_of(_t_max)
                card_title("📉 بدهی ایجادشده در برابر بازپرداخت", _du)
                _jx4, _jt4 = jalali_x_ticks(_tr["d"])
                fig = go.Figure()
                fig.add_bar(x=_tr["d"], y=_inc / _dv, name="بدهی جدید",
                            marker=dict(color="#ef4444", line=dict(width=0)))
                fig.add_bar(x=_tr["d"], y=-(_rep / _dv), name="بازپرداخت",
                            marker=dict(color="#10b981", line=dict(width=0)))
                fig.update_layout(barmode="relative", barcornerradius=4)
                fig.update_xaxes(tickmode="array", tickvals=_jx4, ticktext=_jt4)
                fa_axis(fig, _t_max / _dv, "y", allow_neg=True)
                st.plotly_chart(style_fig(fig, 260, legend=True), width="stretch", config=PLOT_CFG)
    with _b2:
        with st.container(border=True):
            card_title("🗂️ ترکیب دفتر بدهی", "حجم ریالی در بازه")
            _en = DB["entries"]
            if _en.empty:
                empty_state("ردیفی ثبت نشده.")
            else:
                _el = [DEBT_TYPES.get(str(t), (str(t),))[0] for t in _en["type"]]
                _ec = [DEBT_TYPES.get(str(t), (str(t), "#6b7280"))[1] for t in _en["type"]]
                fig = go.Figure(go.Pie(
                    labels=_el, values=to_float_series(_en["amount"]), hole=.58,
                    marker=dict(colors=_ec, line=dict(color="#fff", width=2)),
                    textinfo="percent+label", textfont=dict(family=FONT, size=11),
                    hovertemplate="<b>%{label}</b>: %{value:,}<extra></extra>",
                ))
                st.plotly_chart(style_fig(fig, 260, lm=12), width="stretch", config=PLOT_CFG)

    # ── چرخه‌ی خسارت عودت ──
    with st.container(border=True):
        card_title("↩️ چرخه‌ی خسارت عودت",
                   "بک‌آفیس تأیید می‌کند ← خریدار تأیید می‌کند (اینجا بدهی ساخته می‌شود) ← تسویه")
        _dm = DB["damages"]
        if _dm.empty:
            empty_state("خسارتی ثبت نشده.")
        else:
            _dm = _dm.set_index("state").reindex(list(RD_STATES)).fillna(0).reset_index()
            _cols = st.columns(len(RD_STATES))
            for _c, (_st_key, (_st_lbl, _st_clr)) in zip(_cols, RD_STATES.items()):
                _row = _dm[_dm["state"] == _st_key].iloc[0]
                with _c:
                    st.markdown(
                        f'<div style="border:1px solid {_st_clr}33;background:{_st_clr}0d;'
                        'border-radius:14px;padding:.85rem .7rem;text-align:center">'
                        f'<div style="font-size:.74rem;font-weight:700;color:{_st_clr};'
                        f'margin-bottom:.45rem">{_st_lbl}</div>'
                        f'<div style="font-size:1.45rem;font-weight:800;color:#0b1220;'
                        f'line-height:1.1">{fa(int(_row["count"]))}</div>'
                        f'<div style="font-size:.72rem;color:#6b7280;margin-top:.35rem">'
                        f'{fa_money(float(_row["amount"]))}</div></div>',
                        unsafe_allow_html=True,
                    )

    # ── بدهکاران ──
    _debtors = DB["debtors"]
    if _debtors.empty:
        empty_state("هیچ کاربری بدهی جاری ندارد.", icon="🧾")
    else:
        with st.container(border=True):
            _dh1, _dh2 = st.columns([4, 1])
            with _dh1:
                card_title("👤 بدهکاران", f"{fa(len(_debtors))} کاربر — مرتب بر اساس مبلغ بدهی")
            with _dh2:
                st.download_button("⬇ CSV", df_csv(_debtors), "debtors.csv", "text/csv",
                                   key="dl_debtors", use_container_width=True)
            _drows = ""
            for _, _x in _debtors.head(60).iterrows():
                _bal = to_float(_x["debt_balance"])
                _lim = to_float(_x["credit_limit"])
                if _bal > _lim:
                    _room = f'<span style="color:#be123c;font-weight:800">عبور از سقف — {fa_money(_bal - _lim)}</span>'
                else:
                    _room = f'<span style="color:#15803d;font-weight:700">{fa_money(_lim - _bal)} باقی‌مانده</span>'
                _drows += (
                    f"<tr><td>{escape_html(_safe_text(_x['mobile']).translate(_FA))}</td>"
                    f"<td class='num'>{fa_money(_bal)}</td>"
                    f"<td class='num'>{fa_money(_lim) if _lim > 0 else 'بدون اعتبار'}</td>"
                    f"<td>{_room}</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>موبایل</th><th>بدهی جاری</th><th>سقف اعتبار</th><th>وضعیت سقف</th>'
                f'</tr></thead><tbody>{_drows}</tbody></table>',
                unsafe_allow_html=True,
            )
            if len(_debtors) > 60 or DB["debtors_count"] > len(_debtors):
                st.caption(
                    f"نمایش {fa(min(len(_debtors), 60))} مورد از {fa(DB['debtors_count'])} بدهکار "
                    "(کوئری حداکثر ۱۰۰ بدهکار بزرگ‌تر را می‌آورد)."
                )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — Behavior & Search
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "رفتار و جستجو":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'تحلیل رفتار کاربران، جستجوها و گلوگاه‌های تبدیل — در بازه‌ی انتخابی</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری..."):
        if DEMO:
            B = demo_behavior(G_START, G_END)
        else:
            B, _e = real_behavior(G_START, G_END)
            _ERRORS.extend(_e)

    cards = (
        kpi_html("🔎", "linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.34)",
                 fa(B["searches_total"]), "کل جستجوها", None) +
        kpi_html("🚫", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.32)",
                 fa(B["zero_rate"]) + "٪", "جستجوی بدون‌نتیجه", None) +
        kpi_html("🛒", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)",
                 fa(B["abandon_rate"]) + "٪", "رهاسازی سبد", None) +
        kpi_html("🎯", "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.32)",
                 fa(B["view_purchase"]) + "٪", "بازدید → خرید", None)
    )
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns:repeat(4,1fr)">{cards}</div>',
                unsafe_allow_html=True)
    if B.get("search_since"):
        st.caption(f"🔎 جستجوها فقط {fa(SEARCH_RETENTION_DAYS)} روز نگه‌داری می‌شوند؛ آمارِ جستجو "
                   f"از {j_label(B['search_since'], 'full')} است، نه از ابتدای بازه.")
    if not DEMO:
        st.caption(
            "⏱️ توجه: جستجو، سبد و سفارش بر مبنای روز تهران محاسبه می‌شوند، ولی شاخص «بازدید → خرید» "
            "از `product_view_daily.view_date` / `DATE(viewed_at)` به UTC می‌خواند."
        )

    with st.container(border=True):
        card_title("📈 حجم جستجوی روزانه")
        tr = B["trend"]
        _tr_cnt = to_float_series(tr["count"]) if not tr.empty else pd.Series(dtype=float)
        if tr.empty or _tr_cnt.sum() == 0:
            empty_state("داده‌ای موجود نیست.")
        else:
            fig = go.Figure(go.Scatter(
                x=tr["d"], y=_tr_cnt, mode="lines",
                fill="tozeroy", fillcolor="rgba(79,70,229,.08)",
                line=dict(color="#4f46e5", width=2.5, shape="spline"),
                hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y} جستجو<extra></extra>",
            ))
            fa_axis(fig, float(_tr_cnt.max()), "y")
            st.plotly_chart(style_fig(fig, 220), width="stretch", config=PLOT_CFG)

    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            card_title("🔥 پرتکرارترین جستجوها", "تقاضای فعال")
            tp = B["top"]
            if tp.empty:
                empty_state("داده‌ای موجود نیست.")
            else:
                tp = tp.copy()
                tp["count"] = to_float_series(tp["count"])
                tp = tp.sort_values("count")
                fig = go.Figure(go.Bar(
                    x=tp["count"], y=tp["q"], orientation="h",
                    marker=dict(color="#4f46e5"),
                    text=[fa(to_int(v)) for v in tp["count"]], textposition="auto",
                    textfont=dict(color="#fff", family=FONT, size=11),
                    hovertemplate="<b>%{y}</b><br>%{x} بار<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, float(tp["count"].max()), "x")
                st.plotly_chart(style_fig(fig, 280, lm=150), width="stretch", config=PLOT_CFG)
    with s2:
        with st.container(border=True):
            card_title("⚠️ جستجوهای بدون‌نتیجه", "شکاف موجودی / تقاضا")
            zr = B["zero"]
            if zr.empty:
                st.success("هیچ جستجوی بدون‌نتیجه‌ای ثبت نشده.")
            else:
                zr = zr.copy()
                zr["count"] = to_float_series(zr["count"])
                zr = zr.sort_values("count")
                fig = go.Figure(go.Bar(
                    x=zr["count"], y=zr["q"], orientation="h",
                    marker=dict(color="#e11d48"),
                    text=[fa(to_int(v)) for v in zr["count"]], textposition="auto",
                    textfont=dict(color="#fff", family=FONT, size=11),
                    hovertemplate="<b>%{y}</b><br>%{x} بار بدون نتیجه<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, float(zr["count"].max()), "x")
                st.plotly_chart(style_fig(fig, 280, lm=150), width="stretch", config=PLOT_CFG)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — Cohort Retention
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "نگه‌داشت مشتری":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'نرخ بازگشت مشتری بر اساس ماه اولین خرید (Cohort Retention) — درصد مشتریانِ هر گروه که در ماه‌های بعد دوباره خرید کرده‌اند</p>',
        unsafe_allow_html=True,
    )

    # ── Manager-friendly explanation ──
    st.markdown(
        '<div class="infobox">'
        '<b>📖 این جدول چه می‌گوید؟</b><br>'
        'هر <b>ردیف = گروهی از مشتریان</b> که اولین خریدشان در همان ماه بوده (مثلاً «فروردین»).<br>'
        'هر <b>ستون = چند ماه بعد از اولین خرید</b> است (ماه ۰ = همان ماه اول، ماه ۱ = ماه بعد، ...).<br>'
        'عدد درون هر خانه = <b>چند درصد از آن گروه در آن ماه دوباره خرید کرده‌اند.</b><br>'
        '— رنگ <b>تیره‌تر = بازگشت بیشتر</b> — رنگ <b>روشن‌تر = ریزش بیشتر</b>.<br>'
        '<b>مثال:</b> اگر فروردین / ماه ۳ عدد ۴۵٪ باشد، یعنی ۴۵٪ از مشتریانی که برای اول‌بار '
        'در فروردین خرید کردند، در تیرماه هم برگشتند و خرید کردند.<br>'
        '<b>نرخ نگه‌داشت ماه ۱ زیر ۳۰٪ نشانه هشدار است</b> — باید روی تجربه کاربری اولین خرید کار کرد.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("محاسبه کوهورت..."):
        if DEMO:
            ret, sizes = demo_cohort()
        else:
            ret, sizes, _e = real_cohort()
            _ERRORS.extend(_e)

    if ret.empty:
        empty_state("برای محاسبه نگه‌داشت، حداقل به چند ماه سفارش موفق نیاز است (یا حالت داده نمونه را روشن کن).", icon="🗓️")
    else:
        with st.container(border=True):
            card_title("🗓️ ماتریس نگه‌داشت کوهورت", "درصد بازگشت")
            z = ret.values.astype(float)
            x_cols = list(ret.columns)
            ylab = [f"{c}  ({fa(to_int(sz))})" for c, sz in zip(ret.index, sizes)]
            annotations = []
            for r_i, row in enumerate(z):
                for c_i, val in enumerate(row):
                    if pd.notna(val) and math.isfinite(float(val)):
                        ink = "#ffffff" if float(val) >= 50.0 else "#1e1b4b"
                        annotations.append(dict(
                            x=x_cols[c_i], y=ylab[r_i],
                            text=fa(round(float(val), 1)) + "٪",
                            showarrow=False,
                            font=dict(family=FONT, size=11, color=ink),
                        ))
            fig = go.Figure(go.Heatmap(
                z=z, x=x_cols, y=ylab,
                colorscale=[[0, "#eef2ff"], [0.4, "#a5b4fc"], [0.7, "#6366f1"], [1, "#4338ca"]],
                zmin=0, zmax=100,
                hovertemplate="کوهورت %{y}<br>%{x}: %{z:.1f}٪<extra></extra>",
                xgap=4, ygap=4, showscale=False,
            ))
            fig.update_layout(annotations=annotations)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig, 340, lm=140), width="stretch", config=PLOT_CFG)

        with st.container(border=True):
            card_title("📉 منحنی میانگین نگه‌داشت", "میانگین همهٔ کوهورت‌ها")
            mean_ret = ret.mean(axis=0, skipna=True)
            fig = go.Figure(go.Scatter(
                x=list(ret.columns), y=mean_ret.values, mode="lines+markers",
                line=dict(color="#4f46e5", width=3, shape="spline"),
                marker=dict(size=9, color="#4f46e5", line=dict(color="#fff", width=2)),
                text=["" if pd.isna(v) else fa(round(float(v), 1)) + "٪" for v in mean_ret.values],
                hovertemplate="<b>%{x}</b><br>%{y:.1f}٪ بازگشت<extra></extra>",
            ))
            _mmax = float(mean_ret.max()) if mean_ret.notna().any() else 0.0
            fa_axis(fig, _mmax, "y")
            st.plotly_chart(style_fig(fig, 240), width="stretch", config=PLOT_CFG)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Inventory
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "موجودی انبار":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'پیش‌بینی تقاضای ۷ روز آینده — به‌صورت خودکار هر شب بروزرسانی می‌شود</p>',
        unsafe_allow_html=True,
    )

    with st.spinner("دریافت داده‌ها..."):
        if DEMO:
            inv = demo_inventory()
        else:
            inv, _e = real_inventory()
            _ERRORS.extend(_e)

    if inv.empty:
        empty_state("هنوز پیش‌بینی موجودی محاسبه نشده — job PredictInventoryNeeds را اجرا کن (یا حالت داده نمونه را روشن کن).", icon="📦")
    else:
        PRI = {
            "critical": ("بحرانی", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.3)", "#be123c", "#ffe4e6"),
            "high":     ("بالا",   "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.3)", "#b45309", "#fef3c7"),
            "normal":   ("معمولی", "linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.3)", "#3730a3", "#e0e7ff"),
            "low":      ("پایین",  "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.3)", "#15803d", "#dcfce7"),
        }

        counts = inv["priority"].value_counts().to_dict()
        cards = "".join(
            kpi_html("📦", PRI[key][1], PRI[key][2], fa(counts.get(key, 0)), f"اولویت {PRI[key][0]}", None)
            for key in ["critical", "high", "normal", "low"]
        )
        st.markdown(
            f'<div class="kpi-grid" style="grid-template-columns:repeat(4,1fr)">{cards}</div>',
            unsafe_allow_html=True,
        )

        opts = ["همه"] + [p for p in ["critical", "high", "normal", "low"] if p in inv["priority"].values]
        labels = {"همه": "همه", **{kk: PRI[kk][0] for kk in PRI}}
        sel = st.segmented_control(
            "فیلتر", opts, default="همه", key="inv_filter",
            format_func=lambda x: labels.get(x, x), label_visibility="collapsed",
        )

        sel = sel or "همه"
        fdf = (inv if sel == "همه" else inv[inv["priority"] == sel]).copy()
        fdf["تقاضای_۷_روز"] = to_float_series(fdf["تقاضای_۷_روز"])

        with st.container(border=True):
            card_title("📊 تقاضای پیش‌بینی‌شده به تفکیک محصول")
            fig = go.Figure()
            for key in ["critical", "high", "normal", "low"]:
                d = fdf[fdf["priority"] == key]
                if not d.empty:
                    fig.add_trace(go.Bar(
                        name=PRI[key][0], y=d["محصول"], x=d["تقاضای_۷_روز"], orientation="h",
                        marker=dict(color=PRI[key][3]),
                        hovertemplate="<b>%{y}</b><br>تقاضا: %{x}<extra></extra>",
                    ))
            fig.update_layout(barmode="stack", barcornerradius=6,
                              legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1))
            if not fdf.empty:
                tot_by_prod = float(fdf.groupby("محصول")["تقاضای_۷_روز"].sum().max())
                fa_axis(fig, tot_by_prod, "x")
            st.plotly_chart(style_fig(fig, max(320, 30 * len(fdf)), legend=True, lm=155, tm=34),
                            width="stretch", config=PLOT_CFG)

        st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            _ih1, _ih2 = st.columns([4, 1])
            with _ih1:
                card_title("📋 جدول کامل موجودی")
            with _ih2:
                st.download_button(
                    "⬇ CSV", df_csv(fdf.drop(columns=["priority"])), "inventory.csv", "text/csv",
                    key="dl_inv", use_container_width=True,
                )
            rows = ""
            for _, x in fdf.iterrows():
                lbl, _, _, fg, bg = PRI.get(x["priority"], ("—", "", "", "#475569", "#f1f5f9"))
                pill = f'<span class="pill" style="color:{fg};background:{bg}">{lbl}</span>'
                rows += (
                    f"<tr><td>{escape_html(_safe_text(x['محصول']))}</td>"
                    f"<td>{escape_html(_safe_text(x['واریانت']))}</td>"
                    f"<td>{escape_html(_safe_text(x['SKU']).translate(_FA))}</td>"
                    f"<td>{fa(to_int(x['موجودی_فعلی']))}</td>"
                    f"<td>{fa(round(to_float(x['سرعت_فروش']), 1))}</td>"
                    f"<td>{fa(to_int(x['تقاضای_۷_روز']))}</td>"
                    f"<td><b>{fa(to_int(x['پیشنهاد_شارژ']))}</b></td>"
                    f"<td>{pill}</td>"
                    f"<td style='color:#94a3b8'>{escape_html(_safe_text(x['وضعیت']))}</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>محصول</th><th>واریانت</th><th>SKU</th><th>موجودی</th><th>سرعت فروش</th>'
                '<th>تقاضای ۷ روز</th><th>پیشنهاد شارژ</th><th>اولویت</th><th>وضعیت</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — بازگشت مشتری (Win-Back)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "بازگشت مشتری":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'شناسایی مشتریانی که ریزش کرده یا در معرض ریزش هستند، توضیح مکانیزم «دلتنگتیم» و اقدامات بازگشت</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری..."):
        if DEMO:
            WB = demo_winback()
        else:
            WB, _e = real_winback()
            _ERRORS.extend(_e)

    # ── KPI cards ──
    cards = (
        kpi_html("⚠️", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)",
                 fa(WB["counts"].get("at_risk", 0)), "در معرض ریزش", None) +
        kpi_html("😴", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.32)",
                 fa(WB["counts"].get("hibernating", 0)), "خواب‌رفته", None) +
        kpi_html("💔", "linear-gradient(135deg,#9f1239,#be123c)", "rgba(159,18,57,.32)",
                 fa(WB["counts"].get("lost", 0)), "ازدست‌رفته", None) +
        kpi_html("💰", "linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.34)",
                 fa_money(WB["total_value"]), "ارزش کل CLV در خطر", None)
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(4,1fr)">{cards}</div>',
        unsafe_allow_html=True,
    )

    # ── Mechanism explanation ──
    st.markdown(
        '<div class="infobox">'
        '<b>📲 مکانیزم «دلتنگتیم» چطور کار می‌کند؟</b><br>'
        'هر روز job <b>CalculateCustomerRfm</b> روی تمام مشتریان اجرا می‌شود و بر اساس '
        '<b>R</b>ecency (آخرین خرید)، <b>F</b>requency (تعداد خرید) و <b>M</b>onetary (ارزش خرید) '
        'هر کاربر را در یکی از ۷ سگمنت می‌گذارد.<br>'
        'اگر مشتری از <b>«قهرمانان» یا «وفادار»</b> به '
        '<b>«در معرض ریزش» یا «خواب‌رفته» یا «ازدست‌رفته»</b> تغییر سگمنت دهد، '
        'رویداد <b>CustomerSegmentChanged</b> فیر می‌شود و لیسنر <b>SendWinBackOffer</b> '
        'یک کوپن تخفیف <b>۱۰٪ برای ۲ ماه</b> برای آن مشتری می‌سازد و ارسال می‌کند.<br>'
        '<b>این دقیقاً همان کاری است که اسنپ‌فود، دیجی‌کالا و سایر پلتفرم‌ها می‌کنند</b> — '
        'پیامک «دلتنگتیم» وقتی ارسال می‌شود که کاربر از «فعال» به «غیرفعال» shift کند، نه به‌صورت دستی.'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Segment guide ──
    with st.container(border=True):
        card_title("🗺️ راهنمای سگمنت‌های RFM", "دسته‌بندی کامل مشتریان و اقدام پیشنهادی")
        guide_html = (
            '<div class="guide-tbl">'
            '<div class="guide-head">'
            '<span></span><span>سگمنت</span><span>توضیح</span><span>اقدام پیشنهادی</span>'
            '</div>'
        )
        guide_html += "".join(
            f'<div class="guide-row">'
            f'<div class="guide-dot" style="background:{g["color"]}"></div>'
            f'<div class="guide-name">{g["fa"]}</div>'
            f'<div class="guide-mean">{g["desc"]}</div>'
            f'<div class="guide-act">{g["action"]}</div>'
            f'</div>'
            for g in SEG_GUIDE
        )
        guide_html += "</div>"
        st.markdown(guide_html, unsafe_allow_html=True)

    wb_customers = WB["customers"]

    if wb_customers.empty:
        empty_state("هیچ مشتری در معرض ریزش شناسایی نشده — ابتدا job CalculateCustomerRfm را اجرا کن یا حالت نمونه را روشن کن.", icon="🎉")
    else:
        # ── Recency distribution bar ──
        with st.container(border=True):
            card_title("📊 توزیع روزهای غیبت مشتریان در خطر")
            bin_lbl = ["زیر ۶۰ روز", "۶۰–۹۰ روز", "۹۰–۱۲۰ روز", "۱۲۰–۱۸۰ روز", "۱۸۰–۳۶۵ روز", "بالای ۱ سال"]
            bin_clr = ["#f59e0b", "#fb923c", "#ef4444", "#dc2626", "#be123c", "#9f1239"]
            cnts = bucket_counts(wb_customers["recency_days"], [60, 90, 120, 180, 365])
            fig = go.Figure(go.Bar(
                x=bin_lbl, y=cnts, marker=dict(color=bin_clr),
                text=[fa(c) for c in cnts], textposition="auto",
                textfont=dict(color="#fff", family=FONT, size=12),
                hovertemplate="<b>%{x}</b><br>%{y} مشتری<extra></extra>",
            ))
            fig.update_layout(barcornerradius=8)
            fa_axis(fig, max(cnts) if any(cnts) else 1, "y")
            st.plotly_chart(style_fig(fig, 240, lm=60, bm=60), width="stretch", config=PLOT_CFG)

        # ── Segment pie ──
        with st.container(border=True):
            card_title("🥧 ترکیب سگمنت‌های در خطر")
            # از شمارنده‌ی بدون LIMIT، نه از فهرستِ ۲۰۰تایی
            seg_counts = pd.Series({s: n for s, n in WB["counts"].items() if n}, dtype=int)
            seg_lbls = [WINBACK_SEGS.get(s, (s,))[0] for s in seg_counts.index]
            seg_clrs = [WINBACK_SEGS.get(s, (s, "#6b7280", "#f1f5f9"))[1] for s in seg_counts.index]
            fig = go.Figure(go.Pie(
                labels=seg_lbls, values=seg_counts.values, hole=.6,
                marker=dict(colors=seg_clrs, line=dict(color="#fff", width=2)),
                textinfo="percent+label", textfont=dict(family=FONT, size=12),
                hovertemplate="<b>%{label}</b>: %{value}<extra></extra>",
            ))
            total_wb = int(seg_counts.sum())
            fig.update_layout(annotations=[dict(
                text=fa(total_wb), x=.5, y=.5,
                font=dict(size=20, color="#0b1220", family=FONT), showarrow=False)])
            st.plotly_chart(style_fig(fig, 280, legend=False, lm=12), width="stretch", config=PLOT_CFG)

        # ── Customer list table ──
        with st.container(border=True):
            card_title("👥 لیست مشتریان نیازمند بازگشت", f"{fa(len(wb_customers))} مشتری — مرتب بر اساس روزهای غیبت")
            rows = ""
            for _, x in wb_customers.head(60).iterrows():
                seg_key = str(x["segment"])
                seg_lbl, fg, bg = WINBACK_SEGS.get(seg_key, ("—", "#6b7280", "#f1f5f9"))
                pill = f'<span class="pill" style="color:{fg};background:{bg}">{seg_lbl}</span>'
                rows += (
                    f"<tr>"
                    f"<td>{escape_html(_safe_text(x['mobile']).translate(_FA))}</td>"
                    f"<td>{pill}</td>"
                    f"<td style='font-weight:700;color:#b45309'>{fa(to_int(x['recency_days']))} روز</td>"
                    f"<td>{fa(to_int(x['frequency']))} بار</td>"
                    f"<td>{fa_money(to_float(x['monetary_total']))}</td>"
                    f"</tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>موبایل</th><th>سگمنت</th><th>روزهای غیبت</th><th>تعداد خرید</th><th>ارزش کل خرید</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True,
            )
            _wb_total = sum(WB["counts"].values())
            if len(wb_customers) > 60 or _wb_total > len(wb_customers):
                st.caption(
                    f"KPIها و نمودار دایره‌ای کل {fa(_wb_total)} مشتری در خطر را پوشش می‌دهند؛ "
                    f"هیستوگرام و جدول حداکثر ۲۰۰ مشتری تازه‌تر را می‌خوانند و جدول {fa(min(len(wb_customers), 60))} ردیف اول را نشان می‌دهد."
                )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE — رهاسازی سبد (Cart Abandonment Recovery)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "رهاسازی سبد":
    st.markdown(
        '<p style="color:#6b7280;font-size:.86rem;margin:.2rem 0 1.1rem;font-weight:500">'
        'سبدهای خریدی که ساخته شده‌اند اما به سفارش تبدیل نشده‌اند — فرصت بازیابی فروش با کد تخفیف</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری..."):
        if DEMO:
            AB = demo_abandonment()
        else:
            AB, _e = real_abandonment(G_START, G_END)
            _ERRORS.extend(_e)

    # ── KPI cards ──
    _ab_cards = (
        kpi_html("🛒", "linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)",
                 fa(AB["abandoned"]), "سبد رهاشده", None) +
        kpi_html("📉", "linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.30)",
                 fa(AB["abandon_rate"]) + "٪", "نرخ رهاسازی", None) +
        kpi_html("💸", "linear-gradient(135deg,#7c3aed,#8b5cf6)", "rgba(124,58,237,.30)",
                 fa_money(AB["lost_value"]), "ارزش از‌دست‌رفته", None) +
        kpi_html("♻️", "linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.32)",
                 fa_money(AB["recoverable"]), "قابل بازیابی (≈۱۰٪)", None)
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(4,1fr)">{_ab_cards}</div>',
        unsafe_allow_html=True,
    )

    # ── Mechanism explanation ──
    st.markdown(
        '<div class="infobox">'
        '<b>🛒 سبد رهاشده چیست و چطور بازیابی می‌شود؟</b><br>'
        'سبدی که مهلت پارکش تمام شده و به سفارش تبدیل نشده. بک‌اند پیش از حذفِ '
        'سبدِ منقضی، اسنپ‌شات کاملش را در جدول <b>abandoned_carts</b> ثبت می‌کند — '
        'همان چیزی که این تب می‌خواند.<br>'
        '<b>مکانیزم پیشنهادی بازیابی:</b> یک job شبانه این سبدها را پیدا می‌کند، '
        'برای صاحب سبد یک <b>کد تخفیف شخصی</b> می‌سازد (با همان '
        '<b>CouponService</b> که در «بازگشت مشتری» استفاده می‌شود) و پیامک '
        '«سبد خریدت منتظرته + ۱۰٪ تخفیف» می‌فرستد.<br>'
        '<b>تفاوت با «بازگشت مشتری»:</b> آنجا مشتریِ قدیمیِ غیرفعال را هدف می‌گیریم؛ '
        'اینجا کاربری که <b>همین حالا</b> قصد خرید داشته ولی نهایی نکرده — نرخ تبدیلِ '
        'این گروه معمولاً بسیار بالاتر است چون تمایل خریدش تازه است.'
        '</div>',
        unsafe_allow_html=True,
    )

    ab_carts = AB["carts"]
    if ab_carts.empty:
        empty_state("هیچ سبد رهاشده‌ای یافت نشد — یا همه سبدها تبدیل شده‌اند، یا حالت نمونه را روشن کن.", icon="🛒")
    else:
        # ── distribution by idle time + value ──
        _c1, _c2 = st.columns([3, 2])
        with _c1:
            with st.container(border=True):
                card_title("⏱️ مدت گذشته از انقضای سبد",
                           "هرچه تازه‌تر، شانس بازیابی بیشتر")
                _lbl = ["زیر ۱ روز", "۱–۳ روز", "۳–۷ روز", "۱–۲ هفته", "بیش از ۲ هفته"]
                _clr = ["#16a34a", "#f59e0b", "#fb923c", "#ef4444", "#9f1239"]
                _cnt = bucket_counts(ab_carts["hours_since"], [24, 72, 168, 336])
                fig = go.Figure(go.Bar(
                    x=_lbl, y=_cnt, marker=dict(color=_clr),
                    text=[fa(c) for c in _cnt], textposition="auto",
                    textfont=dict(color="#fff", family=FONT, size=12),
                    hovertemplate="<b>%{x}</b><br>%{y} سبد<extra></extra>",
                ))
                fig.update_layout(barcornerradius=8)
                fa_axis(fig, max(_cnt) if any(_cnt) else 1, "y")
                st.plotly_chart(style_fig(fig, 260, bm=56), width="stretch", config=PLOT_CFG)
        with _c2:
            with st.container(border=True):
                card_title("💰 شاخص‌های کلیدی")

                def _ab_mini(label, value, color):
                    st.markdown(
                        '<div style="display:flex;justify-content:space-between;align-items:baseline;'
                        'padding:.7rem 0;border-bottom:1px solid #f1f2f6">'
                        f'<span style="color:#6b7280;font-size:.82rem;font-weight:600">{label}</span>'
                        f'<b style="color:{color};font-size:1.15rem">{value}</b></div>',
                        unsafe_allow_html=True)

                _ab_mini("میانگین ارزش هر سبد رهاشده", fa_money(AB["avg_value"]), "#7c3aed")
                _ab_mini("سفارش‌های ثبت‌شده در بازه", fa(AB["placed"]), "#16a34a")
                _ab_mini("سبدهای رهاشده در بازه", fa(AB["abandoned"]), "#e11d48")
                _ab_mini("کل سبدهای به‌نتیجه‌رسیده و رهاشده", fa(AB["total_carts"]), "#4f46e5")
                _ab_mini("برآورد بازیابی با کوپن", fa_money(AB["recoverable"]), "#16a34a")

        # ── abandoned carts table ──
        with st.container(border=True):
            _th1, _th2 = st.columns([4, 1])
            with _th1:
                card_title("🛒 سبدهای رهاشده", f"{fa(len(ab_carts))} سبد — مرتب بر اساس ارزش")
            with _th2:
                st.download_button(
                    "⬇ CSV", df_csv(ab_carts), "abandoned_carts.csv", "text/csv",
                    key="dl_abandon", use_container_width=True,
                )
            rows = ""
            for _, x in ab_carts.head(60).iterrows():
                _hrs = max(to_int(x["hours_since"]), 0)
                _idle = f"{fa(_hrs)} ساعت" if _hrs < 48 else f"{fa(_hrs // 24)} روز"
                rows += (
                    f"<tr>"
                    f"<td>{escape_html(_safe_text(x['mobile']).translate(_FA))}</td>"
                    f"<td>{fa(to_int(x['items']))} قلم</td>"
                    f"<td class='num'>{fa_money(to_float(x['cart_value']))}</td>"
                    f"<td style='color:#b45309;font-weight:700'>{_idle}</td>"
                    f"</tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>موبایل</th><th>تعداد اقلام</th><th>ارزش سبد</th><th>از انقضا گذشته</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True,
            )
            if len(ab_carts) > 60 or AB["abandoned"] > len(ab_carts):
                st.caption(
                    f"KPIها کل {fa(AB['abandoned'])} سبد رهاشده‌ی بازه را می‌شمارند؛ "
                    f"نمودار، جدول و CSV به ۲۰۰ سبد پرارزش‌تر محدودند و جدول {fa(min(len(ab_carts), 60))} ردیف اول را نشان می‌دهد."
                )




# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 10 — Supplier (تأمین‌کننده)
# ═══════════════════════════════════════════════════════════════════════════════
elif tab == "تأمین‌کننده":
    start_date, end_date = G_START, G_END

    with st.spinner("در حال بارگذاری داده‌ها..."):
        if DEMO:
            S = demo_supplier(start_date, end_date)
        else:
            S, _e = real_supplier(start_date, end_date)
            _ERRORS.extend(_e)

    k = S["kpis"]
    G = {
        "indigo": ("linear-gradient(135deg,#4f46e5,#6366f1)", "rgba(79,70,229,.38)"),
        "green":  ("linear-gradient(135deg,#059669,#10b981)", "rgba(5,150,105,.34)"),
        "cyan":   ("linear-gradient(135deg,#0891b2,#06b6d4)", "rgba(8,145,178,.34)"),
        "violet": ("linear-gradient(135deg,#7c3aed,#8b5cf6)", "rgba(124,58,237,.34)"),
        "rose":   ("linear-gradient(135deg,#e11d48,#f43f5e)", "rgba(225,29,72,.32)"),
        "amber":  ("linear-gradient(135deg,#d97706,#f59e0b)", "rgba(217,119,6,.32)"),
    }
    _t = S["trend"]
    _tp_ser = to_float_series(_t["payout"]) if not _t.empty else pd.Series(dtype=float)
    _spk = spark_svg((_tp_ser / 10.0).tolist(), "#10b981") if not _t.empty else ""
    cards = (
        kpi_html("🏭", *G["indigo"], fa(k["approved"]),          "تأمین‌کننده فعال",   None) +
        kpi_html("💵", *G["green"],  fa_money(k["payout"]),      "تسویه در بازه",      None, _spk) +
        kpi_html("⏳", *G["amber"],  fa(k["pending"]),           "در صف تأیید",        None) +
        kpi_html("🧾", *G["cyan"],   fa(k["awaiting_doc_o"]),    "منتظر سند مؤدیان",   None) +
        kpi_html("⚠️", *G["rose"],   fa_money(k["debt"]),        "بدهی باز",           None) +
        kpi_html("🔒", *G["violet"], fa_money(k["vat_pending"]), "مالیات معلق",        None)
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

    # مالیاتِ معلق پولِ قفل‌شده است، نه درآمد — تا سندِ O نیاید در `balance_hold`
    # می‌ماند و تأمین‌کننده نمی‌تواند برداشتش کند.
    if k["awaiting_doc_o"] > 0:
        st.markdown(
            f'<div class="alert-warn">🧾 <b>{fa(k["awaiting_doc_o"])}</b> سفارشِ تسویه‌شده هنوز '
            f'سندِ مؤدیانِ تأمین‌کننده (سند O) نگرفته — تا آن زمان '
            f'<b>{fa_money(k["vat_pending"])}</b> مالیات در کیف پول قفل می‌ماند و قابلِ برداشت نیست.</div>',
            unsafe_allow_html=True,
        )
    if k["open_requests"] > 0:
        st.markdown(
            f'<div class="alert-warn">📨 <b>{fa(k["open_requests"])}</b> درخواستِ بازِ تأمین‌کننده '
            f'در صفِ بک‌آفیس منتظرِ بررسی است.</div>',
            unsafe_allow_html=True,
        )

    # ── Row A: payout trend (wide) + onboarding funnel ──
    a1, a2 = st.columns([2, 1])
    with a1:
        with st.container(border=True):
            if _t.empty or _tp_ser.sum() == 0:
                card_title("💵 روند تسویه با تأمین‌کننده")
                empty_state("در این بازه هیچ سفارشی تسویه نشده است.")
            else:
                yt = _tp_ser / 10.0                         # toman
                div, unit = unit_of(float(yt.max()))
                card_title("💵 روند تسویه با تأمین‌کننده", f"مبنا: تاریخ تسویه باسکول · {unit}")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=_t["d"], y=yt / div, mode="lines", name="پرداختی",
                    line=dict(color="#10b981", width=2.4, shape="spline"),
                    fill="tozeroy", fillcolor="rgba(16,185,129,.12)",
                ))
                _jx, _jt = jalali_x_ticks(_t["d"])
                fig.update_xaxes(tickmode="array", tickvals=_jx, ticktext=_jt)
                fa_axis(fig, float((yt / div).max()), "y")
                st.plotly_chart(style_fig(fig, 260), width="stretch", config=PLOT_CFG)
    with a2:
        with st.container(border=True):
            card_title("🏭 وضعیت تأمین‌کننده‌ها")
            f = S["funnel"]
            total = max(sum(f.values()), 1)
            rows = ""
            for key, (label, color, bg) in SUP_STATUS.items():
                n = f.get(key, 0)
                w = round(n / total * 100, 1)
                rows += (
                    f'<div style="margin-bottom:.75rem">'
                    f'<div style="display:flex;justify-content:space-between;font-size:.82rem;'
                    f'font-weight:700;margin-bottom:.3rem">'
                    f'<span style="color:{color}">{label}</span><span>{fa(n)}</span></div>'
                    f'<div style="height:8px;background:{bg};border-radius:99px;overflow:hidden">'
                    f'<div style="height:100%;width:{w}%;background:{color};border-radius:99px"></div>'
                    f'</div></div>'
                )
            st.markdown(rows, unsafe_allow_html=True)
            if f.get("rejected"):
                st.caption(
                    f"{fa(f['rejected'])} پروفایل ردشده — هرکدام دلیلِ ثبت‌شده دارد "
                    "و با ویرایشِ پروفایل دوباره وارد صف می‌شود."
                )

    # ── Row B: top suppliers ──
    with st.container(border=True):
        top = S["top"]
        if top.empty:
            card_title("🏆 تأمین‌کننده‌های برتر")
            empty_state("در این بازه تسویه‌ای ثبت نشده است.")
        else:
            card_title("🏆 تأمین‌کننده‌های برتر", "بر اساس مبلغِ خالصِ پرداختی در بازه")
            rows = ""
            for _, x in top.iterrows():
                _w = to_float(x["weight"])
                rows += (
                    f"<tr><td>{escape_html(_safe_text(x['supplier']))}</td>"
                    f"<td>{fa(to_int(x['orders']))}</td>"
                    f"<td class='num'>{fa_money(to_float(x['net_payout']))}</td>"
                    f"<td class='num'>{fa(round(_w / 1000.0, 1))} تن</td></tr>"
                )
            st.markdown(
                '<table class="tbl"><thead><tr>'
                '<th>تأمین‌کننده</th><th>سفارش تسویه‌شده</th><th>خالص پرداختی</th><th>وزن تحویلی</th>'
                f'</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True,
            )
            st.download_button("⬇ CSV", df_csv(top), "suppliers.csv", "text/csv",
                               key="dl_sup_top", use_container_width=True)

    # ── Row C: request queue + Doc-O aging ──
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            reqs = S["requests"]
            if reqs.empty:
                card_title("📨 صف درخواست‌ها")
                empty_state("درخواستِ بازی وجود ندارد.", "✅")
            else:
                card_title("📨 صف درخواست‌ها", "قدیمی‌ترین بالا")
                rows = ""
                for _, x in reqs.iterrows():
                    label, color = SUP_REQ_TYPES.get(
                        x["type"], (escape_html(_safe_text(x["type"])), "#6b7280"))
                    _h = max(to_int(x["age_hours"]), 0)
                    _age = f"{fa(_h)} ساعت" if _h < 48 else f"{fa(_h // 24)} روز"
                    _late = "color:#9f1239;font-weight:800" if _h >= 48 else "color:#64748b"
                    rows += (
                        f"<tr><td><span style='color:{color};font-weight:700'>{label}</span></td>"
                        f"<td>{escape_html(_safe_text(x['supplier']))}</td>"
                        f"<td style='{_late}'>{_age}</td></tr>"
                    )
                st.markdown(
                    '<table class="tbl"><thead><tr>'
                    '<th>نوع</th><th>تأمین‌کننده</th><th>سن درخواست</th>'
                    f'</tr></thead><tbody>{rows}</tbody></table>',
                    unsafe_allow_html=True,
                )
                if k["open_requests"] > len(reqs):
                    st.caption(
                        f"نمایش {fa(len(reqs))} درخواست قدیمی‌تر از مجموع {fa(k['open_requests'])} درخواست باز."
                    )
                st.caption(
                    "تأییدِ «لغو سفارش» خودش سفارش را لغو نمی‌کند — فقط درخواست را "
                    "می‌بندد. لغوِ واقعی از مسیرِ force-cancel و با تیکت و دلیل انجام می‌شود."
                )
    with c2:
        with st.container(border=True):
            aging = S["aging"]
            if aging.empty:
                card_title("🧾 منتظر سند مؤدیان")
                empty_state("همه‌ی سفارش‌های تسویه‌شده سند دارند.", "✅")
            else:
                card_title("🧾 منتظر سند مؤدیان", "مالیاتِ قفل‌شده تا ارسالِ سند O")
                rows = ""
                for _, x in aging.iterrows():
                    _d = to_int(x["days_open"])
                    _c = "#9f1239" if _d >= 14 else ("#b45309" if _d >= 7 else "#64748b")
                    rows += (
                        f"<tr><td>{escape_html(_safe_text(x['supplier']))}</td>"
                        f"<td style='direction:ltr;text-align:left'>"
                        f"{escape_html(_safe_text(x['order_number']))}</td>"
                        f"<td style='color:{_c};font-weight:700'>{fa(_d)} روز</td>"
                        f"<td class='num'>{fa_money(to_float(x['vat_held']))}</td></tr>"
                    )
                st.markdown(
                    '<table class="tbl"><thead><tr>'
                    '<th>تأمین‌کننده</th><th>شماره سفارش</th><th>باز از</th><th>مالیات قفل‌شده</th>'
                    f'</tr></thead><tbody>{rows}</tbody></table>',
                    unsafe_allow_html=True,
                )
                if k["awaiting_doc_o"] > len(aging):
                    st.caption(
                        f"نمایش {fa(len(aging))} سفارش قدیمی‌تر از مجموع {fa(k['awaiting_doc_o'])} سفارش بدون سند O."
                    )


# ═══════════════════════════════════════════════════════════════════════════════
# Diagnostic banner — فقط حالت واقعی: خطاهای کوئری را به‌جای «خالی» شدنِ بی‌صدا نشان می‌دهد
# ═══════════════════════════════════════════════════════════════════════════════
if not DEMO and _ERRORS:
    _seen: list[tuple[str, str]] = []
    for _pair in _ERRORS:
        if _pair not in _seen:
            _seen.append(_pair)
    with st.expander(
        f"⚠️ {fa(len(_seen), sep=False)} خطای فنی هنگام خواندن داده — برای رفع اشکال",
        expanded=False,
    ):
        st.caption(
            "بخش‌های زیر به‌جای داده، خالی نمایش داده شدند — جزئیات کامل در لاگ سرور ثبت شده است."
        )
        for _where, _msg in _seen:
            st.markdown(
                '<div style="padding:.35rem 0;border-bottom:1px solid #f1f2f6">'
                f'<b style="color:#0b1220;font-size:.84rem">{escape_html(_where)}</b>'
                '<div style="color:#9f1239;font-size:.76rem;direction:ltr;text-align:left;'
                f'font-family:monospace;margin-top:2px">{escape_html(_msg)}</div></div>',
                unsafe_allow_html=True,
            )
