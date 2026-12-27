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
    split_money,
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
    page_icon=":material/monitoring:",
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
  --bg:#f7f8fa; --card:#ffffff; --ink:#0f172a; --muted:#64748b;
  --soft:#94a3b8; --line:rgba(15,23,42,.08); --line-strong:rgba(15,23,42,.14);
  --primary:#4f46e5; --primary-soft:rgba(79,70,229,.08);
}
html,body,.stApp,[class*="css"],input,textarea,button,select{
  font-family:'Estedad','EstedadLatin',system-ui,sans-serif !important;
  direction:rtl !important;
}
.stApp{background:var(--bg) !important;}
[data-testid="stSidebar"]{
  background:#ffffff !important;
  border-left:1px solid var(--line) !important;
}
[data-testid="stSidebar"] > div:first-child{padding-top:1.1rem !important;}
#MainMenu,header,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],
[data-testid="stStatusWidget"],.stDeployButton{display:none !important;}
.block-container{padding:1.1rem 1.75rem 3.2rem !important; max-width:1480px !important;}

/* ── top bar ── */
.topbar{display:flex;align-items:center;justify-content:flex-start;gap:.75rem;width:100%;text-align:right;}
.brand-logo{
  width:38px;height:38px;border-radius:10px;flex:none;
  background:#4f46e5;color:#ffffff;
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 1px 2px rgba(15,23,42,.10), inset 0 1px 0 rgba(255,255,255,.16);
}
.brand-txt{flex:1;min-width:0;text-align:right;}
.brand-title{
  font-size:1.15rem;font-weight:700;margin:0;padding:0;line-height:1.25;
  text-align:right;color:var(--ink);letter-spacing:-.02em;white-space:nowrap;
}
.brand-meta{
  display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:3px;
}
.brand-sub{font-size:.73rem;color:var(--muted);font-weight:500;}
.mode-chip{
  display:inline-flex;align-items:center;gap:5px;font-size:.69rem;font-weight:600;
  padding:2px 9px;border-radius:999px;white-space:nowrap;line-height:1.45;
}
.mode-chip.demo{color:#92400e;background:#fffbeb;border:1px solid #fde68a;}
.mode-chip.live{color:#166534;background:#f0fdf4;border:1px solid #bbf7d0;}
.mode-dot{width:6px;height:6px;border-radius:999px;flex:none;}
.mode-chip.demo .mode-dot{background:#d97706;}
.mode-chip.live .mode-dot{background:#16a34a;}
.app-divider{border:none;border-top:1px solid var(--line);margin:.7rem 0 .85rem;}

/* ── alert & info callouts ── */
.alert-danger,.alert-warn{
  border-radius:10px;padding:.72rem 1rem;font-size:.82rem;font-weight:500;
  display:flex;align-items:center;gap:9px;margin-bottom:.9rem;line-height:1.6;
}
.alert-danger{background:#fef2f2;border:1px solid #fecaca;color:#991b1b;}
.alert-warn{background:#fffbeb;border:1px solid #fde68a;color:#92400e;}
.alert-danger b,.alert-warn b{font-weight:700;}
.alert-ic{flex:none;display:inline-flex;align-items:center;}

.infobox{
  background:#ffffff;border:1px solid var(--line);border-right:3px solid var(--primary);
  border-radius:10px;padding:.9rem 1.1rem;font-size:.82rem;color:#334155;
  line-height:1.95;margin-bottom:1rem;direction:rtl;text-align:right;
  box-shadow:0 1px 2px rgba(15,23,42,.02);
}
.infobox-title{
  display:flex;align-items:center;gap:7px;font-weight:700;color:var(--ink);
  font-size:.84rem;margin-bottom:.3rem;
}
.infobox b{color:var(--ink);font-weight:700;}

/* ── page subtitle ── */
.page-sub{
  color:var(--muted);font-size:.82rem;margin:.1rem 0 .95rem;
  font-weight:500;line-height:1.6;
}

/* ── download button ── */
[data-testid="stDownloadButton"] button{
  font-size:.74rem !important;padding:4px 12px !important;border-radius:8px !important;
  border:1px solid var(--line) !important;background:var(--card) !important;
  color:#475569 !important;font-weight:600 !important;min-height:32px !important;
  box-shadow:0 1px 2px rgba(15,23,42,.02) !important;
  transition:border-color .15s ease, color .15s ease !important;
}
[data-testid="stDownloadButton"] button:hover{
  border-color:var(--primary) !important;color:var(--primary) !important;
}

/* ── KPI grid ── */
.kpi-grid{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-bottom:1rem;}
.kpi{
  display:flex;flex-direction:column;justify-content:space-between;height:100%;
  background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:.88rem .95rem .82rem;box-shadow:0 1px 2px rgba(15,23,42,.03);
  transition:border-color .15s ease, box-shadow .15s ease;min-width:0;
}
.kpi:hover{border-color:var(--line-strong);box-shadow:0 4px 12px rgba(15,23,42,.05);}
.kpi-head{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:.62rem;}
.kpi-lbl{
  font-size:.71rem;color:var(--muted);font-weight:600;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
}
.kpi-ic{
  width:26px;height:26px;border-radius:7px;flex:none;
  display:inline-flex;align-items:center;justify-content:center;
  border:1px solid rgba(15,23,42,.05);
}
.kpi-body{margin-bottom:.2rem;}
.kpi-val{
  font-size:1.48rem;font-weight:700;line-height:1.15;letter-spacing:-.02em;
  color:var(--ink);font-variant-numeric:tabular-nums;
  direction:rtl !important;unicode-bidi:plaintext;text-align:right;white-space:nowrap;
}
.kpi-unit{
  font-size:.7rem;font-weight:500;color:var(--muted);margin-top:3px;
  min-height:1rem;line-height:1.25;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;
}
.kpi-foot{
  display:flex;align-items:flex-end;justify-content:space-between;gap:8px;
  margin-top:.5rem;min-height:24px;
}
.kpi-foot:empty{display:none;min-height:0;margin-top:0;}
.kpi-spark{flex:1;min-width:0;height:22px;display:flex;align-items:flex-end;}
.kpi-trend{
  font-size:.67rem;font-weight:600;padding:2px 7px;border-radius:999px;
  white-space:nowrap;line-height:1.4;border:1px solid transparent;
  font-variant-numeric:tabular-nums;flex:none;
}
.kpi-trend.up{color:#15803d;background:#f0fdf4;border-color:#bbf7d0;}
.kpi-trend.down{color:#be123c;background:#fff1f2;border-color:#fecdd3;}
.kpi-trend.flat{color:#64748b;background:#f8fafc;border-color:#e2e8f0;}

/* ── cards (st.container border) ── */
[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--card) !important;border:1px solid var(--line) !important;
  border-radius:12px !important;box-shadow:0 1px 2px rgba(15,23,42,.03) !important;
}
.card-h{
  display:flex;align-items:center;justify-content:space-between;gap:10px;
  margin-bottom:.45rem;
}
.card-t{
  font-size:.89rem;font-weight:700;color:var(--ink);
  display:inline-flex;align-items:center;gap:7px;line-height:1.3;
}
.card-t-ic{color:var(--muted);display:inline-flex;align-items:center;flex:none;}
.card-s{
  font-size:.7rem;color:var(--soft);font-weight:500;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;
}

/* ── mini stat rows ── */
.mini-row{
  display:flex;justify-content:space-between;align-items:baseline;gap:8px;
  padding:.82rem 0;border-bottom:1px solid rgba(15,23,42,.06);
}
.mini-row:last-child{border-bottom:none;}
.mini-lbl{color:var(--muted);font-size:.79rem;font-weight:500;}
.mini-val{font-size:1.05rem;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap;}

/* ── tables ── */
.tbl{width:100%;border-collapse:collapse;font-size:.82rem;}
.tbl th{
  text-align:right;color:var(--muted);font-weight:600;font-size:.71rem;
  padding:.58rem .72rem;border-bottom:1px solid var(--line);white-space:nowrap;
}
.tbl td{
  padding:.62rem .72rem;border-bottom:1px solid rgba(15,23,42,.045);
  color:#334155;font-weight:500;direction:rtl;
}
.tbl td.num{
  direction:rtl;unicode-bidi:plaintext;text-align:right;
  font-variant-numeric:tabular-nums;white-space:nowrap;
}
.tbl tr:last-child td{border-bottom:none;}
.tbl tr:hover td{background:#f8fafc;}
.pill{
  font-size:.69rem;font-weight:600;padding:3px 9px;border-radius:999px;
  display:inline-block;direction:rtl;unicode-bidi:plaintext;white-space:nowrap;
}
.inline-dot{
  display:inline-block;width:7px;height:7px;border-radius:999px;
  margin-left:6px;vertical-align:middle;
}
.inline-dot.danger{background:#e11d48;}

/* ── native widgets ── */
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{
  border-radius:9px !important;border-color:var(--line-strong) !important;
}
.stDateInput label,.stSelectbox label{
  font-weight:600 !important;color:#475569 !important;font-size:.75rem !important;
}
[data-testid="stExpander"]{
  border:1px solid var(--line) !important;border-radius:10px !important;
  background:var(--card) !important;
}
div[role="radiogroup"]{gap:.3rem;}
::-webkit-scrollbar{width:6px;height:6px;}
::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:999px;}
::-webkit-scrollbar-thumb:hover{background:#94a3b8;}

/* ── segmented controls: calm Linear rail ── */
div[data-testid="stButtonGroup"]{
  display:inline-flex !important;align-items:center !important;gap:3px !important;
  flex-wrap:wrap;background:rgba(15,23,42,.04) !important;
  border:1px solid var(--line) !important;border-radius:10px !important;
  padding:3px !important;width:auto !important;
}
div[data-testid="stButtonGroup"] button{
  border-radius:7px !important;border:1px solid transparent !important;
  background:transparent !important;color:#475569 !important;
  font-weight:600 !important;font-size:.78rem !important;
  padding:.32rem .66rem !important;min-height:30px !important;line-height:1.25 !important;
  box-shadow:none !important;white-space:nowrap !important;
  transition:color .15s ease, background .15s ease, border-color .15s ease !important;
}
div[data-testid="stButtonGroup"] button:hover{
  color:var(--ink) !important;background:rgba(255,255,255,.55) !important;
}
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]{
  background:#ffffff !important;border-color:rgba(15,23,42,.08) !important;
  color:var(--primary) !important;font-weight:700 !important;
  box-shadow:0 1px 2px rgba(15,23,42,.07) !important;
}
div[data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]:hover{
  background:#ffffff !important;color:var(--primary) !important;
}

/* ── single-row navigation bar (all 10 tabs on 1 horizontal row, full readable labels) ── */
.st-key-nav,.st-key-nav > div{width:100% !important;max-width:100% !important;}
.st-key-nav div[data-testid="stButtonGroup"]{
  display:flex !important;flex-direction:row !important;flex-wrap:nowrap !important;
  width:fit-content !important;max-width:100% !important;
  justify-content:flex-start !important;align-items:center !important;
  overflow-x:auto !important;scrollbar-width:none !important;gap:3px !important;
  padding:3px !important;margin-bottom:.35rem !important;
}
.st-key-nav div[data-testid="stButtonGroup"]::-webkit-scrollbar{display:none;}
.st-key-nav div[data-testid="stButtonGroup"] > div{
  display:flex !important;flex-direction:row !important;flex-wrap:nowrap !important;gap:3px !important;
}
.st-key-nav div[data-testid="stButtonGroup"] button{
  flex:0 0 auto !important;width:auto !important;min-width:fit-content !important;
  font-size:.77rem !important;padding:.34rem .74rem !important;
  min-height:32px !important;white-space:nowrap !important;justify-content:center !important;
}

/* ── mode switcher compact rail ── */
.st-key-mode{display:flex !important;justify-content:flex-end !important;}
.st-key-mode div[data-testid="stButtonGroup"]{
  display:inline-flex !important;flex-direction:row !important;flex-wrap:nowrap !important;
  width:max-content !important;
}
.st-key-mode div[data-testid="stButtonGroup"] button{
  flex:0 0 auto !important;width:auto !important;min-width:fit-content !important;
  font-size:.74rem !important;padding:.28rem .68rem !important;min-height:28px !important;
  white-space:nowrap !important;
}

/* ── native action button (refresh) ── */
[data-testid="stButton"] button{
  border-radius:9px !important;border:1px solid var(--line) !important;
  background:var(--card) !important;color:#475569 !important;
  font-weight:600 !important;font-size:.82rem !important;
  box-shadow:0 1px 2px rgba(15,23,42,.02) !important;
  transition:border-color .15s ease, color .15s ease !important;
  min-height:36px !important;padding:.25rem .65rem !important;
}
[data-testid="stButton"] button:hover{
  border-color:var(--primary) !important;color:var(--primary) !important;
}

/* ── CRITICAL: keep Plotly containers LTR so axis tick labels render properly ── */
[data-testid="stPlotlyChart"], [data-testid="stPlotlyChart"] *,
.js-plotly-plot, .js-plotly-plot *, .plot-container, .plot-container *{
  direction:ltr !important;
}

/* ── segment guide ── */
.guide-tbl{direction:rtl;width:100%;}
.guide-head,.guide-row{
  display:grid;
  grid-template-columns:14px minmax(115px,140px) minmax(0,1fr) minmax(220px,300px);
  gap:14px;align-items:center;
}
.guide-head{
  padding:.42rem .5rem .52rem;border-bottom:1px solid var(--line);
  font-size:.71rem;font-weight:600;color:var(--muted);
}
.guide-head span{text-align:right;}
.guide-row{padding:.65rem .5rem;border-bottom:1px solid rgba(15,23,42,.045);}
.guide-row:last-child{border-bottom:none;}
.guide-row:hover{background:#f8fafc;border-radius:8px;}
.guide-dot{width:10px;height:10px;border-radius:3px;}
.guide-name{font-weight:700;font-size:.82rem;color:var(--ink);text-align:right;}
.guide-mean{color:var(--muted);font-size:.78rem;line-height:1.6;text-align:right;}
.guide-act{color:#334155;font-size:.78rem;font-weight:500;line-height:1.6;text-align:right;
  unicode-bidi:plaintext;}

/* ── conversion funnel ── */
.funnel{direction:rtl;padding:.65rem .1rem .55rem;}
.fn-stage{margin-bottom:.1rem;}
.fn-row{display:flex;align-items:center;justify-content:space-between;margin-bottom:7px;gap:10px;}
.fn-label{font-weight:600;font-size:.82rem;color:var(--ink);display:flex;align-items:center;gap:7px;}
.fn-dot{width:9px;height:9px;border-radius:3px;flex:none;}
.fn-vals{
  display:inline-flex;align-items:baseline;gap:7px;font-size:.73rem;
  color:var(--muted);font-weight:500;white-space:nowrap;font-variant-numeric:tabular-nums;
}
.fn-vals b{color:var(--ink);font-size:.92rem;font-weight:700;}
.fn-pct{color:var(--soft);}
.fn-track{height:28px;background:#f1f5f9;border-radius:7px;overflow:hidden;}
.fn-fill{height:100%;border-radius:7px;min-width:6px;transition:width .35s ease;}
.fn-drop{
  display:flex;align-items:center;gap:6px;justify-content:center;
  font-size:.72rem;color:var(--muted);font-weight:500;padding:11px 0;
}
.fn-drop b{color:var(--primary);font-size:.79rem;font-weight:700;}
.fn-drop .ar{color:#cbd5e1;font-size:.8rem;line-height:1;}

/* ── responsive safeguard for narrow screens ── */
@media (max-width:1100px){
  .kpi-grid{grid-template-columns:repeat(3,minmax(0,1fr)) !important;}
}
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


# Monochrome Lucide-style inline SVG icon set (24×24 stroke grid)
_ICON_PATHS = {
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "wallet": '<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>',
    "package": '<path d="m7.5 4.27 9 5.15"/><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "user_check": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><polyline points="16 11 18 13 22 9"/>',
    "user_x": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><line x1="17" y1="8" x2="22" y2="13"/><line x1="22" y1="8" x2="17" y2="13"/>',
    "trending_up": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "trending_down": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "alert_triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "ban": '<circle cx="12" cy="12" r="10"/><line x1="4.93" y1="4.93" x2="19.07" y2="19.07"/>',
    "receipt": '<path d="M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1Z"/><path d="M14 8H8"/><path d="M16 12H8"/><path d="M13 16H8"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
    "bar_chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "pie_chart": '<path d="M21.21 15.89A10 10 0 1 1 8 2.83"/><path d="M22 12A10 10 0 0 0 12 2v10Z"/>',
    "list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "arrow_down_left": '<line x1="17" y1="7" x2="7" y2="17"/><polyline points="17 17 7 17 7 7"/>',
    "arrow_up_right": '<line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/>',
    "briefcase": '<rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "refresh": '<path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16"/><path d="M16 16h5v5"/>',
    "truck": '<path d="M14 18V6a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v11a1 1 0 0 0 1 1h2"/><path d="M15 18H9"/><path d="M19 18h2a1 1 0 0 0 1-1v-3.65a1 1 0 0 0-.22-.624l-3.48-4.35A1 1 0 0 0 17.52 8H14"/><circle cx="17" cy="18" r="2"/><circle cx="7" cy="18" r="2"/>',
    "check_circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "hourglass": '<path d="M5 22h14"/><path d="M5 2h14"/><path d="M17 22v-4.172a2 2 0 0 0-.586-1.414L12 12l-4.414 4.414A2 2 0 0 0 7 17.828V22"/><path d="M7 2v4.172a2 2 0 0 0 .586 1.414L12 12l4.414-4.414A2 2 0 0 0 17 6.172V2"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 5.5 5.5v0a5.5 5.5 0 0 1-5.5 5.5H11"/>',
    "git_merge": '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M6 21V9a9 9 0 0 0 9 9"/>',
    "smartphone": '<rect x="5" y="2" width="14" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/>',
    "factory": '<path d="M2 20a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V8l-7 5V8l-7 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2Z"/><path d="M17 18h1"/><path d="M12 18h1"/><path d="M7 18h1"/>',
    "coins": '<circle cx="8" cy="8" r="6"/><path d="M18.09 10.37A6 6 0 1 1 10.34 18"/><path d="M7 6h1v4"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "shopping_cart": '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/><path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>',
    "flame": '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "book_open": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "map": '<polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21"/><line x1="9" y1="3" x2="9" y2="18"/><line x1="15" y1="6" x2="15" y2="21"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "inbox": '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
}

# Accent tokens for refined subtle KPI badges (color, soft tint bg)
KPI_TONES = {
    "indigo": ("#4f46e5", "rgba(79,70,229,.08)"),
    "green":  ("#059669", "rgba(5,150,105,.08)"),
    "cyan":   ("#0284c7", "rgba(2,132,199,.08)"),
    "violet": ("#7c3aed", "rgba(124,58,237,.08)"),
    "rose":   ("#e11d48", "rgba(225,29,72,.08)"),
    "amber":  ("#d97706", "rgba(217,119,6,.09)"),
    "slate":  ("#475569", "rgba(71,85,105,.08)"),
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor", sw: float = 1.8) -> str:
    body = _ICON_PATHS.get(name, _ICON_PATHS["bar_chart"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{sw}" '
        f'stroke-linecap="round" stroke-linejoin="round" style="display:block;flex:none">'
        f'{body}</svg>'
    )


def alert_box(kind: str, icon: str, html_body: str) -> None:
    color = "#b91c1c" if kind == "danger" else "#b45309"
    st.markdown(
        f'<div class="alert-{kind}">'
        f'<span class="alert-ic">{svg_icon(icon, 16, color)}</span>'
        f'<span>{html_body}</span></div>',
        unsafe_allow_html=True,
    )


def info_box(icon: str, title: str, html_body: str) -> None:
    st.markdown(
        f'<div class="infobox">'
        f'<div class="infobox-title">{svg_icon(icon, 15, "#4f46e5")}<span>{title}</span></div>'
        f'{html_body}</div>',
        unsafe_allow_html=True,
    )


def mini_row(label: str, value: str, color: str = "#0f172a") -> None:
    st.markdown(
        '<div class="mini-row">'
        f'<span class="mini-lbl">{label}</span>'
        f'<span class="mini-val" style="color:{color}">{value}</span></div>',
        unsafe_allow_html=True,
    )


def kpi_html(icon: str, tone: str, value: str, label: str, trend=None,
             spark: str = "", unit: str = "", show_foot: bool = False) -> str:
    fg, bg = KPI_TONES.get(tone, KPI_TONES["indigo"])
    foot = ""
    if trend is not None or spark or show_foot:
        tr = trend_html(trend) if (trend is not None or show_foot) else ""
        sp = f'<div class="kpi-spark">{spark}</div>' if spark else ""
        foot = f"{tr}{sp}"
    unit_html = f'<div class="kpi-unit">{unit}</div>' if unit else ""
    return (
        f'<div class="kpi">'
        f'<div class="kpi-head">'
        f'<span class="kpi-lbl">{label}</span>'
        f'<span class="kpi-ic" style="background:{bg}">{svg_icon(icon, 14, fg)}</span>'
        f'</div>'
        f'<div class="kpi-body">'
        f'<div class="kpi-val">{value}</div>'
        f'{unit_html}'
        f'</div>'
        f'<div class="kpi-foot">{foot}</div>'
        f'</div>'
    )


def kpi_money_html(icon: str, tone: str, rial, label: str, trend=None,
                   spark: str = "", show_foot: bool = False) -> str:
    num, unit = split_money(rial)
    return kpi_html(icon, tone, num, label, trend=trend, spark=spark, unit=unit, show_foot=show_foot)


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


def style_fig(fig, h=240, legend=False, lm=52, bm=52, tm=14, rm=22):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#64748b", size=11),
        margin=dict(l=lm, r=rm, t=tm, b=bm), height=h, showlegend=legend,
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff", family=FONT, size=11), bordercolor="#0f172a"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#475569", size=10.5)),
    )
    fig.update_xaxes(
        automargin=True, gridcolor="rgba(15,23,42,.05)", linecolor="rgba(15,23,42,.10)",
        zeroline=False, tickfont=dict(family=FONT, size=10.5, color="#64748b"),
        ticks="outside", ticklen=5, tickcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(
        automargin=True, gridcolor="rgba(15,23,42,.06)", linecolor="rgba(15,23,42,.08)",
        zeroline=False, tickfont=dict(family=FONT, size=10.5, color="#64748b"),
        ticks="outside", ticklen=6, tickcolor="rgba(0,0,0,0)",
    )
    return fig


def donut_fig(labels, values, colors, center_top="", center_sub="", h=250,
              unit_label="مورد", legend=True, bm=54):
    """Clip-proof executive donut: inside-only labels >= 5%, horizontal legend below."""
    vals = [max(to_float(v), 0.0) for v in values]
    total = sum(vals) or 1.0
    txt = [f"{fa(round(v / total * 100.0, 1))}٪" if (v / total * 100.0) >= 5.0 else "" for v in vals]
    fig = go.Figure(go.Pie(
        labels=list(labels), values=vals, hole=.64, sort=False, direction="clockwise",
        marker=dict(colors=list(colors), line=dict(color="#ffffff", width=2)),
        text=txt, textinfo="text", textposition="inside", insidetextorientation="horizontal",
        textfont=dict(family=FONT, size=10, color="#ffffff"),
        hovertemplate=f"<b>%{{label}}</b><br>%{{value:,.0f}} {unit_label} (%{{percent:.1%}})<extra></extra>",
    ))
    if center_top:
        ann_html = f"<b style='font-size:17px;color:#0f172a'>{center_top}</b>"
        if center_sub:
            ann_html += f"<br><span style='font-size:10px;color:#64748b'>{center_sub}</span>"
        fig.update_layout(annotations=[dict(
            text=ann_html, x=.5, y=.5, showarrow=False, align="center",
            font=dict(family=FONT),
        )])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#64748b", size=11),
        height=h, showlegend=legend,
        margin=dict(l=8, r=8, t=12, b=bm if legend else 12),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff", family=FONT, size=11), bordercolor="#0f172a"),
        legend=dict(
            orientation="h", x=.5, xanchor="center", y=-.04, yanchor="top",
            bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color="#475569", size=10),
            itemwidth=30, tracegroupgap=2,
        ),
    )
    return fig


def card_title(title, sub="", icon=""):
    ic = f'<span class="card-t-ic">{svg_icon(icon, 15, "#64748b")}</span>' if icon else ""
    st.markdown(
        f'<div class="card-h"><span class="card-t">{ic}<span>{title}</span></span>'
        f'<span class="card-s">{sub}</span></div>',
        unsafe_allow_html=True,
    )


def empty_state(msg, icon="inbox"):
    """حالت خالیِ برندشده و یکدست با آیکون تک‌رنگ."""
    st.markdown(
        '<div style="text-align:center;padding:2rem 1rem 2.1rem">'
        f'<div style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:40px;height:40px;border-radius:10px;background:#f1f5f9;margin-bottom:.65rem">'
        f'{svg_icon(icon, 18, "#94a3b8")}</div>'
        '<div style="font-size:.82rem;font-weight:500;color:#64748b;direction:rtl;'
        f'line-height:1.8;max-width:30rem;margin:0 auto">{msg}</div></div>',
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
    target_rev = (560_000_000 * trend * weekly * noise).clip(min=40_000_000)
    daily_aov = r.normal(8_500_000, 6e5, n).clip(min=4_500_000)
    ord_daily = np.rint(target_rev / daily_aov).clip(min=1).astype(np.int64)
    # exact integer Rial totals consistent with daily order counts
    rev_rial = (np.rint((ord_daily * daily_aov) / 100_000.0) * 100_000).astype(np.int64)
    rev_series = pd.DataFrame({"d": days, "total": rev_rial, "orders": ord_daily})

    total_rev = int(rev_series["total"].sum())
    total_orders = int(rev_series["orders"].sum())
    aov = int(round(total_rev / max(total_orders, 1)))

    # 7 live RFM segments — total_customers == active + churned == sum(rfm["count"])
    rfm = pd.DataFrame({
        "segment": [
            "قهرمانان", "وفادار", "مستعد وفاداری", "تازه‌وارد",
            "در معرض ریزش", "خواب‌رفته", "ازدست‌رفته",
        ],
        "count": [168, 251, 134, 62, 173, 141, 318],
    })
    customers = int(rfm["count"].sum())
    churned = int(rfm.loc[rfm["segment"] == "ازدست‌رفته", "count"].iloc[0])
    active = customers - churned

    kpis = {
        "revenue":    (total_rev, 12.4),
        "orders":     (total_orders, 8.1),
        "customers":  (customers, 5.7),
        "active":     (active, 6.9),
        "churned":    (churned, -3.2),
        "churn_rate": (round(churned / customers * 100, 1), -1.4),
    }

    # Coherent B2B conversion funnel: searches > carts > orders == completed_orders
    carts = max(total_orders + 1, int(round(total_orders / 0.285)))
    searches = max(carts + 1, int(round(carts / 0.26)))
    funnel = {"searches": searches, "carts": carts, "orders": total_orders}

    tp = _rng(3)
    top = pd.DataFrame({
        "محصول": PRODUCTS[:6],
        "وزن": tp.integers(420, 1850, 6) * 1000,          # کیلوگرم، مثل order_items.weight
    }).sort_values("وزن", ascending=False).reset_index(drop=True)

    # فقط وضعیت‌های زنده‌ی `Order::STATUS_*` — `delivered` برابر سفارش تکمیل‌شده است
    # تا مجموع دونات («کل سفارش‌ها») همیشه >= سفارش تکمیل‌شده بماند.
    order_status = pd.DataFrame({
        "status": ["delivered", "shipped", "processing", "partially_delivered",
                   "reserved", "awaiting_weight_correction", "returned_to_origin", "cancelled"],
        "count": [
            total_orders,
            max(1, int(round(total_orders * 0.14))),
            max(1, int(round(total_orders * 0.09))),
            max(1, int(round(total_orders * 0.04))),
            max(1, int(round(total_orders * 0.06))),
            max(1, int(round(total_orders * 0.02))),
            max(1, int(round(total_orders * 0.01))),
            max(1, int(round(total_orders * 0.05))),
        ],
    })

    # توزیع روز هفته طوری نرمال می‌شود که جمع دقیقاً برابر کل درآمد شود.
    wd = _rng(5)
    wmul = np.array([1.05, 0.98, 1.08, 1.12, 1.18, 0.72, 0.46]) * wd.normal(1, 0.04, 7)
    wmul = wmul / wmul.sum()
    wd_vals = np.rint(total_rev * wmul).astype(np.int64)
    wd_vals[-1] += total_rev - int(wd_vals.sum())
    weekday = pd.DataFrame({"day": WEEK, "total": wd_vals})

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
        "aov": aov,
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
    dash = demo_dashboard(start, end)
    fn = dash["funnel"]
    searches_total = int(fn["searches"])
    days = pd.date_range(start, end)
    weights = r.normal(1.0, 0.16, len(days)).clip(min=0.35)
    weights = weights / weights.sum()
    daily_counts = np.rint(searches_total * weights).astype(np.int64)
    daily_counts[-1] += searches_total - int(daily_counts.sum())
    if daily_counts[-1] < 0:
        daily_counts = np.maximum(daily_counts, 0)
        searches_total = int(daily_counts.sum())
    trend = pd.DataFrame({"d": days, "count": daily_counts})

    qs = ["میلگرد ۱۴", "سیمان پاکتی", "تیرآهن ۱۸", "آجر سفال", "ورق سیاه",
          "میلگرد ۱۶", "نبشی ۵", "پروفیل ۴۰", "ناودانی ۱۰", "سیمان فله"]
    q_weights = np.sort(r.uniform(0.3, 1.0, len(qs)))[::-1]
    q_share = q_weights / q_weights.sum() * 0.28
    top_counts = np.maximum(1, np.rint(searches_total * q_share).astype(np.int64))
    top = pd.DataFrame({"q": qs, "count": sorted(top_counts.tolist(), reverse=True)})

    zero_total = int(round(searches_total * 0.142))
    zq = ["لوله مانیسمان", "شیرآلات بهداشتی", "کاشی دیواری", "گچ سفیدکاری",
          "رنگ نسوز", "عایق رطوبتی", "موزاییک حیاطی"]
    z_weights = np.sort(r.uniform(0.25, 1.0, len(zq)))[::-1]
    z_share = z_weights / z_weights.sum() * 0.35
    zero_counts = np.maximum(1, np.rint(zero_total * z_share).astype(np.int64)) if zero_total > 0 else np.zeros(len(zq), dtype=np.int64)
    zero = pd.DataFrame({"q": zq, "count": sorted(zero_counts.tolist(), reverse=True)})

    views = max(fn["orders"] + 1, int(round(searches_total * 2.15)))
    return {
        "searches_total": searches_total,
        "zero_rate": round(zero_total / searches_total * 100, 1) if searches_total else 0.0,
        "abandon_rate": round((1 - fn["orders"] / fn["carts"]) * 100, 1) if fn["carts"] else 0.0,
        "view_purchase": round(fn["orders"] / views * 100, 1) if views else 0.0,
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
    dash = demo_dashboard(start, end)
    rs = dash["revenue_series"]
    days = rs["d"]
    n = len(days)
    rev_df = jalali_months(pd.DataFrame({"d": days, "revenue": rs["total"], "orders": rs["orders"]}))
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
        "action": "<span class=\"inline-dot danger\"></span>پیامک «دلتنگتیم» + کد تخفیف ۱۰٪ دوماهه (SendWinBackOffer)",
    },
    {
        "seg": "hibernating", "fa": "خواب‌رفته",      "color": "#ef4444",
        "desc": "غیرفعال برای مدت طولانی؛ تلاش بیشتری برای بازگشت نیاز دارد",
        "action": "<span class=\"inline-dot danger\"></span>کمپین بازگشت قوی‌تر: تخفیف استثنایی، تماس مستقیم فروش",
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


def demo_abandonment(start: date | None = None, end: date | None = None) -> dict:
    if start is None or end is None:
        end = tehran_today()
        start = end - timedelta(days=89)
    span = max(1, (end - start).days + 1)
    r = _rng(71)
    placed = max(4, int(round(span * 1.32)))
    abandoned = max(1, int(round(placed * 0.22)))
    n_rows = min(abandoned, 200)
    max_hours = max(2, span * 24)
    mobiles = [f"۰۹{fa(r.integers(100000000, 399999999), sep=False)}" for _ in range(n_rows)]
    hours = r.integers(1, max_hours + 1, n_rows)
    items = r.integers(1, 7, n_rows)
    value = (r.integers(8, 220, n_rows) * 1_000_000).astype(np.int64)
    df = pd.DataFrame({
        "mobile": mobiles, "hours_since": hours, "items": items, "cart_value": value,
    }).sort_values("cart_value", ascending=False).reset_index(drop=True)
    if abandoned == n_rows:
        lost_value = int(df["cart_value"].sum())
    else:
        lost_value = int(round(float(df["cart_value"].mean()) * abandoned))
    total_carts = abandoned + placed
    return {
        "carts": df,
        "total_carts": total_carts,
        "placed": placed,
        "abandoned": abandoned,
        "abandon_rate": round(abandoned / total_carts * 100, 1),
        "lost_value": lost_value,
        "recoverable": int(lost_value * RECOVERY_RATE),
        "avg_value": int(lost_value // abandoned) if abandoned else 0,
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
    days = pd.date_range(start, end)
    n_days = len(days)
    daily_del = np.rint(r.normal(4.3, 1.8, n_days).clip(min=1)).astype(np.int64)
    trend = pd.DataFrame({"d": days, "delivered": daily_del})
    delivered = int(trend["delivered"].sum())
    late = int(round(delivered * 0.12))
    on_time = delivered - late
    returned = int(round(delivered * 0.045)) if delivered >= 10 else 0
    expired = int(round(delivered * 0.065)) if delivered >= 10 else 0
    arrived = delivered + returned + expired
    in_transit = max(1, int(round(arrived * 0.12)))
    registered = arrived + in_transit
    driver_link = int(round(arrived * 0.82))
    backoffice = arrived - driver_link
    n_pend = min(12, expired) if expired > 0 else 0
    if n_pend > 0:
        pending = pd.DataFrame({
            "order": [f"EZ-۱۴۰۴{i:04d}".translate(_FA) for i in range(1, n_pend + 1)],
            "hours_left": r.integers(-40, 5, n_pend),
            "weight": r.integers(3, 26, n_pend) * 1000,
        }).sort_values("hours_left").reset_index(drop=True)
    else:
        pending = pd.DataFrame(columns=["order", "hours_left", "weight"])
    return {
        "funnel": {"registered": registered, "arrived": arrived, "delivered": delivered},
        "on_time": on_time, "late": late, "expired": expired, "returned": returned,
        "avg_to_arrive": 38.4, "avg_to_confirm": 3.1,
        "sources": pd.DataFrame({"arrival_source": ["driver_link", "backoffice"], "count": [driver_link, backoffice]}),
        "trend": trend,
        "pending": pending,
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
# توجه: `orders` هیچ ستونِ `supplier_user_id` ندارد — تأمین‌کننده روی **سطرهای**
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
if st.session_state.demo:
    _fresh = (
        '<span class="mode-chip demo">'
        '<span class="mode-dot"></span>داده‌ی نمونه — بدون اتصال به دیتابیس</span>'
    )
else:
    _ts, _fresh_errs = data_freshness()
    _ERRORS.extend(_fresh_errs)
    if _ts is not None:
        _when = f'{j_label(_ts.date(), "full")} · {_ts.strftime("%H:%M").translate(_FA)}'
        _fresh = (
            '<span class="mode-chip live">'
            f'<span class="mode-dot"></span>آخرین سفارش در داده: {_when}</span>'
        )
    else:
        _fresh = (
            '<span class="mode-chip live">'
            '<span class="mode-dot"></span>متصل به داده‌ی واقعی</span>'
        )

_brand_col, _mode_col, _ref_col = st.columns([2.9, 1.25, 0.25], vertical_alignment="center")
with _brand_col:
    st.markdown(
        '<div class="topbar">'
        f'<div class="brand-logo">{svg_icon("zap", 18, "#ffffff", 2.0)}</div>'
        '<div class="brand-txt">'
        '<div class="brand-title">EliteZone Analytics</div>'
        '<div class="brand-meta">'
        '<span class="brand-sub">هوش تجاری · فروش · مشتری · تأمین · موجودی</span>'
        f'{_fresh}'
        '</div></div></div>',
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
    if st.button(" ", icon=":material/refresh:", help="پاک کردن کش و بازخوانی داده‌ها",
                 use_container_width=True, key="topbar_refresh"):
        st.cache_data.clear()
        st.rerun()

st.markdown('<hr class="app-divider">', unsafe_allow_html=True)

tab = st.segmented_control(
    "بخش",
    ["داشبورد", "مالی", "تحویل", "بدهی", "تأمین‌کننده",
     "رفتار", "نگه‌داشت", "موجودی", "بازگشت", "سبد رها"],
    default="داشبورد", key="nav", label_visibility="collapsed",
) or "داشبورد"
DEMO = st.session_state.demo

# ═══════════════════════════════════════════════════════════════════════════════
# Global date filter (sidebar) — one source of truth for all date-aware tabs
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div style="font-size:.9rem;font-weight:700;color:#0f172a;margin:.1rem 0 .25rem;'
        f'display:flex;align-items:center;gap:7px">{svg_icon("calendar", 15, "#4f46e5")}<span>فیلتر سراسری</span></div>'
        '<div style="font-size:.73rem;color:#64748b;margin-bottom:.95rem;line-height:1.7">'
        'روی داشبورد، مالی، تحویل، بدهی، تأمین‌کننده، رفتار و سبد رها اعمال می‌شود.</div>',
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
        '<div style="margin-top:.85rem;padding:.55rem .75rem;background:#f8fafc;'
        'border:1px solid rgba(15,23,42,.08);border-radius:9px;font-size:.75rem;'
        'color:#334155;font-weight:600;text-align:center;direction:rtl">'
        f'{j_label(G_START, "full")} تا {j_label(G_END, "full")}</div>',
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
    _rs = D["revenue_series"]
    _spk_rev = spark_svg((to_float_series(_rs["total"]) / 10.0).tolist(), "#4f46e5", h=22) if not _rs.empty else ""
    _spk_ord = spark_svg(to_float_series(_rs["orders"]).tolist(), "#059669", h=22) if (not _rs.empty and "orders" in _rs.columns) else ""
    cards = (
        kpi_money_html("wallet", "indigo", k["revenue"][0], "درآمد", k["revenue"][1], _spk_rev, show_foot=True) +
        kpi_html("package", "green", fa(k["orders"][0]), "سفارش موفق", k["orders"][1], _spk_ord, unit="سفارش", show_foot=True) +
        kpi_html("users", "cyan", fa(k["customers"][0]), "کل مشتریان", k["customers"][1], unit="مشتری", show_foot=True) +
        kpi_html("user_check", "violet", fa(k["active"][0]), "مشتریان فعال", k["active"][1], unit="مشتری", show_foot=True) +
        kpi_html("user_x", "rose", fa(k["churned"][0]), "ریزش مشتری", k["churned"][1], unit="مشتری", show_foot=True) +
        kpi_html("trending_down", "amber", fa(k["churn_rate"][0]), "نرخ ریزش", k["churn_rate"][1], unit="درصد از کل", show_foot=True)
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

    # ── KPI alerts ──
    _cr = k["churn_rate"][0]
    if _cr >= 25:
        alert_box(
            "danger", "alert_triangle",
            f'نرخ ریزش مشتری به <b>{fa(_cr)}٪</b> رسیده است — در تب «بازگشت» کمپین win-back را فعال کنید.',
        )
    elif _cr >= 15:
        alert_box(
            "warn", "alert_triangle",
            f'نرخ ریزش <b>{fa(_cr)}٪</b> — در آستانه‌ی هشدار است. بررسی سگمنت‌های در معرض ریزش توصیه می‌شود.',
        )

    # ── Row A: revenue (wide) + order status ──
    a1, a2 = st.columns([2, 1])
    with a1:
        with st.container(border=True):
            df_rev = D["revenue_series"]
            if df_rev.empty:
                card_title("روند فروش", icon="trending_up")
                empty_state("داده‌ای برای این بازه وجود ندارد.")
            else:
                yt = to_float_series(df_rev["total"]) / 10.0     # toman
                div, unit = unit_of(float(yt.max()))
                y_act = yt / div
                fc = forecast_series(df_rev["d"], y_act.tolist(), horizon=7)
                card_title("روند فروش",
                           f"{unit} · روزانه" + (" · ۷ روز پیش‌بینی" if fc else ""),
                           icon="trending_up")
                fig = go.Figure(go.Scatter(
                    x=df_rev["d"], y=y_act, mode="lines",
                    fill="tozeroy", fillcolor="rgba(79,70,229,.06)",
                    line=dict(color="#4f46e5", width=2.2, shape="spline"),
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
                        fillcolor="rgba(99,102,241,.10)", line=dict(width=0),
                        hoverinfo="skip", showlegend=False))
                    fig.add_trace(go.Scatter(x=_bx, y=_by, mode="lines",
                        line=dict(color="#6366f1", width=2.0, dash="dash"),
                        hovertemplate="<b>%{x|%Y/%m/%d}</b><br>پیش‌بینی: %{y:,.1f} " + unit + "<extra></extra>"))
                    _axis_max = max(_axis_max, float(max(fc["hi"])))
                    _tick_dates += list(fc["dates"])
                _jx_vals, _jx_txt = jalali_x_ticks(_tick_dates)
                fig.update_xaxes(tickmode="array", tickvals=_jx_vals, ticktext=_jx_txt)
                fa_axis(fig, _axis_max, "y")
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_fig(fig, 306, lm=54, bm=56, rm=24, tm=14),
                                width="stretch", config=PLOT_CFG)
    with a2:
        with st.container(border=True):
            card_title("وضعیت سفارش‌ها",
                       "کل تاریخ" if not DEMO else "شامل در جریان و لغوشده",
                       icon="receipt")
            os_df = D["order_status"]
            if os_df.empty:
                empty_state("سفارشی ثبت نشده.")
            else:
                _os_vals = to_float_series(os_df["count"])
                labels = [STATUS.get(s, (str(s),))[0] for s in os_df["status"]]
                colors = [STATUS.get(s, (s, "#475569", "#e5e7eb"))[1] for s in os_df["status"]]
                fig = donut_fig(
                    labels, _os_vals, colors,
                    center_top=fa(int(_os_vals.sum())),
                    center_sub="کل سفارش‌ها",
                    h=306, unit_label="سفارش", legend=True, bm=78,
                )
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    # ── Row B: weekday + funnel + RFM ──
    b1, b2, b3 = st.columns(3)
    with b1:
        with st.container(border=True):
            wd = D["weekday"]
            _wd_vals = to_float_series(wd["total"]) if not wd.empty else pd.Series(dtype=float)
            if wd.empty or _wd_vals.sum() == 0:
                card_title("فروش بر اساس روز هفته", icon="calendar")
                empty_state("داده‌ای موجود نیست.")
            else:
                yt = _wd_vals / 10.0
                div, unit = unit_of(float(yt.max()))
                card_title("فروش بر اساس روز هفته", unit, icon="calendar")
                ymax = int(_wd_vals.idxmax())
                colors = ["#e0e7ff"] * len(wd)
                if 0 <= ymax < len(colors):
                    colors[ymax] = "#4f46e5"
                fig = go.Figure(go.Bar(
                    x=wd["day"], y=yt / div,
                    marker=dict(color=colors),
                    hovertemplate="<b>%{x}</b><br>%{y:,.1f} " + unit + "<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, (yt / div).max(), "y")
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_fig(fig, 276, lm=52, bm=56), width="stretch", config=PLOT_CFG)
    with b2:
        with st.container(border=True):
            _since = D.get("search_since")
            card_title("قیف فروش",
                       f"از {j_label(_since, 'full')} ({fa(SEARCH_RETENTION_DAYS)} روز)"
                       if _since else "بازه‌ی انتخابی",
                       icon="target")
            fn = D["funnel"]
            if fn["searches"] <= 0:
                empty_state("داده کافی برای قیف وجود ندارد.")
            else:
                st.markdown(
                    funnel_html([
                        ("جستجو",     int(fn["searches"]), "#4f46e5"),
                        ("سبد خرید",  int(fn["carts"]),    "#0284c7"),
                        ("ثبت سفارش", int(fn["orders"]),   "#059669"),
                    ]),
                    unsafe_allow_html=True,
                )
    with b3:
        with st.container(border=True):
            card_title("سگمنت‌بندی RFM", f"{fa(int(to_float_series(D['rfm']['count']).sum()))} مشتری" if not D["rfm"].empty else "", icon="users")
            rfm = D["rfm"]
            if rfm.empty:
                empty_state("داده RFM محاسبه نشده.")
            else:
                fig = donut_fig(
                    rfm["segment"], rfm["count"], PAL,
                    center_top=fa(int(to_float_series(rfm["count"]).sum())),
                    center_sub="کل مشتریان",
                    h=276, unit_label="مشتری", legend=True, bm=72,
                )
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    # ── Row C: top products (wide) + CLV/avg ──
    c1, c2 = st.columns([2, 1])
    with c1:
        with st.container(border=True):
            card_title("محصولات پرفروش",
                       "کل تاریخ · وزن (تن)" if not DEMO else "بر اساس وزن فروخته‌شده (تن)",
                       icon="award")
            tp = D["top_products"].copy()
            tp["وزن"] = to_float_series(tp["وزن"]) / 1000.0   # کیلوگرم → تن
            if tp.empty or tp["وزن"].sum() == 0:
                empty_state("هنوز فروش ثبت‌شده‌ای برای محصولات نیست.")
            else:
                tp = tp.sort_values("وزن")
                fig = go.Figure(go.Bar(
                    x=tp["وزن"], y=tp["محصول"], orientation="h",
                    text=[fa(round(float(v), 1)) for v in tp["وزن"]], textposition="auto",
                    textfont=dict(color="#ffffff", size=11, family=FONT),
                    marker=dict(color="#4f46e5"),
                    hovertemplate="<b>%{y}</b><br>%{x:,.1f} تن<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, tp["وزن"].max(), "x")
                st.plotly_chart(style_fig(fig, 250, lm=145, bm=46), width="stretch", config=PLOT_CFG)
    with c2:
        with st.container(border=True):
            card_title("شاخص‌های کلیدی", icon="bar_chart")
            mini_row("میانگین ارزش طول عمر (CLV)", fa_money(D["avg_clv"]), "#7c3aed")
            mini_row("میانگین ارزش سفارش (AOV)", fa_money(D["aov"]), "#4f46e5")
            mini_row("وفاداری (سفارش / مشتری)", fa(D["avg_orders"]), "#0284c7")
            mini_row("نرخ تبدیل (جستجو → خرید)", fa(D["conversion"]) + "٪", "#059669")

    # ── Row D: recent orders ──
    with st.container(border=True):
        _rh1, _rh2 = st.columns([4, 1], vertical_alignment="center")
        with _rh1:
            card_title("سفارش‌های اخیر", "۱۰ مورد آخر", icon="list")
        ro = D["recent"]
        if ro.empty:
            empty_state("سفارشی ثبت نشده.")
        else:
            with _rh2:
                st.download_button(
                    "خروجی CSV", df_csv(ro), "orders.csv", "text/csv",
                    key="dl_orders", use_container_width=True, icon=":material/download:",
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
        '<p class="page-sub">درآمد ماهانه، گردش کیف‌پول و ترکیب تراکنش‌های مالی</p>',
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
        kpi_money_html("wallet", "indigo", fk["total_rev"], "درآمد فروش موفق") +
        kpi_money_html("arrow_down_left", "green", fk["total_dep"], "واریز به کیف‌پول") +
        kpi_money_html("arrow_up_right", "rose", fk["total_with"], "برداشت از کیف‌پول") +
        kpi_money_html("briefcase", "cyan", fk["wallet_bal"], "موجودی آزاد کیف‌پول‌ها") +
        kpi_money_html("lock", "amber", fk["wallet_hold"], "وجه امانی (hold)")
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(5,minmax(0,1fr))">{_fcards}</div>',
        unsafe_allow_html=True,
    )

    # ── Monthly revenue ──
    _ma, _mb = st.columns([3, 2])
    with _ma:
        with st.container(border=True):
            _mdf = F["monthly"]
            _mrev = to_float_series(_mdf["revenue"]) if not _mdf.empty else pd.Series(dtype=float)
            if _mdf.empty or _mrev.sum() == 0:
                card_title("درآمد ماهانه", icon="calendar")
                empty_state("داده‌ای موجود نیست.")
            else:
                _yt = _mrev / 10.0
                _div, _unit = unit_of(float(_yt.max()))
                card_title("درآمد ماهانه", _unit, icon="calendar")
                fig = go.Figure(go.Bar(
                    x=_mdf["month"], y=_yt / _div,
                    marker=dict(color="#4f46e5", line=dict(width=0)),
                    text=[fa(round(float(v), 1)) for v in _yt / _div],
                    textposition="auto",
                    textfont=dict(color="#ffffff", size=11, family=FONT),
                    hovertemplate="<b>%{x}</b><br>%{y:,.1f} " + _unit + "<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, float((_yt / _div).max()), "y")
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_fig(fig, 286, bm=58), width="stretch", config=PLOT_CFG)
    with _mb:
        with st.container(border=True):
            card_title("ترکیب تراکنش‌ها", "کل تاریخ · حجم ریالی" if not DEMO else "حجم ریالی", icon="refresh")
            _tx = F["tx_types"]
            if _tx.empty:
                empty_state("تراکنشی ثبت نشده.")
            else:
                _tx_lbls = [_TX_TYPES.get(str(t), (str(t),))[0] for t in _tx["type"]]
                _tx_clrs = [_TX_TYPES.get(str(t), (str(t), "#6b7280", "#f1f5f9"))[1] for t in _tx["type"]]
                fig = donut_fig(
                    _tx_lbls, to_float_series(_tx["volume"]), _tx_clrs,
                    center_top=fa(len(_tx)), center_sub="نوع تراکنش",
                    h=286, unit_label="ریال", legend=True, bm=64,
                )
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    # ── Wallet balance trend ──
    with st.container(border=True):
        _wt = F["wallet_trend"]
        _wnet = to_float_series(_wt["net"]) if not _wt.empty else pd.Series(dtype=float)
        if _wt.empty or _wnet.abs().sum() == 0:
            card_title("جریان نقدی کیف‌پول", icon="activity")
            empty_state("واریز یا برداشتی در این بازه ثبت نشده.")
        else:
            _wb = _wnet / 10.0
            _wd, _wu = unit_of(float(_wb.abs().max()))
            card_title("جریان نقدی خالص روزانه", f"{_wu} · واریز منهای برداشت", icon="activity")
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
            st.plotly_chart(style_fig(fig, 226), width="stretch", config=PLOT_CFG)

    # ── Monthly table + export ──
    if not _mdf.empty:
        with st.container(border=True):
            _mh1, _mh2 = st.columns([4, 1], vertical_alignment="center")
            with _mh1:
                card_title("جدول درآمد ماهانه", icon="list")
            with _mh2:
                _exp_fin = _mdf.copy()
                _exp_fin.columns = ["ماه", "درآمد (ریال)", "تعداد سفارش"]
                st.download_button(
                    "خروجی CSV", df_csv(_exp_fin), "monthly_revenue.csv", "text/csv",
                    key="dl_fin", use_container_width=True, icon=":material/download:",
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
elif tab == "تحویل":
    st.markdown(
        '<p class="page-sub">چرخه‌ی محموله از ثبت بارنامه تا تأیید تحویل — مهلت‌ها، تأخیرها و عودت به مبدأ</p>',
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
        kpi_html("truck", "indigo", fa(_fn["registered"]), "بارنامه ثبت‌شده", unit="محموله") +
        kpi_html("check_circle", "green", fa(_fn["delivered"]), "تحویل تأییدشده", unit="محموله") +
        kpi_html("clock", "amber", fa(round(DL["on_time"] / _dl_delivered * 100, 1)), "تحویل در مهلت", unit="درصد از تحویل") +
        kpi_html("hourglass", "rose", fa(DL["expired"]), "مهلت گذشته بدون تأیید", unit="محموله") +
        kpi_html("undo", "rose", fa(DL["returned"]), "عودت به مبدأ", unit="محموله")
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(5,minmax(0,1fr))">{_dl_cards}</div>',
        unsafe_allow_html=True,
    )

    if DL["expired"] > 0:
        alert_box(
            "warn", "hourglass",
            f'<b>{fa(DL["expired"])}</b> محموله رسیده ولی مهلت تأییدشان گذشته و نه تحویل خورده‌اند نه عودت — تسویه‌ی آن‌ها متوقف می‌ماند.',
        )

    _d1, _d2 = st.columns([3, 2])
    with _d1:
        with st.container(border=True):
            card_title("قیف چرخه‌ی حمل", "ثبت بارنامه ← رسیدن راننده ← تأیید تحویل", icon="git_merge")
            st.markdown(funnel_html([
                ("بارنامه ثبت‌شده", _fn["registered"], "#4f46e5"),
                ("راننده رسیده",    _fn["arrived"],    "#0284c7"),
                ("تحویل تأییدشده",  _fn["delivered"],  "#059669"),
            ]), unsafe_allow_html=True)
    with _d2:
        with st.container(border=True):
            card_title("میانگین زمان هر مرحله", "ساعت", icon="clock")
            mini_row("ثبت بارنامه تا رسیدن راننده", f'{fa(DL["avg_to_arrive"])} ساعت', "#4f46e5")
            mini_row("رسیدن تا تأیید خریدار", f'{fa(DL["avg_to_confirm"])} ساعت', "#0284c7")
            mini_row("تحویل در مهلت", fa(DL["on_time"]), "#059669")
            mini_row("تحویل با تأخیر", fa(DL["late"]), "#e11d48")

    _d3, _d4 = st.columns([2, 1])
    with _d3:
        with st.container(border=True):
            _tr = DL["trend"]
            if _tr.empty or _tr["delivered"].sum() == 0:
                card_title("روند تحویل روزانه", icon="trending_up")
                empty_state("تحویلی در این بازه ثبت نشده.")
            else:
                card_title("روند تحویل روزانه", "تعداد محموله", icon="trending_up")
                _jx3, _jt3 = jalali_x_ticks(_tr["d"])
                fig = go.Figure(go.Scatter(
                    x=_tr["d"], y=_tr["delivered"], mode="lines",
                    fill="tozeroy", fillcolor="rgba(5,150,105,.07)",
                    line=dict(color="#059669", width=2.2, shape="spline"),
                    hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y} محموله<extra></extra>",
                ))
                fig.update_xaxes(tickmode="array", tickvals=_jx3, ticktext=_jt3)
                fa_axis(fig, float(_tr["delivered"].max()), "y")
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_fig(fig, 260), width="stretch", config=PLOT_CFG)
    with _d4:
        with st.container(border=True):
            card_title("اعلام رسیدن از کجا آمد؟", icon="smartphone")
            _src = DL["sources"]
            if _src.empty:
                empty_state("اعلام رسیدنی ثبت نشده.")
            else:
                _sl = [ARRIVAL_SRC.get(str(x), (str(x), "#6b7280"))[0] for x in _src["arrival_source"]]
                _sc = [ARRIVAL_SRC.get(str(x), (str(x), "#6b7280"))[1] for x in _src["arrival_source"]]
                fig = donut_fig(
                    _sl, _src["count"], _sc,
                    center_top=fa(int(to_float_series(_src["count"]).sum())),
                    center_sub="اعلام رسیدن",
                    h=260, unit_label="محموله", legend=True, bm=50,
                )
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    _pend = DL["pending"]
    if not _pend.empty:
        with st.container(border=True):
            _ph1, _ph2 = st.columns([4, 1], vertical_alignment="center")
            with _ph1:
                card_title("محموله‌های منتظر تأیید تحویل",
                           "مرتب بر اساس نزدیک‌ترین مهلت — منفی یعنی مهلت گذشته",
                           icon="hourglass")
            with _ph2:
                st.download_button("خروجی CSV", df_csv(_pend), "pending_deliveries.csv", "text/csv",
                                   key="dl_pending", use_container_width=True, icon=":material/download:")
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
elif tab == "بدهی":
    st.markdown(
        '<p class="page-sub">دفتر بدهی، سقف اعتبار، چرخه‌ی خسارت عودت و وجوه معلقِ تسویه</p>',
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
        kpi_money_html("receipt", "rose", DB["total_debt"], "کل بدهی جاری") +
        kpi_html("user", "amber", fa(DB["debtors_count"]), "کاربر بدهکار", unit="کاربر") +
        kpi_html("ban", "rose", fa(DB["over_limit"]), "عبور از سقف اعتبار", unit="کاربر") +
        kpi_money_html("factory", "violet", _hl["supplier_debt"], "بدهی معلق تأمین‌کننده") +
        kpi_money_html("lock", "cyan", _hl["supplier_vat"], "مالیات امانی معلق") +
        kpi_money_html("undo", "green", _hl["buyer_refund"], "استرداد معلق خریدار")
    )
    st.markdown(f'<div class="kpi-grid">{_db_cards}</div>', unsafe_allow_html=True)

    if DB["over_limit"] > 0:
        alert_box(
            "danger", "ban",
            f'<b>{fa(DB["over_limit"])}</b> کاربر از سقف اعتبارش عبور کرده است — ثبت سفارش و درخواست برداشت تا تسویه‌ی بدهی مسدود است.',
        )

    info_box(
        "receipt", "بدهی از کجا می‌آید؟",
        '<b>اضافه‌بار باسکول</b> وقتی وزن واقعی از وزن سفارش بیشتر درآید و خریدار مابه‌التفاوت را نپردازد؛ '
        '<b>خسارت عودت</b> فقط پس از تأیید خریدار ساخته می‌شود (تأیید بک‌آفیس به‌تنهایی بدهی نمی‌سازد)؛ '
        '<b>کسری باسکول</b> از سمت تأمین‌کننده. تنها نویسنده‌ی <b>debt_balance</b> سرویس <b>DebtEngine</b> است '
        'و هر تغییر یک ردیفِ تغییرناپذیر در <b>debt_entries</b> می‌گذارد — پس جمع دفتر همیشه باید با موجودی بدهی بخواند.',
    )

    _b1, _b2 = st.columns([3, 2])
    with _b1:
        with st.container(border=True):
            _tr = DB["trend"]
            _t_inc = to_float_series(_tr["incurred"]) if not _tr.empty else pd.Series(dtype=float)
            _t_rep = to_float_series(_tr["repaid"]) if not _tr.empty else pd.Series(dtype=float)
            if _tr.empty or (_t_inc.sum() + _t_rep.sum()) == 0:
                card_title("بدهی ایجادشده در برابر بازپرداخت", icon="trending_down")
                empty_state("در این بازه ردیفی در دفتر بدهی ثبت نشده.")
            else:
                _inc = _t_inc / 10.0
                _rep = _t_rep / 10.0
                _t_max = float(max(_inc.max(), _rep.max()))
                _dv, _du = unit_of(_t_max)
                card_title("بدهی ایجادشده در برابر بازپرداخت", _du, icon="trending_down")
                _jx4, _jt4 = jalali_x_ticks(_tr["d"])
                fig = go.Figure()
                fig.add_bar(x=_tr["d"], y=_inc / _dv, name="بدهی جدید",
                            marker=dict(color="#ef4444", line=dict(width=0)))
                fig.add_bar(x=_tr["d"], y=-(_rep / _dv), name="بازپرداخت",
                            marker=dict(color="#10b981", line=dict(width=0)))
                fig.update_layout(barmode="relative", barcornerradius=4)
                fig.update_xaxes(tickmode="array", tickvals=_jx4, ticktext=_jt4)
                fa_axis(fig, _t_max / _dv, "y", allow_neg=True)
                st.plotly_chart(style_fig(fig, 270, legend=True), width="stretch", config=PLOT_CFG)
    with _b2:
        with st.container(border=True):
            card_title("ترکیب دفتر بدهی", "حجم ریالی در بازه", icon="layers")
            _en = DB["entries"]
            if _en.empty:
                empty_state("ردیفی ثبت نشده.")
            else:
                _el = [DEBT_TYPES.get(str(t), (str(t),))[0] for t in _en["type"]]
                _ec = [DEBT_TYPES.get(str(t), (str(t), "#6b7280"))[1] for t in _en["type"]]
                fig = donut_fig(
                    _el, to_float_series(_en["amount"]), _ec,
                    center_top=fa(len(_en)), center_sub="نوع ردیف",
                    h=270, unit_label="ریال", legend=True, bm=64,
                )
                st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

    # ── چرخه‌ی خسارت عودت ──
    with st.container(border=True):
        card_title("چرخه‌ی خسارت عودت",
                   "بک‌آفیس ← تأیید خریدار (ایجاد بدهی) ← تسویه", icon="undo")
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
                        f'<div style="border:1px solid {_st_clr}33;background:{_st_clr}0a;'
                        'border-radius:10px;padding:.8rem .65rem;text-align:center">'
                        f'<div style="font-size:.72rem;font-weight:600;color:{_st_clr};'
                        f'margin-bottom:.4rem">{_st_lbl}</div>'
                        f'<div style="font-size:1.38rem;font-weight:700;color:#0f172a;'
                        f'font-variant-numeric:tabular-nums;line-height:1.1">{fa(int(_row["count"]))}</div>'
                        f'<div style="font-size:.7rem;color:#64748b;margin-top:.32rem">'
                        f'{fa_money(float(_row["amount"]))}</div></div>',
                        unsafe_allow_html=True,
                    )

    # ── بدهکاران ──
    _debtors = DB["debtors"]
    if _debtors.empty:
        empty_state("هیچ کاربری بدهی جاری ندارد.", icon="receipt")
    else:
        with st.container(border=True):
            _dh1, _dh2 = st.columns([4, 1], vertical_alignment="center")
            with _dh1:
                card_title("بدهکاران", f"{fa(len(_debtors))} کاربر — مرتب بر اساس مبلغ بدهی", icon="user")
            with _dh2:
                st.download_button("خروجی CSV", df_csv(_debtors), "debtors.csv", "text/csv",
                                   key="dl_debtors", use_container_width=True, icon=":material/download:")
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
elif tab == "رفتار":
    st.markdown(
        '<p class="page-sub">تحلیل رفتار کاربران، جستجوها و گلوگاه‌های تبدیل — در بازه‌ی انتخابی</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری..."):
        if DEMO:
            B = demo_behavior(G_START, G_END)
        else:
            B, _e = real_behavior(G_START, G_END)
            _ERRORS.extend(_e)

    cards = (
        kpi_html("search", "indigo", fa(B["searches_total"]), "کل جستجوها", unit="جستجو") +
        kpi_html("ban", "rose", fa(B["zero_rate"]), "جستجوی بدون‌نتیجه", unit="درصد از جستجوها") +
        kpi_html("shopping_cart", "amber", fa(B["abandon_rate"]), "رهاسازی سبد", unit="درصد از سبدها") +
        kpi_html("target", "green", fa(B["view_purchase"]), "بازدید → خرید", unit="درصد تبدیل")
    )
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">{cards}</div>',
                unsafe_allow_html=True)
    if B.get("search_since"):
        st.caption(f"جستجوها فقط {fa(SEARCH_RETENTION_DAYS)} روز نگه‌داری می‌شوند؛ آمار جستجو "
                   f"از {j_label(B['search_since'], 'full')} است، نه از ابتدای بازه.")
    if not DEMO:
        st.caption(
            "توجه: جستجو، سبد و سفارش بر مبنای روز تهران محاسبه می‌شوند، ولی شاخص «بازدید → خرید» "
            "از `product_view_daily.view_date` / `DATE(viewed_at)` به UTC می‌خواند."
        )

    with st.container(border=True):
        card_title("حجم جستجوی روزانه", icon="trending_up")
        tr = B["trend"]
        _tr_cnt = to_float_series(tr["count"]) if not tr.empty else pd.Series(dtype=float)
        if tr.empty or _tr_cnt.sum() == 0:
            empty_state("داده‌ای موجود نیست.")
        else:
            fig = go.Figure(go.Scatter(
                x=tr["d"], y=_tr_cnt, mode="lines",
                fill="tozeroy", fillcolor="rgba(79,70,229,.06)",
                line=dict(color="#4f46e5", width=2.2, shape="spline"),
                hovertemplate="<b>%{x|%Y/%m/%d}</b><br>%{y} جستجو<extra></extra>",
            ))
            _jx_b, _jt_b = jalali_x_ticks(tr["d"])
            fig.update_xaxes(tickmode="array", tickvals=_jx_b, ticktext=_jt_b)
            fa_axis(fig, float(_tr_cnt.max()), "y")
            fig.update_yaxes(rangemode="tozero")
            st.plotly_chart(style_fig(fig, 226), width="stretch", config=PLOT_CFG)

    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            card_title("پرتکرارترین جستجوها", "تقاضای فعال", icon="flame")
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
                    textfont=dict(color="#ffffff", family=FONT, size=11),
                    hovertemplate="<b>%{y}</b><br>%{x} بار<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, float(tp["count"].max()), "x")
                st.plotly_chart(style_fig(fig, 280, lm=145), width="stretch", config=PLOT_CFG)
    with s2:
        with st.container(border=True):
            card_title("جستجوهای بدون‌نتیجه", "شکاف موجودی / تقاضا", icon="alert_triangle")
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
elif tab == "نگه‌داشت":
    st.markdown(
        '<p class="page-sub">نرخ بازگشت مشتری بر اساس ماه اولین خرید (Cohort Retention) — درصد مشتریانِ هر گروه که در ماه‌های بعد دوباره خرید کرده‌اند</p>',
        unsafe_allow_html=True,
    )

    info_box(
        "book_open", "این جدول چه می‌گوید؟",
        'هر <b>ردیف = گروهی از مشتریان</b> که اولین خریدشان در همان ماه بوده (مثلاً «فروردین»). '
        'هر <b>ستون = چند ماه بعد از اولین خرید</b> است (ماه ۰ = ماه اول، ماه ۱ = ماه بعد، ...). '
        'عدد درون هر خانه نشان می‌دهد چند درصد از آن گروه دوباره خرید کرده‌اند '
        '(رنگ تیره‌تر = بازگشت بیشتر). '
        '<b>نرخ نگه‌داشت ماه ۱ زیر ۳۰٪ نشانه هشدار است</b> — باید روی تجربه‌ی اولین خرید کار کرد.',
    )

    with st.spinner("محاسبه کوهورت..."):
        if DEMO:
            ret, sizes = demo_cohort()
        else:
            ret, sizes, _e = real_cohort()
            _ERRORS.extend(_e)

    if ret.empty:
        empty_state("برای محاسبه نگه‌داشت، حداقل به چند ماه سفارش موفق نیاز است (یا حالت داده نمونه را روشن کن).", icon="calendar")
    else:
        with st.container(border=True):
            card_title("ماتریس نگه‌داشت کوهورت", "درصد بازگشت", icon="calendar")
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
            st.plotly_chart(style_fig(fig, 325, lm=135, bm=44), width="stretch", config=PLOT_CFG)

        with st.container(border=True):
            card_title("منحنی میانگین نگه‌داشت", "میانگین همه‌ی کوهورت‌ها", icon="trending_down")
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
elif tab == "موجودی":
    st.markdown(
        '<p class="page-sub">پیش‌بینی تقاضای ۷ روز آینده — به‌صورت خودکار هر شب بروزرسانی می‌شود</p>',
        unsafe_allow_html=True,
    )

    with st.spinner("دریافت داده‌ها..."):
        if DEMO:
            inv = demo_inventory()
        else:
            inv, _e = real_inventory()
            _ERRORS.extend(_e)

    if inv.empty:
        empty_state("هنوز پیش‌بینی موجودی محاسبه نشده — job PredictInventoryNeeds را اجرا کن (یا حالت داده نمونه را روشن کن).", icon="package")
    else:
        PRI = {
            "critical": ("بحرانی", "rose",   "#be123c", "#ffe4e6"),
            "high":     ("بالا",   "amber",  "#b45309", "#fef3c7"),
            "normal":   ("معمولی", "indigo", "#3730a3", "#e0e7ff"),
            "low":      ("پایین",  "green",  "#15803d", "#dcfce7"),
        }

        counts = inv["priority"].value_counts().to_dict()
        cards = "".join(
            kpi_html("package", PRI[key][1], fa(counts.get(key, 0)), f"اولویت {PRI[key][0]}", unit="قلم کالا")
            for key in ["critical", "high", "normal", "low"]
        )
        st.markdown(
            f'<div class="kpi-grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">{cards}</div>',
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
            card_title("تقاضای پیش‌بینی‌شده به تفکیک محصول", icon="bar_chart")
            fig = go.Figure()
            for key in ["critical", "high", "normal", "low"]:
                d = fdf[fdf["priority"] == key]
                if not d.empty:
                    fig.add_trace(go.Bar(
                        name=PRI[key][0], y=d["محصول"], x=d["تقاضای_۷_روز"], orientation="h",
                        marker=dict(color=PRI[key][2]),
                        hovertemplate="<b>%{y}</b><br>تقاضا: %{x}<extra></extra>",
                    ))
            fig.update_layout(barmode="stack", barcornerradius=6,
                              legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1))
            if not fdf.empty:
                tot_by_prod = float(fdf.groupby("محصول")["تقاضای_۷_روز"].sum().max())
                fa_axis(fig, tot_by_prod, "x")
            st.plotly_chart(style_fig(fig, max(320, 30 * len(fdf)), legend=True, lm=148, tm=34),
                            width="stretch", config=PLOT_CFG)

        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            _ih1, _ih2 = st.columns([4, 1], vertical_alignment="center")
            with _ih1:
                card_title("جدول کامل موجودی", icon="list")
            with _ih2:
                st.download_button(
                    "خروجی CSV", df_csv(fdf.drop(columns=["priority"])), "inventory.csv", "text/csv",
                    key="dl_inv", use_container_width=True, icon=":material/download:",
                )
            rows = ""
            for _, x in fdf.iterrows():
                lbl, _, fg, bg = PRI.get(x["priority"], ("—", "", "#475569", "#f1f5f9"))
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
elif tab == "بازگشت":
    st.markdown(
        '<p class="page-sub">شناسایی مشتریانی که ریزش کرده یا در معرض ریزش هستند، مکانیزم «دلتنگتیم» و اقدامات بازگشت</p>',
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
        kpi_html("alert_triangle", "amber", fa(WB["counts"].get("at_risk", 0)), "در معرض ریزش", unit="مشتری") +
        kpi_html("moon", "rose", fa(WB["counts"].get("hibernating", 0)), "خواب‌رفته", unit="مشتری") +
        kpi_html("user_x", "rose", fa(WB["counts"].get("lost", 0)), "ازدست‌رفته", unit="مشتری") +
        kpi_money_html("wallet", "indigo", WB["total_value"], "ارزش کل CLV در خطر")
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">{cards}</div>',
        unsafe_allow_html=True,
    )

    info_box(
        "refresh", "مکانیزم «دلتنگتیم» چطور کار می‌کند؟",
        'هر روز job <b>CalculateCustomerRfm</b> بر اساس <b>R</b>ecency (آخرین خرید)، <b>F</b>requency (تعداد خرید) و <b>M</b>onetary (ارزش خرید) '
        'هر کاربر را در یکی از ۷ سگمنت می‌گذارد. اگر مشتری از <b>«قهرمانان» یا «وفادار»</b> به '
        '<b>«در معرض ریزش»، «خواب‌رفته» یا «ازدست‌رفته»</b> تغییر سگمنت دهد، رویداد <b>CustomerSegmentChanged</b> '
        'اجرا می‌شود و لیسنر <b>SendWinBackOffer</b> یک کوپن تخفیف <b>۱۰٪ دوماهه</b> برای او ارسال می‌کند.',
    )

    # ── Segment guide ──
    with st.container(border=True):
        card_title("راهنمای سگمنت‌های RFM", "دسته‌بندی کامل مشتریان و اقدام پیشنهادی", icon="map")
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
        empty_state("هیچ مشتری در معرض ریزش شناسایی نشده — ابتدا job CalculateCustomerRfm را اجرا کن یا حالت نمونه را روشن کن.", icon="check_circle")
    else:
        # ── Recency distribution bar ──
        with st.container(border=True):
            card_title("توزیع روزهای غیبت مشتریان در خطر", icon="bar_chart")
            bin_lbl = ["زیر ۶۰ روز", "۶۰–۹۰ روز", "۹۰–۱۲۰ روز", "۱۲۰–۱۸۰ روز", "۱۸۰–۳۶۵ روز", "بالای ۱ سال"]
            bin_clr = ["#f59e0b", "#fb923c", "#ef4444", "#dc2626", "#be123c", "#9f1239"]
            cnts = bucket_counts(wb_customers["recency_days"], [60, 90, 120, 180, 365])
            fig = go.Figure(go.Bar(
                x=bin_lbl, y=cnts, marker=dict(color=bin_clr),
                text=[fa(c) for c in cnts], textposition="auto",
                textfont=dict(color="#ffffff", family=FONT, size=11),
                hovertemplate="<b>%{x}</b><br>%{y} مشتری<extra></extra>",
            ))
            fig.update_layout(barcornerradius=6)
            fa_axis(fig, max(cnts) if any(cnts) else 1, "y")
            st.plotly_chart(style_fig(fig, 240, lm=54, bm=56), width="stretch", config=PLOT_CFG)

        # ── Segment pie ──
        with st.container(border=True):
            card_title("ترکیب سگمنت‌های در خطر", icon="pie_chart")
            seg_counts = pd.Series({s: n for s, n in WB["counts"].items() if n}, dtype=int)
            seg_lbls = [WINBACK_SEGS.get(s, (s,))[0] for s in seg_counts.index]
            seg_clrs = [WINBACK_SEGS.get(s, (s, "#6b7280", "#f1f5f9"))[1] for s in seg_counts.index]
            total_wb = int(seg_counts.sum())
            fig = donut_fig(
                seg_lbls, seg_counts.values, seg_clrs,
                center_top=fa(total_wb), center_sub="مشتری در خطر",
                h=280, unit_label="مشتری", legend=True, bm=52,
            )
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG)

        # ── Customer list table ──
        with st.container(border=True):
            card_title("لیست مشتریان نیازمند بازگشت", f"{fa(len(wb_customers))} مشتری — مرتب بر اساس روزهای غیبت", icon="users")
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
elif tab == "سبد رها":
    st.markdown(
        '<p class="page-sub">سبدهای خریدی که ساخته شده‌اند اما به سفارش تبدیل نشده‌اند — فرصت بازیابی فروش با کد تخفیف</p>',
        unsafe_allow_html=True,
    )
    with st.spinner("بارگذاری..."):
        if DEMO:
            AB = demo_abandonment(G_START, G_END)
        else:
            AB, _e = real_abandonment(G_START, G_END)
            _ERRORS.extend(_e)

    # ── KPI cards ──
    _ab_cards = (
        kpi_html("shopping_cart", "amber", fa(AB["abandoned"]), "سبد رهاشده", unit="سبد") +
        kpi_html("trending_down", "rose", fa(AB["abandon_rate"]), "نرخ رهاسازی", unit="درصد از کل سبدها") +
        kpi_money_html("coins", "violet", AB["lost_value"], "ارزش از‌دست‌رفته") +
        kpi_money_html("refresh", "green", AB["recoverable"], "قابل بازیابی (≈۱۰٪)")
    )
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat(4,minmax(0,1fr))">{_ab_cards}</div>',
        unsafe_allow_html=True,
    )

    info_box(
        "shopping_cart", "سبد رهاشده چیست و چطور بازیابی می‌شود؟",
        'سبدی که مهلت پارکش تمام شده و به سفارش تبدیل نشده. بک‌اند پیش از حذف سبد منقضی، اسنپ‌شات کاملش را در جدول '
        '<b>abandoned_carts</b> ثبت می‌کند. با ارسال کد تخفیف شخصی (از طریق <b>CouponService</b>) می‌توان بخشی از این تقاضای تازه را بازیابی کرد.',
    )

    ab_carts = AB["carts"]
    if ab_carts.empty:
        empty_state("هیچ سبد رهاشده‌ای یافت نشد — یا همه سبدها تبدیل شده‌اند، یا حالت نمونه را روشن کن.", icon="shopping_cart")
    else:
        # ── distribution by idle time + value ──
        _c1, _c2 = st.columns([3, 2])
        with _c1:
            with st.container(border=True):
                card_title("مدت گذشته از انقضای سبد",
                           "هرچه تازه‌تر، شانس بازیابی بیشتر", icon="clock")
                _lbl = ["زیر ۱ روز", "۱–۳ روز", "۳–۷ روز", "۱–۲ هفته", "بیش از ۲ هفته"]
                _clr = ["#059669", "#f59e0b", "#fb923c", "#ef4444", "#9f1239"]
                _cnt = bucket_counts(ab_carts["hours_since"], [24, 72, 168, 336])
                fig = go.Figure(go.Bar(
                    x=_lbl, y=_cnt, marker=dict(color=_clr),
                    text=[fa(c) for c in _cnt], textposition="auto",
                    textfont=dict(color="#ffffff", family=FONT, size=11),
                    hovertemplate="<b>%{x}</b><br>%{y} سبد<extra></extra>",
                ))
                fig.update_layout(barcornerradius=6)
                fa_axis(fig, max(_cnt) if any(_cnt) else 1, "y")
                st.plotly_chart(style_fig(fig, 260, bm=56), width="stretch", config=PLOT_CFG)
        with _c2:
            with st.container(border=True):
                card_title("شاخص‌های کلیدی", icon="bar_chart")
                mini_row("میانگین ارزش سبد رهاشده", fa_money(AB["avg_value"]), "#7c3aed")
                mini_row("سفارش‌های ثبت‌شده در بازه", fa(AB["placed"]), "#059669")
                mini_row("سبدهای رهاشده در بازه", fa(AB["abandoned"]), "#e11d48")
                mini_row("کل سبدهای بازه", fa(AB["total_carts"]), "#4f46e5")
                mini_row("برآورد بازیابی با کوپن", fa_money(AB["recoverable"]), "#059669")

        # ── abandoned carts table ──
        with st.container(border=True):
            _th1, _th2 = st.columns([4, 1], vertical_alignment="center")
            with _th1:
                card_title("سبدهای رهاشده", f"{fa(len(ab_carts))} سبد — مرتب بر اساس ارزش", icon="shopping_cart")
            with _th2:
                st.download_button(
                    "خروجی CSV", df_csv(ab_carts), "abandoned_carts.csv", "text/csv",
                    key="dl_abandon", use_container_width=True, icon=":material/download:",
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
    _t = S["trend"]
    _tp_ser = to_float_series(_t["payout"]) if not _t.empty else pd.Series(dtype=float)
    _spk = spark_svg((_tp_ser / 10.0).tolist(), "#059669", h=22) if not _t.empty else ""
    cards = (
        kpi_html("factory", "indigo", fa(k["approved"]), "تأمین‌کننده فعال", unit="تأمین‌کننده", show_foot=True) +
        kpi_money_html("coins", "green", k["payout"], "تسویه در بازه", spark=_spk, show_foot=True) +
        kpi_html("hourglass", "amber", fa(k["pending"]), "در صف تأیید", unit="پروفایل", show_foot=True) +
        kpi_html("receipt", "cyan", fa(k["awaiting_doc_o"]), "منتظر سند مؤدیان", unit="سفارش", show_foot=True) +
        kpi_money_html("alert_triangle", "rose", k["debt"], "بدهی باز", show_foot=True) +
        kpi_money_html("lock", "violet", k["vat_pending"], "مالیات معلق", show_foot=True)
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

    if k["awaiting_doc_o"] > 0:
        alert_box(
            "warn", "receipt",
            f'<b>{fa(k["awaiting_doc_o"])}</b> سفارش تسویه‌شده هنوز سند مؤدیان (سند O) نگرفته — تا آن زمان '
            f'<b>{fa_money(k["vat_pending"])}</b> مالیات در کیف‌پول قفل می‌ماند و قابل برداشت نیست.',
        )
    if k["open_requests"] > 0:
        alert_box(
            "warn", "inbox",
            f'<b>{fa(k["open_requests"])}</b> درخواست باز تأمین‌کننده در صف بک‌آفیس منتظر بررسی است.',
        )

    # ── Row A: payout trend (wide) + onboarding funnel ──
    a1, a2 = st.columns([2, 1])
    with a1:
        with st.container(border=True):
            if _t.empty or _tp_ser.sum() == 0:
                card_title("روند تسویه با تأمین‌کننده", icon="coins")
                empty_state("در این بازه هیچ سفارشی تسویه نشده است.")
            else:
                yt = _tp_ser / 10.0                         # toman
                div, unit = unit_of(float(yt.max()))
                card_title("روند تسویه با تأمین‌کننده", f"مبنا: تاریخ تسویه باسکول · {unit}", icon="coins")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=_t["d"], y=yt / div, mode="lines", name="پرداختی",
                    line=dict(color="#059669", width=2.2, shape="spline"),
                    fill="tozeroy", fillcolor="rgba(5,150,105,.07)",
                ))
                _jx, _jt = jalali_x_ticks(_t["d"])
                fig.update_xaxes(tickmode="array", tickvals=_jx, ticktext=_jt)
                fa_axis(fig, float((yt / div).max()), "y")
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(style_fig(fig, 260), width="stretch", config=PLOT_CFG)
    with a2:
        with st.container(border=True):
            card_title("وضعیت تأمین‌کننده‌ها", icon="factory")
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
            card_title("تأمین‌کننده‌های برتر", icon="award")
            empty_state("در این بازه تسویه‌ای ثبت نشده است.")
        else:
            _sh1, _sh2 = st.columns([4, 1], vertical_alignment="center")
            with _sh1:
                card_title("تأمین‌کننده‌های برتر", "بر اساس مبلغ خالص پرداختی در بازه", icon="award")
            with _sh2:
                st.download_button("خروجی CSV", df_csv(top), "suppliers.csv", "text/csv",
                                   key="dl_sup_top", use_container_width=True, icon=":material/download:")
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

    # ── Row C: request queue + Doc-O aging ──
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            reqs = S["requests"]
            if reqs.empty:
                card_title("صف درخواست‌ها", icon="inbox")
                empty_state("درخواست بازی وجود ندارد.", icon="check_circle")
            else:
                card_title("صف درخواست‌ها", "قدیمی‌ترین بالا", icon="inbox")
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
                card_title("منتظر سند مؤدیان", icon="receipt")
                empty_state("همه‌ی سفارش‌های تسویه‌شده سند دارند.", icon="check_circle")
            else:
                card_title("منتظر سند مؤدیان", "مالیات قفل‌شده تا ارسال سند O", icon="receipt")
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
        f"{fa(len(_seen), sep=False)} خطای فنی هنگام خواندن داده — برای رفع اشکال",
        expanded=False,
        icon=":material/warning:",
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
