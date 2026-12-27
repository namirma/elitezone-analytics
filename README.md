# EliteZone Analytics

Internal BI and decision-support dashboard for **Elite Zone**, a B2B construction-materials marketplace (110+ MySQL models). Built with **Python, Streamlit, Pandas, NumPy, Plotly, and SQLAlchemy**.

![EliteZone Analytics Dashboard (Synthetic Demo Data)](docs/dashboard-demo.png)

> All screenshots use built-in **Demo Mode** (synthetic in-memory data with no database connection and no real customer data).

## Cohort Retention Heatmap

![Cohort Retention Heatmap (Synthetic Demo Data)](docs/cohort-demo.png)

## Requirements

- **Python >= 3.11** (required by `numpy==2.4.6` in `requirements.txt`)
- MySQL (optional, only required for Live Mode)

## Key Highlights

- **Dual mode (Demo default / Live MySQL):** Opens immediately with synthetic data for safe walkthroughs. Switching to live mode connects to the Laravel MySQL database via `.streamlit/secrets.toml` (gitignored; see `.streamlit/secrets.toml.example`).
- **10 modules in one interface:**
  1. **Executive Dashboard:** KPI cards with sparklines, Jalali calendar filters (with `امسال` anchored to 1 Farvardin), churn rate, average CLV/AOV, day-of-week sales, all-time order status and top products by weight, and a **7-day OLS linear forecast with a 95% prediction interval** (daily gap-filling, `ddof=2`, Student-t critical value).
  2. **Financial:** Monthly revenue grouped by Jalali calendar months, all-time wallet transaction mix (`confirmed` + `hold`), daily net wallet cash flow (deposits minus withdrawals), and current user wallet free/hold balances excluding system/VAT wallets.
  3. **Delivery & Logistics:** Shipment cycle funnel (registered, arrived, delivered), on-time vs late counts, expired confirmation alerts, arrival source mix, daily delivery trend, and up to 100 pending confirmations sorted by nearest deadline (top 50 shown in table).
  4. **Debt & Settlement:** Credit-limit breach alerts (handling zero and `NULL` credit limits), debt ledger inflow vs repayment chart with symmetric negative axis ticks, return-damage state funnel, pending supplier/buyer holds, and top 100 debtors (top 60 shown in table).
  5. **Suppliers:** Approval funnel, weighing-date settlement payouts, pending tax-invoice (`Doc O`) aging (top 40 shown), open request queue (top 60 shown), and top suppliers by net payout.
  6. **Behavior & Search:** Daily search volume, zero-result queries, and conversion rates. Search metrics are clipped to the 90-day retention window; note that `بازدید -> خرید` uses UTC day buckets from `product_view_daily.view_date` / `DATE(viewed_at)` while searches, carts, and orders use `Asia/Tehran` time.
  7. **Cohort Retention:** Monthly acquisition-cohort retention heatmap across all available cohort ages (`M0` onward) with adaptive light/dark cell text contrast.
  8. **Inventory:** Priority-tiered stock health (`critical`, `high`, `normal`, `low`) with decimal-preserving sales velocity and CSV export.
  9. **Win-Back & RFM:** 7-segment RFM breakdown aligned with the queued Laravel job `CalculateCustomerRfm` (both Demo Mode and Live Mode include all 7 segments). KPIs and the risk pie chart use full uncapped totals; the recency histogram and table are capped at the 200 most recent at-risk customers (top 60 shown in table).
  10. **Cart Abandonment Recovery:** Snapshot-backed metrics from `abandoned_carts`, conservative 10% recovery estimate, idle-time distribution, and outreach CSV export. KPIs cover the full selected date range; the chart, table, and CSV are capped at the 200 highest-value carts (top 60 shown in table).
- **Hardening & data safety:**
  - Read-only MySQL session (`SET SESSION TRANSACTION READ ONLY`), `connect_timeout=8s`, `read_timeout=20s`, `write_timeout=20s`, `pool_pre_ping=True`, `pool_recycle=1800`, and optional TLS (`ssl` / `ssl_ca` in `.streamlit/secrets.toml`).
  - Safe SQLAlchemy URL construction via `URL.create("mysql+pymysql", ...)` so special characters in passwords (`@`, `:`, `/`, `#`, `%`) never break parsing.
  - Strict SQL identifier validation in `teh()`, HTML escaping for DB-sourced values in rendered tables, and Excel formula neutralization (`sanitize_csv_cell`) in all UTF-8-BOM CSV exports.
  - Non-global per-call `(data, errors)` error propagation with sanitized browser diagnostics and full server-side logging via `logging`.
  - Pure, Streamlit-free helper module in [`analytics_core.py`](analytics_core.py) for testability and reuse.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

By default, the app starts in **Demo Mode**. To connect to a live MySQL instance, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and use a read-only (`SELECT`-only) database account.

## Verification

Run syntax compilation and the automated check suite (unit tests for `analytics_core.py`, AST checks, and a headless Streamlit `AppTest` smoke test across all 10 tabs in Demo Mode):

```bash
python -m py_compile *.py
python check.py
```
