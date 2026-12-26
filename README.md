# EliteZone Analytics

Internal BI and decision-support dashboard for **Elite Zone**, a B2B construction-materials marketplace (110+ MySQL models). Built with **Python, Streamlit, Pandas, NumPy, Plotly, and SQLAlchemy**.

![EliteZone Analytics Dashboard (Synthetic Demo Data)](docs/dashboard-demo.png)

> All screenshots use built-in **Demo Mode** (synthetic in-memory data with no database connection and no real customer data).

## Cohort Retention Heatmap

![Cohort Retention Heatmap (Synthetic Demo Data)](docs/cohort-demo.png)

## Key Highlights

- **Dual mode (Demo default / Live MySQL):** Opens immediately with synthetic data for safe walkthroughs. Switching to live mode connects to the Laravel MySQL database via `.streamlit/secrets.toml` (gitignored; see `.streamlit/secrets.toml.example`).
- **10 modules in one interface:**
  1. **Executive Dashboard:** KPI cards with sparklines, Jalali calendar filters, churn rate, average CLV, day-of-week distribution, top products, and a **7-day linear trend forecast with a 95% confidence band (`±1.96σ`)**.
  2. **Financial:** wallet flows, payment success rates, VAT, and commission breakdowns.
  3. **Delivery & Logistics:** shipment tracking, overdue alerts, and expired delivery confirmation windows.
  4. **Debt & Settlement:** credit-limit breach alerts, debtor ranking, and pending supplier settlements.
  5. **Suppliers:** approval funnel, payout tracking, pending tax invoices, and open requests.
  6. **Behavior & Search:** search volume trends, zero-result queries, and conversion funnel (`Search -> Cart -> Order`).
  7. **Cohort Retention:** monthly acquisition-cohort retention heatmap (`M0` to `M5+`).
  8. **Inventory:** priority-tiered stock health (`critical`, `high`, `normal`, `low`) with CSV export.
  9. **Win-Back & RFM:** 7-segment RFM breakdown aligned with the queued Laravel job `CalculateCustomerRfm` (cursor streaming, dual fixed/quintile scoring, 180-day churn rule).
  10. **Cart Abandonment Recovery:** abandonment metrics, lost-revenue estimates, and outreach CSV exports.
- **Data consistency & UX:** Shared `SUCCESS_SQL` contract synchronized with `CalculateCustomerRfm::statsQuery()`, `Asia/Tehran` timezone normalization (`teh()`), Rial-to-Toman executive formatting, Excel-ready UTF-8-BOM CSV exports, and bundled local `Estedad` fonts for crisp Persian RTL rendering.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

By default, the app starts in **Demo Mode**. To connect to a live MySQL instance, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and use a read-only (`SELECT`-only) database account.
