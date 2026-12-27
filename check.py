"""
Automated checks for EliteZone Analytics (stdlib + existing deps, no pytest).

Run:
    python check.py
"""

from __future__ import annotations

import ast
from datetime import date
from decimal import Decimal
import math
from pathlib import Path
import py_compile
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import analytics_core as core


class TestNumericAndFormatting(unittest.TestCase):
    def test_to_float_and_int(self):
        self.assertEqual(core.to_float(Decimal("12.5")), 12.5)
        self.assertEqual(core.to_float(None, default=3.0), 3.0)
        self.assertEqual(core.to_float(float("nan"), default=-1.0), -1.0)
        self.assertEqual(core.to_float(float("inf"), default=0.0), 0.0)
        self.assertEqual(core.to_float(Decimal("NaN"), default=7.0), 7.0)
        self.assertEqual(core.to_float("42.25"), 42.25)
        self.assertEqual(core.to_float("bad", default=9.0), 9.0)
        self.assertEqual(core.to_float(True, default=0.0), 0.0)

        big = 9_007_199_254_740_993  # > 2**53
        self.assertEqual(core.to_int(big), big)
        self.assertEqual(core.to_int(Decimal("9007199254740993")), big)
        self.assertEqual(core.to_int(float("nan"), default=5), 5)
        self.assertEqual(core.to_int(None, default=0), 0)

    def test_to_float_series(self):
        s = pd.Series([Decimal("10.5"), None, float("nan"), float("inf"), "bad", 3])
        out = core.to_float_series(s)
        self.assertEqual(out.dtype, np.float64)
        self.assertEqual(out.tolist(), [10.5, 0.0, 0.0, 0.0, 0.0, 3.0])
        out_keep_na = core.to_float_series(s, fillna=None)
        self.assertTrue(pd.isna(out_keep_na.iloc[1]))
        self.assertTrue(pd.isna(out_keep_na.iloc[3]))

    def test_fa(self):
        self.assertEqual(core.fa(0), "۰")
        self.assertEqual(core.fa(-0.0), "۰")
        self.assertEqual(core.fa(1234), "۱٬۲۳۴")
        self.assertEqual(core.fa(1234, sep=False), "۱۲۳۴")
        self.assertEqual(core.fa(Decimal("1250.5")), "۱٬۲۵۰.۵")
        self.assertEqual(core.fa(Decimal("1250.00")), "۱٬۲۵۰")
        for bad in (None, float("nan"), float("inf"), float("-inf"), Decimal("NaN")):
            self.assertEqual(core.fa(bad), "—")

    def test_fa_money(self):
        self.assertEqual(core.fa_money(0), "۰ تومان")
        self.assertEqual(core.fa_money(-0.5), "۰ تومان")
        self.assertEqual(core.fa_money(-50_000), "-۵ هزار تومان")
        self.assertEqual(core.fa_money(Decimal("125000000")), "۱۲.۵ میلیون تومان")
        self.assertEqual(core.fa_money(9_999_990_000), "۱ میلیارد تومان")
        self.assertNotIn("۱٬۰۰۰ میلیون", core.fa_money(9_999_990_000))
        self.assertEqual(core.fa_money(99_999_900_000), "۱۰ میلیارد تومان")
        self.assertEqual(core.fa_money(9_999_999), "۱ میلیون تومان")
        self.assertEqual(core.fa_money(9_999), "۱ هزار تومان")
        self.assertEqual(core.fa_money(123_456, unit=False), "۱۲.۳ هزار")
        for bad in (None, float("nan"), float("inf"), Decimal("Infinity")):
            self.assertEqual(core.fa_money(bad), "—")

    def test_split_money(self):
        self.assertEqual(core.split_money(0), ("۰", "تومان"))
        self.assertEqual(core.split_money(Decimal("125000000")), ("۱۲.۵", "میلیون تومان"))
        self.assertEqual(core.split_money(53_000_000_000), ("۵.۳", "میلیارد تومان"))
        self.assertEqual(core.split_money(None), ("—", ""))
        self.assertEqual(core.split_money(float("nan")), ("—", ""))

    def test_pct(self):
        self.assertEqual(core.pct(120, 100), 20.0)
        self.assertEqual(core.pct(0, -100), 100.0)  # uses abs(prev)
        self.assertEqual(core.pct(-50, -100), 50.0)
        self.assertEqual(core.pct(-150, -100), -50.0)
        self.assertIsNone(core.pct(10, 0))
        self.assertIsNone(core.pct(float("nan"), 10))
        self.assertIsNone(core.pct(10, float("inf")))
        self.assertIsNone(core.pct(None, 10))

    def test_trend_html(self):
        self.assertIn("flat", core.trend_html(None))
        self.assertIn("flat", core.trend_html(float("nan")))
        self.assertIn("flat", core.trend_html(float("inf")))
        self.assertNotIn("nan", core.trend_html(float("nan")).lower())
        self.assertIn("up", core.trend_html(12.3))
        self.assertIn("down", core.trend_html(-4.5))

    def test_nice_ticks_and_format_tick(self):
        self.assertEqual(core.nice_ticks(0), [0.0])
        self.assertEqual(core.nice_ticks(-5), [0.0])
        self.assertEqual(core.nice_ticks(float("nan")), [0.0])
        self.assertEqual(core.nice_ticks(None), [0.0])

        small = core.nice_ticks(0.001)
        self.assertGreater(len(set(small)), 2)
        self.assertEqual(small[0], 0.0)
        self.assertGreaterEqual(small[-1], 0.001)
        step = small[1] - small[0]
        labels = [core.format_tick(t, step) for t in small]
        self.assertEqual(len(set(labels)), len(labels))

        sym = core.nice_ticks(100, allow_neg=True)
        self.assertIn(0.0, sym)
        self.assertLess(sym[0], 0.0)
        self.assertEqual(sym[0], -sym[-1])

    def test_csv_sanitization_and_html_escape(self):
        for payload in ("=1+1", "+cmd", "-1+2", "@SUM(A1)", "\t=1", "\r=1"):
            self.assertEqual(core.sanitize_csv_cell(payload), "'" + payload)
        self.assertEqual(core.sanitize_csv_cell(-42), -42)
        self.assertEqual(core.sanitize_csv_cell(3.14), 3.14)
        self.assertEqual(core.sanitize_csv_cell("normal text"), "normal text")

        df = pd.DataFrame({
            "=col": ["=SUM(A1)", "safe", "@bad"],
            "amount": [-100, 200, 300],
        })
        raw = core.df_csv(df)
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        decoded = raw.decode("utf-8-sig")
        self.assertIn("'=col", decoded)
        self.assertIn("'=SUM(A1)", decoded)
        self.assertIn("'@bad", decoded)
        self.assertIn("-100", decoded)
        self.assertNotIn("'-100", decoded)

        escaped = core.escape_html('<script>"x\'&</script>')
        self.assertEqual(escaped, "&lt;script&gt;&quot;x&#x27;&amp;&lt;/script&gt;")
        self.assertEqual(core.escape_html(None), "")

    def test_sanitize_error(self):
        class FakeOrig:
            args = (1045, "Access denied for user 'secret'@'10.0.0.1'")

        class FakeOperationalError(Exception):
            orig = FakeOrig()

        msg = core.sanitize_error(FakeOperationalError("SELECT * FROM users WHERE pw='secret'"))
        self.assertEqual(msg, "FakeOperationalError (code 1045)")
        self.assertNotIn("secret", msg)
        self.assertNotIn("SELECT", msg)


class TestJalaliAndTehran(unittest.TestCase):
    def test_gre_to_jal_nowruz_and_leap_2021_2028(self):
        cases = [
            ((2021, 3, 20), (1399, 12, 30)),  # 1399 leap day
            ((2021, 3, 21), (1400, 1, 1)),
            ((2022, 3, 21), (1401, 1, 1)),
            ((2023, 3, 21), (1402, 1, 1)),
            ((2024, 3, 20), (1403, 1, 1)),
            ((2025, 3, 20), (1403, 12, 30)),  # 1403 leap day
            ((2025, 3, 21), (1404, 1, 1)),
            ((2026, 3, 21), (1405, 1, 1)),
            ((2027, 3, 21), (1406, 1, 1)),
            ((2028, 3, 20), (1407, 1, 1)),
        ]
        for (gy, gm, gd), expected in cases:
            with self.subTest(g=(gy, gm, gd)):
                self.assertEqual(core.gre_to_jal(gy, gm, gd), expected)
                self.assertEqual(core.jal_to_gre(*expected), date(gy, gm, gd))

    def test_current_jalali_year_start(self):
        self.assertEqual(core.current_jalali_year_start(date(2026, 1, 15)), date(2025, 3, 21))
        self.assertEqual(core.current_jalali_year_start(date(2026, 3, 20)), date(2025, 3, 21))
        self.assertEqual(core.current_jalali_year_start(date(2026, 3, 21)), date(2026, 3, 21))
        self.assertEqual(core.current_jalali_year_start(date(2025, 2, 10)), date(2024, 3, 20))
        self.assertEqual(core.current_jalali_year_start(date(2028, 6, 1)), date(2028, 3, 20))

    def test_teh_sql_identifier_validation(self):
        self.assertEqual(
            core.teh("created_at"),
            "CONVERT_TZ(created_at,'+00:00','+03:30')",
        )
        self.assertEqual(
            core.teh("o.weighing_completed_at"),
            "CONVERT_TZ(o.weighing_completed_at,'+00:00','+03:30')",
        )
        bad_idents = [
            "",
            "created_at); DROP TABLE orders;--",
            "created_at, 'x'",
            "1bad",
            ".created_at",
            "o..created_at",
            "o.created_at.",
            "a b",
            None,
        ]
        for bad in bad_idents:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    core.teh(bad)  # type: ignore[arg-type]

    def test_jalali_months_decimal(self):
        daily = pd.DataFrame({
            "d": [date(2026, 3, 20), date(2026, 3, 21), date(2026, 3, 22)],
            "revenue": [Decimal("100.5"), Decimal("200"), Decimal("50.5")],
            "orders": [Decimal("1"), Decimal("2"), Decimal("3")],
        })
        out = core.jalali_months(daily)
        self.assertEqual(len(out), 2)
        self.assertEqual(out["revenue"].tolist(), [100.5, 250.5])
        self.assertEqual(out["orders"].tolist(), [1.0, 5.0])


class TestStatsAndDbUrl(unittest.TestCase):
    def test_forecast_series_short(self):
        dates = pd.date_range("2026-01-01", periods=6)
        self.assertIsNone(core.forecast_series(dates, [1, 2, 3, 4, 5, 6]))

    def test_forecast_series_exact_linear(self):
        dates = pd.date_range("2026-01-01", periods=10)
        ys = [10.0 + 2.0 * i for i in range(10)]
        fc = core.forecast_series(dates, ys, horizon=3)
        self.assertIsNotNone(fc)
        assert fc is not None
        self.assertEqual(fc["dates"][0], pd.Timestamp("2026-01-11"))
        np.testing.assert_allclose(fc["yhat"], [30.0, 32.0, 34.0], atol=1e-9)
        np.testing.assert_allclose(fc["lo"], fc["yhat"], atol=1e-9)
        np.testing.assert_allclose(fc["hi"], fc["yhat"], atol=1e-9)

    def test_forecast_series_constant(self):
        dates = pd.date_range("2026-01-01", periods=8)
        fc = core.forecast_series(dates, [100.0] * 8, horizon=4)
        assert fc is not None
        np.testing.assert_allclose(fc["yhat"], [100.0] * 4, atol=1e-9)
        np.testing.assert_allclose(fc["lo"], [100.0] * 4, atol=1e-9)
        np.testing.assert_allclose(fc["hi"], [100.0] * 4, atol=1e-9)

    def test_forecast_series_sparse_dates_fill_missing(self):
        dates = [
            date(2026, 1, 1),
            date(2026, 1, 2),
            date(2026, 1, 10),
        ]
        fc = core.forecast_series(dates, [10, 10, 10], horizon=2, fill_missing=True)
        assert fc is not None
        self.assertEqual(len(fc["dates"]), 2)
        self.assertEqual(fc["dates"][0], pd.Timestamp("2026-01-11"))
        # Missing days filled with 0.0 -> non-zero residual variance -> real band
        self.assertGreater(float(fc["hi"][0]), float(fc["yhat"][0]))

        fc_no_fill = core.forecast_series(dates, [10, 10, 10], horizon=2, fill_missing=False)
        self.assertIsNone(fc_no_fill)

    def test_spark_svg_non_finite(self):
        svg = core.spark_svg([1, float("nan"), float("inf"), float("-inf"), Decimal("3")])
        self.assertIn("<svg", svg)
        self.assertNotIn("nan", svg.lower())
        self.assertNotIn("inf", svg.lower())
        self.assertEqual(core.spark_svg([float("nan"), float("inf")]), "")

    def test_compute_cohort_matrix_guards_missing_and_zero_m0(self):
        no_m0 = pd.DataFrame({
            "cohort": ["2026-01", "2026-01"],
            "midx": [1, 2],
            "users": [5, 3],
        })
        ret, sizes = core.compute_cohort_matrix(no_m0)
        self.assertEqual(sizes, [0])
        self.assertTrue(ret.isna().all().all())

        zero_m0 = pd.DataFrame({
            "cohort": ["2026-01", "2026-01", "2026-02", "2026-02"],
            "midx": [0, 1, 0, 1],
            "users": [0, 2, Decimal("10"), Decimal("4")],
        })
        ret2, sizes2 = core.compute_cohort_matrix(zero_m0, bucket_max=1)
        self.assertEqual(sizes2, [0, 10])
        self.assertTrue(ret2.iloc[0].isna().all())
        self.assertEqual(ret2.iloc[1].tolist(), [100.0, 40.0])

    def test_bucket_counts(self):
        vals = [-5, 0, 24, 25, 72, 168, 336, 999999, float("nan"), float("inf")]
        self.assertEqual(core.bucket_counts(vals, [24, 72, 168, 336]), [3, 2, 1, 1, 1])
        self.assertEqual(core.bucket_counts([0, 60, 61, 99999], [60, 90, 120, 180, 365]), [2, 1, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            core.bucket_counts([1, 2], [20, 10])

    def test_build_db_url_special_chars(self):
        pw = "p@ss:wo/rd#1%2?3&4"
        url = core.build_db_url({
            "host": "db.internal",
            "port": 3307,
            "name": "elitezone",
            "user": "ro:user@app",
            "password": pw,
        })
        self.assertEqual(url.drivername, "mysql+pymysql")
        self.assertEqual(url.host, "db.internal")
        self.assertEqual(url.port, 3307)
        self.assertEqual(url.database, "elitezone")
        self.assertEqual(url.username, "ro:user@app")
        self.assertEqual(url.password, pw)
        rendered = url.render_as_string(hide_password=False)
        self.assertNotIn("p@ss:wo/rd#1%2?3&4", rendered)
        self.assertIn("charset=utf8mb4", rendered)


class TestAppCompilationAndDemoSmoke(unittest.TestCase):
    def test_ast_and_py_compile(self):
        for py_file in (ROOT / "analytics_core.py", ROOT / "app.py", ROOT / "check.py"):
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(py_file))
            py_compile.compile(str(py_file), doraise=True)

    def test_streamlit_apptest_all_10_tabs_demo_mode(self):
        from streamlit.testing.v1 import AppTest

        tabs = [
            "داشبورد", "مالی", "تحویل", "بدهی", "تأمین‌کننده",
            "رفتار", "نگه‌داشت", "موجودی", "بازگشت", "سبد رها",
        ]
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"Initial load failed: {at.exception}")

        for tab_name in tabs:
            with self.subTest(tab=tab_name):
                nav_widget = next(w for w in at.get("button_group") if w.key == "nav")
                nav_widget.set_value(tab_name).run()
                self.assertEqual(len(at.exception), 0, msg=f"Tab {tab_name!r} failed: {at.exception}")

        # Verify 'امسال' Jalali preset runs cleanly without error
        nav_widget = next(w for w in at.get("button_group") if w.key == "nav")
        nav_widget.set_value("داشبورد").run()
        preset = next(w for w in at.selectbox if w.key == "g_preset")
        preset.set_value("امسال").run()
        self.assertEqual(len(at.exception), 0, msg=f"Preset 'امسال' failed: {at.exception}")

        # Verify all 10 tabs render with zero references to unsafe/legacy symbols
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        for forbidden in ("_capture(", "st.stop()", "html.escape(", "_gre_to_jal("):
            self.assertNotIn(forbidden, app_src, msg=f"Unexpected legacy symbol {forbidden!r} in app.py")

        # Verify Demo Mode consistency contracts on extracted checks
        nav_widget = next(w for w in at.get("button_group") if w.key == "nav")
        nav_widget.set_value("داشبورد").run()
        self.assertIn("امسال", [w.value for w in at.selectbox if w.key == "g_preset"])

        # Verify PyMySQL Connection signature supports all connect_args used in get_engine()
        import inspect
        import pymysql
        sig_params = inspect.signature(pymysql.connections.Connection.__init__).parameters
        for arg in ("connect_timeout", "read_timeout", "write_timeout", "init_command", "ssl"):
            self.assertIn(arg, sig_params, msg=f"PyMySQL missing connect_arg {arg!r}")


class TestDemoMathematicalCoherence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import types
        from unittest.mock import patch

        src = (ROOT / "app.py").read_text(encoding="utf-8")
        marker = "# Top bar"
        idx = src.index(marker)
        prefix = src[:idx]

        fake_st = types.ModuleType("streamlit")
        fake_st.set_page_config = lambda **kw: None
        fake_st.markdown = lambda *a, **kw: None
        fake_st.cache_data = lambda *a, **kw: (lambda fn: fn)
        fake_st.cache_resource = lambda fn: fn
        fake_st.secrets = {}

        ns: dict = {"__name__": "app_demo_check"}
        with patch.dict(sys.modules, {"streamlit": fake_st}):
            exec(compile(prefix, str(ROOT / "app.py"), "exec"), ns)
        cls.ns = ns

    def test_dashboard_behavior_financial_delivery_abandonment_coherence(self):
        ranges = [
            (date(2026, 12, 27), date(2026, 12, 27)),  # 1 day
            (date(2026, 12, 21), date(2026, 12, 27)),  # 7 days
            (date(2026, 11, 28), date(2026, 12, 27)),  # 30 days
            (date(2026, 9, 29), date(2026, 12, 27)),   # 90 days
            (date(2025, 12, 28), date(2026, 12, 27)),  # 365 days
        ]
        demo_dash = self.ns["demo_dashboard"]
        demo_beh = self.ns["demo_behavior"]
        demo_fin = self.ns["demo_financial"]
        demo_del = self.ns["demo_delivery"]
        demo_abn = self.ns["demo_abandonment"]
        recovery_rate = self.ns["RECOVERY_RATE"]

        prev_abn = 0
        prev_del = 0
        for s, e in ranges:
            with self.subTest(start=s, end=e):
                d = demo_dash(s, e)
                rs = d["revenue_series"]
                completed_orders = d["kpis"]["orders"][0]
                revenue_rial = d["kpis"]["revenue"][0]

                self.assertEqual(completed_orders, int(rs["orders"].sum()))
                self.assertEqual(revenue_rial, int(rs["total"].sum()))
                self.assertEqual(d["aov"], int(round(revenue_rial / completed_orders)))
                self.assertEqual(int(d["weekday"]["total"].sum()), revenue_rial)

                fn = d["funnel"]
                self.assertEqual(fn["orders"], completed_orders)
                self.assertGreater(fn["carts"], fn["orders"])
                self.assertGreater(fn["searches"], fn["carts"])
                self.assertEqual(d["conversion"], round(fn["orders"] / fn["searches"] * 100, 1))

                total_c = d["kpis"]["customers"][0]
                active_c = d["kpis"]["active"][0]
                churned_c = d["kpis"]["churned"][0]
                self.assertEqual(len(d["rfm"]), 7)
                self.assertEqual(active_c + churned_c, total_c)
                self.assertEqual(int(d["rfm"]["count"].sum()), total_c)
                self.assertEqual(d["kpis"]["churn_rate"][0], round(churned_c / total_c * 100, 1))

                os_df = d["order_status"]
                delivered_cnt = int(os_df.loc[os_df["status"] == "delivered", "count"].iloc[0])
                self.assertEqual(delivered_cnt, completed_orders)
                self.assertGreaterEqual(int(os_df["count"].sum()), completed_orders)

                # Behavior aligned with dashboard funnel
                b = demo_beh(s, e)
                self.assertEqual(b["searches_total"], fn["searches"])
                self.assertEqual(int(b["trend"]["count"].sum()), b["searches_total"])
                self.assertEqual(b["abandon_rate"], round((1 - fn["orders"] / fn["carts"]) * 100, 1))

                # Financial aligned with dashboard revenue
                f = demo_fin(s, e)
                self.assertEqual(f["kpis"]["total_rev"], revenue_rial)
                self.assertEqual(int(f["monthly"]["revenue"].sum()), revenue_rial)
                self.assertEqual(int(f["monthly"]["orders"].sum()), completed_orders)

                # Delivery scales coherently with date range
                dl = demo_del(s, e)
                dl_fn = dl["funnel"]
                self.assertEqual(dl_fn["delivered"], int(dl["trend"]["delivered"].sum()))
                self.assertEqual(dl["on_time"] + dl["late"], dl_fn["delivered"])
                self.assertEqual(dl_fn["arrived"], dl_fn["delivered"] + dl["returned"] + dl["expired"])
                self.assertGreaterEqual(dl_fn["registered"], dl_fn["arrived"])
                self.assertEqual(int(dl["sources"]["count"].sum()), dl_fn["arrived"])
                self.assertGreaterEqual(dl_fn["delivered"], prev_del)
                prev_del = dl_fn["delivered"]

                # Abandonment scales coherently with date range
                ab = demo_abn(s, e)
                self.assertEqual(ab["total_carts"], ab["abandoned"] + ab["placed"])
                self.assertEqual(ab["abandon_rate"], round(ab["abandoned"] / ab["total_carts"] * 100, 1))
                self.assertEqual(ab["recoverable"], int(ab["lost_value"] * recovery_rate))
                if ab["abandoned"] <= 200:
                    self.assertEqual(len(ab["carts"]), ab["abandoned"])
                    self.assertEqual(int(ab["carts"]["cart_value"].sum()), ab["lost_value"])
                self.assertGreaterEqual(ab["abandoned"], prev_abn)
                prev_abn = ab["abandoned"]

        # Verify default zero-arg call stays backwards-compatible
        ab_default = demo_abn()
        self.assertEqual(ab_default["total_carts"], ab_default["abandoned"] + ab_default["placed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
