"""Gap backfill and chip failures must not silently create fresh signals."""
import sqlite3

import pandas as pd
import pytest

from core import data_pipeline as dp
from core import exchange_shareholding


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = str(tmp_path / "isolated-market.db")
    monkeypatch.setattr(dp.config, "DB_PATH", path)
    monkeypatch.setattr(dp.config, "DATA_SOURCE", "finmind")
    monkeypatch.setattr(dp.config, "ROTATION_FASTSELL_GATE", True)
    monkeypatch.setattr(dp, "_hydrate_market_seed", lambda conn: None)
    monkeypatch.setattr(dp, "_last_trading_day", lambda *args: pd.Timestamp("2026-10-02"))
    monkeypatch.setattr(dp, "_TWSE_SNAPSHOT_CACHE", None)
    monkeypatch.setattr(dp, "_FINMIND_BLOCKED_UNTIL", None)
    monkeypatch.setattr(dp.time, "sleep", lambda duration: None)

    def no_network(*args, **kwargs):
        raise AssertionError("Integrity tests must not access the network")

    monkeypatch.setattr(dp.requests, "get", no_network)
    dp.ensure_db()
    return path


def prices(symbol, dates):
    return pd.DataFrame([{"symbol": symbol, "date": date, "open": 100., "high": 101.,
                          "low": 99., "close": 100., "volume": 1000.} for date in dates])


def put_prices(path, symbol, dates):
    with sqlite3.connect(path) as conn:
        prices(symbol, dates).to_sql("ohlcv", conn, if_exists="append", index=False)


def put_chip(path, symbol, date):
    with sqlite3.connect(path) as conn:
        conn.execute("INSERT INTO chip_weekly VALUES (?,?,?,?)", (symbol, date, 50., 100.))


def chips_response(date="2026-10-02"):
    return pd.DataFrame({"date": [date], "ForeignInvestmentShares": [60.], "NumberOfSharesIssued": [100.]})


def test_multimonth_gap_backfills_every_requested_month(store, monkeypatch):
    put_prices(store, "2330", ["2026-06-30"])
    seen = []

    class Response:
        def __init__(self, month):
            self.month = month

        def raise_for_status(self):
            pass

        def json(self):
            month = int(self.month[4:6])
            return {"stat": "OK", "data": [
                [f"115/{month:02d}/01", "1000", "100000", "100", "101", "99", "100", "0", "10"],
                [f"115/{month:02d}/02", "1000", "100000", "100", "101", "99", "100", "0", "10"],
            ]}

    def get(url, **kwargs):
        seen.append(kwargs["params"]["date"])
        return Response(seen[-1])

    monkeypatch.setattr(dp.requests, "get", get)
    monkeypatch.setattr(dp, "_twse_latest_snapshot", lambda: (_ for _ in ()).throw(
        AssertionError("A one-row snapshot cannot repair this gap")))
    dp.fetch_twse_latest_data("2330")
    assert seen == ["20261001", "20260901", "20260801", "20260701"]
    stored = dp.load_ohlcv("2330")
    assert len(stored) == 9
    assert pd.Timestamp("2026-07-01") in stored.index
    assert pd.Timestamp("2026-09-02") in stored.index
    assert stored.index.max() == pd.Timestamp("2026-10-02")


def test_gap_failure_does_not_advance_latest_date(store, monkeypatch):
    put_prices(store, "2330", ["2026-09-01"])
    monkeypatch.setattr(dp, "_twse_recent_prices", lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("missing month timeout")))
    with pytest.raises(RuntimeError, match="missing month"):
        dp.fetch_twse_latest_data("2330")
    assert dp.last_ohlcv_date("2330") == pd.Timestamp("2026-09-01")


def test_missing_backfill_month_does_not_mask_gap_with_current_prices(store, monkeypatch):
    put_prices(store, "2330", ["2026-08-31"])

    class Response:
        def __init__(self, month):
            self.month = month

        def raise_for_status(self):
            pass

        def json(self):
            if self.month == "20260901":
                return {"stat": "No data", "data": []}
            return {"stat": "OK", "data": [
                ["115/10/02", "1000", "100000", "100", "101", "99", "100", "0", "10"]]}

    monkeypatch.setattr(dp.requests, "get", lambda *args, **kwargs:
                        Response(kwargs["params"]["date"]))
    with pytest.raises(RuntimeError, match="2026-09.*缺少補段"):
        dp.fetch_twse_latest_data("2330")
    assert dp.last_ohlcv_date("2330") == pd.Timestamp("2026-08-31")


def test_price_write_failure_rolls_back_existing_history(store):
    put_prices(store, "2330", ["2026-09-01"])
    with sqlite3.connect(store) as conn:
        conn.execute("CREATE TRIGGER reject_new_price BEFORE INSERT ON ohlcv "
                     "WHEN NEW.date = '2026-10-02' BEGIN SELECT RAISE(ABORT, 'write failed'); END")
    before = dp.load_ohlcv("2330")
    with pytest.raises(sqlite3.IntegrityError, match="write failed"):
        dp._merge_twse_prices("2330", prices("2330", ["2026-10-02"]))
    pd.testing.assert_frame_equal(dp.load_ohlcv("2330"), before)


def test_fresh_prices_with_stale_chips_trigger_independent_refresh(store, monkeypatch):
    put_prices(store, "2330", ["2026-10-02"])
    put_chip(store, "2330", "2026-08-31")
    assert dp.needs_update("2330")
    calls = []
    monkeypatch.setattr(dp, "fetch_twse_latest_data", lambda symbol: None)
    monkeypatch.setattr(dp, "_finmind_get", lambda dataset, symbol, start:
                        calls.append((dataset, symbol, start)) or chips_response())
    result = dp.update_symbols(["2330"], ignore_throttle=True)
    assert calls == [("TaiwanStockShareholding", "2330", "2026-08-31")]
    assert result["updated"] == 1
    assert result["failed"] == result["stale"] == 0
    assert result["chip_dates"] == {"2330": "2026-10-02"}
    assert dp.load_chip_weekly("2330").index.tolist() == [pd.Timestamp("2026-08-31"), pd.Timestamp("2026-10-02")]
    assert not dp.needs_update("2330")


def test_finmind_block_uses_dated_official_reports_shared_across_symbols(store, monkeypatch):
    symbols = ["2330", "2317", "6488"]
    dates = ["2026-09-30", "2026-10-01", "2026-10-02"]
    for symbol in symbols:
        put_prices(store, symbol, dates)
        put_chip(store, symbol, "2026-09-24")
    monkeypatch.setattr(dp, "_FINMIND_BLOCKED_UNTIL", dp._dt.datetime.max)
    exchange_shareholding._snapshot.cache_clear()
    calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def get(url, **kwargs):
        market = "tpex" if "tpex.org.tw" in url else "twse"
        date = kwargs["params"]["date"].replace("/", "")
        calls.append((market, date))
        if market == "twse":
            assert url.endswith("/MI_QFIIS")
            assert kwargs["params"]["selectType"] == "ALLBUT0999"
            return Response({"stat": "OK", "date": date,
                             "fields": ["證券代號", "發行股數", "全體外資及陸資持有股數"],
                             "data": [["2330", "2,000", "1,400"], ["2317", "1,000", "200"]]})
        assert url.endswith("/insti/qfii")
        return Response({"stat": "ok", "date": date,
                         "tables": [{"date": f"115/{date[4:6]}/{date[6:]}",
                                     "fields": ["代號", "僑外資及陸資持有股數(C)", "發行股數(A)"],
                                     "data": [["6488", "300", "900"]]}]})

    monkeypatch.setattr(dp.requests, "get", get)
    try:
        result = dp.update_symbols(symbols, ignore_throttle=True, time_budget_seconds=30)
    finally:
        exchange_shareholding._snapshot.cache_clear()
    assert result["updated"] == 3
    assert result["failed"] == result["pending"] == 0
    assert result["stale_chip_symbols"] == []
    assert sorted(calls) == [(market, date.replace("-", ""))
                             for market in ("tpex", "twse") for date in dates]
    for symbol, shares in zip(symbols, [(1400, 2000), (200, 1000), (300, 900)]):
        chip = dp.load_chip_weekly(symbol)
        assert chip.index.strftime("%Y-%m-%d").tolist() == ["2026-09-24", *dates]
        assert chip.iloc[0].tolist() == [50., 100.]
        assert tuple(chip.iloc[-1]) == shares


@pytest.mark.parametrize("prefix_date, missing_date, saved_date", [
    ("2026-09-24", "2026-09-25", "2026-09-24"),
    ("2026-09-25", "2026-09-28", "2026-09-23"),
])
def test_wrong_report_date_keeps_gap_visible(store, monkeypatch, prefix_date, missing_date, saved_date):
    symbols = ["2330", "2317"]
    for symbol in symbols:
        put_prices(store, symbol, [prefix_date, missing_date, "2026-10-02"])
        put_chip(store, symbol, "2026-09-23")
    monkeypatch.setattr(dp, "_FINMIND_BLOCKED_UNTIL", dp._dt.datetime.max)
    exchange_shareholding._snapshot.cache_clear()
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"stat": "OK", "date": prefix_date.replace("-", ""),
                    "fields": ["證券代號", "發行股數", "全體外資及陸資持有股數"],
                    "data": [["2330", "100", "60"], ["2317", "100", "50"]]}

    def get(url, **kwargs):
        calls.append(kwargs["params"]["date"])
        return Response()

    monkeypatch.setattr(dp.requests, "get", get)
    try:
        result = dp.update_symbols(symbols, ignore_throttle=True, time_budget_seconds=30, max_attempts=1)
    finally:
        exchange_shareholding._snapshot.cache_clear()
    assert calls == [prefix_date.replace("-", ""), missing_date.replace("-", "")]
    assert result["failed_symbols"] == result["stale_chip_symbols"] == symbols
    assert result["chip_dates"] == dict.fromkeys(symbols, saved_date)
    assert all(f"TWSE {missing_date}" in error for error in result["errors"].values())
    assert dp.load_chip_weekly("2330").index.strftime("%Y-%m-%d").tolist() == sorted({"2026-09-23", saved_date})


@pytest.mark.parametrize("response", [None, "empty", "old", "bad"])
def test_chip_failure_preserves_cache_and_remains_not_current(store, monkeypatch, response):
    put_prices(store, "2330", ["2026-10-02"])
    put_chip(store, "2330", "2026-08-31")
    before = dp.load_chip_weekly("2330")
    monkeypatch.setattr(dp, "fetch_twse_latest_data", lambda symbol: None)

    def upstream(*args):
        if response is None:
            raise RuntimeError("FinMind quota")
        if response == "empty":
            return pd.DataFrame()
        if response == "bad":
            return chips_response().assign(NumberOfSharesIssued=-1)
        return chips_response("2026-08-31").assign(ForeignInvestmentShares=50.)

    monkeypatch.setattr(dp, "_finmind_get", upstream)
    result = dp.update_symbols(["2330"], ignore_throttle=True)
    assert result["updated"] == result["current"] == 0
    assert result["failed"] + result["stale"] == 1
    assert result["stale_chip_symbols"] == ["2330"]
    assert result["chip_dates"] == {"2330": "2026-08-31"}
    pd.testing.assert_frame_equal(dp.load_chip_weekly("2330"), before)
    assert dp.needs_update("2330")


def test_full_price_refresh_chip_error_does_not_delete_old_chips(store, monkeypatch):
    put_prices(store, "2330", ["2026-09-01"])
    put_chip(store, "2330", "2026-08-31")
    before = dp.load_chip_weekly("2330")

    def upstream(dataset, *args):
        if dataset == "TaiwanStockShareholding":
            raise RuntimeError("shareholding unavailable")
        return pd.DataFrame({"date": ["2026-10-02"], "open": [100.], "max": [101.],
                             "min": [99.], "close": [100.], "Trading_Volume": [1000.]})

    monkeypatch.setattr(dp, "_finmind_get", upstream)
    dp.fetch_real_data("2330")
    assert dp.last_ohlcv_date("2330") == pd.Timestamp("2026-10-02")
    pd.testing.assert_frame_equal(dp.load_chip_weekly("2330"), before)


def test_benchmark_does_not_require_stock_shareholding(store):
    put_prices(store, dp.config.BENCHMARK_SYMBOL, ["2026-10-02"])
    assert not dp.chip_needs_update(dp.config.BENCHMARK_SYMBOL)
    assert not dp.needs_update(dp.config.BENCHMARK_SYMBOL)


def test_chip_seven_day_grace_boundary(store):
    put_prices(store, "2330", ["2026-10-02"])
    put_chip(store, "2330", "2026-09-25")
    put_prices(store, "2317", ["2026-10-02"])
    put_chip(store, "2317", "2026-09-24")
    assert not dp.chip_needs_update("2330")
    assert dp.chip_needs_update("2317")
