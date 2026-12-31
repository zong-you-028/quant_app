"""Tests for the isolated automated local Taiwan paper trading simulator."""
import pandas as pd
import pytest

from core import paper_simulator as ps


def _make_price_df(dates, opens, closes):
    return pd.DataFrame({"open": opens, "close": closes}, index=pd.DatetimeIndex(dates))


def test_taiwan_fee_and_tax_calculation():
    # 100,000 TWD * 0.001425 * 0.6 = 85.5 -> floor 85
    assert ps.calc_fee(100_000, fee_discount=0.6, min_fee=1) == 85
    # Minimum fee applies to tiny odd-lot trades
    assert ps.calc_fee(100, fee_discount=0.6, min_fee=1) == 1
    assert ps.calc_fee(100, fee_discount=0.6, min_fee=20) == 20
    # Stock sell tax 0.3% vs ETF sell tax 0.1%
    assert ps.calc_sell_tax("2330", 100_000) == 300
    assert ps.calc_sell_tax("006208", 100_000) == 100


def test_simulator_t_plus_2_execution_limit_lock_and_idempotency(tmp_path):
    dates = pd.bdate_range("2026-10-01", periods=6)
    bm = _make_price_df(dates, [100., 100., 100., 101., 102., 103.], [100., 100., 101., 102., 103., 104.])
    # Stock A opens +10% limit-up on day 2 (t+2 after day 0 signal) -> deferred to day 3!
    df_a = _make_price_df(
        dates,
        [100., 100., 110.0, 108.0, 110.0, 112.0],
        [100., 100., 110.0, 109.0, 111.0, 113.0],
    )
    # Stock B trades normally
    df_b = _make_price_df(
        dates,
        [50., 50., 50., 51., 52., 53.],
        [50., 50., 51., 52., 53., 54.],
    )
    prices = {"A": df_a, "B": df_b}

    # Day 0 signal targets 50% A + 50% B; day 3 signal switches to 100% B (sells A at day 5 open)
    tw = pd.DataFrame(
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        index=dates, columns=["A", "B"],
    )
    rot_res = {"target_weights": tw}

    sim_dir = tmp_path / "sim"
    ps.init_account(sim_dir, initial_capital=1_000_000.0, lot_mode="odd",
                    fee_discount=0.6, execution_lag=2, start_date=str(dates[0].date()))

    # Advance through day 2 (t+2 open): B buys, A is deferred due to limit-up lock!
    s2 = ps.sync_account(sim_dir, rotation_result={"target_weights": tw.iloc[:3]},
                         prices={k: v.iloc[:3] for k, v in prices.items()},
                         benchmark_df=bm.iloc[:3])
    assert s2["limit_deferrals"] == 1
    assert [h["symbol"] for h in s2["holdings"]] == ["B"]
    assert s2["pending_order"]["deferred_reasons"] == {"A": "limit_up_locked"}

    # Re-running on identical data is strictly idempotent
    s2_again = ps.sync_account(sim_dir, rotation_result={"target_weights": tw.iloc[:3]},
                               prices={k: v.iloc[:3] for k, v in prices.items()},
                               benchmark_df=bm.iloc[:3])
    assert s2_again["total_fills"] == s2["total_fills"]
    assert s2_again["nav"] == s2["nav"]

    # Advance through day 5: A fills on day 3, then sells on day 5 with 0.3% sell tax
    s5 = ps.sync_account(sim_dir, rotation_result=rot_res, prices=prices, benchmark_df=bm)
    assert s5["asof"] == str(dates[-1].date())
    assert [h["symbol"] for h in s5["holdings"]] == ["B"]
    assert s5["total_fees_paid"] > 0
    assert s5["total_taxes_paid"] > 0
    assert len(s5["nav_history"]) == 6


def test_board_lot_rounds_to_1000_shares(tmp_path):
    dates = pd.bdate_range("2026-10-01", periods=4)
    bm = _make_price_df(dates, [100.] * 4, [100.] * 4)
    df_a = _make_price_df(dates, [120.] * 4, [120.] * 4)
    tw = pd.DataFrame([[1.0]] * 4, index=dates, columns=["A"])
    sim_dir = tmp_path / "board_sim"
    ps.init_account(sim_dir, initial_capital=300_000.0, lot_mode="board",
                    fee_discount=0.6, execution_lag=2, start_date=str(dates[0].date()))
    summary = ps.sync_account(sim_dir, rotation_result={"target_weights": tw},
                              prices={"A": df_a}, benchmark_df=bm)
    # 300,000 / 120 = 2,500 shares -> rounds down to 2,000 shares (2 board lots)
    assert summary["holdings"][0]["shares"] == 2000
    assert summary["cash"] > 59_000


def test_drift_tolerance_skips_micro_rebalance_on_retained_stock(tmp_path):
    dates = pd.bdate_range("2026-10-01", periods=6)
    bm = _make_price_df(dates, [100.] * 6, [100.] * 6)
    # Stock A drifts slightly (+1%) while staying at 50% weight; B stays flat -> micro-rebalance skipped
    df_a = _make_price_df(dates, [100., 100., 100., 101., 101., 101.], [100., 100., 100., 101., 101., 101.])
    df_b = _make_price_df(dates, [100.] * 6, [100.] * 6)
    prices = {"A": df_a, "B": df_b}
    # Slight target weight shift 0.50 -> 0.51 (< 2% drift tolerance) on day 3
    tw = pd.DataFrame(
        [[0.50, 0.50], [0.50, 0.50], [0.50, 0.50], [0.51, 0.49], [0.51, 0.49], [0.51, 0.49]],
        index=dates, columns=["A", "B"],
    )
    sim_dir = tmp_path / "drift_sim"
    ps.init_account(sim_dir, initial_capital=1_000_000.0, lot_mode="odd",
                    fee_discount=0.6, execution_lag=2, drift_tolerance=0.02,
                    start_date=str(dates[0].date()))
    summary = ps.sync_account(sim_dir, rotation_result={"target_weights": tw},
                              prices=prices, benchmark_df=bm)
    # Only the initial 2 buys should occur; the 1% micro-rebalance on day 5 is skipped!
    assert summary["total_fills"] == 2


def test_historical_dry_run_real_seed():
    summary = ps.run_historical_dry_run(days=60, initial_capital=1_000_000.0, lot_mode="odd")
    assert summary["exists"] is True
    assert summary["total_fills"] > 0
    assert summary["nav"] > 0
    assert len(summary["nav_history"]) == 61
