"""Unit and causality tests for the Pareto risk/return strategy upgrades."""
import numpy as np
import pandas as pd
import pytest

import config
from core import market_regime, portfolio_reconcile, rotation


def test_hysteresis_regime_suppresses_ma_whipsaws():
    idx = pd.bdate_range("2025-01-01", periods=15)
    # MA5 is ~100; oscillating +/-1% around 100 must NOT flip with 2% band,
    # whereas dropping below 98 flips OFF and rising above 102 flips back ON.
    vals = [100., 100., 100., 100., 100., 99.0, 101.0, 99.0, 96.0, 99.0, 100.5, 103.5, 101.0, 100.0, 100.0]
    s = pd.Series(vals, index=idx)
    raw = market_regime.hysteresis_regime_series(s, ma_len=5, band=0.0)
    hyst = market_regime.hysteresis_regime_series(s, ma_len=5, band=0.02)
    assert (hyst.diff().abs() > 0).sum() < (raw.diff().abs() > 0).sum()
    assert hyst.iloc[5] == 1.0  # -1% dip stays RISK ON
    assert hyst.iloc[8] == 0.0  # drop to 96 (< 98) flips RISK OFF
    assert hyst.iloc[9] == 0.0  # partial bounce to 99 stays RISK OFF
    assert hyst.iloc[11] == 1.0  # breakout above +2% flips RISK ON


def test_benchmark_vol_scale_is_causal_quantized_and_floored():
    idx = pd.bdate_range("2024-01-01", periods=80)
    rng = np.random.default_rng(123)
    # Calm first 40 days (~10% vol), turbulent next 40 days (~60% vol)
    r_calm = rng.normal(0.0005, 0.006, 40)
    r_turb = rng.normal(-0.002, 0.04, 40)
    bm = pd.Series(100.0 * np.exp(np.cumsum(np.concatenate([r_calm, r_turb]))), index=idx)

    scale_full = market_regime.benchmark_vol_scale_series(bm, target_vol=0.20, window=20, floor=0.25)
    # Calm regime stays at 1.0; turbulent regime scales down toward floor
    assert scale_full.iloc[30:40].eq(1.0).all()
    assert scale_full.iloc[-1] <= 0.50
    assert scale_full.min() >= 0.25
    # All values are quantized to 0.25 increments
    assert np.allclose((scale_full * 4).round(), scale_full * 4)

    # Strict causality: truncating at day 50 cannot change values on days 0..50
    scale_cut = market_regime.benchmark_vol_scale_series(bm.iloc[:50], target_vol=0.20, window=20, floor=0.25)
    pd.testing.assert_series_equal(scale_cut, scale_full.iloc[:50])


def test_fastsell_backfill_replaces_blocked_candidate_with_next_clean_stock(monkeypatch):
    idx = pd.bdate_range("2026-08-03", periods=10)
    cols = ["A", "B", "C", "D"]
    close = pd.DataFrame({c: np.linspace(100., 110., len(idx)) for c in cols}, index=idx)
    scores = pd.DataFrame([[4., 3., 2., 1.]] * len(idx), index=idx, columns=cols)
    # Stock A is rank #1 but suffers foreign fast-selling (z = -2.5 < -1.5)
    fs_panel = pd.DataFrame([[-2.5, 0.0, 0.0, 0.0]] * len(idx), index=idx, columns=cols)

    prices = {c: pd.DataFrame({"open": close[c], "close": close[c]}) for c in cols}
    prices[config.BENCHMARK_SYMBOL] = pd.DataFrame({"open": close["B"], "close": close["B"]})
    baseline = pd.DataFrame(0.2, index=idx, columns=cols)

    monkeypatch.setattr(rotation, "_load_panel", lambda *args: (
        close.pct_change(fill_method=None), baseline, baseline, {c: c for c in cols}))
    monkeypatch.setattr(rotation, "load_ohlcv", lambda s: prices[s])
    monkeypatch.setattr(rotation, "ensure_data", lambda s: "cached")
    monkeypatch.setattr(rotation, "build_rank_scores", lambda *a, **kw: scores.copy())
    monkeypatch.setattr(rotation, "validation_status", lambda mode: "test")
    monkeypatch.setattr(rotation, "data_quality", lambda symbols, prices: {
        "asof": str(idx[-1].date()), "target_date": str(idx[-1].date()),
        "stale": False, "reasons": [], "coverage": 1.0,
    })
    monkeypatch.setattr(config, "ROTATION_ABS_MOM", False)
    monkeypatch.setattr(config, "ROTATION_FASTSELL_GATE", True)
    monkeypatch.setattr(config, "ROTATION_FASTSELL_BACKFILL", True)
    monkeypatch.setattr(config, "ROTATION_SOX_GATE", False)
    monkeypatch.setattr(config, "ROTATION_BENCHMARK_VOL_TARGET", 0.0)
    from core import chip_data
    monkeypatch.setattr(chip_data, "fastsell_z_panel", lambda symbols, index: fs_panel)

    res = rotation.run_rotation(symbols=cols, top_k=2, rebal_days=5, cost_per_turnover=0.0,
                                abs_mom=False, defensive=False, sox_gate=False)
    # Instead of holding only B (50% cash), backfill promotes C so we hold B and C
    assert res["held"] == ["B", "C"]
    assert res["model_current_holdings"] == ["B", "C"]


def test_residual_foreign_scores_are_strictly_causal_and_respect_warmup():
    from core.strategy_models import build_residual_foreign_scores
    idx = pd.bdate_range("2022-01-03", periods=420)
    rng = np.random.default_rng(99)
    bm = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(idx)))), index=idx)
    closes = pd.DataFrame({
        s: 50.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, len(idx))))
        for s in ("A", "B", "C", "D")
    }, index=idx)
    closes.iloc[:100, 3] = np.nan  # D is a recent IPO
    hold = pd.DataFrame({
        s: 0.2 + np.cumsum(rng.normal(0.0, 0.001, len(idx)))
        for s in ("A", "B", "C", "D")
    }, index=idx)

    full = build_residual_foreign_scores(closes, bm, holding_ratio=hold)
    # Unwarmed D must stay NaN for first 100 + 251 bars
    assert full["D"].iloc[:351].isna().all()
    assert pd.notna(full["D"].iloc[-1])

    # Strict prefix causality: mutating future prices/chips cannot alter past scores
    cut = 360
    closes_mut = closes.copy()
    bm_mut = bm.copy()
    hold_mut = hold.copy()
    closes_mut.iloc[cut:] *= 3.0
    bm_mut.iloc[cut:] *= 0.4
    hold_mut.iloc[cut:] += 0.5
    mut = build_residual_foreign_scores(closes_mut, bm_mut, holding_ratio=hold_mut)
    pd.testing.assert_frame_equal(full.iloc[:cut], mut.iloc[:cut])


def test_real_seed_rotation_improves_pareto_and_reconciles():
    res = rotation.run_rotation()
    net = res["net_returns"].loc["2018-09-18":"2026-10-02"]
    eq = (1.0 + net).cumprod()
    years = (net.index[-1] - net.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1.0 / years) - 1.0
    mdd = (eq / eq.cummax() - 1.0).min()
    sharpe = (net.mean() / net.std()) * np.sqrt(252)

    assert cagr > 0.55, f"Expected CAGR > 55%, got {cagr:.2%}"
    assert mdd > -0.30, f"Expected MDD > -30%, got {mdd:.2%}"
    assert sharpe > 1.65, f"Expected Sharpe > 1.65, got {sharpe:.2f}"
    assert res["vol_control"]["enabled"] is True

    # Verify compatibility with portfolio_reconcile
    rec = portfolio_reconcile.reconcile_portfolio(res, [])
    assert rec["state_available"] is True
    assert len(rec["current"]) <= 8
    assert 0.0 <= rec["model_cash_weight"] <= 1.0
