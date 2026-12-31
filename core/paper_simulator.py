# -*- coding: utf-8 -*-
"""
paper_simulator.py - 全自動本機台股紙上模擬盤引擎（與個人帳本完全隔離）

核心規則：
  1. 嚴格前瞻、只追加不倒填：建立帳號後只針對起點之後的新交易日執行模擬撮合。
  2. 誠實 t+lag 開盤成交：訊號於 t 日收盤產生，滿 execution_lag 個實際交易日後
     於當日真實開盤價執行（先賣後買，賣出款項可供同日買進使用）。
  3. 真實台股制度：
     - 買進手續費 = max(min_fee, floor(價金 × 0.001425 × 折扣))
     - 賣出費用   = 手續費 + floor(價金 × 證交稅率)；個股 0.3%、ETF(00開頭) 0.1%
     - 股數取整   = 零股("odd", 單位 1 股) 或 整股("board", 單位 1000 股)
     - 漲跌停鎖死檢查：開盤價相對前收漲幅 >= limit_pct(預設 9.5%) 視為漲停買不到，
       跌幅 <= -limit_pct 視為跌停賣不掉，自動延後至次一交易日重試。
  4. 同步追蹤同期 006208 買進持有基準模擬盤，方便公平比較超額報酬與回撤。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from core import rotation
from core.data_pipeline import get_stock_name, load_ohlcv

DEFAULT_SIM_DIR = Path(config.DATA_DIR) / "paper_sim" / "default_v1"
BROKER_FEE_RATE = 0.001425
STOCK_TAX_RATE = 0.003
ETF_TAX_RATE = 0.001
DEFAULT_LIMIT_PCT = 0.095
DEFAULT_DRIFT_TOLERANCE = 0.02


def _now_taipei_iso() -> str:
    tz = dt.timezone(dt.timedelta(hours=8))
    return dt.datetime.now(tz).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tmp", dir=str(path.parent), delete=False, encoding="utf-8"
        ) as f:
            tmp = f.name
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def _append_jsonl(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _tax_rate_for(symbol: str, stock_tax: float = STOCK_TAX_RATE, etf_tax: float = ETF_TAX_RATE) -> float:
    return etf_tax if str(symbol).startswith("00") else stock_tax


def calc_fee(gross: float, fee_rate: float = BROKER_FEE_RATE,
             fee_discount: float = 0.6, min_fee: int = 1) -> int:
    if gross <= 0:
        return 0
    return max(int(min_fee), int(math.floor(gross * fee_rate * fee_discount)))


def calc_sell_tax(symbol: str, gross: float,
                  stock_tax: float = STOCK_TAX_RATE, etf_tax: float = ETF_TAX_RATE) -> int:
    if gross <= 0:
        return 0
    return int(math.floor(gross * _tax_rate_for(symbol, stock_tax, etf_tax)))


def _lot_unit(lot_mode: str) -> int:
    return 1000 if lot_mode == "board" else 1


def _round_down_shares(raw_shares: float, unit: int) -> int:
    if not np.isfinite(raw_shares) or raw_shares <= 0:
        return 0
    return int(math.floor(raw_shares / unit)) * unit


def _is_limit_up(open_price: float, prev_close: float | None, limit_pct: float) -> bool:
    if prev_close is None or not np.isfinite(prev_close) or prev_close <= 0:
        return False
    return open_price >= prev_close * (1.0 + limit_pct)


def _is_limit_down(open_price: float, prev_close: float | None, limit_pct: float) -> bool:
    if prev_close is None or not np.isfinite(prev_close) or prev_close <= 0:
        return False
    return open_price <= prev_close * (1.0 - limit_pct)


def _bar_at(df: pd.DataFrame | None, date: pd.Timestamp) -> tuple[float | None, float | None, float | None]:
    """Return (open, close, prev_close) at `date` (prev_close from last valid close before `date`)."""
    if df is None or df.empty:
        return None, None, None
    op = cl = prev_cl = None
    if date in df.index:
        row = df.loc[date]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        v_op = float(row["open"]) if "open" in row and pd.notna(row["open"]) else None
        v_cl = float(row["close"]) if "close" in row and pd.notna(row["close"]) else None
        op = v_op if (v_op is not None and np.isfinite(v_op) and v_op > 0) else None
        cl = v_cl if (v_cl is not None and np.isfinite(v_cl) and v_cl > 0) else None
    before = df.loc[df.index < date, "close"].dropna()
    if not before.empty:
        v_prev = float(before.iloc[-1])
        if np.isfinite(v_prev) and v_prev > 0:
            prev_cl = v_prev
    return op, cl, prev_cl


def _last_close_up_to(df: pd.DataFrame | None, date: pd.Timestamp) -> float | None:
    if df is None or df.empty or "close" not in df.columns:
        return None
    sub = df.loc[df.index <= date, "close"].dropna()
    if sub.empty:
        return None
    val = float(sub.iloc[-1])
    return val if (np.isfinite(val) and val > 0) else None


def _weights_equal(a: dict[str, float], b: dict[str, float], tol: float = 1e-6) -> bool:
    keys = set(a) | set(b)
    return all(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) <= tol for k in keys)


def _clean_weights(raw: dict) -> dict[str, float]:
    out = {}
    for sym, w in (raw or {}).items():
        val = float(w)
        if np.isfinite(val) and val > 1e-9:
            out[str(sym).strip().upper()] = round(val, 6)
    return dict(sorted(out.items()))


def init_account(
    sim_dir: str | Path = DEFAULT_SIM_DIR,
    initial_capital: float = 1_000_000.0,
    lot_mode: str = "odd",
    fee_discount: float = 0.6,
    min_fee: int | None = None,
    execution_lag: int | None = None,
    limit_pct: float = DEFAULT_LIMIT_PCT,
    drift_tolerance: float = DEFAULT_DRIFT_TOLERANCE,
    start_date: str | None = None,
    overwrite: bool = False,
) -> dict:
    """Create a fresh, isolated local paper trading account starting from cash."""
    sim_path = Path(sim_dir)
    state_file = sim_path / "state.json"
    if state_file.exists() and not overwrite:
        raise FileExistsError(f"模擬盤已存在：{state_file}（若要重建請傳入 overwrite=True）")
    if lot_mode not in ("odd", "board"):
        raise ValueError("lot_mode 必須為 'odd'（零股）或 'board'（整股）")
    if initial_capital <= 0:
        raise ValueError("initial_capital 必須大於 0")

    if start_date is None:
        bm = load_ohlcv(config.BENCHMARK_SYMBOL)
        if bm is None or bm.empty:
            raise RuntimeError("無法讀取 006208 基準行情，請先更新資料")
        start_date = str(pd.Timestamp(bm.index.max()).date())

    lag = int(config.ROTATION_EXECUTION_LAG if execution_lag is None else execution_lag)
    resolved_min_fee = int(min_fee if min_fee is not None else (1 if lot_mode == "odd" else 20))

    sim_path.mkdir(parents=True, exist_ok=True)
    for fname in ("orders.jsonl", "fills.jsonl", "nav.csv"):
        fp = sim_path / fname
        if overwrite and fp.exists():
            fp.unlink()

    state = {
        "version": 1,
        "created_at": _now_taipei_iso(),
        "updated_at": _now_taipei_iso(),
        "start_date": start_date,
        "last_processed_date": start_date,
        "initial_capital": float(initial_capital),
        "cash": float(initial_capital),
        "positions": {},          # symbol -> {"shares": int, "avg_cost": float}
        "benchmark_symbol": config.BENCHMARK_SYMBOL,
        "benchmark_cash": float(initial_capital),
        "benchmark_shares": 0,
        "benchmark_initialized": False,
        "lot_mode": lot_mode,
        "fee_rate": BROKER_FEE_RATE,
        "fee_discount": float(fee_discount),
        "min_fee": resolved_min_fee,
        "stock_tax_rate": STOCK_TAX_RATE,
        "etf_tax_rate": ETF_TAX_RATE,
        "execution_lag": lag,
        "limit_pct": float(limit_pct),
        "drift_tolerance": float(drift_tolerance),
        "active_target_weights": {},
        "last_signal_date": None,
        "pending_order": None,    # {"signal_date": str, "target_weights": dict, "deferred_reasons": dict}
        "total_fees_paid": 0.0,
        "total_taxes_paid": 0.0,
        "limit_deferrals": 0,
        "peak_nav": float(initial_capital),
        "model_snapshot": {
            "score_mode": "buffered_momentum",
            "top_k": config.ROTATION_TOP_K,
            "rebal_days": config.ROTATION_REBAL_DAYS,
            "fastsell_backfill": getattr(config, "ROTATION_FASTSELL_BACKFILL", False),
            "sox_hysteresis": getattr(config, "ROTATION_SOX_HYSTERESIS", 0.0),
            "benchmark_vol_target": getattr(config, "ROTATION_BENCHMARK_VOL_TARGET", None),
        },
    }
    _atomic_write_json(state_file, state)

    nav_df = pd.DataFrame([{
        "date": start_date,
        "cash": round(float(initial_capital), 2),
        "market_value": 0.0,
        "nav": round(float(initial_capital), 2),
        "return_pct": 0.0,
        "drawdown_pct": 0.0,
        "benchmark_nav": round(float(initial_capital), 2),
        "benchmark_return_pct": 0.0,
        "excess_return_pct": 0.0,
        "holdings_count": 0,
        "exposure_pct": 0.0,
        "pending": False,
    }])
    nav_df.to_csv(sim_path / "nav.csv", index=False, encoding="utf-8")
    return state


def _execute_rebalance_day(
    state: dict,
    trade_date: pd.Timestamp,
    target_weights: dict[str, float],
    signal_date: str,
    prices: dict[str, pd.DataFrame],
) -> tuple[list[dict], dict[str, str]]:
    """Execute sells first then buys at trade_date open; return (fills, deferred_reasons)."""
    unit = _lot_unit(state["lot_mode"])
    fee_rate = float(state["fee_rate"])
    fee_disc = float(state["fee_discount"])
    min_fee = int(state["min_fee"])
    stock_tax = float(state["stock_tax_rate"])
    etf_tax = float(state["etf_tax_rate"])
    limit_pct = float(state["limit_pct"])

    positions = state["positions"]
    cash = float(state["cash"])
    fills = []
    deferred: dict[str, str] = {}

    # 1. Estimate total equity at today's open (fallback to last close for missing opens)
    open_marks: dict[str, tuple[float | None, float | None]] = {}
    est_equity = cash
    all_syms = sorted(set(positions) | set(target_weights))
    for sym in all_syms:
        op, cl, prev_cl = _bar_at(prices.get(sym), trade_date)
        open_marks[sym] = (op, prev_cl)
        if sym in positions and positions[sym]["shares"] > 0:
            mark = op if op is not None else _last_close_up_to(prices.get(sym), trade_date)
            if mark is not None:
                est_equity += positions[sym]["shares"] * mark

    # Compute desired share counts per symbol
    drift_tol = float(state.get("drift_tolerance", DEFAULT_DRIFT_TOLERANCE))
    desired_shares: dict[str, int] = {}
    for sym in all_syms:
        w = float(target_weights.get(sym, 0.0))
        cur_sh = int(positions.get(sym, {}).get("shares", 0))
        if w <= 0:
            desired_shares[sym] = 0
            continue
        op, _ = open_marks[sym]
        if op is None:
            desired_shares[sym] = cur_sh
            deferred[sym] = "missing_open"
            continue
        # Reserve tiny fee buffer (~0.15%) so rounded buy never exceeds cash
        alloc = est_equity * w / (1.0 + fee_rate * fee_disc)
        des_sh = _round_down_shares(alloc / op, unit)
        # Skip tiny micro-rebalances on retained holdings within drift tolerance
        if cur_sh > 0 and drift_tol > 0 and abs(des_sh - cur_sh) * op < est_equity * drift_tol:
            des_sh = cur_sh
        desired_shares[sym] = des_sh

    # 2. Execute SELLS first to free up cash
    for sym in all_syms:
        cur_sh = int(positions.get(sym, {}).get("shares", 0))
        des_sh = desired_shares[sym]
        sell_sh = cur_sh - des_sh
        if sell_sh <= 0:
            continue
        op, prev_cl = open_marks[sym]
        if op is None:
            deferred[sym] = "missing_open"
            continue
        if _is_limit_down(op, prev_cl, limit_pct):
            deferred[sym] = "limit_down_locked"
            state["limit_deferrals"] = int(state.get("limit_deferrals", 0)) + 1
            continue
        gross = sell_sh * op
        fee = calc_fee(gross, fee_rate, fee_disc, min_fee)
        tax = calc_sell_tax(sym, gross, stock_tax, etf_tax)
        proceeds = gross - fee - tax
        cash += proceeds
        state["total_fees_paid"] = float(state.get("total_fees_paid", 0.0)) + fee
        state["total_taxes_paid"] = float(state.get("total_taxes_paid", 0.0)) + tax
        rem = cur_sh - sell_sh
        if rem <= 0:
            positions.pop(sym, None)
        else:
            positions[sym]["shares"] = rem
        fills.append({
            "fill_date": str(trade_date.date()),
            "signal_date": signal_date,
            "symbol": sym,
            "side": "SELL",
            "shares": sell_sh,
            "price": round(op, 4),
            "gross": round(gross, 2),
            "fee": fee,
            "tax": tax,
            "net_cash_delta": round(proceeds, 2),
        })

    # 3. Execute BUYS with available cash
    for sym in all_syms:
        cur_sh = int(positions.get(sym, {}).get("shares", 0))
        des_sh = desired_shares[sym]
        buy_sh = des_sh - cur_sh
        if buy_sh <= 0:
            continue
        op, prev_cl = open_marks[sym]
        if op is None:
            deferred[sym] = "missing_open"
            continue
        if _is_limit_up(op, prev_cl, limit_pct):
            deferred[sym] = "limit_up_locked"
            state["limit_deferrals"] = int(state.get("limit_deferrals", 0)) + 1
            continue
        # Ensure we never spend more than available cash
        while buy_sh >= unit:
            gross = buy_sh * op
            fee = calc_fee(gross, fee_rate, fee_disc, min_fee)
            if gross + fee <= cash + 1e-6:
                break
            buy_sh -= unit
        if buy_sh < unit:
            continue
        gross = buy_sh * op
        fee = calc_fee(gross, fee_rate, fee_disc, min_fee)
        cost_total = gross + fee
        cash -= cost_total
        state["total_fees_paid"] = float(state.get("total_fees_paid", 0.0)) + fee
        old_pos = positions.get(sym)
        if old_pos and old_pos["shares"] > 0:
            new_total_sh = old_pos["shares"] + buy_sh
            new_avg = (old_pos["shares"] * old_pos["avg_cost"] + cost_total) / new_total_sh
            positions[sym] = {"shares": new_total_sh, "avg_cost": round(new_avg, 4)}
        else:
            positions[sym] = {"shares": buy_sh, "avg_cost": round(cost_total / buy_sh, 4)}
        fills.append({
            "fill_date": str(trade_date.date()),
            "signal_date": signal_date,
            "symbol": sym,
            "side": "BUY",
            "shares": buy_sh,
            "price": round(op, 4),
            "gross": round(gross, 2),
            "fee": fee,
            "tax": 0,
            "net_cash_delta": round(-cost_total, 2),
        })

    state["cash"] = round(cash, 2)
    return fills, deferred


def _sync_benchmark_entry(state: dict, trade_date: pd.Timestamp, bm_df: pd.DataFrame) -> None:
    """Buy-and-hold 006208 on the first available trading day after start_date."""
    if state.get("benchmark_initialized"):
        return
    op, _, _ = _bar_at(bm_df, trade_date)
    if op is None:
        return
    unit = _lot_unit(state["lot_mode"])
    cash = float(state["benchmark_cash"])
    fee_rate = float(state["fee_rate"])
    fee_disc = float(state["fee_discount"])
    min_fee = int(state["min_fee"])
    sh = _round_down_shares((cash / (1.0 + fee_rate * fee_disc)) / op, unit)
    while sh >= unit:
        gross = sh * op
        fee = calc_fee(gross, fee_rate, fee_disc, min_fee)
        if gross + fee <= cash + 1e-6:
            break
        sh -= unit
    if sh >= unit:
        gross = sh * op
        fee = calc_fee(gross, fee_rate, fee_disc, min_fee)
        state["benchmark_shares"] = sh
        state["benchmark_cash"] = round(cash - gross - fee, 2)
        state["benchmark_initialized"] = True


def sync_account(
    sim_dir: str | Path = DEFAULT_SIM_DIR,
    rotation_result: dict | None = None,
    prices: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
) -> dict:
    """Advance the local paper account forward to the latest available trading day.

    Idempotent: re-running on the same market date never duplicates fills or NAV rows.
    """
    sim_path = Path(sim_dir)
    state_file = sim_path / "state.json"
    if not state_file.exists():
        raise FileNotFoundError(f"找不到模擬盤帳號：{state_file}，請先執行 init_account()")

    state = json.loads(state_file.read_text(encoding="utf-8"))
    if rotation_result is None:
        rotation_result = rotation.run_rotation()

    target_weights_df: pd.DataFrame = rotation_result["target_weights"]
    bm_symbol = state.get("benchmark_symbol", config.BENCHMARK_SYMBOL)
    if benchmark_df is None:
        benchmark_df = load_ohlcv(bm_symbol)
    if benchmark_df is None or benchmark_df.empty:
        raise RuntimeError(f"無法讀取基準 {bm_symbol} 行情")
    benchmark_df = benchmark_df.sort_index()
    calendar = pd.DatetimeIndex(benchmark_df["close"].dropna().index).sort_values()

    # Collect all symbols we may need prices for
    needed_syms = set(state["positions"].keys()) | set(target_weights_df.columns)
    if state.get("pending_order"):
        needed_syms |= set(state["pending_order"].get("target_weights", {}).keys())

    price_map: dict[str, pd.DataFrame] = {} if prices is None else dict(prices)
    for sym in needed_syms:
        if sym not in price_map:
            df = load_ohlcv(sym)
            if df is not None and not df.empty:
                price_map[sym] = df.sort_index()

    last_proc = pd.Timestamp(state["last_processed_date"])
    new_dates = calendar[calendar > last_proc]

    # Queue initial signal at start_date if account has never queued a signal yet
    new_orders: list[dict] = []
    new_fills: list[dict] = []
    nav_rows: list[dict] = []

    if state["last_signal_date"] is None and last_proc in target_weights_df.index:
        init_w = _clean_weights(target_weights_df.loc[last_proc].to_dict())
        if init_w:
            order = {
                "queued_at": _now_taipei_iso(),
                "signal_date": str(last_proc.date()),
                "target_weights": init_w,
                "status": "pending",
                "deferred_reasons": {},
            }
            state["pending_order"] = order
            state["last_signal_date"] = str(last_proc.date())
            new_orders.append(order)

    lag = int(state["execution_lag"])
    init_cap = float(state["initial_capital"])

    for d in new_dates:
        # 1. Benchmark entry on first post-start trading day
        _sync_benchmark_entry(state, d, benchmark_df)

        # 2. Check if a pending order has reached t+lag open
        pending = state.get("pending_order")
        if pending is not None:
            sig_ts = pd.Timestamp(pending["signal_date"])
            elapsed = int(((calendar > sig_ts) & (calendar <= d)).sum())
            if elapsed >= lag:
                fills, deferred = _execute_rebalance_day(
                    state, d, pending["target_weights"], pending["signal_date"], price_map
                )
                new_fills.extend(fills)
                if deferred:
                    pending["deferred_reasons"] = deferred
                    pending["status"] = "partial_deferred"
                    state["pending_order"] = pending
                else:
                    state["active_target_weights"] = dict(pending["target_weights"])
                    state["pending_order"] = None

        # 3. Check if today's close produced a new target change (queued for future t+lag)
        if d in target_weights_df.index:
            today_w = _clean_weights(target_weights_df.loc[d].to_dict())
            ref_w = (state["pending_order"]["target_weights"]
                     if state.get("pending_order") else state.get("active_target_weights", {}))
            if not _weights_equal(today_w, ref_w):
                order = {
                    "queued_at": _now_taipei_iso(),
                    "signal_date": str(d.date()),
                    "target_weights": today_w,
                    "status": "pending",
                    "deferred_reasons": {},
                }
                state["pending_order"] = order
                state["last_signal_date"] = str(d.date())
                new_orders.append(order)

        # 4. Mark-to-market daily NAV
        mv = 0.0
        for sym, pos in state["positions"].items():
            cl = _last_close_up_to(price_map.get(sym), d)
            if cl is not None:
                mv += pos["shares"] * cl
        nav = float(state["cash"]) + mv
        state["peak_nav"] = max(float(state.get("peak_nav", init_cap)), nav)
        dd_pct = (nav / state["peak_nav"] - 1.0) * 100.0 if state["peak_nav"] > 0 else 0.0
        ret_pct = (nav / init_cap - 1.0) * 100.0

        bm_cl = _last_close_up_to(benchmark_df, d) or 0.0
        bm_nav = float(state["benchmark_cash"]) + int(state["benchmark_shares"]) * bm_cl
        bm_ret_pct = (bm_nav / init_cap - 1.0) * 100.0

        nav_rows.append({
            "date": str(d.date()),
            "cash": round(float(state["cash"]), 2),
            "market_value": round(mv, 2),
            "nav": round(nav, 2),
            "return_pct": round(ret_pct, 4),
            "drawdown_pct": round(dd_pct, 4),
            "benchmark_nav": round(bm_nav, 2),
            "benchmark_return_pct": round(bm_ret_pct, 4),
            "excess_return_pct": round(ret_pct - bm_ret_pct, 4),
            "holdings_count": len(state["positions"]),
            "exposure_pct": round((mv / nav * 100.0) if nav > 0 else 0.0, 2),
            "pending": state.get("pending_order") is not None,
        })
        state["last_processed_date"] = str(d.date())

    state["updated_at"] = _now_taipei_iso()
    _atomic_write_json(state_file, state)
    _append_jsonl(sim_path / "orders.jsonl", new_orders)
    _append_jsonl(sim_path / "fills.jsonl", new_fills)

    if nav_rows:
        nav_file = sim_path / "nav.csv"
        existing = pd.read_csv(nav_file) if nav_file.exists() else pd.DataFrame()
        combined = pd.concat([existing, pd.DataFrame(nav_rows)], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        combined.to_csv(nav_file, index=False, encoding="utf-8")

    return load_summary(sim_path, prices=price_map, benchmark_df=benchmark_df)


def load_summary(
    sim_dir: str | Path = DEFAULT_SIM_DIR,
    prices: dict[str, pd.DataFrame] | None = None,
    benchmark_df: pd.DataFrame | None = None,
) -> dict:
    """Read current paper portfolio state, holdings P&L, fills, and NAV history."""
    sim_path = Path(sim_dir)
    state_file = sim_path / "state.json"
    if not state_file.exists():
        return {"exists": False, "sim_dir": str(sim_path)}

    state = json.loads(state_file.read_text(encoding="utf-8"))
    nav_file = sim_path / "nav.csv"
    nav_df = pd.read_csv(nav_file) if nav_file.exists() else pd.DataFrame()
    fills = _read_jsonl(sim_path / "fills.jsonl")
    orders = _read_jsonl(sim_path / "orders.jsonl")

    asof = pd.Timestamp(state["last_processed_date"])
    holdings = []
    mv = 0.0
    for sym, pos in sorted(state["positions"].items()):
        df = prices.get(sym) if prices is not None else load_ohlcv(sym)
        cl = _last_close_up_to(df, asof)
        val = (pos["shares"] * cl) if cl is not None else 0.0
        cost_basis = pos["shares"] * pos["avg_cost"]
        pnl = val - cost_basis if cl is not None else 0.0
        pnl_pct = (pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
        mv += val
        holdings.append({
            "symbol": sym,
            "name": get_stock_name(sym) or "",
            "shares": pos["shares"],
            "avg_cost": pos["avg_cost"],
            "last_close": cl,
            "market_value": round(val, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
        })

    cash = float(state["cash"])
    nav = cash + mv
    init_cap = float(state["initial_capital"])
    ret_pct = (nav / init_cap - 1.0) * 100.0
    max_dd = float(nav_df["drawdown_pct"].min()) if (not nav_df.empty and "drawdown_pct" in nav_df) else 0.0

    bm_df = benchmark_df if benchmark_df is not None else load_ohlcv(state.get("benchmark_symbol", config.BENCHMARK_SYMBOL))
    bm_cl = _last_close_up_to(bm_df, asof) or 0.0
    bm_nav = float(state["benchmark_cash"]) + int(state["benchmark_shares"]) * bm_cl
    bm_ret_pct = (bm_nav / init_cap - 1.0) * 100.0

    cagr_pct = None
    bm_cagr_pct = None
    try:
        span_days = (pd.Timestamp(state["last_processed_date"]) - pd.Timestamp(state["start_date"])).days
        if span_days >= 60 and nav > 0 and bm_nav > 0:
            yrs = span_days / 365.25
            cagr_pct = round(((nav / init_cap) ** (1.0 / yrs) - 1.0) * 100.0, 2)
            bm_cagr_pct = round(((bm_nav / init_cap) ** (1.0 / yrs) - 1.0) * 100.0, 2)
    except Exception:
        pass

    return {
        "exists": True,
        "sim_dir": str(sim_path),
        "start_date": state["start_date"],
        "asof": state["last_processed_date"],
        "initial_capital": init_cap,
        "lot_mode": state["lot_mode"],
        "fee_discount": state["fee_discount"],
        "cash": round(cash, 2),
        "market_value": round(mv, 2),
        "nav": round(nav, 2),
        "return_pct": round(ret_pct, 2),
        "cagr_pct": cagr_pct,
        "max_drawdown_pct": round(max_dd, 2),
        "benchmark_symbol": state.get("benchmark_symbol", config.BENCHMARK_SYMBOL),
        "benchmark_nav": round(bm_nav, 2),
        "benchmark_return_pct": round(bm_ret_pct, 2),
        "benchmark_cagr_pct": bm_cagr_pct,
        "excess_return_pct": round(ret_pct - bm_ret_pct, 2),
        "exposure_pct": round((mv / nav * 100.0) if nav > 0 else 0.0, 2),
        "holdings": holdings,
        "pending_order": state.get("pending_order"),
        "total_fills": len(fills),
        "recent_fills": fills[-20:],
        "total_orders": len(orders),
        "total_fees_paid": round(float(state.get("total_fees_paid", 0.0)), 2),
        "total_taxes_paid": round(float(state.get("total_taxes_paid", 0.0)), 2),
        "limit_deferrals": int(state.get("limit_deferrals", 0)),
        "nav_history": nav_df,
    }


def run_historical_dry_run(
    days: int | str | None = 126,
    initial_capital: float = 1_000_000.0,
    lot_mode: str = "odd",
    fee_discount: float = 0.6,
) -> dict:
    """Preview realistic paper execution over the last `days` trading days (or 'max' from 2018-09)."""
    res = rotation.run_rotation()
    bm = load_ohlcv(config.BENCHMARK_SYMBOL).sort_index()
    cal = pd.DatetimeIndex(bm["close"].dropna().index).sort_values()
    if days is None or str(days).strip().lower() in ("max", "all", "0"):
        warmup_start = pd.Timestamp("2018-09-18")
        eligible = cal[cal >= warmup_start]
        if eligible.empty:
            start_date = str(cal[min(252, len(cal) - 1)].date())
        else:
            start_date = str(eligible[0].date())
    else:
        n_days = int(days)
        if n_days < 1:
            raise ValueError("重播天數必須大於 0")
        if len(cal) <= n_days:
            start_date = str(cal[min(252, len(cal) - 1)].date())
        else:
            start_date = str(cal[-n_days - 1].date())
    with tempfile.TemporaryDirectory(prefix="quant_paper_dryrun_") as tmpdir:
        init_account(
            tmpdir, initial_capital=initial_capital, lot_mode=lot_mode,
            fee_discount=fee_discount, start_date=start_date, overwrite=True,
        )
        summary = sync_account(tmpdir, rotation_result=res, benchmark_df=bm)
        return summary


def _print_summary(s: dict) -> None:
    if not s.get("exists"):
        print(f"尚未建立模擬盤（{s['sim_dir']}），請先執行：python -m core.paper_simulator --init")
        return
    lot_txt = "零股" if s["lot_mode"] == "odd" else "整股"
    print(f"=== 本機全自動模擬盤 ({s['start_date']} ~ {s['asof']}) ===")
    print(f"初始資金 : {s['initial_capital']:,.0f} TWD | 單位: {lot_txt} | 手續費折數: {s['fee_discount']}")
    print(f"策略淨值 : {s['nav']:,.0f} TWD ({s['return_pct']:+.2f}%) | 最大回撤: {s['max_drawdown_pct']:.2f}%")
    print(f"基準 {s['benchmark_symbol']} : {s['benchmark_nav']:,.0f} TWD ({s['benchmark_return_pct']:+.2f}%) | 超額: {s['excess_return_pct']:+.2f}%")
    print(f"現金/持股: 現金 {s['cash']:,.0f} | 市值 {s['market_value']:,.0f} (水位 {s['exposure_pct']:.1f}%)")
    print(f"累積成本 : 成交 {s['total_fills']} 筆 | 手續費 {s['total_fees_paid']:,.0f} | 證交稅 {s['total_taxes_paid']:,.0f} | 漲跌停延後 {s['limit_deferrals']} 次")
    if s["holdings"]:
        print("\n目前模擬持倉:")
        for h in s["holdings"]:
            print(f"  {h['symbol']} {h['name']:<6} | {h['shares']:>6,} 股 | 均價 {h['avg_cost']:>7.2f} | 現價 {h['last_close'] or 0:>7.2f} | 損益 {h['pnl']:+9,.0f} ({h['pnl_pct']:+.1f}%)")
    if s["pending_order"]:
        p = s["pending_order"]
        print(f"\n待執行目標（訊號日 {p['signal_date']}，於 t+2 開盤撮合）: {list(p['target_weights'].keys())}")
        if p.get("deferred_reasons"):
            print(f"  延後原因: {p['deferred_reasons']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="全自動本機台股模擬盤")
    parser.add_argument("--dir", default=str(DEFAULT_SIM_DIR), help="模擬盤資料目錄")
    parser.add_argument("--init", action="store_true", help="初始化新模擬盤（從目前最新交易日現金起跑）")
    parser.add_argument("--overwrite", action="store_true", help="搭配 --init 覆寫既有模擬盤")
    parser.add_argument("--sync", action="store_true", help="同步最新行情並自動執行到期開盤撮合與淨值結算")
    parser.add_argument("--status", action="store_true", help="查看目前模擬盤狀態")
    parser.add_argument("--dry-run", default="", help="在暫存目錄重播近 N 個交易日（或 'max' 代表 2018-09 起全期）")
    parser.add_argument("--capital", type=float, default=1_000_000.0, help="初始資金（新台幣）")
    parser.add_argument("--lot", choices=("odd", "board"), default="odd", help="零股(odd) 或 整股(board)")
    parser.add_argument("--discount", type=float, default=0.6, help="券商手續費折數（預設 0.6 = 6 折）")
    args = parser.parse_args(argv)

    if str(args.dry_run).strip():
        summary = run_historical_dry_run(
            days=args.dry_run, initial_capital=args.capital,
            lot_mode=args.lot, fee_discount=args.discount,
        )
        _print_summary(summary)
        return
    if args.init:
        init_account(
            args.dir, initial_capital=args.capital, lot_mode=args.lot,
            fee_discount=args.discount, overwrite=args.overwrite,
        )
        summary = sync_account(args.dir)
        _print_summary(summary)
        return
    if args.sync:
        summary = sync_account(args.dir)
        _print_summary(summary)
        return
    _print_summary(load_summary(args.dir))


if __name__ == "__main__":
    main()
