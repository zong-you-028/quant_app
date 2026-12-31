# -*- coding: utf-8 -*-
"""Daily automated runner: refresh market data (150 stocks + 006208 + SOX) and sync local paper simulator."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from core import market_update_workflow, paper_simulator, rotation


def _now_taipei() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def run_daily(sim_dir: Path, skip_update: bool = False) -> dict:
    ts = _now_taipei()
    update_summary = None
    if not skip_update:
        symbols = list(dict.fromkeys([config.BENCHMARK_SYMBOL, *config.UNIVERSE]))
        update_summary = market_update_workflow.run_update(symbols, startup=False)

    if not (sim_dir / "state.json").exists():
        paper_simulator.init_account(sim_dir, initial_capital=1_000_000.0, lot_mode="odd", fee_discount=0.6)

    rot_res = rotation.run_rotation()
    summary = paper_simulator.sync_account(sim_dir, rotation_result=rot_res)

    record = {
        "run_at": ts,
        "skip_update": skip_update,
        "asof": summary["asof"],
        "start_date": summary["start_date"],
        "nav": summary["nav"],
        "return_pct": summary["return_pct"],
        "max_drawdown_pct": summary["max_drawdown_pct"],
        "benchmark_return_pct": summary["benchmark_return_pct"],
        "excess_return_pct": summary["excess_return_pct"],
        "exposure_pct": summary["exposure_pct"],
        "holdings_count": len(summary["holdings"]),
        "total_fills": summary["total_fills"],
        "sox_risk_on": bool((rot_res.get("sox") or {}).get("risk_on", True)),
        "vol_scale": float((rot_res.get("vol_control") or {}).get("scale", 1.0)),
        "data_stale": bool((rot_res.get("data_quality") or {}).get("stale", False)),
        "pending_signal_date": (summary.get("pending_order") or {}).get("signal_date"),
        "update_failed": len((update_summary or {}).get("failed_symbols", [])) if isinstance(update_summary, dict) else 0,
    }
    log_path = sim_dir / "daily_runner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{ts}] 本機模擬盤每日同步完成")
    print(f"資料日期: {record['asof']} | 過期旗標: {record['data_stale']} | SOX: {'RISK ON' if record['sox_risk_on'] else 'RISK OFF'} | 波動係數: {record['vol_scale']*100:.0f}%")
    print(f"模擬淨值: {record['nav']:,.0f} 元 ({record['return_pct']:+.2f}%) | 最大回撤: {record['max_drawdown_pct']:.2f}%")
    print(f"基準 006208: {record['benchmark_return_pct']:+.2f}% | 超額報酬: {record['excess_return_pct']:+.2f}%")
    print(f"持倉檔數: {record['holdings_count']} 檔 (水位 {record['exposure_pct']:.1f}%) | 累計成交: {record['total_fills']} 筆")
    if record["pending_signal_date"]:
        print(f"待執行目標訊號日: {record['pending_signal_date']} (滿 t+2 開盤撮合)")
    print(f"紀錄檔: {log_path}")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description="每日自動更新行情並同步本機模擬盤")
    parser.add_argument("--dir", default=str(paper_simulator.DEFAULT_SIM_DIR), help="模擬盤資料目錄")
    parser.add_argument("--skip-update", action="store_true", help="略過網路更新，只用本機行情同步模擬盤")
    args = parser.parse_args(argv)
    run_daily(Path(args.dir), skip_update=args.skip_update)


if __name__ == "__main__":
    main()
