# -*- coding: utf-8 -*-
"""
main.py - Flet 手機直式 UI + Async 編排(專案進入點)
版面:
  頂部:股票代號 TextField + 「開始運算」按鈕
  燈號:大字彩色卡(依最新訊號顯示中文名 + 台股慣例顏色)
  中間:matplotlib 權益曲線圖
  底部:總報酬率 / 最大回撤 / 勝率 三張 KPI 卡
非同步:on_click 為 async,重運算用 asyncio.to_thread 丟背景執行緒,
        期間顯示 ProgressBar,完成後一次 page.update()。
"""
import asyncio
import base64
import hashlib
import hmac
import io
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")                       # 非互動後端;搭配下方 FigureCanvasAgg
from matplotlib.figure import Figure        # 用 Figure 物件而非全域 pyplot(thread-safe)
from matplotlib.backends.backend_agg import FigureCanvasAgg

from core.chart_fonts import configure_chart_fonts

configure_chart_fonts()

import flet as ft

import config
from core.data_pipeline import ensure_data, get_stock_name, load_ohlcv, format_update_status
from core.market_update_workflow import run_update as update_symbols
from core.exit_radar import RadarSettings, analyze_exit_radar
from core import rotation
from core import journal
from core import paper_simulator
from core.strategy_models import ACTIVE_MODEL_ID, active_model_spec, data_quality as model_data_quality
from core.portfolio_reconcile import reconcile_portfolio

# --- 新舊版相容:Colors / Icons / Border(新版大寫、舊版小寫)---
C = getattr(ft, "Colors", None) or getattr(ft, "colors", None)
I = getattr(ft, "Icons", None) or getattr(ft, "icons", None)
B = getattr(ft, "Border", None) or getattr(ft, "border", None)

AUTH_STORAGE_KEY = "quant_app.remembered_login.v1"


def _score_text(value: float, score_kind: str = "momentum_return") -> str:
    """排名分與歷史動能報酬使用不同單位；分數不是預測報酬。"""
    if score_kind == "percentile":
        return f"排名分 {value * 100:.1f} / 100"
    return f"動能 {value * 100:+.1f}%"


def _quality_text(result: dict) -> tuple[str, bool]:
    quality = result.get("data_quality") or {}
    asof = quality.get("asof") or result.get("last_date") or result.get("asof") or "尚未確認"
    target = quality.get("target_date") or "尚未確認"
    stale = bool(quality.get("stale"))
    if stale:
        text = f"資料未達更新目標 · 資料 {asof} / 目標 {target}"
        text += "\n名單僅供歷史檢視，請更新資料並重新計算後再記錄輪動交易。"
    elif quality:
        text = f"資料已達更新目標 · 資料 {asof} / 目標 {target}"
    else:
        text = f"資料 {asof} · 新鮮度尚未確認"
    if quality.get("coverage") is not None:
        text += f"\n已達目標覆蓋率 {quality['coverage'] * 100:.0f}%"
        if quality.get("stale_symbols"):
            text += f" · 未更新 {len(quality['stale_symbols'])} / {quality.get('total_symbols', '—')} 檔"
    context = []
    for key, label in (("benchmark_asof", "006208"), ("sox_asof", "費半"),
                       ("chip_asof", "外資持股最舊日期"), ("signal_asof", "選股依據")):
        if quality.get(key):
            context.append(f"{label} {quality[key]}")
    if context:
        text += "\n" + " · ".join(context)
    if quality.get("reasons"):
        text += "\n" + "；".join(str(reason) for reason in quality["reasons"])
    return text, stale


def make_model_status_card(result: dict) -> ft.Container:
    """首頁與輪動頁共用的模型／資料狀態，可無 GUI 驗證。"""
    spec = active_model_spec()
    status = result.get("validation_status") or spec.get("status", "研究候選")
    if isinstance(status, dict):
        status = status.get("label") or status.get("status") or "待驗證"
    quality_text, stale = _quality_text(result)
    border_col = "#F59E0B" if stale else "#CBD5E1"
    return ft.Container(content=ft.Column([
        ft.Row([
            ft.Text(spec["label"], size=17, weight=ft.FontWeight.BOLD, color="#0F172A"),
            ft.Container(
                content=ft.Text(f"驗證狀態：{status}", size=11, color="#1565C0", weight=ft.FontWeight.W_600),
                bgcolor="#DBEAFE", padding=6, border_radius=8,
            ),
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN, wrap=True),
        ft.Text(spec.get("description", ""), size=12, color="#334155"),
        ft.Text(_universe_text(result), size=12, color="#475569"),
        ft.Text(quality_text, size=12, weight=ft.FontWeight.BOLD,
                color="#B26A00" if stale else "#1E293B"),
    ], spacing=5), bgcolor="#FFFBEB" if stale else "#FFFFFF",
        border=B.all(1, border_col) if B else None,
        padding=14, border_radius=14)


def _universe_text(result=None) -> str:
    size = len(config.UNIVERSE)
    date = getattr(config, "UNIVERSE_ASOF", None)
    if getattr(config, "UNIVERSE_KIND", "") == "market_cap":
        markets = getattr(config, "UNIVERSE_MARKETS", {})
        listed = sum(markets.get(symbol) == "twse" for symbol in config.UNIVERSE)
        otc = sum(markets.get(symbol) == "tpex" for symbol in config.UNIVERSE)
        text = (f"選股池：估算市值前 {size} 名（上市 {listed}／上櫃 {otc}）"
                f" · 成分名單快照 {date}（非行情日期）\n按有有效收盤的普通股選池；最多持有 8 檔。"
                "滿 252 日資料才可排名，成分採固定快照。")
        if result and "ranking" in result:
            text += f"\n最近換股日可排名 {len(result['ranking'])}／{size} 檔。"
        return text
    return f"選股池：{size} 檔 · 最多持有 8 檔"


def _set_button_label(button, label: str) -> None:
    if hasattr(button, "content"):
        button.content = label
    else:
        button.text = label


def _auth_token(password: str) -> str:
    """產生瀏覽器記住登入用的憑證；不保存明文密碼。"""
    return hmac.new(
        password.encode("utf-8"),
        b"quant-app-remembered-login-v1",
        hashlib.sha256,
    ).hexdigest()


# 註:flet-charts 0.85 的 MatplotlibChart 是「互動式」後端(WebAgg 串流),
# 需要 figure.canvas.manager,裸 Figure 會在 resize 時 add_web_socket 報錯。
# 權益曲線是靜態圖,故改用 Agg 轉 PNG base64 -> ft.Image,桌面/web 皆穩定且 thread-safe。


# ---------------------------------------------------------------------------
# 繪製近 6 個月走勢 / 近 5 日收盤(回傳 matplotlib Figure 物件)
# ---------------------------------------------------------------------------
def make_price_figure(price5, target=None) -> Figure:
    """
    畫近 5 日收盤折線(上漲紅、下跌綠,符合台股慣例)。
    target 有給時加一條虛線水平線標註「預期目標價」。
    """
    vals = price5.values
    up = vals[-1] >= vals[0]
    color = "#D32F2F" if up else "#2E7D32"
    fig = Figure(figsize=(5, 1.7), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(range(len(vals)), vals, color=color, linewidth=1.8,
            marker="o", markersize=4)
    # 預期目標價:水平虛線 + 右側文字標註
    if target is not None and np.isfinite(target):
        ax.axhline(target, color="#1565C0", linewidth=1.1, linestyle="--",
                   label=f"Target {target:.2f}")
        ax.annotate(f"目標 {target:.2f}", (len(vals) - 1, target), fontsize=7,
                    color="#1565C0", xytext=(2, 2), textcoords="offset points",
                    ha="right", va="bottom")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([d.strftime("%m/%d") for d in price5.index], fontsize=7)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)
    ax.set_title("Last 5 Closes", fontsize=9)
    fig.tight_layout()
    return fig


def _fig_to_image(fig: Figure) -> ft.Image:
    """Figure -> Agg 渲染 PNG -> base64 -> ft.Image(thread-safe,無互動 websocket)。"""
    canvas = FigureCanvasAgg(fig)            # 明確綁定 Agg canvas
    buf = io.BytesIO()
    canvas.print_png(buf)                    # 渲染成 PNG bytes
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    # ft.Image 的 src 可吃 base64 字串
    return ft.Image(src=b64, fit=ft.BoxFit.CONTAIN, expand=True)


def price_image(price5, target=None) -> ft.Image:
    """近 5 日收盤曲線(可疊預期目標價)-> PNG base64 -> ft.Image。"""
    return _fig_to_image(make_price_figure(price5, target))


def make_stock_price_figure(price6, title=None) -> Figure:
    """近 6 個月收盤走勢(上漲紅、下跌綠);取代沒 edge 的權益曲線。"""
    vals = price6.values
    up = len(vals) > 1 and vals[-1] >= vals[0]
    color = "#D32F2F" if up else "#2E7D32"
    fig = Figure(figsize=(5, 2.3), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(price6.index, vals, color=color, linewidth=1.6)
    ax.set_title((f"{title} · " if title else "") + "近 6 個月走勢", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    return fig


def stock_price_image(price6, title=None) -> ft.Image:
    """近 6 個月走勢 -> PNG base64 -> ft.Image。"""
    return _fig_to_image(make_stock_price_figure(price6, title))


def make_exit_radar_figure(result: dict, title: str = "") -> Figure:
    """近一年價格、20/60 日線、ATR/Chandelier 與結構防守價。"""
    df = result["frame"].tail(250)
    fig = Figure(figsize=(5, 2.8), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(df.index, df["close"], color="#263238", linewidth=1.4, label="收盤")
    ax.plot(df.index, df["sma20"], color="#1976D2", linewidth=1.0, label="20日線")
    ax.plot(df.index, df["sma60"], color="#7B1FA2", linewidth=1.0, label="60日線")
    atr_line = df["high"].rolling(60, min_periods=1).max() - result["atr_multiplier"] * df["atr14"]
    ax.plot(df.index, atr_line, color="#EF6C00", linewidth=.9, linestyle="--", label="ATR停利")
    ax.plot(df.index, df["chandelier"], color="#00897B", linewidth=.8, linestyle=":", label="Chandelier")
    if result.get("pivot_low"):
        ax.axhline(result["pivot_low"], color="#B71C1C", linewidth=.9, linestyle="--", label="波段低點")
    ax.set_title((title + " · " if title else "") + "出場雷達", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=.18)
    ax.legend(fontsize=6.5, ncol=3, loc="best")
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig


def _mini_radar_kpi(title: str, value: str) -> ft.Container:
    return ft.Container(content=ft.Column([
        ft.Text(title, size=10, color=getattr(C, "GREY_700", "#616161")),
        ft.Text(value, size=14, weight=ft.FontWeight.BOLD),
    ], spacing=1, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
        bgcolor=getattr(C, "GREY_100", "#F5F5F5"), padding=9,
        border_radius=10, expand=True, alignment=ft.Alignment.CENTER)


def make_exit_radar_controls(result: dict, title: str = "") -> list:
    """把純分析結果轉為手機友善、可解釋的 Flet 卡片。"""
    if not result.get("available"):
        return [ft.Container(content=ft.Column([
            ft.Text("出場雷達：資料不足", size=18, weight=ft.FontWeight.BOLD),
            ft.Text(result.get("message", "無法分析"), size=12),
        ], spacing=4), padding=14, border_radius=14, bgcolor="#FFF8E1")]

    def money(v):
        return "--" if v is None or not np.isfinite(v) else f"{v:,.2f}"

    status = ft.Container(content=ft.Column([
        ft.Text(result["status"], size=23, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
        ft.Text(result["advice"], size=12, color="#FFFFFF"),
        ft.Text(f"{title} · 資料 {result['asof']} · {result['price_basis']}", size=10, color="#FFFFFF"),
    ], spacing=4), bgcolor=result["color"], padding=16, border_radius=14)
    levels = ft.Row([
        _mini_radar_kpi("現價", money(result["last_close"])),
        _mini_radar_kpi("第一防守", money(result["first_defense"])),
        _mini_radar_kpi("關鍵防守", money(result["key_defense"])),
    ], spacing=7)
    risk = ft.Row([
        _mini_radar_kpi(f"ATR {result['atr_multiplier']:.0f}×", money(result["atr_stop"])),
        _mini_radar_kpi("Chandelier", money(result["chandelier"])),
        _mini_radar_kpi("高點回撤", f"{result['drawdown']*100:.1f}%"),
    ], spacing=7)
    signal_rows = []
    for signal in result["signals"]:
        icon = {"leading": "⚠", "confirm": "◆", "reinforce": "●"}[signal["kind"]]
        signal_rows.append(ft.Text(f"{icon} {signal['title']}｜{signal['detail']}", size=11))
    if not signal_rows:
        signal_rows = [ft.Text("✓ 目前沒有觸發技術面轉弱條件", size=11, color="#2E7D32")]
    pending = [ft.Text("— " + item, size=11, color=getattr(C, "GREY_700", "#616161"))
               for item in result.get("pending", [])]
    basis = ("未提供此持倉買入日，ATR 停利暫以近 60 個交易日高點估算。"
             if result.get("holding_fallback") else "ATR 停利依此持倉買入日至今最高價計算。")
    details = ft.Container(content=ft.Column([
        ft.Text("已觸發警訊", size=13, weight=ft.FontWeight.BOLD), *signal_rows,
        ft.Divider(), ft.Text("尚未確認", size=13, weight=ft.FontWeight.BOLD),
        *(pending or [ft.Text("目前主要確認條件均已觸發。", size=11)]), ft.Divider(),
        ft.Text(f"RSI {money(result['rsi14'])}　量比 {money(result['relative_volume'])}×　ATR {money(result['atr14'])}", size=11),
        ft.Text(basis, size=10, color=getattr(C, "GREY_700", "#616161")),
        ft.Text("技術訊號可能出現假突破或延遲，請配合持倉週期與可承受風險使用。",
                size=10, color=getattr(C, "GREY_700", "#616161")),
    ], spacing=6), bgcolor="#FFFFFF", padding=12, border_radius=12,
        border=B.all(1, getattr(C, "GREY_300", "#E0E0E0")) if B else None)
    chart = ft.Container(content=_fig_to_image(make_exit_radar_figure(result, title)), height=285,
                         bgcolor="#FFFFFF", border_radius=12)
    return [status, levels, risk, chart, details]


# ---------------------------------------------------------------------------
# 套用回測結果到 UI 控件(抽出為 module-level,方便無 GUI 單元測試)
def apply_fit(ui: dict, res: dict) -> None:
    """
    把 rotation.analyze_stock 的結果套到「個股分析(策略適配檢查)」控件:
      - 大卡:符合/不符合/轉現金 + 動能排名(取代沒 edge 的 ML 燈號)
      - KPI:動能排名 / 絕對動能 / 近 60 日波動
      - 圖:近 6 個月走勢(取代沒 edge 的權益曲線)
    純控件賦值,不呼叫 page.update();便於測試。
    """
    name = res.get("name") or ""
    label = (f"{name} {res['symbol']}".strip()
             if name and name != res["symbol"] else res["symbol"])
    ui["signal_name"].value = res["verdict_short"]
    model_label = active_model_spec()["label"]
    score = res.get("score", res["mom"])
    if _quality_text(res)[1]:
        ui["signal_name"].value = "歷史判定：" + res["verdict_short"]
    ui["signal_sub"].value = (
        f"{label} · {model_label}\n{_score_text(score, res.get('score_kind', 'momentum_return'))}"
        f" · 輪動排名 {res['rank']}/{res['n']} · 資料 {res['asof']}")
    ui["signal_card"].bgcolor = res["verdict_color"]
    if "note_hint" in ui:
        ui["note_hint"].value = res["note"]
        ui["note_hint"].color = res["verdict_color"]
        quality_text, stale = _quality_text(res)
        if stale:
            ui["note_hint"].value = quality_text + "\n" + res["note"]
            ui["note_hint"].color = "#B26A00"

    # 當前股價卡(收盤 + 當日漲跌)
    dc = res["day_change"]
    up = dc >= 0
    pc = "#D32F2F" if up else "#2E7D32"
    ui["price_val"].value = f"{res['last_close']:.2f}"
    ui["price_val"].color = pc
    ui["price_chg"].value = f"{'▲' if up else '▼'} {dc:+.2f} ({res['day_change_pct']*100:+.2f}%)"
    ui["price_chg"].color = pc
    ui["price_date"].value = f"資料日 {res['asof']}"
    ui["price_holder"].content = price_image(res["price5"])
    ui["price_holder"].bgcolor = "#FFFFFF"

    # 近 6 個月走勢(取代權益曲線)
    ui["chart_holder"].content = stock_price_image(res["price6"], label)
    ui["chart_holder"].bgcolor = "#FFFFFF"

    # KPI:動能排名 / 絕對動能 / 波動
    ui["rank_val"].value = f"{res['rank']}/{res['n']}"
    ui["rank_val"].color = "#D32F2F" if res["in_top_k"] else getattr(C, "GREY_700", "#616161")
    m = res.get("absolute_momentum", res["mom"])
    ui["abs_val"].value = f"{m*100:+.0f}%"
    ui["abs_val"].color = "#D32F2F" if m >= 0 else "#2E7D32"
    ui["vol_val"].value = f"{res['vol_annual']*100:.0f}%"
    if "mom_line" in ui:
        ui["mom_line"].value = (
            f"近5日 {res['mom5']*100:+.1f}% · 近20日 {res['mom20']*100:+.1f}% · "
            f"近60日 {m*100:+.1f}%　|　近1年最大回撤 {res['mdd']*100:.0f}%")


# ---------------------------------------------------------------------------
# 本月持有建議:8檔相對強弱動能輪動，只輸出通過全部閘門者
def monthly_holdings(defensive: bool = False) -> dict:
    """8檔相對強弱輪動入口；只回傳通過全部閘門的實際持有名單。"""
    return rotation.run_rotation(defensive=defensive, score_mode=ACTIVE_MODEL_ID)

def make_reconciliation_rows(res: dict, positions: list) -> list:
    """Stock-set comparison only; no trading or journal-write callbacks."""
    view = reconcile_portfolio(res, positions)
    ready = view["verified"]

    def stock_text(row, weight=False):
        title = f"{row['name']} {row['symbol']}".strip()
        detail = f" · 帳本 {row['shares']:g} 股" if row["shares"] else " · 帳本未持有"
        if weight:
            detail += f" · 模型名額 {row['target_weight']:.1%}"
        return title + detail

    controls = [
        ft.Text("我的持倉核對", size=18, weight=ft.FontWeight.BOLD),
        ft.Text("模型最多 8 檔；前 16 名是續留排名範圍，不是持有 16 檔。", size=12, weight=ft.FontWeight.BOLD),
        ft.Text(f"{'目前應持有' if ready else '歷史模型名單'} {len(view['current'])}/8 檔 · "
                f"帳本 {view['actual_count']} 檔 · 資料日 {view['asof'] or '未確認'}", size=13, weight=ft.FontWeight.BOLD),
    ]
    if not ready:
        controls.append(ft.Text("；".join(view["issues"]) + "。請更新並重新計算，這份對照不可當成即時買賣清單。",
                                size=12, color="#B26A00", weight=ft.FontWeight.BOLD))
    if not view["state_available"]:
        return [ft.Container(content=ft.Column(controls[:2] + [controls[-1]], spacing=6),
                             padding=14, border_radius=14, bgcolor="#FFF8E1")]
    if view["model_execution_date"]:
        controls.append(ft.Text(f"模型最近執行日 {view['model_execution_date']} · 依 t+2 開盤及缺價延後規則核對，非你的實際成交。", size=11))
    controls.extend(ft.Text(stock_text(row, weight=True), size=12) for row in view["current"])
    if not view["current"]:
        controls.append(ft.Text("此資料日的模型已執行名單為空，配置維持現金。", size=12))
    controls.append(ft.Text(f"模型名額的現金配置 {view['model_cash_weight']:.1%}；實際比例會隨價格變動，與帳本現金分開。", size=11, color="#455A64"))
    if not view["actual_count"]:
        controls.append(ft.Text("帳本尚無持倉。若你實際有股票，先到「投資紀錄」匯入，退出清單才會完整。", size=12, color="#B26A00"))
    elif view["actual_count"] > 8:
        controls.append(ft.Text("帳本持有超過 8 檔：可能尚未換股、提前買入或包含其他投資。兩期名單不應合併成 16 檔模型配置。", size=12, color="#B26A00"))

    def group(title, rows, color):
        controls.append(ft.Divider())
        controls.append(ft.Text(f"{title} · {len(rows)} 檔", size=13, weight=ft.FontWeight.BOLD, color=color))
        controls.extend(ft.Text(stock_text(row), size=12) for row in rows)
        if not rows:
            controls.append(ft.Text("無", size=12, color="#616161"))

    group("應保留（帳本已有）" if ready else "歷史名單內且帳本持有", view["keep"], "#1565C0")
    group("待補入（目前名單尚缺）" if ready else "歷史名單內但帳本未持有", view["missing"], "#D32F2F")
    if view["unheld_outgoing"]:
        group("目前未持有、下一次將移出，先核對時序" if ready else "歷史名單未持有且下一期移出", view["unheld_outgoing"], "#B26A00")
    group("依模型應退出（目前名單外）" if ready else "帳本持倉不在歷史名單", view["exit"], "#2E7D32")
    if view["early"]:
        group("已提前持有下一次目標，待執行時核對", view["early"], "#B26A00")
    if view["pending_change"]:
        controls.append(ft.Divider())
        controls.append(ft.Text("下一次目標（尚待執行）" if ready else "歷史待執行目標（不可作為即時清單）", size=14, weight=ft.FontWeight.BOLD, color="#B26A00"))
        date = view["planned_execution_date"] or "後續交易日尚未收錄，待確認"
        controls.append(ft.Text(f"目標成交日 {date}；目前名單尚未切換，不能把新舊兩期加在一起。", size=12))
        if view["execution_deferred"]:
            controls.append(ft.Text("必需開盤價缺漏，模型已延後整批換股；資料齊全前沿用目前名單。", size=12, color="#B26A00"))
        names = "、".join(f"{row['name']} {row['symbol']}".strip() for row in view["next_target"]) or "全部現金"
        controls.append(ft.Text(f"下一次應持有 {len(view['next_target'])}/8 檔：{names}", size=12))
        for label, rows in (("到執行時帳本待補入", view["planned_buys"]), ("到執行時帳本待退出", view["planned_exits"])):
            names = "、".join(f"{row['name']} {row['symbol']}".strip() for row in rows) or "無"
            controls.append(ft.Text(f"{label}（依目前帳本）：{names}", size=12))
    controls.append(ft.Text("以完整帳本為準，未與券商同步。比對所有持倉（含手動與定額），若另有策略請核對用途。只核對股票種類，保留不代表股數或金額已符合；本功能不會下單或修改紀錄。", size=11, color="#455A64"))
    return [ft.Container(content=ft.Column(controls, spacing=6), padding=14, border_radius=14, bgcolor="#EAF3F8")]
def make_holdings_rows(res: dict, on_add=None, held_trades=None,
                       on_renew=None, include_model_header: bool = True) -> list:
    """
    把輪動結果渲染成 Flet 卡片:頂部統計列 + 每檔持有卡 + 賣出提示。
    on_add 有給時,每檔持有卡附「金額/買入價/停損/停利」輸入 + 一鍵「加入庫存」按鈕;
    回呼簽章:on_add(symbol, name, amount_field, price_field, stop_field, take_field)。
    held_trades:{代號: 持有中紀錄}(來源=輪動)。換股日又選到同一檔(續抱)時,
    該卡改顯示持有資訊 + 「續抱·更新輪替日」按鈕(on_renew(symbol)),
    而不是再開一次買入欄位 —— 對應「20 天後還選到同一支 -> 更新輪替日期」。
    """
    held_trades = held_trades or {}
    # Standalone renderers keep their metadata card; the app already has one
    # shared, refreshed status card above the tabs.
    cards = [make_model_status_card(res)] if include_model_header else []
    _, stale = _quality_text(res)
    # 0) 費半市場燈(RISK ON/OFF;策略切換門檻) + 006208 波動率倉位係數
    sox = res.get("sox") or {}
    vol_ctl = res.get("vol_control") or {}
    market_off = bool(sox.get("ok") and not sox.get("risk_on", True))
    if sox.get("ok"):
        on = sox.get("risk_on", True)
        hyst = float(sox.get("hysteresis") or 0.0)
        hyst_note = f"（±{hyst*100:.0f}%遲滯帶）" if hyst > 0 else ""
        vol_line = []
        if vol_ctl.get("enabled") and on:
            v_scale = float(vol_ctl.get("scale", 1.0))
            v_val = vol_ctl.get("vol")
            v_tgt = float(vol_ctl.get("target") or 0.20)
            v_txt = (f"大盤 20 日年化波動 {v_val*100:.1f}%（門檻 {v_tgt*100:.0f}%）"
                     f" · 建議倉位係數 {v_scale*100:.0f}%"
                     if v_val is not None else f"建議倉位係數 {v_scale*100:.0f}%")
            vol_line.append(ft.Text(v_txt, size=11, color="#FFFFFF"))
        cards.append(ft.Container(
            content=ft.Column([
                ft.Text("🟢 市場 RISK ON" if on else "🔴 市場 RISK OFF",
                        size=18, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
                ft.Text(f"費半 {sox['close']:.0f} {'>' if on else '<'} "
                        f"{sox['ma_len']}日均線 {sox['ma']:.0f}({sox['pct']:+.1f}%){hyst_note}"
                        f" · 資料 {sox['asof']}",
                        size=11, color="#FFFFFF"),
                *vol_line,
                ft.Text(("歷史市場狀態；請先更新資料再判斷交易。" if stale else
                         "市場閘門允許股票配置；目前持有名單以持倉核對為準。" if on else
                         "最新模型目標轉現金；請依持倉核對的目標成交日切換。"),
                        size=13, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
            ], spacing=2),
            bgcolor="#2E7D32" if on else "#B71C1C",
            padding=14, border_radius=14))
    # 1) 策略統計列(年化 vs 大盤、回撤、規則)
    beat = res["cagr"] >= res["market_cagr"]
    stat = ft.Column([
        ft.Text(
            f"扣成本後年化 {res['cagr']*100:.1f}%\n{res.get('benchmark', '006208')} 同期年化 {res['market_cagr']*100:.1f}%"
            f"　{'✓ 勝出' if beat else '✗ 落後'}",
            size=13, weight=ft.FontWeight.BOLD,
            color="#D32F2F" if beat else "#2E7D32"),
        ft.Text(
            f"最大回撤 {res['mdd']*100:.1f}%({res.get('benchmark', '大盤')} {res['market_mdd']*100:.1f}%)"
            f"　·　比較期間 {res.get('eval_start', '—')}～{res.get('eval_end', '—')}",
            size=11, color=getattr(C, "GREY_700", "#616161")),
        ft.Text(
            f"全期 CAGR {res.get('full_cagr', 0)*100:.1f}%　vs　"
            f"{res.get('benchmark', '大盤')} {res.get('full_market_cagr', 0)*100:.1f}%"
            f"　·　{res.get('full_start', '—')}～{res.get('full_end', '—')}",
            size=10, color=getattr(C, "GREY", "#9E9E9E")),
        ft.Text(
            f"{'防禦濾網' if res.get('defensive') else '標準濾網'}"
            f" · 最多 {res['top_k']} 檔 · 上期模型名單可保留至前 {res['top_k'] * 2} 名"
            f" · 每 {res['rebal_days']} 交易日換股",
            size=10, color=getattr(C, "GREY", "#9E9E9E")),
        ft.Text(
            f"成本假設：每單位換手 {res.get('cost_per_turnover', config.COST_PER_TURNOVER)*100:.2f}%"
            "；以後續開盤成交，含缺價時延後交易。歷史績效不代表未來報酬。",
            size=10, color=getattr(C, "GREY_700", "#616161")),
    ], spacing=2)
    execution_date = (res.get("target_execution_date") if "target_execution_date" in res
                      else res.get("selection_execution_date"))
    stat.controls.append(ft.Text(
        f"選股依據日 {res.get('selection_date', '—')} · "
        f"目標成交日 {execution_date or '待後續交易日確認'} · "
        f"{res.get('execution_basis', '')}；顯示目標名單，非已成交持倉。"
        f"歷史缺開盤價延後交易 {res.get('deferred_trade_days', 0)} 天",
        size=11, color="#B26A00"))
    # 已啟用閘門的合併排除名單，可能包含動能、外資或市場閘門。
    cash_syms = res.get("cash_symbols", [])
    if res.get("abs_mom"):
        if cash_syms:
            stat.controls.append(ft.Text(
                f"⚠ {len(cash_syms)} 檔候選未通過已啟用閘門 → 對應名額保留現金",
                size=11, weight=ft.FontWeight.BOLD, color="#2E7D32"))
        else:
            stat.controls.append(ft.Text(
                "配置以通過閘門的目標名單為準；空缺名額保留現金。",
                size=10, color=getattr(C, "GREY", "#9E9E9E")))
    cards.append(ft.Container(content=stat, bgcolor="#FFF8E1",
                              padding=12, border_radius=12))
    cards.append(ft.Text("以下為本期模型目標，異動標籤比較上期模型名單；目前是否應持有或退出，請看上方「我的持倉核對」。", size=11, color="#455A64"))

    # 2) 每檔持有卡(等權;新進=買進紅、續抱=藍)+ 一鍵加入庫存
    slot = getattr(config, "ROTATION_SLOT_AMOUNT", 30000)
    name_map = res.get("names", {})
    rank_map = {s: (nm, mv) for s, nm, mv in res["ranking"]}
    visible_holdings = list((res.get("held") if "held" in res else res.get("holdings")) or [])
    for i, sym in enumerate(visible_holdings, 1):
        nm, mv = rank_map.get(sym, (name_map.get(sym, ""), 0.0))
        title = f"{nm} {sym}".strip()
        is_new = sym in res.get("buys", [])
        if is_new:
            tag, tag_color = "歷史入選" if stale else "本期模型新入選", "#D32F2F"
        else:
            tag, tag_color = "歷史續抱" if stale else "本期模型續留", "#1565C0"
        badge = ft.Container(
            content=ft.Text(tag, size=12, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
            bgcolor=tag_color, padding=ft.Padding(10, 3, 10, 3), border_radius=8)
        head = ft.Row(
            [ft.Text(f"{i}. {title}", size=16, weight=ft.FontWeight.BOLD),
             badge,
             ft.Text(_score_text(mv, res.get("score_kind", "momentum_return")), size=13, weight=ft.FontWeight.BOLD,
                     color="#D32F2F" if mv >= 0 else "#2E7D32")],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True, spacing=6)
        col = [head]
        held_t = held_trades.get(sym)
        if held_t is not None:
            # 已持有(上次輪替買入、本期又選到 = 續抱):更新輪替日,不重複開買入欄
            lr = held_t.get("last_rotation") or held_t.get("buy_time", "")[:10]
            col.append(ft.Text(
                f"✓ 已持有 {held_t['shares']:.2f} 股 @ {held_t['buy_price']:.2f}"
                f"　·　最近輪替 {lr or '—'}",
                size=12, color=getattr(C, "GREY_700", "#616161")))
            if on_renew is not None:
                try:
                    renew_btn = ft.Button(content="續抱·更新輪替日",
                                          icon=getattr(I, "EVENT_REPEAT", None))
                except Exception:
                    renew_btn = ft.ElevatedButton(text="續抱·更新輪替日",
                                                  icon=getattr(I, "EVENT_REPEAT", None))
                renew_btn.on_click = (lambda e, s=sym: on_renew(s))
                renew_btn.disabled = stale
                if stale:
                    renew_btn.tooltip = "資料未達更新目標，更新並重新計算後才能續抱。"
                col.append(ft.Row([renew_btn]))
        elif on_add is None:
            col.append(ft.Text(f"等權持有　建議投入 約 NT$ {slot:,}", size=12,
                               color=getattr(C, "GREY_700", "#616161")))
        else:
            # 預設買入價=最新收盤;停損/停利用 ATR 波動式(波動大→自動放寬),皆可改
            last = journal.get_last_close(sym)
            p0 = float(last) if last else 0.0
            pv = f"{p0:.2f}" if p0 else ""
            sl_lvl, tk_lvl = rotation.stop_take_levels(sym, p0) if p0 else (0.0, None)
            amt_f = ft.TextField(label="金額", value=str(slot), width=86,
                                 dense=True, text_size=13)
            price_f = ft.TextField(label="買入價", value=pv, width=86,
                                   dense=True, text_size=13)
            stop_f = ft.TextField(label="停損", width=82, dense=True, text_size=13,
                                  value=(f"{sl_lvl:.2f}" if p0 else ""))
            take_f = ft.TextField(label="停利", width=82, dense=True, text_size=13,
                                  value=(f"{tk_lvl:.2f}" if (p0 and tk_lvl) else ""))
            try:
                add_btn = ft.Button(content="加入庫存",
                                    icon=getattr(I, "ADD_SHOPPING_CART", None))
            except Exception:
                add_btn = ft.ElevatedButton(text="加入庫存",
                                            icon=getattr(I, "ADD_SHOPPING_CART", None))
            add_btn.on_click = (
                lambda e, s=sym, n=nm, a=amt_f, p=price_f, sl=stop_f, tp=take_f:
                on_add(s, n, a, p, sl, tp))
            add_btn.disabled = stale
            if stale:
                add_btn.tooltip = "資料未達更新目標，更新並重新計算後才能加入庫存。"
            col.append(ft.Row([amt_f, price_f], spacing=6))
            col.append(ft.Row([stop_f, take_f, add_btn], spacing=6,
                              vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True))
        cards.append(ft.Container(
            content=ft.Column(col, spacing=6),
            bgcolor=getattr(C, "GREY_100", "#F5F5F5"), padding=12, border_radius=12))

    if not visible_holdings:
        cards.append(ft.Container(
            content=ft.Text("本期沒有通過全部閘門的標的，最新目標為現金；目前名單依持倉核對的執行時序。",
                            size=13, weight=ft.FontWeight.BOLD, color="#2E7D32"),
            bgcolor="#E8F5E9", padding=12, border_radius=12))

    # 3) 賣出提示(上期持有、本期掉出前 K 的標的)
    sells = res.get("sells", [])
    if sells:
        names = "、".join(f"{name_map.get(s,'')} {s}".strip() for s in sells)
        cards.append(ft.Container(
            content=ft.Text(f"{'歷史移出名單' if stale else '本期模型移出'}(移出本期目標名單):{names}",
                            size=12, weight=ft.FontWeight.BOLD, color="#2E7D32"),
            bgcolor="#E8F5E9", padding=12, border_radius=12))
    return cards


# ---------------------------------------------------------------------------
# 投資紀錄(交易日誌):從 0 記錄投入金額、買入/賣出點位與時間、報酬
# ---------------------------------------------------------------------------
def make_summary_text(s: dict) -> str:
    """顯示總資產、現金、成本與已／未實現績效。"""
    current_return = s.get("current_return")
    if current_return is None and s.get("unrealized_pnl") is not None:
        current_return = (s.get("unrealized_pnl", 0) / s["invested"]
                          if s.get("invested") else 0.0)
    total_assets = (f"{s['total_assets']:,.0f}" if s.get("total_assets") is not None
                    else "待行情")
    market_value = (f"{s['market_value']:,.0f}" if s.get("market_value") is not None
                    else "待行情")
    current_gain = (f"{s['unrealized_pnl']:+,.0f}（{current_return*100:+.1f}%）"
                    if s.get("unrealized_pnl") is not None else "待行情")
    total_pnl = (f"{s['total_pnl']:+,.0f}" if s.get("total_pnl") is not None else "待行情")
    total_return = (f"{s['total_return']*100:+.1f}%" if s.get("total_return") is not None
                    else "待行情")
    return (
        f"總資產 {total_assets}　"
        f"持倉市值 {market_value}　"
        f"現金 {s.get('cash', 0):,.0f}\n"
        f"持倉成本 {s['invested']:,.0f}　"
        f"目前收益 {current_gain}　"
        f"已實現 {s['realized_pnl']:+,.0f}　"
        f"股利 {s.get('dividend_income', 0):+,.0f}\n"
        f"證券總損益 {total_pnl}　"
        f"累計成本報酬率 {total_return}　·　"
        f"持倉 lot {s['n_open']} · 已平倉 {s['n_closed']}"
    )


def make_position_rows(positions: list) -> list:
    """把彙總持倉與逐筆交易 lot 分開顯示。"""
    cards = []
    for position in positions:
        title = f"{position.get('name') or ''} {position['symbol']}".strip()
        pnl = position.get("pnl")
        ret = position.get("return")
        color = "#D32F2F" if (pnl or 0) >= 0 else "#2E7D32"
        market = ("現值待行情" if position.get("market_value") is None
                  else f"現值 {position['market_value']:,.0f}")
        performance = ("損益待行情" if pnl is None
                       else f"損益 {pnl:+,.0f}（{ret*100:+.1f}%）")
        cards.append(ft.Container(
            content=ft.Column([
                ft.Row([
                    ft.Text(title, size=15, weight=ft.FontWeight.BOLD),
                    ft.Text(performance, size=13, weight=ft.FontWeight.BOLD,
                            color=color),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                ft.Text(
                    f"{position['shares']:g} 單位 · 平均成本 "
                    f"{position['average_cost']:,.2f} · 成本 {position['cost']:,.0f}",
                    size=12),
                ft.Text(f"{market} · {position['lots']} 個成本 lot",
                        size=11, color=getattr(C, "GREY_700", "#616161")),
            ], spacing=4),
            bgcolor=getattr(C, "GREY_100", "#F5F5F5"),
            padding=12, border_radius=12))
    return cards


def _edit_card(t: dict, on_save, on_cancel) -> "ft.Container":
    """
    單筆紀錄的「編輯模式」卡:可手動改 金額/買入價/買入時間/停損停利/備註,
    已平倉再加 賣出價/賣出時間。儲存 -> on_save(id, {欄位: TextField});取消 -> on_cancel()。
    (股數不直接改:改金額或買入價後由 journal.update_trade 自動重算 = 金額/買入價)
    """
    tid = t["id"]
    is_open = t["status"] == "open"
    title = f"{t.get('name') or ''} {t['symbol']}".strip()

    def F(label, val, w=95):
        return ft.TextField(label=label, value=("" if val is None else str(val)),
                            width=w, dense=True, text_size=13)

    f = {
        "amount": F("金額", f"{t['amount']:.0f}"),
        "buy_price": F("買入價", f"{t['buy_price']:.2f}"),
        "buy_time": F("買入時間", t.get("buy_time") or "", 130),
        "stop_loss": F("停損(空=無)",
                       "" if t.get("stop_loss") is None else f"{t['stop_loss']:.2f}", 105),
        "take_profit": F("停利(空=無)",
                         "" if t.get("take_profit") is None else f"{t['take_profit']:.2f}", 105),
        "note": F("備註", t.get("note") or "", 230),
    }
    rows = [ft.Row([f["amount"], f["buy_price"], f["buy_time"]], spacing=6, wrap=True),
            ft.Row([f["stop_loss"], f["take_profit"]], spacing=6, wrap=True)]
    if not is_open:
        f["sell_price"] = F("賣出價",
                            "" if t.get("sell_price") is None else f"{t['sell_price']:.2f}")
        f["sell_time"] = F("賣出時間", t.get("sell_time") or "", 130)
        rows.append(ft.Row([f["sell_price"], f["sell_time"]], spacing=6, wrap=True))
    rows.append(ft.Row([f["note"]], spacing=6))
    try:
        save_btn = ft.Button(content="儲存", icon=getattr(I, "SAVE", None))
        cancel_btn = ft.Button(content="取消")
    except Exception:
        save_btn = ft.ElevatedButton(text="儲存", icon=getattr(I, "SAVE", None))
        cancel_btn = ft.ElevatedButton(text="取消")
    save_btn.on_click = (lambda e, _id=tid, _f=f: on_save(_id, _f))
    cancel_btn.on_click = (lambda e: on_cancel())
    return ft.Container(
        content=ft.Column(
            [ft.Text(f"✏ 編輯:{title or f'#{tid}'}", size=14,
                     weight=ft.FontWeight.BOLD)] + rows
            + [ft.Row([save_btn, cancel_btn], spacing=8)],
            spacing=6),
        bgcolor="#FFF3E0", padding=12, border_radius=12)


def make_journal_rows(trades: list, on_sell, on_delete, on_edit=None,
                      editing_id=None, on_save=None, on_cancel=None,
                      on_reopen=None) -> list:
    """
    把交易紀錄渲染成 Flet 卡片(module-level,callback 由 main 注入)。
      on_sell(trade_id, price_field, qty_field):股數留空=整筆平倉,填了=部分賣出。
      on_delete(trade_id):刪除;on_edit(trade_id):進入編輯模式;
      on_reopen(trade_id):把誤平倉復原成持有中。
      editing_id:目前編輯中的紀錄 id(該卡渲染成可改欄位的編輯卡)。
    持有中:成本 + 浮動損益 + 停損停利警示 + 賣出價/股數 + 賣出/編輯/刪除。
    已平倉:賣出價/時間/持有天數 + 已實現損益 + 復原/編輯/刪除。
    """
    cards = []
    for t in trades:
        tid = t["id"]
        is_open = t["status"] == "open"
        title = f"{t.get('name') or ''} {t['symbol']}".strip()
        if editing_id == tid and on_save is not None:
            cards.append(_edit_card(t, on_save, on_cancel))
            continue
        tag, tag_color = ("持有中", "#1565C0") if is_open else ("已平倉", "#616161")
        if t.get("source") == "dca":
            tag += "·定額"
        elif t.get("source") == "rotation":
            tag += "·推薦"
        badge = ft.Container(
            content=ft.Text(tag, size=11, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
            bgcolor=tag_color, padding=ft.Padding(8, 2, 8, 2), border_radius=8)

        # 損益(台股紅正綠負;持有中=浮動、已平倉=已實現)
        pnl = t.get("pnl")
        ret = t.get("ret")
        if pnl is None:
            pnl_str = "現價未知(僅顯示成本)"
            pnl_color = getattr(C, "GREY_700", "#616161")
        else:
            pnl_color = "#D32F2F" if pnl >= 0 else "#2E7D32"
            kind = "浮動損益" if is_open else "已實現"
            pnl_str = f"{kind} {pnl:+,.0f}　({ret*100:+.1f}%)"

        head = ft.Row(
            [ft.Text(title or f"#{tid}", size=15, weight=ft.FontWeight.BOLD),
             badge,
             ft.Text(pnl_str, size=12, weight=ft.FontWeight.BOLD, color=pnl_color)],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True)

        cost_line = (f"投入 {t['amount']:,.0f}　{t['shares']:.2f} 股 @ "
                     f"{t['buy_price']:.2f}　買入 {t['buy_time']}")
        lr = t.get("last_rotation") or ""
        if lr and lr != (t.get("buy_time") or "")[:10]:
            cost_line += f"　·　最近輪替 {lr}"

        # 刪除鈕(共用)
        del_btn = ft.IconButton(
            icon=getattr(I, "DELETE_OUTLINE", None), icon_size=18,
            icon_color="#B71C1C", tooltip="刪除這筆紀錄",
            on_click=(lambda e, _id=tid: on_delete(_id)))

        col = [head, ft.Text(cost_line, size=11,
                             color=getattr(C, "GREY_700", "#616161"))]
        if t.get("note"):
            col.append(ft.Text(f"📝 {t['note']}", size=11,
                               color=getattr(C, "GREY_700", "#616161")))

        # 停損/停利(由本月推薦加入時記錄);持有中且現價觸價時跳警示
        sl, tp = t.get("stop_loss"), t.get("take_profit")
        if sl or tp:
            cur = t.get("cur_price")
            seg = []
            if sl:
                seg.append(f"停損 {sl:.2f}")
            if tp:
                seg.append(f"停利 {tp:.2f}")
            line, line_color = "　".join(seg), getattr(C, "GREY_700", "#616161")
            if is_open and cur is not None:
                if sl and cur <= sl:
                    line += "　⚠ 已觸停損,建議賣出"
                    line_color = "#2E7D32"
                elif tp and cur >= tp:
                    line += "　✔ 已達停利,可獲利了結"
                    line_color = "#D32F2F"
            col.append(ft.Text(line, size=11, weight=ft.FontWeight.BOLD,
                               color=line_color))

        if is_open:
            cur = t.get("cur_price")
            cur_line = (f"現價 {cur:.2f}　現值 {t['value']:,.0f}　持有 {t['hold_days']} 天"
                        if cur is not None else f"現價未知　持有 {t['hold_days']} 天")
            col.append(ft.Text(cur_line, size=11,
                               color=getattr(C, "GREY_700", "#616161")))
            sell_field = ft.TextField(
                label="賣出價", width=88, dense=True, text_size=13,
                value=(f"{cur:.2f}" if cur is not None else ""))
            qty_field = ft.TextField(
                label="股數(空=全部)", width=110, dense=True, text_size=13)
            try:
                sell_btn = ft.Button(content="賣出")
            except Exception:
                sell_btn = ft.ElevatedButton(text="賣出")
            sell_btn.on_click = (lambda e, _id=tid, _f=sell_field, _q=qty_field:
                                 on_sell(_id, _f, _q))
            edit_btn = ft.IconButton(
                icon=getattr(I, "EDIT_OUTLINED", None), icon_size=18,
                tooltip="編輯這筆(金額/價格/時間/停損停利/備註)",
                on_click=(lambda e, _id=tid: on_edit(_id))) if on_edit else None
            row = [sell_field, qty_field, sell_btn]
            if edit_btn:
                row.append(edit_btn)
            row.append(del_btn)
            col.append(ft.Row(row, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                              spacing=6, wrap=True))
        else:
            sold_line = (f"賣出 {t['sell_price']:.2f}　{t.get('sell_time') or ''}"
                         f"　持有 {t['hold_days']} 天")
            btns = []
            if on_reopen:
                btns.append(ft.IconButton(
                    icon=getattr(I, "UNDO", None), icon_size=18,
                    tooltip="復原成持有中(誤平倉用)",
                    on_click=(lambda e, _id=tid: on_reopen(_id))))
            if on_edit:
                btns.append(ft.IconButton(
                    icon=getattr(I, "EDIT_OUTLINED", None), icon_size=18,
                    tooltip="編輯這筆",
                    on_click=(lambda e, _id=tid: on_edit(_id))))
            btns.append(del_btn)
            col.append(ft.Row(
                [ft.Text(sold_line, size=11,
                         color=getattr(C, "GREY_700", "#616161")),
                 ft.Row(btns, spacing=0)],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True))

        cards.append(ft.Container(
            content=ft.Column(col, spacing=4),
            bgcolor=getattr(C, "GREY_100", "#F5F5F5"), padding=12, border_radius=12))
    return cards


def make_dca_rows(plans: list, on_toggle, on_delete) -> list:
    """
    把定期定額計畫渲染成卡片(module-level,callback 由 main 注入)。
      on_toggle(plan_id, active):啟用/停用;on_delete(plan_id):刪除。
    顯示:代號名稱、每期金額、頻率、下次扣款日、啟用狀態 + 切換/刪除鈕。
    """
    cards = []
    for p in plans:
        pid = p["id"]
        title = f"{p.get('name') or ''} {p['symbol']}".strip()
        active = p["active"]
        tag, tag_color = ("啟用中", "#2E7D32") if active else ("已停用", "#9E9E9E")
        badge = ft.Container(
            content=ft.Text(tag, size=11, weight=ft.FontWeight.BOLD, color="#FFFFFF"),
            bgcolor=tag_color, padding=ft.Padding(8, 2, 8, 2), border_radius=8)
        head = ft.Row(
            [ft.Text(title or f"#{pid}", size=15, weight=ft.FontWeight.BOLD), badge,
             ft.Text(f"{p['freq_label']} {p['amount']:,.0f}", size=13,
                     weight=ft.FontWeight.BOLD, color="#1565C0")],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True)
        toggle_btn = ft.IconButton(
            icon=getattr(I, "PAUSE_CIRCLE_OUTLINE" if active else "PLAY_CIRCLE_OUTLINE", None),
            icon_size=20, tooltip=("停用" if active else "啟用"),
            on_click=(lambda e, _id=pid, _a=active: on_toggle(_id, not _a)))
        del_btn = ft.IconButton(
            icon=getattr(I, "DELETE_OUTLINE", None), icon_size=18, icon_color="#B71C1C",
            tooltip="刪除計畫", on_click=(lambda e, _id=pid: on_delete(_id)))
        info = ft.Row(
            [ft.Text(f"下次扣款 {p['next_date']}", size=11,
                     color=getattr(C, "GREY_700", "#616161")),
             ft.Row([toggle_btn, del_btn], spacing=0)],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True)
        cards.append(ft.Container(
            content=ft.Column([head, info], spacing=4),
            bgcolor="#FFF8E1", padding=12, border_radius=12))
    return cards


def make_asset_history_rows(history: list, on_delete=None, on_edit=None,
                            editing_id=None, on_save=None, on_cancel=None) -> list:
    """把總資產快照渲染成清單，並提供編輯、刪除操作。"""
    rows = []
    for h in history:
        snap_id = h.get("id")
        if editing_id == snap_id and on_save is not None:
            ts_field = ft.TextField(label="時間", value=h.get("ts") or "",
                                    width=155, dense=True, text_size=12)
            invested_field = ft.TextField(
                label="累計投入", value=f"{h.get('invested') or 0:g}",
                width=115, dense=True, text_size=12)
            assets_field = ft.TextField(
                label="總資產", value=f"{h.get('total_assets') or 0:g}",
                width=115, dense=True, text_size=12)
            try:
                save_btn = ft.Button(content="儲存", icon=getattr(I, "SAVE", None))
                cancel_btn = ft.Button(content="取消")
            except Exception:
                save_btn = ft.ElevatedButton(text="儲存", icon=getattr(I, "SAVE", None))
                cancel_btn = ft.ElevatedButton(text="取消")
            fields = {"ts": ts_field, "invested": invested_field,
                      "total_assets": assets_field}
            save_btn.on_click = lambda e, _id=snap_id, _f=fields: on_save(_id, _f)
            cancel_btn.on_click = lambda e: on_cancel()
            rows.append(ft.Container(
                content=ft.Column([
                    ft.Row([ts_field, invested_field, assets_field], spacing=6, wrap=True),
                    ft.Row([save_btn, cancel_btn], spacing=8),
                ], spacing=6),
                bgcolor="#FFF3E0", padding=10, border_radius=10))
            continue
        pnl = h.get("total_pnl") or 0.0
        cells = [ft.Text(h["ts"], size=11, color=getattr(C, "GREY_700", "#616161")),
                 ft.Text(f"總資產 {h.get('total_assets', 0):,.0f}", size=12,
                         weight=ft.FontWeight.BOLD),
                 ft.Text(f"{pnl:+,.0f}", size=12,
                         color="#D32F2F" if pnl >= 0 else "#2E7D32")]
        if h.get("auto_day"):
            dates = sorted({d for d in h.get("price_dates", {}).values() if d})
            date_text = ("～".join((dates[0], dates[-1])) if len(dates) > 1 else dates[0]) if dates else ""
            state = {"latest": "持股行情已達目標", "cached": "部分行情待更新",
                     "cash": "僅現金"}.get(h.get("price_status"), "快取估值")
            cells.append(ft.Text(f"每日自動 · {state} {date_text}", size=11, color="#616161"))
        if on_edit is not None and snap_id is not None:
            cells.append(ft.IconButton(
                icon=getattr(I, "EDIT_OUTLINED", None), icon_size=16,
                tooltip="編輯這筆總資產紀錄",
                on_click=(lambda e, _id=snap_id: on_edit(_id))))
        if on_delete is not None and snap_id is not None:
            cells.append(ft.IconButton(
                icon=getattr(I, "DELETE_OUTLINE", None), icon_size=16,
                icon_color="#B71C1C", tooltip="刪除這筆快照",
                on_click=(lambda e, _id=snap_id: on_delete(_id))))
        rows.append(ft.Row(cells, alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                           vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True))
    return rows


def make_asset_figure(history: list) -> Figure:
    """總資產成長曲線(快照時間序;紅=賺 綠=賠,疊上累計投入虛線作對照)。"""
    hs = sorted((h for h in history if h.get("total_assets") is not None), key=lambda h: h["ts"])
    ts = [pd.to_datetime(h["ts"]) for h in hs]
    assets = [h.get("total_assets") or 0.0 for h in hs]
    invested = [h.get("invested") or 0.0 for h in hs]
    up = assets[-1] >= invested[-1] if hs else True
    color = "#D32F2F" if up else "#2E7D32"
    fig = Figure(figsize=(5, 2.0), dpi=110)
    ax = fig.add_subplot(111)
    ax.plot(ts, assets, color=color, linewidth=1.8, marker="o",
            markersize=3, label="總資產")
    ax.plot(ts, invested, color="#9E9E9E", linewidth=1.2, linestyle="--",
            label="累計投入")
    if len(ts) == 1:
        # Matplotlib otherwise expands a lone date into a multi-year axis.
        ax.set_xlim(ts[0] - pd.Timedelta(hours=12), ts[0] + pd.Timedelta(hours=12))
        ax.set_xticks(ts, [ts[0].strftime("%Y-%m-%d")])
    ax.set_title("總資產成長曲線", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7, loc="upper left")
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    return fig


def asset_history_image(history: list) -> ft.Image:
    """總資產快照 -> 成長曲線 PNG -> ft.Image。"""
    return _fig_to_image(make_asset_figure(history))


# ---------------------------------------------------------------------------
# Flet 主程式
# ---------------------------------------------------------------------------
def _build_app(page: ft.Page, on_logout=None):
    page.title = "量化交易燈號系統"
    if on_logout is not None:
        try:
            page.appbar = ft.AppBar(
                title=ft.Text("量化交易燈號系統"),
                actions=[ft.IconButton(icon=getattr(I, "LOGOUT", None),
                                       tooltip="登出", on_click=on_logout)])
        except Exception:
            page.appbar = None
    page.theme_mode = getattr(ft, "ThemeMode", None) and ft.ThemeMode.LIGHT
    page.bgcolor = "#F4F6F9"
    try:
        page.theme = ft.Theme(color_scheme_seed="#1565C0")
    except Exception:
        pass
    # 分頁版面:外層不滾動(固定視窗高),改由每個分頁內容各自滾動
    page.scroll = None
    page.padding = 16
    # 舒適桌面尺寸(手機窄螢幕仍會自動換行響應式呈現)
    try:
        page.window.width = 960
        page.window.height = 860
    except Exception:
        pass

    # --- 頂部:代號輸入 + 按鈕 ---
    compute_state = {"busy": False}
    model_overview = ft.Container(content=make_model_status_card({"score_mode": ACTIVE_MODEL_ID}))
    compute_status = ft.Text("使用低換手多視窗模型，分析個股或計算輪動名單。", size=11, color="#455A64")
    update_progress = ft.ProgressBar(visible=False, value=0)  # 所有分頁共用的更新進度
    symbol_field = ft.TextField(
        label="股票代號", value="2330", expand=True,
        text_size=16, dense=True,
    )
    # 新舊版相容:新版 ft.Button(content=...)、舊版 ft.ElevatedButton(text=...)
    try:
        run_btn = ft.Button(content="分析這檔", icon=getattr(I, "SEARCH", None))
    except Exception:
        run_btn = ft.ElevatedButton(text="分析這檔", icon=getattr(I, "SEARCH", None))
    # 8檔動能輪動按鈕(新舊版相容)
    try:
        scan_btn = ft.Button(content="計算輪動名單", icon=getattr(I, "LEADERBOARD", None))
    except Exception:
        scan_btn = ft.ElevatedButton(text="計算輪動名單", icon=getattr(I, "LEADERBOARD", None))
    # 更新每日資料按鈕(增量:抓最新收盤)
    try:
        update_btn = ft.Button(content="更新每日資料", icon=getattr(I, "CLOUD_DOWNLOAD", None))
    except Exception:
        update_btn = ft.ElevatedButton(text="更新每日資料", icon=getattr(I, "CLOUD_DOWNLOAD", None))
    try:
        reconcile_btn = ft.Button(content="核對我的持倉", icon=getattr(I, "CHECKLIST", None), disabled=True)
    except Exception:
        reconcile_btn = ft.ElevatedButton(text="核對我的持倉", disabled=True)

    progress = ft.ProgressBar(visible=False)      # 個股分析進度條
    scan_progress = ft.ProgressBar(visible=False) # 本月持有進度條

    # --- 策略適配大卡(符合/不符合/轉現金;取代沒 edge 的 ML 燈號)---
    signal_name = ft.Text("尚未分析", size=30, weight=ft.FontWeight.BOLD,
                          color="#FFFFFF", text_align=ft.TextAlign.CENTER)
    signal_sub = ft.Text("輸入代號後按「分析這檔」(檢查它符不符合輪動策略)", size=13,
                         color="#FFFFFF", text_align=ft.TextAlign.CENTER)
    signal_card = ft.Container(
        content=ft.Column([signal_name, signal_sub],
                          horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                          spacing=4),
        bgcolor="#9E9E9E", padding=22, border_radius=16,
        alignment=ft.Alignment.CENTER,
    )

    # --- 適配說明橫幅(分析後顯示:為什麼符合/不符合 + 閘門邏輯)---
    trade_hint = ft.Text("分析後顯示：低換手多視窗排名與全部閘門判定",
                         size=14, weight=ft.FontWeight.BOLD,
                         color=getattr(C, "GREY_700", "#616161"),
                         text_align=ft.TextAlign.CENTER)
    trade_card = ft.Container(
        content=trade_hint, padding=14, border_radius=14,
        alignment=ft.Alignment.CENTER,
        bgcolor=getattr(C, "GREY_100", "#F5F5F5"),
        border=B.all(1, getattr(C, "GREY_300", "#E0E0E0")) if B else None,
    )

    # --- 當前股價卡(收盤價 + 當日漲跌)+ 近 5 日收盤曲線 ---
    price_val = ft.Text("--", size=34, weight=ft.FontWeight.BOLD, color="#212121")
    price_chg = ft.Text("查詢後顯示當前股價", size=14, color=getattr(C, "GREY_700", "#616161"))
    price_date = ft.Text("", size=11, color=getattr(C, "GREY", "#9E9E9E"))
    price_info = ft.Column(
        [ft.Text("最近資料收盤價", size=12, color=getattr(C, "GREY_700", "#616161")),
         price_val, price_chg, price_date],
        horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=2,
    )
    price_holder = ft.Container(
        content=ft.Text("近 5 日收盤曲線", size=11, color=getattr(C, "GREY", "#9E9E9E")),
        height=130, alignment=ft.Alignment.CENTER,
        bgcolor=getattr(C, "GREY_100", "#F5F5F5"), border_radius=10,
    )
    price_card = ft.Container(
        content=ft.Column([price_info, price_holder], spacing=8),
        bgcolor="#FFFFFF", padding=14, border_radius=14,
        border=B.all(1, getattr(C, "GREY_300", "#E0E0E0")) if B else None,
    )

    # --- 中間:近 6 個月走勢圖容器 ---
    chart_holder = ft.Container(
        content=ft.Text("近 6 個月走勢將顯示於此", size=12, color=getattr(C, "GREY", "#9E9E9E")),
        height=240, alignment=ft.Alignment.CENTER,
        bgcolor=getattr(C, "GREY_100", "#F5F5F5"), border_radius=12,
    )

    # --- 底部:三張 KPI 卡(動能排名 / 絕對動能 / 波動)---
    def kpi_card(title: str):
        val = ft.Text("--", size=20, weight=ft.FontWeight.BOLD)
        box = ft.Container(
            content=ft.Column(
                [ft.Text(title, size=12, color=getattr(C, "GREY_700", "#616161")), val],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=2),
            bgcolor=getattr(C, "GREY_100", "#F5F5F5"), padding=14,
            border_radius=12, expand=True, alignment=ft.Alignment.CENTER,
        )
        return box, val

    rank_box, rank_val = kpi_card("輪動排名")
    abs_box, abs_val = kpi_card("60日歷史報酬")
    vol_box, vol_val = kpi_card("近60日波動")
    kpi_row = ft.Row([rank_box, abs_box, vol_box], spacing=10)

    # 動能脈絡文字(近 5/20/60 日動能 + 近一年回撤)
    bench = ft.Text("分析後顯示:近 5/20/60 日動能 與 近一年最大回撤", size=12,
                    color=getattr(C, "GREY_700", "#616161"),
                    text_align=ft.TextAlign.CENTER)

    # --- 技術面出場雷達（沿用持倉買入日；無持倉時以近 60 日估算）---
    radar_horizon = ft.Dropdown(
        label="持有週期", width=140, value="swing",
        options=[ft.DropdownOption(key="short", text="短線"),
                 ft.DropdownOption(key="swing", text="波段"),
                 ft.DropdownOption(key="long", text="中長期")])
    radar_atr_mode = ft.Dropdown(
        label="移動停利", width=140, value="balanced",
        options=[ft.DropdownOption(key="aggressive", text="積極 2×ATR"),
                 ft.DropdownOption(key="balanced", text="平衡 3×ATR"),
                 ft.DropdownOption(key="loose", text="寬鬆 4×ATR")])
    radar_panel = ft.Column([
        ft.Container(content=ft.Column([
            ft.Text("技術面出場雷達", size=18, weight=ft.FontWeight.BOLD),
            ft.Text("分析後顯示動能警訊、趨勢確認、關鍵防守與移動停利。", size=11),
        ], spacing=3), padding=14, border_radius=14, bgcolor="#ECEFF1")
    ], spacing=10)
    # --- 8檔動能輪動標的（只顯示通過全部閘門者）---
    scan_title = ft.Text("輪動績效與候選名單", size=14, weight=ft.FontWeight.BOLD)
    scan_panel = ft.Column(
        [ft.Text("按「計算輪動名單」查看低換手多視窗模型的成本後績效與候選標的。",
                 size=12, color=getattr(C, "GREY", "#9E9E9E"))],
        spacing=8,
    )
    scan_msg = ft.Text("", size=12, weight=ft.FontWeight.BOLD)  # 加入庫存的結果提示
    scan_state = {"res": None}
    reconciliation_panel = ft.Column([ft.Text("先計算輪動名單，即可核對目前應持有與帳本待退出股票。", size=12)], spacing=8)

    # --- 投資紀錄區塊(交易日誌:從 0 記錄投入/買賣點位與時間/報酬)---
    jrnl_title = ft.Text("匯入目前資產與現金", size=14,
                         weight=ft.FontWeight.BOLD)
    j_symbol = ft.TextField(label="代號", width=90, dense=True, text_size=14)
    j_amount = ft.TextField(label="持有數量", width=110, dense=True, text_size=14)
    j_price = ft.TextField(label="平均成本", width=100, dense=True, text_size=14)
    j_date = ft.TextField(label="成本日期(選填)", width=180,
                          dense=True, text_size=13)
    j_note = ft.TextField(label="備註(選填)", width=170, dense=True, text_size=13)
    try:
        j_add_btn = ft.Button(content="新增目前資產", icon=getattr(I, "ADD", None))
    except Exception:
        j_add_btn = ft.ElevatedButton(text="新增目前資產", icon=getattr(I, "ADD", None))
    j_cash = ft.TextField(label="目前現金", width=140, dense=True, text_size=14)
    try:
        j_cash_btn = ft.Button(content="儲存現金", icon=getattr(I, "ACCOUNT_BALANCE_WALLET", None))
    except Exception:
        j_cash_btn = ft.ElevatedButton(text="儲存現金")

    tx_title = ft.Text("快速記錄新交易", size=14, weight=ft.FontWeight.BOLD)
    tx_side = ft.Dropdown(
        label="交易", width=95, value="buy",
        options=[ft.DropdownOption(key="buy", text="買進"),
                 ft.DropdownOption(key="sell", text="賣出")])
    tx_symbol = ft.TextField(label="代號", width=90, dense=True, text_size=14)
    tx_qty = ft.TextField(label="成交數量", width=110, dense=True, text_size=14)
    tx_price = ft.TextField(label="成交價", width=100, dense=True, text_size=14)
    tx_date = ft.TextField(label="日期（選填）", width=160, dense=True, text_size=13)
    tx_note = ft.TextField(label="備註（選填）", width=170, dense=True, text_size=13)
    try:
        tx_add_btn = ft.Button(content="記錄交易", icon=getattr(I, "ADD_CHART", None))
    except Exception:
        tx_add_btn = ft.ElevatedButton(text="記錄交易")
    tx_msg = ft.Text("", size=11, color="#B71C1C")

    ca_title = ft.Text("除權息／股票分割", size=14, weight=ft.FontWeight.BOLD)
    ca_kind = ft.Dropdown(
        label="公司行動", width=145, value="cash_dividend",
        options=[ft.DropdownOption(key="cash_dividend", text="現金股利"),
                 ft.DropdownOption(key="stock_split", text="分割／股票股利")])
    ca_symbol = ft.TextField(label="代號", width=90, dense=True, text_size=14)
    ca_value = ft.TextField(label="每股股利／股數倍數", width=170,
                            dense=True, text_size=14)
    ca_date = ft.TextField(label="除權息日", width=145, dense=True, text_size=13)
    ca_note = ft.TextField(label="備註（選填）", width=170, dense=True, text_size=13)
    try:
        ca_add_btn = ft.Button(content="套用公司行動", icon=getattr(I, "SYNC_ALT", None))
    except Exception:
        ca_add_btn = ft.ElevatedButton(text="套用公司行動")
    ca_msg = ft.Text("", size=11, color="#B71C1C")

    positions_title = ft.Text("目前持倉", size=14, weight=ft.FontWeight.BOLD)
    positions_panel = ft.Column([], spacing=8)

    j_msg = ft.Text("", size=11, color="#B71C1C")
    j_summary = ft.Text("尚無紀錄", size=12, weight=ft.FontWeight.BOLD,
                        color=getattr(C, "GREY_700", "#616161"))
    j_quote_status = ft.Text("", size=10, color=getattr(C, "GREY_700", "#616161"))
    j_summary_card = ft.Container(content=ft.Column([j_summary, j_quote_status], spacing=4),
                                  bgcolor="#E3F2FD", padding=12, border_radius=12)
    try:
        j_records_btn = ft.Button(content="展開投資紀錄", icon=getattr(I, "EXPAND_MORE", None))
    except Exception:
        j_records_btn = ft.ElevatedButton(text="展開投資紀錄",
                                          icon=getattr(I, "EXPAND_MORE", None))
    j_panel = ft.Column(
        [ft.Text("還沒有資產，輸入代號、持有數量與平均成本即可新增。",
                 size=12, color=getattr(C, "GREY", "#9E9E9E"))],
        spacing=8, visible=False)

    # 總資產快照(記錄總資產隨時間變化)
    try:
        j_snap_btn = ft.Button(content="記錄總資產", icon=getattr(I, "SAVE_ALT", None))
    except Exception:
        j_snap_btn = ft.ElevatedButton(text="記錄總資產", icon=getattr(I, "SAVE_ALT", None))
    j_hist_panel = ft.Column([], spacing=4)
    j_hist_chart = ft.Container(visible=False, height=170,
                                alignment=ft.Alignment.CENTER,
                                bgcolor="#FFFFFF", border_radius=10)
    try:
        j_history_btn = ft.Button(content="展開總資產紀錄",
                                  icon=getattr(I, "EXPAND_MORE", None))
    except Exception:
        j_history_btn = ft.ElevatedButton(text="展開總資產紀錄")
    j_history_content = ft.Column(
        [j_hist_panel], spacing=8, visible=False)
    j_asset_status = ft.Text("每日更新會自動記錄總資產；同一天更新同一筆。", size=11, color="#616161")

    # 定期定額(DCA)設定:代號 / 每期金額 / 頻率 / 起始日
    dca_title = ft.Text("定期定額(自動回補買入)", size=13, weight=ft.FontWeight.BOLD)
    dca_symbol = ft.TextField(label="代號", width=80, dense=True, text_size=14)
    dca_amount = ft.TextField(label="每期金額", width=100, dense=True, text_size=14)
    dca_freq = ft.Dropdown(
        label="頻率", width=100, value="monthly",
        options=[ft.DropdownOption(key=k, text=v) for k, v in journal.FREQ_LABELS.items()])
    dca_start = ft.TextField(label="起始日(YYYY-MM-DD)", width=160, dense=True,
                             text_size=14)
    try:
        dca_add_btn = ft.Button(content="新增計畫", icon=getattr(I, "ADD_TASK", None))
        dca_run_btn = ft.Button(content="立即更新", icon=getattr(I, "AUTORENEW", None))
    except Exception:
        dca_add_btn = ft.ElevatedButton(text="新增計畫", icon=getattr(I, "ADD_TASK", None))
        dca_run_btn = ft.ElevatedButton(text="立即更新", icon=getattr(I, "AUTORENEW", None))
    dca_msg = ft.Text("", size=11, color=getattr(C, "GREY_700", "#616161"))
    dca_panel = ft.Column(
        [ft.Text("尚無定期定額計畫。設定後按「立即更新」會依排程用歷史收盤價自動補買。",
                 size=12, color=getattr(C, "GREY", "#9E9E9E"))],
        spacing=8)

    # 將所有需更新的控件收進 dict,交給 module-level 的 apply_results 處理,
    # 使「按鈕後燈號變色 + KPI/圖表更新」的邏輯可獨立於 GUI 進行單元測試。
    ui = {
        "signal_name": signal_name, "signal_sub": signal_sub,
        "signal_card": signal_card, "chart_holder": chart_holder,
        "note_hint": trade_hint,
        "price_val": price_val, "price_chg": price_chg,
        "price_date": price_date, "price_holder": price_holder,
        "rank_val": rank_val, "abs_val": abs_val, "vol_val": vol_val,
        "mom_line": bench,
    }

    def refresh_model_overview(result=None):
        result = dict(result or {})
        result["score_mode"] = ACTIVE_MODEL_ID
        if not result.get("data_quality"):
            try:
                result["data_quality"] = model_data_quality()
            except Exception:
                pass
        model_overview.content = make_model_status_card(result)

    def clear_stock_result():
        signal_name.value = "尚未分析"
        signal_sub.value = "請重新分析低換手多視窗模型的個股適配。"
        signal_card.bgcolor = "#9E9E9E"
        trade_hint.value = "重新分析後顯示模型排名與閘門判定。"
        trade_hint.color = "#616161"
        for key in ("price_val", "price_chg", "price_date", "rank_val", "abs_val", "vol_val", "mom_line"):
            ui[key].value = "--"
        price_holder.content = ft.Text("分析後顯示近 5 日收盤曲線", size=11)
        chart_holder.content = ft.Text("分析後顯示近 6 個月走勢", size=12)
        radar_panel.controls = [ft.Text("分析後顯示技術面出場雷達。", size=12)]

    def invalidate_results(message):
        scan_state["res"] = None
        reconciliation_panel.controls = [ft.Text("資料更新後請重新計算，再核對持倉。", size=12)]
        reconcile_btn.disabled = True
        clear_stock_result()
        scan_panel.controls = [ft.Text(message, size=12, color="#455A64")]

    def set_computing(busy, message):
        compute_state["busy"] = busy
        run_btn.disabled = scan_btn.disabled = update_btn.disabled = busy
        reconcile_btn.disabled = busy or scan_state.get("res") is None
        compute_status.value = message
        compute_status.color = "#455A64"

    def check_active_result(result):
        if result.get("score_mode", ACTIVE_MODEL_ID) != ACTIVE_MODEL_ID:
            raise ValueError("運算結果模型不一致，請重新計算低換手多視窗模型。")

    # --- 事件處理(async)---
    async def on_run(e):
        # 進入分析:鎖按鈕、顯示進度條
        if compute_state["busy"]:
            return
        clear_stock_result()
        set_computing(True, f"正在以 {active_model_spec()['label']} 分析個股與出場雷達…")
        _set_button_label(run_btn, "分析中…")
        progress.visible = True
        signal_name.value = "分析中"
        signal_sub.value = "計算目前模型排名與全部閘門…"
        page.update()

        symbol = (symbol_field.value or "2330").strip().upper()
        try:
            # 輪動適配與出場雷達共用同一批本地行情。
            res = await asyncio.to_thread(rotation.analyze_stock, symbol, score_mode=ACTIVE_MODEL_ID)
            check_active_result(res)
            apply_fit(ui, res)
            refresh_model_overview(res)
            price_df = await asyncio.to_thread(load_ohlcv, symbol)
            open_trade = next((trade for trade in journal.list_trades()
                               if trade["status"] == "open" and trade["symbol"] == symbol), None)
            settings = RadarSettings(
                horizon=radar_horizon.value or "swing",
                atr_mode=radar_atr_mode.value or "balanced",
                buy_price=open_trade.get("buy_price") if open_trade else None,
                buy_date=open_trade.get("buy_time") if open_trade else None,
            )
            radar = await asyncio.to_thread(analyze_exit_radar, price_df, settings)
            label = f"{res.get('name') or ''} {symbol}".strip()
            radar_panel.controls = make_exit_radar_controls(radar, label)
            compute_status.value = f"{symbol} 分析完成 · {active_model_spec()['label']}"
        except Exception as ex:
            signal_name.value = "分析失敗"
            signal_sub.value = str(ex)
            signal_card.bgcolor = "#B71C1C"
            radar_panel.controls = [ft.Text(f"出場雷達載入失敗：{ex}",
                                            size=12, color="#B71C1C")]
            compute_status.value = "分析失敗，可按「重新分析」重試。"
            compute_status.color = "#B71C1C"
        finally:
            # 一次性收尾更新
            compute_state["busy"] = False
            run_btn.disabled = scan_btn.disabled = update_btn.disabled = False
            reconcile_btn.disabled = scan_state.get("res") is None
            _set_button_label(run_btn, "重新分析")
            progress.visible = False
            page.update()

    run_btn.on_click = on_run

    # --- 8檔動能輪動事件 ---
    async def on_scan(e):
        if compute_state["busy"]:
            return
        scan_state["res"] = None
        reconciliation_panel.controls = [ft.Text("計算完成後會自動核對帳本持倉…", size=12)]
        set_computing(True, f"正在計算 {active_model_spec()['label']} 的排名與回測…")
        _set_button_label(scan_btn, "計算中…")
        scan_progress.visible = True
        scan_panel.controls = [ft.Text("計算模型排名、全部閘門與扣成本後回測…", size=12)]
        scan_msg.value = ""
        page.update()
        try:
            res = await asyncio.to_thread(monthly_holdings)
            check_active_result(res)
            scan_state["res"] = res
            refresh_model_overview(res)
            trades, positions = await asyncio.to_thread(load_rotation_book)
            held_trades = {
                t["symbol"]: t for t in trades
                if t["status"] == "open" and t["source"] == "rotation"
            }
            scan_panel.controls = make_holdings_rows(
                res, on_add=on_add_inventory, held_trades=held_trades,
                on_renew=on_renew_rotation, include_model_header=False)
            book_ok = refresh_reconciliation(positions)
            compute_status.value = f"輪動計算完成 · {active_model_spec()['label']}"
            if not book_ok:
                compute_status.value += "；持倉核對失敗，請核對帳本或重新核對。"
        except Exception as ex:
            scan_state["res"] = None
            reconciliation_panel.controls = [ft.Text("持倉核對尚未完成，請重新計算。", size=12, color="#B26A00")]
            scan_panel.controls = [ft.Text(f"輪動計算失敗：{ex}", size=12, color="#B71C1C")]
            compute_status.value = "輪動計算失敗，可按「重新計算名單」重試。"
            compute_status.color = "#B71C1C"
        finally:
            compute_state["busy"] = False
            run_btn.disabled = scan_btn.disabled = update_btn.disabled = False
            reconcile_btn.disabled = scan_state.get("res") is None
            _set_button_label(scan_btn, "重新計算名單")
            scan_progress.visible = False
            page.update()

    scan_btn.on_click = on_scan

    def load_rotation_book():
        return journal.list_trades(), journal.positions()

    def refresh_reconciliation(positions, fresh_quality=None):
        result = scan_state.get("res")
        if result is None:
            reconciliation_panel.controls = [ft.Text("先計算輪動名單，再核對目前應持有與帳本待退出股票。", size=12)]
            return False
        result = dict(result)
        if fresh_quality is not None:
            quality = dict(fresh_quality)
            quality["stale"] = quality.get("stale", True) or (result.get("data_quality") or {}).get("stale", True)
            try:
                model_date = result.get("model_current_asof")
                target_date = quality.get("target_date")
                model_old = not model_date or not target_date or pd.Timestamp(model_date) < pd.Timestamp(target_date)
            except (ValueError, TypeError):
                model_old = True
            if model_old:
                quality["stale"] = True
                quality["reasons"] = list(quality.get("reasons") or []) + ["模型結果未達目前資料目標，請重新計算"]
            result["data_quality"] = quality
            # Persist newly detected staleness across later journal refreshes.
            scan_state["res"] = result
            refresh_model_overview(result)
            if quality["stale"]:
                scan_panel.controls = make_holdings_rows(result, include_model_header=False)
        try:
            reconciliation_panel.controls = make_reconciliation_rows(result, positions)
            return True
        except Exception as ex:
            reconciliation_panel.controls = [ft.Text(f"持倉核對失敗：{ex}；未產生買賣清單。", size=12, color="#B71C1C")]
            return False

    async def on_reconcile(e):
        if compute_state["busy"] or scan_state.get("res") is None:
            return
        set_computing(True, "正在讀取帳本並核對目前模型名單…")
        _set_button_label(reconcile_btn, "核對中…")
        reconciliation_panel.controls = [ft.Text("正在核對持倉與資料時效…", size=12)]
        page.update()
        try:
            positions = await asyncio.to_thread(journal.positions)
            quality = await asyncio.to_thread(model_data_quality)
            if refresh_reconciliation(positions, quality):
                compute_status.value = "持倉核對完成，請依資料日與目標成交日閱讀清單。"
            else:
                compute_status.value = "持倉核對失敗，請核對帳本或重新計算。"
                compute_status.color = "#B71C1C"
        except Exception as ex:
            reconciliation_panel.controls = [ft.Text(f"無法讀取持倉：{ex}；未產生買賣清單，請重試。", size=12, color="#B71C1C")]
            compute_status.value = "持倉核對失敗，可重新核對。"
            compute_status.color = "#B71C1C"
        finally:
            compute_state["busy"] = False
            run_btn.disabled = scan_btn.disabled = update_btn.disabled = False
            reconcile_btn.disabled = scan_state.get("res") is None
            _set_button_label(reconcile_btn, "核對我的持倉")
            page.update()

    reconcile_btn.on_click = on_reconcile

    # --- 每日資料更新 ---
    def _update_targets():
        """要更新的標的:輪動池 + 觀察清單 + 對標 + 庫存中持有(去重)。"""
        syms = (list(getattr(config, "UNIVERSE", []))
                + list(config.WATCHLIST)
                + [getattr(config, "BENCHMARK_SYMBOL", "006208")]
                + [t["symbol"] for t in journal.list_trades()
                   if t["status"] == "open"])
        return list(dict.fromkeys(s for s in syms if s))

    async def run_daily_update(startup=False):
        if compute_state["busy"]:
            return
        set_computing(True, "已載入保存行情，檢查是否有新資料…" if startup else "正在更新每日資料…")
        invalidate_results("資料更新中，完成後請重新計算目前模型。")
        _set_button_label(update_btn, "更新中…")
        update_progress.visible = True
        update_progress.value = 0
        scan_msg.value = "先還原已保存的行情；更新會自動接續未完成項目，同一資料目標不重抓。"
        scan_msg.color = getattr(C, "GREY_700", "#616161")
        page.update()
        loop = asyncio.get_running_loop()
        started = loop.time()
        events = asyncio.Queue()
        asset_views = asyncio.Queue()
        asset_errors = []
        asset_result = [{}]
        asset_checked = [False]
        held_symbols = set()
        phase = [0, 0, "", "準備更新清單"]
        final_label = "更新每日資料"

        def report(done, total, symbol, message):
            # Pipeline callbacks run on a worker; UI mutations stay on this loop.
            message = {"updated": "已更新", "current": "已達目標", "stale": "仍未達目標",
                       "failed": "更新失敗"}.get(message, message)
            loop.call_soon_threadsafe(events.put_nowait, (done, total, symbol, message))

        def save_assets(symbol=None, expected_asof=None):
            # An unheld stock cannot change portfolio value. Avoid querying the
            # remote ledger for all 150 quotes; revalue every held quote, the
            # first saved item, and once more at batch end (including cash edits).
            if symbol is not None and asset_checked[0] and symbol not in held_symbols:
                return
            try:
                view = load_journal_view()
                outcome = journal.snapshot_assets_daily(snapshot=view, expected_asof=expected_asof)
                asset_errors.clear()
                asset_result[0] = outcome
                asset_checked[0] = True
                if outcome.get("saved"):
                    view["history"] = journal.list_asset_history()
                loop.call_soon_threadsafe(asset_views.put_nowait, view)
            except Exception as exc:
                asset_errors.append(str(exc)[:200])

        def paint_assets():
            latest = None
            while not asset_views.empty():
                latest = asset_views.get_nowait()
            if latest is not None:
                refresh_journal(latest)
            outcome = asset_result[0]
            errors = list(asset_errors)
            if outcome.get("saved"):
                j_asset_status.value = f"已自動更新 {outcome['day']} 總資產紀錄與折線圖（同日一筆）。"
                j_asset_status.color = "#2E7D32"
            elif outcome.get("reason"):
                j_asset_status.value = outcome["reason"]
                j_asset_status.color = "#B26A00"
            if errors:
                j_asset_status.value = f"行情已保存；總資產紀錄更新失敗：{errors[-1]}"
                j_asset_status.color = "#B71C1C"

        async def paint_progress():
            while True:
                try:
                    phase[:] = await asyncio.wait_for(events.get(), timeout=0.5)
                    while not events.empty():
                        phase[:] = events.get_nowait()
                except asyncio.TimeoutError:
                    pass
                done, total, symbol, message = phase
                elapsed = int(loop.time() - started)
                checked = f"已檢查 {done}/{total} 檔 · " if total else ""
                compute_status.value = f"{checked}{symbol} {message} · 已用 {elapsed} 秒"
                update_progress.value = min(done / total, 1) if total else None
                paint_assets()
                page.update()
                await asyncio.sleep(0.2)

        painter = asyncio.create_task(paint_progress())
        try:
            targets = await asyncio.to_thread(_update_targets)
            held_symbols.update(p["symbol"] for p in await asyncio.to_thread(journal.positions))
            res = await asyncio.to_thread(
                update_symbols, targets, startup=startup,
                time_budget_seconds=90,
                on_start=report, progress=report, on_saved=save_assets)
            if not res.get("busy"):
                await asyncio.to_thread(save_assets, expected_asof=res.get("expected_asof"))
            sox_error = ("費半更新失敗：" + str(res["sox_error"])[:200]
                         if res.get("sox_error") else "")
            scan_msg.value = format_update_status(res)
            if res.get("daily_skipped_symbols"):
                scan_msg.value += f"\n本日已保存 {len(res['daily_skipped_symbols'])} 檔，直接讀取資料庫，未重複下載。"
            if not res.get("busy"):
                if res.get("automatic_continuation"):
                    scan_msg.value += f"\n已自動接續 {res.get('batches', 1)} 批，完成的項目未重複下載。"
                storage = res.get("storage") or {}
                if storage.get("configured") and storage.get("durable") and not res.get("cloud_errors"):
                    scan_msg.value += "\n行情已保存至雲端資料庫；Render 重啟後會先還原已保存資料。"
                elif storage.get("configured"):
                    scan_msg.value += "\n雲端行情尚未確認保存；本機快取仍保留，請稍後重試保存。"
                else:
                    scan_msg.value += "\n行情已保存於本機。Render 網頁版須設定雲端資料庫才能跨重啟保留。"
            if res.get("pending") and not res.get("busy"):
                scan_msg.value += "\n" + (res.get("continuation_stop_reason") or "仍有未完成項目，已保留進度，可稍後接續。")
                final_label = "繼續更新未完成資料"
            cloud_errors = res.get("cloud_errors") or {}
            if cloud_errors:
                scan_msg.value += "\n" + str(next(iter(cloud_errors.values())))[:240]
                final_label = "重試行情保存或更新"
            if res.get("failed"):
                failed = "、".join(res.get("failed_symbols", [])[:6])
                first_error = next(iter((res.get("errors") or {}).values()), "")
                scan_msg.value += f"\n失敗標的:{failed or '未知'}"
                if first_error:
                    scan_msg.value += f"\n原因:{first_error[:240]}"
                scan_msg.color = "#B71C1C"
            if sox_error:
                scan_msg.value += f"\n{sox_error}"
            if final_label == "更新每日資料" and (res.get("stale") or res.get("failed") or sox_error):
                final_label = "重試未完成資料"
            report(len(targets), len(targets), "", "檢查更新後資料時效")
            quality = await asyncio.to_thread(model_data_quality)
            report(len(targets), len(targets), "", "讀快取刷新帳本市值")
            snapshot = await asyncio.to_thread(load_journal_view)
            painter.cancel()
            await asyncio.gather(painter, return_exceptions=True)
            paint_assets()
            refresh_journal(snapshot)  # UI mutations stay on the event loop
            if asset_errors:
                scan_msg.value += f"\n行情已保存，但總資產紀錄未能完成：{asset_errors[-1]}"
            invalidate_results("本批更新結束，請依資料時效重新計算目前模型的輪動名單。")
            refresh_model_overview({"data_quality": quality})
            incomplete = (res.get("stale") or res.get("failed") or res.get("pending")
                          or sox_error or cloud_errors or quality.get("stale"))
            scan_msg.color = "#B71C1C" if res.get("failed") or sox_error or cloud_errors or asset_errors else "#B26A00" if incomplete or res.get("busy") else "#2E7D32"
            if res.get("busy"):
                compute_status.value = "另一個畫面正在更新；請稍後檢查資料日期。"
                compute_status.color = "#B26A00"
            elif cloud_errors:
                compute_status.value = (res.get("public_message") or
                                        "行情已保留在本機，但雲端保存未完成；請稍後重試保存。")
                compute_status.color = "#B71C1C"
            elif incomplete:
                compute_status.value = "仍有資料未達更新目標；計算結果僅供歷史檢視。"
                compute_status.color = "#B26A00"
            else:
                compute_status.value = "資料更新完成；請重新分析個股或計算輪動名單。"
                compute_status.color = "#2E7D32"
            if not res.get("busy"):
                compute_status.value += (f"\n更新 {res.get('updated', 0)} · 已達目標 {res.get('current', 0)}"
                                         f" · 未達 {res.get('stale', 0)} · 失敗 {res.get('failed', 0)}"
                                         f" · 待續抓 {res.get('pending', 0)} · {res.get('batches', 1)} 批 · 耗時 {int(loop.time() - started)} 秒")
                first_error = next(iter((res.get("errors") or {}).values()), "")
                if sox_error or first_error:
                    compute_status.value += f"\n{sox_error or first_error[:180]}"
        except Exception as ex:
            scan_msg.value = f"更新失敗:{ex}"
            scan_msg.color = "#B71C1C"
            compute_status.value = "資料更新失敗，可重新更新。"
            compute_status.color = "#B71C1C"
            final_label = "重試未完成資料"
        finally:
            painter.cancel()
            await asyncio.gather(painter, return_exceptions=True)
            paint_assets()
            compute_state["busy"] = False
            run_btn.disabled = scan_btn.disabled = update_btn.disabled = False
            reconcile_btn.disabled = scan_state.get("res") is None
            _set_button_label(update_btn, final_label)
            update_progress.visible = False
            page.update()

    async def on_update(e):
        await run_daily_update()

    update_btn.on_click = on_update

    async def _auto_update():
        """One logical update drains resumable chunks without duplicate holdings downloads."""
        await run_daily_update(startup=True)

    # 續抱:本期又選到已持有的標的 -> 更新輪替日 + 依現價重算停損/停利(月度移動停損)
    def require_current_rotation():
        result = scan_state.get("res")
        if compute_state["busy"] or not result or result.get("score_mode", ACTIVE_MODEL_ID) != ACTIVE_MODEL_ID or _quality_text(result)[1]:
            scan_msg.value = "請先更新資料並重新計算目前模型，再記錄輪動交易；手動交易仍可在投資紀錄操作。"
            scan_msg.color = "#B26A00"
            page.update()
            return False
        return True

    def on_renew_rotation(symbol):
        if not require_current_rotation():
            return
        try:
            cur = journal.get_last_close(symbol)
            sl = tk = None
            if cur:
                sl, tk = rotation.stop_take_levels(symbol, cur)
                sl, tk = round(sl, 2), (round(tk, 2) if tk else None)
            n = journal.mark_rotation(symbol, stop_loss=sl, take_profit=tk)
            if n:
                scan_msg.value = (f"已續抱 {symbol}:輪替日更新為今天"
                                  + (f",停損/停利依現價重算({sl} / {tk})" if sl else ""))
                scan_msg.color = "#1565C0"
                refresh_journal()
                # 重畫持有卡上的「最近輪替」
                res = scan_state.get("res")
                if res and res.get("holdings"):
                    held = {t["symbol"]: t for t in journal.list_trades()
                            if t["status"] == "open" and t["source"] == "rotation"}
                    scan_panel.controls = make_holdings_rows(
                        res, on_add=on_add_inventory, held_trades=held,
                        on_renew=on_renew_rotation, include_model_header=False)
            else:
                scan_msg.value = f"{symbol} 沒有持有中的輪動紀錄可更新"
                scan_msg.color = "#B71C1C"
        except Exception as ex:
            scan_msg.value = f"續抱更新失敗:{ex}"
            scan_msg.color = "#B71C1C"
        page.update()

    # 一鍵把本月推薦的標的加入庫存(source='rotation',另記停損/停利)
    def on_add_inventory(symbol, name, amt_field, price_field, stop_field, take_field):
        if not require_current_rotation():
            return
        try:
            amount = float(amt_field.value)
            price = float(price_field.value)
            stop = (float(stop_field.value)
                    if (stop_field.value or "").strip() else None)
            take = (float(take_field.value)
                    if (take_field.value or "").strip() else None)
            journal.add_buy(symbol, amount, price, name=name, source="rotation",
                            stop_loss=stop, take_profit=take)
            scan_msg.value = (f"已加入庫存:{name} {symbol}　投入 {amount:,.0f} @ "
                              f"{price:.2f}"
                              + (f"　停損 {stop:.2f}" if stop else "")
                              + (f"　停利 {take:.2f}" if take else "")
                              + "（見「投資紀錄」分頁）")
            scan_msg.color = "#2E7D32"
            refresh_journal()        # 同步更新投資紀錄分頁
        except Exception as ex:
            scan_msg.value = f"加入失敗:{ex}"
            scan_msg.color = "#B71C1C"
        page.update()

    # --- 投資紀錄事件 ---
    j_state = {"editing": None, "editing_snapshot": None,
               "records_expanded": False, "history_expanded": False}

    def load_journal_view():
        """Fetch remote journal reads off the UI loop during market updates."""
        return {"trades": journal.list_trades(), "positions": journal.positions(),
                "summary": journal.summary(),
                "history": journal.list_asset_history(), "plans": journal.list_dca_plans()}

    def refresh_journal(snapshot=None):
        """重建紀錄清單 + 彙總 + 總資產快照 + 定期定額清單(讀 DB),由呼叫端 page.update()。"""
        snapshot = snapshot if snapshot is not None else load_journal_view()
        trades = snapshot["trades"]
        current_positions = snapshot["positions"]
        positions_panel.controls = (
            make_position_rows(current_positions) if current_positions else
            [ft.Text("目前沒有持倉", size=12,
                     color=getattr(C, "GREY", "#9E9E9E"))]
        )
        j_cash.value = f"{snapshot['summary'].get('cash', 0):g}"
        records_label = ("收合" if j_state["records_expanded"] else "展開")
        records_label += f"投資紀錄（{len(trades)} 筆）"
        j_records_btn.content = records_label
        j_records_btn.visible = bool(trades)
        j_panel.visible = bool(trades) and j_state["records_expanded"]
        if trades:
            open_trades = [t for t in trades if t["status"] == "open"]
            closed_trades = [t for t in trades if t["status"] == "closed"]

            def _rows(ts):
                return make_journal_rows(
                    ts, on_sell_trade, on_delete_trade,
                    on_edit=on_edit_trade, editing_id=j_state["editing"],
                    on_save=on_save_trade, on_cancel=on_cancel_edit,
                    on_reopen=on_reopen_trade)

            controls = [ft.Text(f"持有中({len(open_trades)})", size=13,
                                weight=ft.FontWeight.BOLD, color="#1565C0")]
            controls += (_rows(open_trades) if open_trades else
                         [ft.Text("目前沒有持有中的標的", size=12,
                                  color=getattr(C, "GREY", "#9E9E9E"))])
            # 已平倉獨立成一區,與持有中分開顯示
            if closed_trades:
                controls.append(ft.Divider())
                controls.append(ft.Text(
                    f"已平倉({len(closed_trades)})", size=13,
                    weight=ft.FontWeight.BOLD,
                    color=getattr(C, "GREY_700", "#616161")))
                controls += _rows(closed_trades)
            j_panel.controls = controls
        else:
            j_panel.controls = [ft.Text(
                "還沒有資產，輸入代號、持有數量與平均成本即可新增。",
                size=12, color=getattr(C, "GREY", "#9E9E9E"))]
        j_summary.value = make_summary_text(snapshot["summary"])
        # A single saved day is already a valid point; never fabricate a past day.
        hist = snapshot["history"]
        history_label = ("收合" if j_state["history_expanded"] else "展開")
        j_history_btn.content = f"{history_label}總資產紀錄（{len(hist)} 筆）"
        j_history_btn.visible = bool(hist)
        j_history_content.visible = bool(hist) and j_state["history_expanded"]
        j_hist_panel.controls = (
            make_asset_history_rows(
                hist, on_delete=on_delete_snapshot, on_edit=on_edit_snapshot,
                editing_id=j_state["editing_snapshot"],
                on_save=on_save_snapshot, on_cancel=on_cancel_snapshot_edit) if hist else
            [ft.Text("尚無快照,按「記錄總資產」存一筆", size=11,
                     color=getattr(C, "GREY", "#9E9E9E"))])
        if any(h.get("total_assets") is not None for h in hist):
            j_hist_chart.content = asset_history_image(hist)
            j_hist_chart.visible = True
        else:
            j_hist_chart.visible = False
        # 定期定額計畫清單
        plans = snapshot["plans"]
        dca_panel.controls = (make_dca_rows(plans, on_toggle_dca, on_delete_dca) if plans else
                              [ft.Text("尚無定期定額計畫。設定後按「立即更新」自動補買。",
                                       size=12, color=getattr(C, "GREY", "#9E9E9E"))])
        refresh_reconciliation(current_positions)

    def on_toggle_records(e):
        j_state["records_expanded"] = not j_state["records_expanded"]
        refresh_journal()
        page.update()

    def on_toggle_history(e):
        j_state["history_expanded"] = not j_state["history_expanded"]
        refresh_journal()
        page.update()

    def on_add_buy(e):
        j_msg.value = ""
        try:
            sym = (j_symbol.value or "").strip()
            quantity = float(j_amount.value)
            price = float(j_price.value)
            journal.add_current_asset(
                sym, quantity, price,
                asof=(j_date.value or "").strip() or None,
                note=(j_note.value or "").strip())
            j_msg.value = f"已匯入 {sym.upper()}：{quantity:g} 單位，平均成本 {price:g}"
            j_msg.color = "#2E7D32"
            j_state["records_expanded"] = False
            j_symbol.value = j_amount.value = j_price.value = ""
            j_date.value = j_note.value = ""
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"匯入失敗：{ex}"
            j_msg.color = "#B71C1C"
        page.update()

    def on_set_cash(e):
        j_msg.value = ""
        try:
            balance = journal.set_cash_balance(float(j_cash.value))
            j_msg.value = f"目前現金已更新為 {balance:,.0f}"
            j_msg.color = "#2E7D32"
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"現金更新失敗：{ex}"
            j_msg.color = "#B71C1C"
        page.update()

    def on_record_transaction(e):
        tx_msg.value = ""
        try:
            side = tx_side.value or "buy"
            symbol = (tx_symbol.value or "").strip()
            quantity = float(tx_qty.value)
            price = float(tx_price.value)
            when = (tx_date.value or "").strip() or None
            note = (tx_note.value or "").strip()
            if side == "sell":
                journal.record_sell(symbol, quantity, price, when, note)
                action = "賣出"
            else:
                journal.record_buy(symbol, quantity, price, when, note)
                action = "買進"
            tx_msg.value = f"已記錄 {action} {symbol.upper()} {quantity:g} 單位 @ {price:g}"
            tx_msg.color = "#2E7D32"
            tx_symbol.value = tx_qty.value = tx_price.value = ""
            tx_date.value = tx_note.value = ""
            j_state["records_expanded"] = False
            refresh_journal()
        except Exception as ex:
            tx_msg.value = f"交易失敗：{ex}"
            tx_msg.color = "#B71C1C"
        page.update()

    def on_corporate_action(e):
        ca_msg.value = ""
        try:
            symbol = (ca_symbol.value or "").strip()
            value = float(ca_value.value)
            when = (ca_date.value or "").strip()
            note = (ca_note.value or "").strip()
            if ca_kind.value == "stock_split":
                result = journal.record_stock_split(symbol, value, when, note)
                ca_msg.value = (f"已調整 {result['symbol']}：{result['before']:g} → "
                                f"{result['after']:g} 股，成本單價同步調整")
            else:
                result = journal.record_cash_dividend(symbol, value, when, note)
                ca_msg.value = (f"已記錄 {result['symbol']} 現金股利 "
                                f"{result['cash']:,.0f}")
            ca_msg.color = "#2E7D32"
            ca_symbol.value = ca_value.value = ca_date.value = ca_note.value = ""
            refresh_journal()
        except Exception as ex:
            ca_msg.value = f"公司行動套用失敗：{ex}"
            ca_msg.color = "#B71C1C"
        page.update()

    def on_sell_trade(trade_id, price_field, qty_field=None):
        """股數留空 = 整筆平倉;有填 = 部分賣出(拆成已平倉 + 剩餘持有)。"""
        j_msg.value = ""
        try:
            qty = (qty_field.value or "").strip() if qty_field is not None else ""
            if qty:
                journal.sell_partial(trade_id, float(qty), float(price_field.value))
            else:
                journal.close_trade(trade_id, float(price_field.value))
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"賣出失敗:{ex}"
        page.update()

    def on_edit_trade(trade_id):
        j_msg.value = ""
        j_state["editing"] = trade_id
        refresh_journal()
        page.update()

    def on_cancel_edit():
        j_state["editing"] = None
        refresh_journal()
        page.update()

    def on_save_trade(trade_id, fmap):
        """把編輯卡的欄位寫回(空白=不變;停損/停利空白=清除)。"""
        j_msg.value = ""
        try:
            journal.update_trade(trade_id,
                                 **{k: fl.value for k, fl in fmap.items()})
            j_state["editing"] = None
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"儲存失敗:{ex}"
        page.update()

    def on_reopen_trade(trade_id):
        j_msg.value = ""
        try:
            journal.reopen_trade(trade_id)
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"復原失敗:{ex}"
        page.update()

    def on_delete_snapshot(snap_id):
        j_msg.value = ""
        try:
            journal.delete_asset_snapshot(snap_id)
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"刪除快照失敗:{ex}"
        page.update()

    def on_edit_snapshot(snap_id):
        j_msg.value = ""
        j_state["editing_snapshot"] = snap_id
        j_state["history_expanded"] = True
        refresh_journal()
        page.update()

    def on_cancel_snapshot_edit():
        j_state["editing_snapshot"] = None
        refresh_journal()
        page.update()

    def on_save_snapshot(snap_id, fields):
        j_msg.value = ""
        try:
            journal.update_asset_snapshot(
                snap_id, ts=fields["ts"].value,
                invested=fields["invested"].value,
                total_assets=fields["total_assets"].value)
            j_state["editing_snapshot"] = None
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"更新總資產紀錄失敗:{ex}"
            j_msg.color = "#B71C1C"
        page.update()

    def on_delete_trade(trade_id):
        j_msg.value = ""
        try:
            journal.delete_trade(trade_id)
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"刪除失敗:{ex}"
        page.update()

    def on_snapshot(e):
        j_msg.value = ""
        try:
            journal.snapshot_assets()
            j_state["history_expanded"] = False
            refresh_journal()
        except Exception as ex:
            j_msg.value = f"記錄總資產失敗:{ex}"
        page.update()

    def on_add_dca(e):
        dca_msg.value = ""
        try:
            sym = (dca_symbol.value or "").strip()
            amt = float(dca_amount.value)
            journal.add_dca_plan(sym, amt, dca_freq.value or "monthly",
                                 (dca_start.value or "").strip() or None)
            dca_symbol.value = dca_amount.value = dca_start.value = ""
            refresh_journal()
            dca_msg.value = "已新增計畫。按「立即更新」開始自動補買。"
        except Exception as ex:
            dca_msg.value = f"新增計畫失敗:{ex}"
        page.update()

    async def on_run_dca(e):
        dca_run_btn.disabled = True
        dca_msg.value = "更新中(抓取歷史價並回補)..."
        page.update()
        try:
            r = await asyncio.to_thread(journal.run_dca_update)
            refresh_journal()
            dca_msg.value = f"已自動補買 {r['created']} 筆({r['plans']} 個計畫)。"
        except Exception as ex:
            dca_msg.value = f"更新失敗:{ex}"
        finally:
            dca_run_btn.disabled = False
            page.update()

    def on_toggle_dca(plan_id, active):
        try:
            journal.set_dca_active(plan_id, active)
            refresh_journal()
        except Exception as ex:
            dca_msg.value = f"切換失敗:{ex}"
        page.update()

    def on_delete_dca(plan_id):
        try:
            journal.delete_dca_plan(plan_id)
            refresh_journal()
        except Exception as ex:
            dca_msg.value = f"刪除失敗:{ex}"
        page.update()

    j_add_btn.on_click = on_add_buy
    j_cash_btn.on_click = on_set_cash
    tx_add_btn.on_click = on_record_transaction
    ca_add_btn.on_click = on_corporate_action
    j_records_btn.on_click = on_toggle_records
    j_history_btn.on_click = on_toggle_history
    j_snap_btn.on_click = on_snapshot
    dca_add_btn.on_click = on_add_dca
    dca_run_btn.on_click = on_run_dca
    refresh_journal()        # 啟動時載入既有紀錄
    refresh_model_overview()

    # --- 組裝版面(四個分頁,卡片化視覺層次)---
    _scroll = getattr(ft, "ScrollMode", None) and ft.ScrollMode.AUTO

    def _ui_card(controls, bgcolor="#FFFFFF", border_color="#E2E8F0", padding=14, spacing=10):
        return ft.Container(
            content=ft.Column(controls, spacing=spacing),
            bgcolor=bgcolor,
            border=B.all(1, border_color) if B else None,
            padding=padding,
            border_radius=14,
        )

    # 分頁 1:個股分析
    tab_stock = ft.Column(
        [
            _ui_card([
                ft.Row([symbol_field, run_btn],
                       alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                progress,
            ], padding=12, spacing=6),
            signal_card,
            trade_card,
            price_card,
            chart_holder,
            kpi_row,
            bench,
            _ui_card([
                ft.Text("技術面出場雷達（ATR 移動停利與關鍵防守）", size=14, weight=ft.FontWeight.BOLD, color="#0F172A"),
                ft.Row([radar_horizon, radar_atr_mode], spacing=8, wrap=True),
                radar_panel,
            ]),
        ],
        spacing=12, scroll=_scroll, expand=True,
    )

    # 分頁 2:本月持有(相對強弱輪動)
    usage_guide = ft.Container(
        content=ft.ExpansionTile(
            title=ft.Text("使用流程與完整策略規則（點此展開）", size=13, weight=ft.FontWeight.BOLD, color="#0F172A"),
            controls=[ft.Container(content=ft.Column([
                ft.Text("【一、每日標準操作流程】", size=12, weight=ft.FontWeight.BOLD, color="#1565C0"),
                ft.Text("1. 建議台北時間 18:00 後開啟 App 或按「更新每日資料」：會自動分批補齊 150 檔股票、006208、外資持股與費半指數；同一目標日已完成者不重抓。", size=12),
                ft.Text("2. 確認頂部資料狀態已達更新目標後，按「計算輪動名單」查看最新績效、排名與風控狀態。", size=12),
                ft.Text("3. 查看「我的持倉核對」的目前應持有、應保留、待補入與依模型應退出；先核對「目標成交日」，待執行目標須等 t+2 開盤才切換。", size=12),
                ft.Text("4. 若實際下單成交，請到「投資紀錄」填寫成交價與股數；若只想跑免費模擬驗證，切到「模擬盤」按「立即同步撮合」即可自動記帳。", size=12),
                ft.Divider(height=8),
                ft.Text("【二、正式策略核心規則（低換手殘差動能模型）】", size=12, weight=ft.FontWeight.BOLD, color="#1565C0"),
                ft.Text("• 選股池與暖機：台股估算市值前 150 檔普通股（上市 126／上櫃 24），滿 252 日歷史資料才參與排名。", size=12),
                ft.Text("• 殘差動能與外資吸籌（85% / 15%）：扣除 006208 滾動 120 日 Beta（延遲 1 日保因果性）後的 60／120／252 日殘差動能排名佔 85%，搭配外資 60 日持股比變化 Z-score 排名佔 15%。", size=12),
                ft.Text("• 低換手緩衝配置：每 20 個交易日換股一次、最多等權持有 8 檔，上期持倉仍在前 16 名優先續抱。", size=12),
                ft.Text("• 外資急賣先剔除後遞補：外資持股比 5 日變化 Z-score < -1.5 視為個股警訊，先自候選池剔除再由後續強勢股遞補滿 8 檔，避免多頭資金閒置。", size=12),
                ft.Text("• 絕對動能與費半遲滯帶：個股 60 日原始動能須 > 0；費半（^SOX）跌破 200MA × 0.98 轉 RISK OFF 全現金，站回 200MA × 1.02 才恢復 RISK ON，避免均線洗盤。", size=12),
                ft.Text("• 大盤波動率階梯倉位：依 006208 近 20 日年化波動率（目標 20%）自動以 100% / 75% / 50% / 25% 階梯調節持股水位，平時滿倉、高波動急殺期自動降倉防禦。", size=12),
                ft.Text("• 誠實成交時序：t 日收盤產出訊號 → t+1 資料到位 → t+2 開盤執行；回測每單位換手扣 0.3% 成本。", size=12),
                ft.Divider(height=8),
                ft.Text("【三、帳本與風險須知】", size=12, weight=ft.FontWeight.BOLD, color="#B26A00"),
                ft.Text("• 「加入庫存」僅新增庫存紀錄、不扣現金；若已在「快速記錄新交易」記帳，勿再加入造成重複記帳。", size=11, color="#475569"),
                ft.Text("• 「續抱」只更新輪替日期與 ATR 停損停利，不代表市場已成交。", size=11, color="#475569"),
                ft.Text("• App 提供分析、模擬盤與帳本功能，不會自動下單；歷史回測含選池存活者偏誤，不保證未來報酬。", size=11, color="#475569"),
            ], spacing=6), padding=12)],
        ),
        bgcolor="#FFFFFF", border=B.all(1, "#E2E8F0") if B else None, border_radius=14,
    )
    tab_holdings = ft.Column(
        [
            _ui_card([
                ft.Row([scan_btn, update_btn, reconcile_btn], spacing=8, wrap=True),
                ft.Text(_universe_text(), size=12, color="#475569"),
                scan_progress,
                scan_msg,
            ], padding=12, spacing=8),
            usage_guide,
            reconciliation_panel,
            scan_title,
            scan_panel,
        ],
        spacing=12, scroll=_scroll, expand=True,
    )

    # 分頁 3:投資紀錄(手動買賣 + 總資產 + 定期定額)
    tab_journal = ft.Column(
        [
            _ui_card([
                ft.Text("績效與目前持倉總覽", size=15, weight=ft.FontWeight.BOLD, color="#0F172A"),
                j_summary_card,
                positions_title,
                positions_panel,
            ]),
            _ui_card([
                tx_title,
                ft.Text("真實買賣成交請從這裡記錄，系統會自動加減帳本現金並更新持倉均價。", size=11, color="#475569"),
                ft.Row([tx_side, tx_symbol, tx_qty], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                ft.Row([tx_price, tx_date, tx_note], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                tx_add_btn,
                tx_msg,
            ]),
            _ui_card([
                jrnl_title,
                ft.Text("第一次使用時，逐筆輸入目前持倉與剩餘現金；這些期初資料不會扣除現金。",
                        size=11, color=getattr(C, "GREY_700", "#616161")),
                ft.Row([j_symbol, j_amount, j_price], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                ft.Row([j_date, j_note], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                ft.Row([j_add_btn, j_cash, j_cash_btn], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                j_msg,
            ]),
            _ui_card([
                ft.Text("總資產成長曲線與交易明細", size=14, weight=ft.FontWeight.BOLD, color="#0F172A"),
                j_asset_status,
                j_hist_chart,
                ft.Row([j_snap_btn, j_history_btn, j_records_btn], spacing=8, wrap=True),
                j_history_content,
                j_panel,
            ]),
            _ui_card([
                ca_title,
                ft.Text("現金股利填每股金額；分割／股票股利填股數倍數，例如 1 股變 2 股填 2。",
                        size=11, color=getattr(C, "GREY_700", "#616161")),
                ft.Row([ca_kind, ca_symbol, ca_value], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                ft.Row([ca_date, ca_note, ca_add_btn], alignment=ft.MainAxisAlignment.START, spacing=8, wrap=True),
                ca_msg,
            ]),
            _ui_card([
                dca_title,
                ft.Row([dca_symbol, dca_amount, dca_freq], alignment=ft.MainAxisAlignment.START, spacing=8,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True),
                ft.Row([dca_start, dca_add_btn, dca_run_btn], alignment=ft.MainAxisAlignment.START, spacing=8,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True),
                dca_msg,
                dca_panel,
            ]),
        ],
        spacing=12, scroll=_scroll, expand=True,
    )

    # 分頁 4:本機全自動模擬盤(與個人帳本隔離;自動 t+2 開盤撮合、真實費稅與漲跌停檢查)
    sim_capital_tf = ft.TextField(label="初始資金(元)", value="1000000", width=140, dense=True)
    sim_discount_tf = ft.TextField(label="手續費折數", value="0.6", width=105, dense=True)
    sim_lot_dd = ft.Dropdown(
        label="交易單位", value="odd", width=120, dense=True,
        options=[ft.dropdown.Option("odd", "零股(1股)"), ft.dropdown.Option("board", "整股(1000股)")],
    )
    sim_days_dd = ft.Dropdown(
        label="重播期間", value="252", width=175, dense=True,
        options=[
            ft.dropdown.Option("60", "近 3 個月（60 日）"),
            ft.dropdown.Option("126", "近半年（126 日）"),
            ft.dropdown.Option("252", "近 1 年（252 日）"),
            ft.dropdown.Option("504", "近 2 年（504 日）"),
            ft.dropdown.Option("756", "近 3 年（756 日）"),
            ft.dropdown.Option("1260", "近 5 年（1260 日）"),
            ft.dropdown.Option("max", "完整全期（2018-09 起）"),
        ],
    )
    sim_status_txt = ft.Text("尚未載入模擬盤狀態。", size=12, color="#455A64")
    sim_content = ft.Column(spacing=10)

    def _sim_chart_image(nav_df: pd.DataFrame):
        if nav_df is None or nav_df.empty or len(nav_df) < 1:
            return None
        fig = Figure(figsize=(5.6, 2.5), dpi=120)
        ax = fig.add_subplot(111)
        dates = pd.to_datetime(nav_df["date"])
        s_ret = nav_df["return_pct"].astype(float)
        b_ret = nav_df["benchmark_return_pct"].astype(float)
        if len(dates) == 1:
            ax.scatter(dates, s_ret, color="#D32F2F", s=36, label="模擬策略")
            ax.scatter(dates, b_ret, color="#1976D2", s=28, label="006208 基準")
        else:
            ax.plot(dates, s_ret, color="#D32F2F", lw=1.8, label="模擬策略")
            ax.plot(dates, b_ret, color="#1976D2", lw=1.4, ls="--", label="006208 基準")
        ax.axhline(0, color="#9E9E9E", lw=0.8, ls=":")
        ax.set_title("模擬盤累計報酬率 (%) vs 006208", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)
        fig.autofmt_xdate()
        fig.tight_layout()
        return _fig_to_image(fig)

    def _render_sim_summary(summary: dict, header_note: str = ""):
        sim_content.controls.clear()
        if not summary or not summary.get("exists"):
            sim_content.controls.append(ft.Container(
                content=ft.Text(
                    "尚未建立本機模擬盤。請設定初始資金與交易單位，按下「建立模擬盤」即從目前最新交易日以現金起跑；\n"
                    "之後每次更新每日行情後按「立即同步撮合」，系統將自動依 t+2 真實開盤價、台股費稅與漲跌停規則撮合。\n"
                    "也可按「近半年擬真重播」先體驗完整模擬成交紀錄。",
                    size=12, color="#455A64",
                ),
                bgcolor="#F5F7FA", padding=12, border_radius=12,
            ))
            return
        if header_note:
            sim_content.controls.append(ft.Text(header_note, size=12, weight=ft.FontWeight.BOLD, color="#1565C0"))
        lot_label = "零股" if summary["lot_mode"] == "odd" else "整股"
        ret_color = "#D32F2F" if summary["return_pct"] >= 0 else "#2E7D32"
        ex_color = "#D32F2F" if summary["excess_return_pct"] >= 0 else "#2E7D32"

        def _kpi_tile(title_txt, val_txt, sub_txt, val_color="#0F172A"):
            return ft.Container(
                content=ft.Column([
                    ft.Text(title_txt, size=11, color="#64748B", weight=ft.FontWeight.W_600),
                    ft.Text(val_txt, size=16, weight=ft.FontWeight.BOLD, color=val_color),
                    ft.Text(sub_txt, size=11, color="#475569"),
                ], spacing=2),
                bgcolor="#FFFFFF",
                border=B.all(1, "#E2E8F0") if B else None,
                padding=12,
                border_radius=12,
                width=205,
            )

        sim_content.controls.append(ft.Text(
            f"模擬期間：{summary['start_date']} ～ {summary['asof']} · {lot_label} · 手續費 {summary['fee_discount']} 折",
            size=12, color="#475569", weight=ft.FontWeight.W_600,
        ))
        cagr_sub = (f"累計 {summary['return_pct']:+.1f}% · 年化 {summary['cagr_pct']:+.1f}%"
                    if summary.get("cagr_pct") is not None else f"累計報酬 {summary['return_pct']:+.2f}%")
        bm_sub = (f"基準 {summary['benchmark_return_pct']:+.1f}%（年化 {summary['benchmark_cagr_pct']:+.1f}%）"
                  if summary.get("benchmark_cagr_pct") is not None else f"基準報酬 {summary['benchmark_return_pct']:+.2f}%")
        sim_content.controls.append(ft.Row([
            _kpi_tile("模擬總淨值", f"{summary['nav']:,.0f} 元", cagr_sub, ret_color),
            _kpi_tile("最大回撤 (MDD)", f"{summary['max_drawdown_pct']:.2f}%",
                      f"現金 {summary['cash']:,.0f} 元", "#0F172A"),
            _kpi_tile(f"vs {summary['benchmark_symbol']} 超額", f"{summary['excess_return_pct']:+.2f}%",
                      bm_sub, ex_color),
            _kpi_tile("持股水位與交易成本", f"{summary['exposure_pct']:.1f}%",
                      f"成交 {summary['total_fills']} 筆 · 費稅 {summary['total_fees_paid'] + summary['total_taxes_paid']:,.0f} 元", "#0F172A"),
        ], wrap=True, spacing=8))
        if summary["limit_deferrals"] > 0:
            sim_content.controls.append(ft.Text(
                f"※ 期間內遇開盤漲跌停鎖死共自動延後 {summary['limit_deferrals']} 次。",
                size=11, color="#B26A00",
            ))
        chart_img = _sim_chart_image(summary.get("nav_history"))
        if chart_img is not None:
            sim_content.controls.append(_ui_card([chart_img], padding=10))
        pending = summary.get("pending_order")
        if pending:
            syms_txt = "、".join(pending.get("target_weights", {}).keys()) or "全數轉現金"
            def_txt = f"（延後：{pending['deferred_reasons']}）" if pending.get("deferred_reasons") else ""
            sim_content.controls.append(ft.Container(
                content=ft.Text(f"待執行目標（訊號日 {pending['signal_date']}，滿 t+2 開盤撮合）：{syms_txt}{def_txt}",
                                size=12, color="#B26A00", weight=ft.FontWeight.BOLD),
                bgcolor="#FFFBEB", border=B.all(1, "#F59E0B") if B else None,
                padding=10, border_radius=10,
            ))
        if summary.get("holdings"):
            rows = [ft.Text(f"目前模擬持倉（{len(summary['holdings'])} 檔）", size=13, weight=ft.FontWeight.BOLD, color="#0F172A")]
            for h in summary["holdings"]:
                c_pnl = "#D32F2F" if h["pnl"] >= 0 else "#2E7D32"
                rows.append(ft.Text(
                    f"{h['symbol']} {h['name']} · {h['shares']:,} 股 · 均價 {h['avg_cost']:.2f} · 現價 {h['last_close'] or 0:.2f} "
                    f"· 損益 {h['pnl']:+,.0f} ({h['pnl_pct']:+.1f}%)",
                    size=12, color=c_pnl,
                ))
            sim_content.controls.append(_ui_card(rows, padding=12, spacing=4))
        if summary.get("recent_fills"):
            f_rows = [ft.Text("最近模擬成交紀錄（最多顯示 12 筆）", size=13, weight=ft.FontWeight.BOLD, color="#0F172A")]
            for fl in reversed(summary["recent_fills"][-12:]):
                side_lbl = "買進" if fl["side"] == "BUY" else "賣出"
                f_rows.append(ft.Text(
                    f"{fl['fill_date']} {side_lbl} {fl['symbol']} {fl['shares']:,} 股 @ {fl['price']:.2f}"
                    f"（手續費 {fl['fee']} / 稅 {fl['tax']}）",
                    size=11, color="#475569",
                ))
            sim_content.controls.append(_ui_card(f_rows, bgcolor="#F8FAFC", padding=12, spacing=3))

    async def on_sim_init(e=None):
        sim_status_txt.value = "正在建立並初始化本機模擬盤..."
        page.update()
        try:
            cap = float((sim_capital_tf.value or "1000000").replace(",", "").strip())
            disc = float((sim_discount_tf.value or "0.6").strip())
            lot = sim_lot_dd.value or "odd"
            await asyncio.to_thread(
                paper_simulator.init_account,
                initial_capital=cap, lot_mode=lot, fee_discount=disc, overwrite=True,
            )
            summary = await asyncio.to_thread(paper_simulator.sync_account)
            sim_status_txt.value = f"已建立新模擬盤（起點 {summary['start_date']}），與個人帳本完全隔離。"
            _render_sim_summary(summary)
        except Exception as ex:
            sim_status_txt.value = f"建立失敗：{ex}"
        page.update()

    async def on_sim_sync(e=None):
        sim_status_txt.value = "正在依最新行情執行到期開盤撮合與淨值結算..."
        page.update()
        try:
            summary = await asyncio.to_thread(paper_simulator.sync_account)
            sim_status_txt.value = f"同步完成（資料截至 {summary['asof']}）。"
            _render_sim_summary(summary)
        except FileNotFoundError:
            sim_status_txt.value = "尚未建立模擬盤，請先按「建立模擬盤」。"
        except Exception as ex:
            sim_status_txt.value = f"同步失敗：{ex}"
        page.update()

    async def on_sim_dryrun(e=None):
        sel_days = sim_days_dd.value or "252"
        lbl_map = {
            "60": "近 3 個月（60 交易日）", "126": "近半年（126 交易日）",
            "252": "近 1 年（252 交易日）", "504": "近 2 年（504 交易日）",
            "756": "近 3 年（756 交易日）", "1260": "近 5 年（1260 交易日）",
            "max": "完整暖機後全期（2018-09 起）",
        }
        period_lbl = lbl_map.get(sel_days, f"近 {sel_days} 交易日")
        sim_status_txt.value = f"正在以真實台股費稅與漲跌停規則重播{period_lbl}..."
        page.update()
        try:
            cap = float((sim_capital_tf.value or "1000000").replace(",", "").strip())
            disc = float((sim_discount_tf.value or "0.6").strip())
            lot = sim_lot_dd.value or "odd"
            summary = await asyncio.to_thread(
                paper_simulator.run_historical_dry_run,
                days=sel_days, initial_capital=cap, lot_mode=lot, fee_discount=disc,
            )
            sim_status_txt.value = f"{period_lbl}擬真撮合重播完成（僅預覽，不影響正式前瞻模擬盤）。"
            _render_sim_summary(summary, header_note=f"【歷史{period_lbl}擬真重播預覽】")
        except Exception as ex:
            sim_status_txt.value = f"重播失敗：{ex}"
        page.update()

    try:
        _render_sim_summary(paper_simulator.load_summary())
    except Exception:
        pass

    try:
        sim_init_btn = ft.Button(content="建立／重設模擬盤", on_click=on_sim_init)
        sim_sync_btn = ft.Button(content="立即同步撮合", on_click=on_sim_sync)
        sim_dry_btn = ft.OutlinedButton(content="執行擬真重播", on_click=on_sim_dryrun)
    except Exception:
        sim_init_btn = ft.ElevatedButton(text="建立／重設模擬盤", on_click=on_sim_init)
        sim_sync_btn = ft.ElevatedButton(text="立即同步撮合", on_click=on_sim_sync)
        sim_dry_btn = ft.OutlinedButton(text="執行擬真重播", on_click=on_sim_dryrun)

    sim_rules_guide = ft.Container(
        content=ft.ExpansionTile(
            title=ft.Text("模擬盤使用規則與撮合機制（點此展開）", size=13, weight=ft.FontWeight.BOLD, color="#0F172A"),
            controls=[ft.Container(content=ft.Column([
                ft.Text("1. 獨立隔離帳本：模擬盤資料存放於 data/paper_sim/default_v1/，與你的「投資紀錄」完全隔離，絕不混帳。", size=12),
                ft.Text("2. 每日操作節奏：每天台北 18:00 後先按「更新每日資料」，再切到本分頁按「立即同步撮合」，即自動結算到期開盤成交與當日淨值。", size=12),
                ft.Text("3. 誠實 t+2 開盤撮合：訊號日收盤決定目標權重，滿 2 個實際交易日後於開盤價先賣後買（不倒填歷史成交）。", size=12),
                ft.Text("4. 真實台股費稅與取整：手續費 0.1425% × 折數（零股最低 1 元、整股最低 20 元）；賣出證交稅個股 0.3%、ETF 0.1%；股數依零股(1股)或整股(1000股)向下取整。", size=12),
                ft.Text("5. 漲跌停鎖死與 2% 容忍門檻：開盤相對前收 ≥ +9.5%（漲停買不到）或 ≤ -9.5%（跌停賣不掉）會自動延後至次日重試；續抱股偏離目標權重 < 2% 時略過零星碎單微調。", size=12),
                ft.Text("6. 同期基準對照：同步以相同起點與初始資金模擬買進持有 006208，並繪製累計報酬對比折線圖。", size=12),
            ], spacing=6), padding=12)],
        ),
        bgcolor="#FFFFFF", border=B.all(1, "#E2E8F0") if B else None, border_radius=14,
    )

    tab_paper_sim = ft.Column(
        [
            _ui_card([
                ft.Text("全自動本機模擬盤（免券商開戶 · 獨立隔離帳本）", size=15, weight=ft.FontWeight.BOLD, color="#0F172A"),
                ft.Row([sim_capital_tf, sim_lot_dd, sim_discount_tf, sim_days_dd], wrap=True, spacing=8),
                ft.Row([sim_init_btn, sim_sync_btn, sim_dry_btn], wrap=True, spacing=8),
                sim_status_txt,
            ], padding=12, spacing=8),
            sim_rules_guide,
            sim_content,
        ],
        spacing=12, scroll=_scroll, expand=True,
    )

    # 新版 Flet(v1)分頁:Tabs(length) 包 TabBar(分頁標籤) + TabBarView(各頁內容);
    # 舊版退回單一捲動 Column,確保任何環境都能顯示。
    try:
        tabs = ft.Tabs(
            length=4, selected_index=0, expand=True,
            content=ft.Column(
                [
                    ft.TabBar(tabs=[
                        ft.Tab(label="個股分析", icon=getattr(I, "INSIGHTS", None)),
                        ft.Tab(label="策略輪動", icon=getattr(I, "LEADERBOARD", None)),
                        ft.Tab(label="投資紀錄", icon=getattr(I, "BOOK", None)),
                        ft.Tab(label="模擬盤", icon=getattr(I, "SCIENCE", None)),
                    ]),
                    ft.TabBarView(
                        controls=[tab_stock, tab_holdings, tab_journal, tab_paper_sim],
                        expand=True),
                ],
                expand=True, spacing=8,
            ),
        )
        page.add(ft.Column([
            model_overview, compute_status, update_progress, tabs,
        ], spacing=8, expand=True))
    except Exception:
        # 舊版相容:無分頁元件時,退回單欄捲動版面
        page.scroll = _scroll
        page.add(ft.Column(
            [model_overview, compute_status, update_progress,
             ft.Text("個股分析", size=16, weight=ft.FontWeight.BOLD), tab_stock,
             ft.Divider(),
             ft.Text("策略輪動", size=16, weight=ft.FontWeight.BOLD), tab_holdings,
             ft.Divider(),
             ft.Text("投資紀錄", size=16, weight=ft.FontWeight.BOLD), tab_journal,
             ft.Divider(),
             ft.Text("模擬盤", size=16, weight=ft.FontWeight.BOLD), tab_paper_sim],
            spacing=16, scroll=_scroll))

    # 啟動後背景自動更新每日資料一次(受節流;不卡 UI)
    offline_preview = os.environ.get("QUANT_APP_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    if hasattr(page, "run_task") and not offline_preview:
        try:
            page.run_task(_auto_update)
        except Exception as ex:
            compute_status.value = f"無法啟動自動更新：{ex}；可按「更新每日資料」重試。"
            compute_status.color = "#B71C1C"
            page.update()


# ---------------------------------------------------------------------------
# 進入點:
#   桌面視窗:  python main.py
#   瀏覽器:    FLET_FORCE_WEB_SERVER=true python main.py
# requirements.txt 固定相容的 Flet / FastAPI / Starlette，建置時檢查實際啟動。
async def _open_saved_app(page, on_logout=None):
    """Show the authenticated app only after its saved public cache is ready."""
    from core.market_startup import prepare_saved_market_data
    page.add(ft.Column([
        ft.Text("正在載入已保存的雲端行情…", size=16),
        ft.Text("載入完成後會直接顯示已保存的行情日期，無需重新下載台股。", size=12),
        ft.ProgressBar(),
    ], spacing=12))
    page.update()
    try:
        outcome = await asyncio.to_thread(prepare_saved_market_data)
    except Exception:
        outcome = {"configured": True, "durable": False,
                   "error": "雲端行情載入失敗，請稍後重試；目前資料尚未確認。"}
    page.clean()
    if outcome.get("configured") and not outcome.get("durable"):
        message = ft.Text(outcome.get("error") or "雲端行情尚未還原完成", color="#B71C1C")
        async def retry(e=None):
            page.clean()
            await _open_saved_app(page, on_logout)
        page.add(ft.Column([message, ft.Button(content="重試載入已保存行情", on_click=retry)], spacing=12))
        page.update()
        return
    _build_app(page, on_logout=on_logout)


async def main(page: ft.Page):
    """本機直接開啟；Web 部署先驗證 APP_PASSWORD 才載入投資資料。"""
    page.title = "量化交易燈號系統｜登入"
    page.theme_mode = getattr(ft.ThemeMode, "LIGHT", None)
    page.padding = 20
    configured_password = os.environ.get("APP_PASSWORD", "")
    web_deployment = os.environ.get("FLET_FORCE_WEB_SERVER", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    preferences = ft.SharedPreferences()

    def clear_page():
        page.appbar = None
        try:
            page.clean()
        except Exception:
            page.controls.clear()

    async def logout(e=None):
        try:
            await preferences.remove(AUTH_STORAGE_KEY)
        except Exception:
            pass
        clear_page()
        show_login()
        page.update()

    async def unlock():
        clear_page()
        await _open_saved_app(page, on_logout=logout)

    async def submit_login(e=None):
        candidate = password_field.value or ""
        if configured_password and hmac.compare_digest(candidate, configured_password):
            if remember_box.value:
                await preferences.set(AUTH_STORAGE_KEY, _auth_token(configured_password))
            else:
                try:
                    await preferences.remove(AUTH_STORAGE_KEY)
                except Exception:
                    pass
            await unlock()
            return
        login_message.value = "密碼錯誤"
        login_message.color = "#B71C1C"
        password_field.value = ""
        page.update()

    def show_login():
        nonlocal password_field, remember_box, login_message
        password_field = ft.TextField(
            label="密碼", password=True, can_reveal_password=True,
            width=300, autofocus=True, on_submit=submit_login)
        remember_box = ft.Checkbox(label="在此瀏覽器記住登入", value=True)
        login_message = ft.Text("", size=12)
        try:
            login_button = ft.Button(
                content="登入", icon=getattr(I, "LOGIN", None),
                on_click=submit_login)
        except Exception:
            login_button = ft.ElevatedButton(text="登入", on_click=submit_login)
        if not configured_password:
            password_field.disabled = True
            remember_box.disabled = True
            login_button.disabled = True
            login_message.value = "網站尚未設定 APP_PASSWORD，已安全鎖定。"
            login_message.color = "#B71C1C"
        card = ft.Container(
            content=ft.Column([
                ft.Text("量化交易燈號系統", size=24, weight=ft.FontWeight.BOLD),
                ft.Text("請先登入，才能查看或修改投資資料。", size=12),
                password_field,
                remember_box,
                login_button,
                login_message,
            ], spacing=12, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            width=360, padding=24, border_radius=16, bgcolor="#FFFFFF")
        page.add(ft.Column(
            [card], expand=True,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER))

    if not web_deployment:
        clear_page()
        _build_app(page, on_logout=None)
        return

    password_field = remember_box = login_message = None
    remembered = None
    if configured_password:
        try:
            remembered = await preferences.get(AUTH_STORAGE_KEY)
        except Exception:
            remembered = None
    expected = _auth_token(configured_password) if configured_password else ""
    if (isinstance(remembered, str) and expected
            and hmac.compare_digest(remembered, expected)):
        await unlock()
    else:
        show_login()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from core.market_cache_storage import configured
    if configured():
        import threading
        from core.market_startup import prepare_saved_market_data
        threading.Thread(target=prepare_saved_market_data, daemon=True,
                         name="market-cache-startup").start()
    ft.run(main)
