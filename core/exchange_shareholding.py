"""Official daily foreign and mainland investment holdings, in shares."""

from datetime import date as calendar_date
from functools import lru_cache
import time

import requests


_REPORTS = {
    "twse": (
        "https://www.twse.com.tw/rwd/zh/fund/MI_QFIIS",
        ("證券代號", "全體外資及陸資持有股數", "發行股數"),
    ),
    "tpex": (
        "https://www.tpex.org.tw/www/zh-tw/insti/qfii",
        ("代號", "僑外資及陸資持有股數(C)", "發行股數(A)"),
    ),
}


def _parse_report(market, date, payload):
    if payload.get("date") != date.replace("-", "") or str(payload.get("stat")).lower() != "ok":
        raise ValueError("報表尚未發布或日期不符")
    table = payload if market == "twse" else payload["tables"][0]
    if market == "tpex":
        day = calendar_date.fromisoformat(date)
        if table.get("date") != f"{day.year - 1911:03d}/{day.month:02d}/{day.day:02d}":
            raise ValueError("報表內的交易日期不符")
    fields = table["fields"]
    code_col, held_col, issued_col = (fields.index(field) for field in _REPORTS[market][1])
    holdings = {}
    seen = set()
    for row in table["data"]:
        symbol = row[code_col].strip()
        if symbol in seen:
            raise ValueError(f"{symbol} 在同一天的報表重複出現")
        seen.add(symbol)
        try:
            held = int(str(row[held_col]).replace(",", ""))
            issued = int(str(row[issued_col]).replace(",", ""))
        except (TypeError, ValueError):
            # An individual security can have a blank or unavailable share count.
            continue
        if 0 <= held <= issued and issued > 0:
            holdings[symbol] = (held, issued)
    if not holdings:
        raise ValueError("報表沒有有效外資持股股數")
    return holdings


@lru_cache(maxsize=128)
def _snapshot(market, date, time_bucket, timeout):
    url, _ = _REPORTS[market]
    if market == "twse":
        params = {"date": date.replace("-", ""), "selectType": "ALLBUT0999", "response": "json"}
    else:
        params = {"date": date.replace("-", "/"), "response": "json"}
    response = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"},
                            timeout=timeout())
    response.raise_for_status()
    return _parse_report(market, date, response.json())


def daily_holdings(market, date, timeout):
    """Share a dated all-market report across symbols in the same update."""
    try:
        return _snapshot(market, date, int(time.monotonic() // 300), timeout)
    except (requests.RequestException, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{market.upper()} {date} 外資持股報表無法使用：{exc}") from exc
