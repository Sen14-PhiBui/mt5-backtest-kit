# -*- coding: utf-8 -*-
"""Read a MetaTrader 5 Strategy Tester report (.htm, UTF-16 or UTF-8).

  summary(path)  -> {"Total Net Profit": "1 234.56", "Profit Factor": "1.52", ...}  (raw strings, as in the report)
  metrics(path)  -> {"net", "pf", "dd_rel_pct", "trades", "deposit", "from", "to", "quality"}  (numbers)
  deals(path)    -> list of 13-column rows of the Deals table
  orders(path)   -> {order id: (sl, tp)} at order time
  legs(path)     -> DataFrame, one row per closed position piece (profit-matched pairing, see legs_from_deals)
  daily(path)    -> {date: return}, Mon-Fri, return = day's closed P&L / previous close balance
"""
import datetime as dt
import html
import re
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd


def _text(path):
    raw = Path(path).read_bytes()
    return raw.decode("utf-16", "ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "ignore")


def num(s):
    """'10 000.00' / '-1 690.41' / '37.45% (3 746.36)' -> float of the first number, nan if none."""
    m = re.search(r"-?[\d ]*\d\.?\d*", (s or "").replace("\xa0", " "))
    return float(m.group().replace(" ", "")) if m else float("nan")


def _rows(t, start, stop, min_cols):
    seg = t[start:stop] if stop > 0 else t[start:]
    out = []
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", seg, re.S):
        c = [html.unescape(re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
        if len(c) >= min_cols and re.match(r"\d{4}\.\d\d\.\d\d", c[0]):
            out.append(c)
    return out


def summary(path):
    t = _text(path)
    t = t[: t.find(">Orders<")] if ">Orders<" in t else t
    cells = [c for c in (html.unescape(re.sub(r"<[^>]+>", "", x)).strip() for x in re.split(r"</td>", t)) if c]
    m = {}
    for i, c in enumerate(cells[:-1]):
        if c.endswith(":") and len(c) < 60 and c != "Inputs:":
            m.setdefault(c[:-1], cells[i + 1])
    return m


def metrics(path):
    s = summary(path)
    per = re.findall(r"\d{4}\.\d\d\.\d\d", s.get("Period", ""))
    return dict(net=num(s.get("Total Net Profit")), pf=num(s.get("Profit Factor")),
                dd_rel_pct=num(s.get("Equity Drawdown Relative")), trades=num(s.get("Total Trades")),
                deposit=num(s.get("Initial Deposit")), quality=s.get("History Quality", ""),
                start=per[0] if per else None, end=per[1] if len(per) > 1 else None)


def deals(path):
    t = _text(path)
    return [c for c in _rows(t, t.find(">Deals<"), -1, 13)]


def orders(path):
    t = _text(path)
    return {c[1]: (num(c[6]), num(c[7])) for c in _rows(t, t.find(">Orders<"), t.find(">Deals<"), 10)}


def order_types(path):
    t = _text(path)
    return {c[1]: c[3] for c in _rows(t, t.find(">Orders<"), t.find(">Deals<"), 10)}


def legs_from_deals(rows, orders=None, contract=100.0):
    """Pair each OUT deal with the open position it closed.
    Reports carry no position id, but an out deal's Profit equals (px_out - px_in) * vol * contract * side, so pick the
    open position (same side, remaining >= vol) whose implied profit is closest; FIFO only if none fits.
    Plain FIFO mis-assigns P&L when an EA runs several positions that close out of order.
    pnl = out deal profit + commission + swap (split by lots) + the entry deal's costs.  match_err = |implied - profit|."""
    orders = orders or {}
    book = {"buy": deque(), "sell": deque()}
    out = []
    for c in rows:
        typ, dirn = c[3], c[4]
        if typ not in ("buy", "sell"):
            continue
        ts, vol, px = pd.Timestamp(c[0].replace(".", "-")), num(c[5]), num(c[6])
        cost = np.nansum([num(c[8]), num(c[9])])
        pnl = np.nansum([cost, num(c[10])])
        if dirn == "in":
            sl, tp = orders.get(c[7], (np.nan, np.nan))
            book[typ].append([ts, vol, px, sl, tp, c[12], cost / vol if vol else 0.0, c[7]])
        elif dirn in ("out", "in/out", "out by"):
            side = "sell" if typ == "buy" else "buy"
            q, left, sg = book[side], vol, 1 if side == "buy" else -1
            fit = [(abs(sg * (px - e[2]) * vol * contract - num(c[10])), k) for k, e in enumerate(q) if e[1] >= vol - 1e-9]
            err, i = min(fit) if fit else (np.nan, 0)
            while left > 1e-9 and q:
                e = q[i]
                take = min(left, e[1])
                out.append((e[0], ts, sg, take, e[2], px, e[3], e[4], e[5], e[7], pnl * take / vol + e[6] * take, round(err, 2)))
                e[1] -= take
                left -= take
                if e[1] <= 1e-9:
                    del q[i]
                i, err = 0, np.nan            # remainder without a single fit: FIFO
    L = pd.DataFrame(out, columns=["entry", "exit", "sign", "lots", "px_in", "px_out", "sl_in", "tp_in", "comment_in",
                                   "order_in", "pnl", "match_err"])
    L["sl_in"] = L["sl_in"].where(L["sl_in"] > 0)
    L["tp_in"] = L["tp_in"].where(L["tp_in"] > 0)
    return L


def legs(path, contract=100.0):
    """legs_from_deals + the entry order type ('buy', 'buy limit', ...) in column otype."""
    L = legs_from_deals(deals(path), orders(path), contract)
    ot = order_types(path)
    L["otype"] = L.order_in.map(ot).fillna("")
    return L


def _bdays(d0, d1):
    return [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1) if (d0 + dt.timedelta(i)).weekday() < 5]


def daily(path):
    """{date: return} over Mon-Fri; return = closed P&L of the day / balance at the previous day's close."""
    pnl, bal = {}, {}
    for c in deals(path):
        day = dt.datetime.strptime(c[0][:10], "%Y.%m.%d").date()
        bal[day] = num(c[11])
        if c[3] != "balance":
            pnl[day] = pnl.get(day, 0.0) + np.nansum([num(c[8]), num(c[9]), num(c[10])])
    if not bal:
        return {}
    days = sorted(bal)
    out, k = {}, 0
    for d in _bdays(days[0] + dt.timedelta(1), days[-1]):
        while k + 1 < len(days) and days[k + 1] < d:
            k += 1
        base = bal[days[k]]
        if base > 0:
            out[d] = pnl.get(d, 0.0) / base
    return out


def closing_pnls(path):
    """[(close time, pnl incl. commission+swap, balance before)] for every closing deal."""
    out = []
    for c in deals(path):
        if c[4] in ("out", "in/out", "out by"):
            p = float(np.nansum([num(c[8]), num(c[9]), num(c[10])]))
            out.append((c[0], p, num(c[11]) - p))
    return out
