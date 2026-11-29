# -*- coding: utf-8 -*-
"""Tick-level simulator that follows the MT5 Strategy Tester's rules ("Every tick based on real ticks"), for fast
parameter scans in Python.  Confirm the final candidate in MT5 anyway, and check parity on one report first.

MT5 behaviours reproduced (each was matched trade-by-trade against MT5 reports on XAUUSD real ticks):
  1. bars are built from BID ticks; the EA decides on the first tick of a new bar using closed bars
  2. on every tick the tester checks SL/TP BEFORE OnTick; a stop fills at the price of the tick that crossed it
     (bid for a buy, ask for a sell) -> real slippage through gaps
  3. outside the symbol's trading session stops do not fill and orders are rejected, but the EA's "new bar" moment
     is still consumed (the signal of that bar is lost)
  4. swap is charged per lot at each daily rollover the position is held, triple on one weekday (Wednesday by default)
  5. ToDate is exclusive (the test stops at 00:00 of ToDate); a position still open closes at the last tick
  6. drawdown = MT5 "Equity Drawdown Relative": max over ticks of (peak equity - equity) / peak equity

Write a strategy:

    class MyEA(Strategy):
        def prepare(self, m1):              # m1: bid OHLC per minute (DataFrame, index = minute open time)
            ...                             # precompute signals with pandas, store arrays indexed by minute
        def on_minute(self, j, sim):        # first tick of minute j, inside the session, after stop checks
            if sim.pos is None and self.signal[j] == 1:
                sim.buy(sim.lots_for_risk(1.0, 5.0), sl=sim.ask - 5.0)

    res = Simulator(ticks, Symbol(contract=100, swap_long=-40, swap_short=20)).run(MyEA(), "2025-03-01", "2025-06-01")

ponytail: the EA acts on the first tick of each minute only (enough for bar-based EAs).  A tick-scalper needs a
per-tick callback; add it by calling the strategy inside the tick loop of Simulator._minute.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd


@dataclass
class Symbol:
    contract: float = 100.0                 # units per lot (XAUUSD 100 oz, EURUSD 100 000, BTCUSD 1)
    digits: int = 3                         # price rounding for SL/TP
    lot_step: float = 0.01
    min_lot: float = 0.01
    swap_long: float = 0.0                  # account currency per lot per night
    swap_short: float = 0.0
    triple_swap_weekday: int = 2            # 0 = Monday ... 2 = Wednesday
    commission_per_lot: float = 0.0         # per lot per deal (charged on entry and on exit)
    session: Optional[Callable] = None      # f(minute_of_day ndarray, weekday ndarray) -> bool ndarray; None = 24/5


def xau_session(mod, wd):
    """Example: a broker's XAUUSD hours, Mon 00:01-23:00, Tue-Fri 00:00-23:00 (server time)."""
    return (mod < 23 * 60) & ~((wd == 0) & (mod < 1))


@dataclass
class Ticks:
    ms: np.ndarray                          # int64 epoch milliseconds, server time, sorted
    bid: np.ndarray
    ask: np.ndarray

    @classmethod
    def from_csv(cls, path, time_col=0, bid_col=1, ask_col=2):
        """CSV with time,bid,ask (time parseable by pandas, e.g. 2025.03.03 01:00:00.123)."""
        d = pd.read_csv(path, sep=None, engine="python", usecols=[time_col, bid_col, ask_col])
        t = pd.to_datetime(d.iloc[:, 0].astype(str).str.replace(".", "-", n=2, regex=False))
        o = np.argsort(t.values, kind="stable")
        return cls((t.values.astype("datetime64[ms]").astype(np.int64))[o], d.iloc[:, 1].to_numpy(float)[o], d.iloc[:, 2].to_numpy(float)[o])

    def m1(self):
        """Bid OHLC per minute (only minutes with ticks, like MT5) + tick index range [i0, i1)."""
        key = self.ms // 60000
        st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        en = np.r_[st[1:], len(self.ms)]
        b = self.bid
        df = pd.DataFrame({"open": b[st], "high": np.maximum.reduceat(b, st), "low": np.minimum.reduceat(b, st),
                           "close": b[en - 1], "i0": st, "i1": en}, index=pd.to_datetime(key[st] * 60000, unit="ms"))
        df.index.name = "time"
        return df


def resample(m1, tf):
    """Bid bars of timeframe tf ('15min', '1h', '4h', '1D'), left-labelled, only bars that have ticks."""
    return m1.resample(tf, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


@dataclass
class Position:
    side: int                               # +1 buy, -1 sell
    lots: float
    entry: float
    sl: float = 0.0
    tp: float = 0.0
    t_in: int = 0                           # ms
    swap: float = 0.0
    comm: float = 0.0


class Strategy:
    def prepare(self, m1):
        pass

    def on_minute(self, j, sim):
        pass


@dataclass
class Simulator:
    ticks: Ticks
    sym: Symbol = field(default_factory=Symbol)

    def __post_init__(self):
        self.M = self.ticks.m1()
        idx = self.M.index
        self.day = idx.values.astype("datetime64[D]").astype(np.int64)        # unit-safe (pandas 2 may use ms)
        self.wd = idx.day_of_week.to_numpy()
        mod = (idx.hour * 60 + idx.minute).to_numpy()
        self.sess = self.sym.session(mod, self.wd) if self.sym.session else self.wd < 5

    # ---------------------------------------------------------------- state + orders (called by the strategy)
    @property
    def equity(self):
        p = self.pos
        if p is None:
            return self.balance
        return self.balance + ((self.bid if p.side == 1 else self.ask) - p.entry) * p.side * p.lots * self.sym.contract

    def lots_for_risk(self, risk_pct, sl_dist):
        """Lots so that hitting a stop sl_dist away loses risk_pct % of equity (rounded down to lot_step)."""
        s = self.sym
        lt = np.floor(self.equity * risk_pct / 100 / (sl_dist * s.contract) / s.lot_step + 1e-9) * s.lot_step
        return round(lt, 8) if lt >= s.min_lot else 0.0

    def buy(self, lots, sl=0.0, tp=0.0):
        return self._open(1, lots, sl, tp)

    def sell(self, lots, sl=0.0, tp=0.0):
        return self._open(-1, lots, sl, tp)

    def _open(self, side, lots, sl, tp):
        if self.pos is not None or lots < self.sym.min_lot:
            return False
        r = self.sym.digits
        c = self.sym.commission_per_lot * lots
        self.balance -= c
        self.pos = Position(side, lots, self.ask if side == 1 else self.bid, round(sl, r) if sl else 0.0,
                            round(tp, r) if tp else 0.0, int(self.now), comm=c)
        return True

    def modify(self, sl=None, tp=None):
        r = self.sym.digits
        if self.pos is not None:
            if sl is not None:
                self.pos.sl = round(sl, r)
            if tp is not None:
                self.pos.tp = round(tp, r)

    def close(self, reason="ea"):
        if self.pos is not None:
            self._close(self.bid if self.pos.side == 1 else self.ask, self.now, reason)

    # ---------------------------------------------------------------- engine
    def _close(self, px, ms, reason):
        p, s = self.pos, self.sym
        c = s.commission_per_lot * p.lots
        prof = (px - p.entry) * p.side * p.lots * s.contract
        self.balance += prof - c
        self.trades.append(dict(t_in=p.t_in, t_out=int(ms), side=p.side, lots=p.lots, p_in=p.entry, p_out=px,
                                profit=prof, swap=p.swap, commission=p.comm + c, net=prof + p.swap - p.comm - c, reason=reason))
        self.pos = None

    def _equity_path(self, k0, k1):
        p = self.pos
        if p is None:
            return np.full(k1 - k0, self.balance)
        px = self.ticks.bid[k0:k1] if p.side == 1 else self.ticks.ask[k0:k1]
        return self.balance + (px - p.entry) * p.side * p.lots * self.sym.contract

    def _track_dd(self, eq):
        if len(eq):
            pk = np.maximum.accumulate(np.r_[self.peak, eq])[1:]
            self.max_dd = max(self.max_dd, float(np.max((pk - eq) / pk)))
            self.peak = float(pk[-1])

    def _stop_scan(self, k0, k1):
        """First tick in [k0, k1) where the open position's SL/TP fills -> (tick index, price, reason) or None."""
        p, T = self.pos, self.ticks
        if p.side == 1:
            b = T.bid[k0:k1]
            hit = (b <= p.sl) if p.sl else np.zeros(len(b), bool)
            if p.tp:
                hit |= b >= p.tp
            px = b
        else:
            a = T.ask[k0:k1]
            hit = (a >= p.sl) if p.sl else np.zeros(len(a), bool)
            if p.tp:
                hit |= a <= p.tp
            px = a
        i = np.flatnonzero(hit)
        if not len(i):
            return None
        k = int(i[0])
        is_sl = p.sl and (px[k] <= p.sl if p.side == 1 else px[k] >= p.sl)
        return k0 + k, float(px[k]), "sl" if is_sl else "tp"

    def _segment(self, k0, k1, in_session):
        """Advance ticks [k0, k1): equity/DD per tick, stops fill at the crossing tick (in session only)."""
        if self.pos is not None and in_session:
            h = self._stop_scan(k0, k1)
            if h:
                k, px, why = h
                self._track_dd(self._equity_path(k0, k))
                self._close(px, self.ticks.ms[k], why)
                self._track_dd(np.array([self.balance]))
                k0 = k + 1
        self._track_dd(self._equity_path(k0, k1))

    def _rollover(self, j):
        if self.pos is None or j == 0:
            return
        d, wd = self.day[j - 1], self.wd[j - 1]
        while d < self.day[j]:
            if wd < 5:
                s = self.sym
                sw = (s.swap_long if self.pos.side == 1 else s.swap_short) * self.pos.lots * (3 if wd == s.triple_swap_weekday else 1)
                self.pos.swap += sw
                self.balance += sw
            d += 1
            wd = (wd + 1) % 7

    def run(self, strategy, start, end, deposit=10000.0):
        """start inclusive, end exclusive (as MT5 ToDate)."""
        M, T = self.M, self.ticks
        strategy.prepare(M)
        j0, j1 = M.index.searchsorted(pd.Timestamp(start)), M.index.searchsorted(pd.Timestamp(end))
        i0, i1 = M.i0.to_numpy(), M.i1.to_numpy()
        self.balance = self.peak = float(deposit)
        self.max_dd, self.pos, self.trades = 0.0, None, []
        for j in range(j0, j1):
            if j > j0 and self.day[j] != self.day[j - 1]:
                self._rollover(j)
            k = i0[j]
            self.now, self.bid, self.ask = T.ms[k], T.bid[k], T.ask[k]
            self._segment(k, k + 1, self.sess[j])          # tester: stops before OnTick
            if self.sess[j]:
                strategy.on_minute(j, self)
            self._segment(k + 1, i1[j], self.sess[j])
        if self.pos is not None and j1 > j0:               # end of test
            k = i1[j1 - 1] - 1
            self.now, self.bid, self.ask = T.ms[k], T.bid[k], T.ask[k]
            self.close("end of test")
        tr = pd.DataFrame(self.trades)
        if len(tr):
            tr["t_in"], tr["t_out"] = pd.to_datetime(tr.t_in, unit="ms"), pd.to_datetime(tr.t_out, unit="ms")
        x = tr.net.to_numpy() if len(tr) else np.array([])
        gl = -x[x < 0].sum()
        return dict(net=self.balance - deposit, dd_rel_pct=self.max_dd * 100, trades=len(x),
                    pf=float(x[x > 0].sum() / gl) if gl > 0 else float("inf"),
                    win_pct=float((x > 0).mean() * 100) if len(x) else 0.0, log=tr)
