# -*- coding: utf-8 -*-
"""Example strategy for mt5kit.ticksim: H1 EMA 20/50 cross, stop 1.5 x ATR(14), break-even at +1R, 1 % risk.
It is a teaching example, NOT a profitable system.

  python examples/ema_cross_sim.py                       # synthetic ticks, runs anywhere
  python examples/ema_cross_sim.py ticks.csv 2025-03-01 2025-09-01   # your ticks: time,bid,ask (server time)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mt5kit.ticksim import Simulator, Strategy, Symbol, Ticks, resample, xau_session


class EmaCross(Strategy):
    def __init__(self, fast=20, slow=50, atr_n=14, sl_atr=1.5, risk=1.0, be_r=1.0):
        self.fast, self.slow, self.atr_n, self.sl_atr, self.risk, self.be_r = fast, slow, atr_n, sl_atr, risk, be_r

    def prepare(self, m1):
        h = resample(m1, "1h")
        f, s = h.close.ewm(span=self.fast, adjust=False).mean(), h.close.ewm(span=self.slow, adjust=False).mean()
        tr = pd.concat([h.high - h.low, (h.high - h.close.shift()).abs(), (h.low - h.close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(self.atr_n).mean()
        sig = np.sign(f - s).diff().fillna(0).clip(-1, 1)          # +1 cross up, -1 cross down, on the bar's close
        # each minute sees the last CLOSED H1 bar; act only on the first minute of a new H1 bar
        bar = h.index.get_indexer(m1.index.floor("1h"))
        self.new_bar = np.r_[True, bar[1:] != bar[:-1]]
        prev = np.clip(bar - 1, 0, None)
        self.sig = np.where(bar > 0, sig.to_numpy()[prev], 0)
        self.atr = np.nan_to_num(np.where(bar > 0, atr.to_numpy()[prev], 0))

    def on_minute(self, j, sim):
        p = sim.pos
        if p is not None and self.be_r and p.sl:                   # break-even once price is +1R away
            r = abs(p.entry - p.sl) if p.sl != p.entry else 0
            gain = (sim.bid - p.entry) if p.side == 1 else (p.entry - sim.ask)
            if r and gain >= self.be_r * r:
                sim.modify(sl=p.entry)
        if not self.new_bar[j] or self.atr[j] <= 0 or self.sig[j] == 0:
            return
        if p is not None and p.side != self.sig[j]:
            sim.close()                                            # opposite cross: exit
        if sim.pos is None:
            dist = self.sl_atr * self.atr[j]
            lots = sim.lots_for_risk(self.risk, dist)
            if self.sig[j] > 0:
                sim.buy(lots, sl=sim.ask - dist)
            else:
                sim.sell(lots, sl=sim.bid + dist)


def synthetic_ticks(days=120, seed=7):
    """Random-walk gold-like ticks, ~1 tick / 5 s, spread 0.20, weekends removed."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-03-03", periods=days * 24 * 720, freq="5s")
    t = t[t.day_of_week < 5]
    bid = 2900 + np.cumsum(rng.normal(0, 0.06, len(t)))
    return Ticks(t.values.astype("datetime64[ms]").astype(np.int64), bid.round(3), (bid + 0.20).round(3))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ticks, start, end = Ticks.from_csv(sys.argv[1]), sys.argv[2], sys.argv[3]
    else:
        ticks, start, end = synthetic_ticks(), "2025-03-10", "2025-06-30"
    sym = Symbol(contract=100, digits=3, swap_long=-40, swap_short=20, session=xau_session)
    r = Simulator(ticks, sym).run(EmaCross(), start, end)
    print(f"net {r['net']:+.2f}  PF {r['pf']:.2f}  eqDD {r['dd_rel_pct']:.2f} %  trades {r['trades']}  win {r['win_pct']:.1f} %")
    print(r["log"].tail(5).to_string())
