# -*- coding: utf-8 -*-
"""Self-check, no data needed:  python tests/test_kit.py   (or: python -m pytest tests)"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mt5kit import gate, report as rp, runner, stats as st, ticksim as ts


# ------------------------------------------------------------------ a fake MT5 report (same table layout)
def fake_report(path, trades, deposit=10000.0, start="2025.03.01", end="2025.09.01", contract=100.0, quality="100% real ticks"):
    """trades: list of (t_in, t_out, side 'buy'/'sell', lots, px_in, px_out).  Writes a UTF-16 report like MT5."""
    td = lambda *c: "<tr>" + "".join(f"<td>{x}</td>" for x in c) + "</tr>"
    bal, rows, orders, net, gp, gl = deposit, [td(start + " 00:00:00", 1, "", "balance", "", "", "", "", "0.00", "0.00", f"{deposit:.2f}", f"{deposit:.2f}", "")], [], 0, 0, 0
    for n, (ti, to, side, lots, pi, po) in enumerate(trades):
        sg = 1 if side == "buy" else -1
        pr = round((po - pi) * sg * lots * contract, 2)
        orders.append(td(ti, 2 * n + 2, "X", side, lots, pi, 0, 0, ti, "filled", ""))
        rows.append(td(ti, 2 * n + 2, "X", side, "in", lots, pi, 2 * n + 2, "0.00", "0.00", "0.00", f"{bal:.2f}", ""))
        bal += pr; net += pr; gp += max(pr, 0); gl += min(pr, 0)
        rows.append(td(to, 2 * n + 3, "X", "sell" if side == "buy" else "buy", "out", lots, po, 2 * n + 3, "0.00", "0.00", f"{pr:.2f}", f"{bal:.2f}", ""))
    s = lambda k, v: f"<tr><td>{k}:</td><td><b>{v}</b></td></tr>"
    pf = gp / -gl if gl else 99
    body = (s("Period", f"H1 ({start} - {end})") + s("Initial Deposit", f"{deposit:.2f}") + s("History Quality", quality)
            + s("Total Net Profit", f"{net:.2f}") + s("Profit Factor", f"{pf:.2f}") + s("Equity Drawdown Relative", "10.00% (1000.00)")
            + s("Total Trades", len(trades)) + "<b>>Orders<</b>" + "".join(orders)
            + "<b>>Deals<</b>" + "".join(rows))
    Path(path).write_bytes(b"\xff\xfe" + f"<html><table>{body}</table></html>".encode("utf-16-le"))
    return net


def test_report_and_gate():
    rng = np.random.default_rng(1)
    d = Path(tempfile.mkdtemp())
    days = pd.bdate_range("2025-03-03", "2025-08-29")
    tr = []
    for i, day in enumerate(days):
        win = rng.random() < 0.6
        tr.append((f"{day:%Y.%m.%d} 10:00:00", f"{day:%Y.%m.%d} 15:00:00", "buy" if i % 2 else "sell", 0.5,
                   2000.0, 2000.0 + (8.0 if win else -5.0) * (1 if i % 2 else -1)))
    net = fake_report(d / "CONT.htm", tr)
    m = rp.metrics(d / "CONT.htm")
    assert abs(m["net"] - net) < 0.01 and m["deposit"] == 10000 and m["start"] == "2025.03.01" and m["quality"] == "100% real ticks"
    L = rp.legs(d / "CONT.htm")
    assert len(L) == len(tr) and abs(L.pnl.sum() - net) < 0.01 and (L.match_err == 0).all()
    assert len(rp.daily(d / "CONT.htm")) > 100
    periods = []
    for k in range(5):
        periods.append(d / f"P{k + 1}.htm")
        fake_report(periods[-1], tr[k * 25:(k + 1) * 25])
    res = gate.evaluate(d / "CONT.htm", periods)
    assert res["PRE"]["real_ticks"][0] and res["PRE"]["deal_pairing"][0], res["PRE"]
    assert res["A"]["periods"][0] and res["A"]["trades"][0] and res["A"]["win_rate"][0], res["A"]
    # a run on bar data must fail PRE
    fake_report(d / "BAD.htm", tr, quality="n/a")
    assert gate.evaluate(d / "BAD.htm", periods)["verdict"].startswith("FAIL PRE")


def test_profit_matched_pairing():
    # two buys open, the SECOND closes first: FIFO would swap the P&L, profit matching must not
    rows = [["2025.03.03 10:00:00", "2", "X", "buy", "in", "1", "2000", "2", "0", "0", "0", "10000", "a"],
            ["2025.03.03 11:00:00", "3", "X", "buy", "in", "1", "2010", "3", "0", "0", "0", "10000", "b"],
            ["2025.03.03 12:00:00", "4", "X", "sell", "out", "1", "2020", "4", "0", "0", "1000", "11000", ""],
            ["2025.03.03 13:00:00", "5", "X", "sell", "out", "1", "2005", "5", "0", "0", "500", "11500", ""]]
    L = rp.legs_from_deals(rows)
    assert list(L.px_in) == [2010.0, 2000.0] and list(L.pnl) == [1000.0, 500.0], L


def test_stats():
    rng = np.random.default_rng(3)
    r = rng.normal(0.002, 0.01, 400)
    assert st.deflated_sharpe(r, 1)["dsr"] > st.deflated_sharpe(r, 500)["dsr"]           # more trials -> less sure
    days = pd.bdate_range("2024-01-01", periods=500).date
    x = rng.normal(0.0005, 0.01, 500)
    a = st.nw_alpha(dict(zip(days, 2 * x + rng.normal(0, 0.004, 500))), dict(zip(days, x)))
    assert abs(a["beta"] - 2) < 0.15 and abs(a["t_alpha"]) < 2.5, a                       # leveraged beta, no alpha
    m = st.mc_drawdown(rng.normal(10, 100, 300))
    assert 0 < m["p50"] < m["p95"] < m["p99"]
    # random timing: trades with foresight must beat the null, coin flips must not
    n = 20000
    px = 2000 + np.cumsum(rng.normal(0, 0.5, n))
    t = pd.date_range("2025-03-03", periods=n, freq="min")
    bars = pd.DataFrame(dict(time=t, open=px, high=px + 0.3, low=px - 0.3, close=px))
    s0 = np.arange(100, n - 100, 150)
    mk = lambda sg: pd.DataFrame(dict(entry=t[s0], exit=t[s0 + 30], sign=sg, lots=0.1, pnl=(sg * (px[s0 + 30] - px[s0]) - 0.3) * 10))
    assert st.random_timing_null(mk(np.sign(px[s0 + 30] - px[s0])), bars, 0.3, 100, 300)["ok"]
    assert not st.random_timing_null(mk(rng.choice([-1, 1], len(s0))), bars, 0.3, 100, 300)["ok"]


def test_ticksim_mt5_rules():
    t = lambda s: pd.Timestamp(s).value // 1_000_000
    # Tue 2025-03-04 .. Thu 2025-03-06; bid path with a gap through the stop on Thursday
    ms = np.array([t("2025-03-04 10:00:00"), t("2025-03-04 10:00:30"), t("2025-03-04 22:59:00"), t("2025-03-04 23:30:00"),
                   t("2025-03-05 10:00:00"), t("2025-03-06 10:00:00"), t("2025-03-06 10:00:10"), t("2025-03-06 11:00:00")])
    bid = np.array([2000.0, 2001.0, 2000.0, 1980.0, 1999.0, 1998.0, 1990.0, 2005.0])
    sym = ts.Symbol(contract=100, swap_long=-40, swap_short=20, session=ts.xau_session)

    class BuyOnce(ts.Strategy):
        def on_minute(self, j, sim):
            if j == 0:
                sim.buy(0.10, sl=sim.ask - 5.0)

    sim = ts.Simulator(ts.Ticks(ms, bid, bid + 0.2), sym)
    r = sim.run(BuyOnce(), "2025-03-04", "2025-03-07")
    tr = r["log"].iloc[0]
    assert abs(tr.p_in - 2000.2) < 1e-9                                  # buy fills at the ask of the first tick
    # 23:30 tick (1980) is outside the session -> no fill; the stop fills on Thursday's gap tick at 1990, not at 1995.2
    assert tr.p_out == 1990.0 and tr.reason == "sl", tr
    # nights Tue->Wed (x1) and Wed->Thu (x3, Wednesday rollover): -40 * 0.1 * 4 = -16
    assert abs(tr.swap + 16.0) < 1e-9, tr.swap
    assert abs(r["net"] - ((1990.0 - 2000.2) * 10 - 16)) < 1e-6
    assert r["dd_rel_pct"] > 2.0                                          # the out-of-session 1980 tick counts for DD
    # ToDate exclusive: ending on 2025-03-06 never sees Thursday -> closed at the last tick (Wed) as end of test
    r2 = ts.Simulator(ts.Ticks(ms, bid, bid + 0.2), sym).run(BuyOnce(), "2025-03-04", "2025-03-06")
    assert r2["log"].iloc[0].reason == "end of test" and r2["log"].iloc[0].p_out == 1999.0


def test_runner_files():
    d = Path(tempfile.mkdtemp())
    (d / "a.set").write_bytes(b"\xff\xfe" + "Risk=1.0||0.5||0.1||2||N\r\nMagic=7\r\n".encode("utf-16-le"))
    assert runner.read_set(d / "a.set", {"Risk": "2.0", "New": "1"}) == ["Risk=2.0||0.5||0.1||2||N", "Magic=7", "New=1"]
    cfg = runner.load_config(Path(__file__).resolve().parents[1] / "examples" / "config.example.json")
    ini = runner.write_ini(cfg, d, r"mt5kit\X.ex5", "mt5kit_X.set", "X_P1", cfg["periods"]["P1"]).read_bytes()
    txt = ini[2:].decode("utf-16-le")
    assert ini[:2] == b"\xff\xfe" and "Model = 4" in txt and "ShutdownTerminal = 1" in txt and "Login" not in txt, txt


if __name__ == "__main__":
    for f in [test_report_and_gate, test_profit_matched_pairing, test_stats, test_ticksim_mt5_rules, test_runner_files]:
        f()
        print("PASS", f.__name__)
