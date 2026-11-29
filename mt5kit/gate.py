# -*- coding: utf-8 -*-
r"""Acceptance gate for an MT5 EA from Strategy Tester reports.

  python -m mt5kit.gate --cont CONT.htm --periods P1.htm P2.htm P3.htm P4.htm P5.htm
                        [--bench bench_D1.csv] [--m1 m1.csv --spread 0.65] [--contract 100]
                        [--trials N --rho 0.5] [--declaration DECL.md] [--thresholds my.json] [--json out.json]

Three blocks, verdict PASS only if every scored row passes (exit code 0 = PASS):
  PRE   is the run trustworthy?   real ticks in every report; legs re-paired from deals sum to the report net;
                                  optional: the declaration file is older than every report (no peeking)
  A     performance               periods positive, CAGR, PF + bootstrap lower bound, equity DD in every run,
                                  win rate, trades, close days; optional: NW t(alpha) vs --bench, random-timing p and
                                  limit touch-fill haircut (need --m1)
  POST  overfitting               DSR >= threshold when --trials >= 10
Info rows (never fail): Monte Carlo DD95 and the lot factor that brings it to the DD target, consistency.

Default thresholds = "Rubric FX-QUANT v2" (aggressive: CAGR >= 100 %/yr).  Lower them with --thresholds for your own
standard, e.g. {"cagr_min": 0.25, "dd_max": 20}.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import report as rp, stats as st

DEFAULTS = dict(periods_pos_min=4, cagr_min=1.00, pf_min=1.30, pf_low_min=1.10, dd_max=25.0, wr_min=45.0,
                trades_min=80, close_days_min=60, t_alpha_min=2.0, dsr_min=0.90, random_p_max=0.05,
                touch_pf_min=1.20, mc_dd_target=20.0, boot_iters=5000, mc_iters=10000, block=10)


def cagr(net, deposit, start, end):
    days = max((dt.datetime.strptime(end, "%Y.%m.%d") - dt.datetime.strptime(start, "%Y.%m.%d")).days, 1)
    return -1.0 if net <= -deposit else ((deposit + net) / deposit) ** (365 / days) - 1     # -100 % = account wiped


def load_bars(path):
    b = pd.read_csv(path, sep=None, engine="python")                    # comma or tab (MT5 export)
    b.columns = [c.strip("<>").lower() for c in b.columns]
    if "date" in b.columns:                                             # MT5 export: <DATE> <TIME> columns
        b["time"] = b["date"].astype(str) + " " + (b["time"].astype(str) if "time" in b.columns else "")
    b["time"] = pd.to_datetime(b["time"].astype(str).str.replace(".", "-", regex=False))
    return b.sort_values("time").reset_index(drop=True)


def evaluate(cont, periods, th=None, bench=None, m1=None, spread=0.0, contract=100.0, trials=1, rho=0.5, declaration=None):
    th = {**DEFAULTS, **(th or {})}
    runs = {"CONT": cont, **{Path(p).stem: p for p in periods}}
    M = {k: rp.metrics(p) for k, p in runs.items()}
    c = M["CONT"]
    res = {"PRE": {}, "A": {}, "POST": {}, "INFO": {}}

    # ---- PRE
    bad = [k for k, m in M.items() if "100% real ticks" not in m["quality"]]
    res["PRE"]["real_ticks"] = (not bad, f"{len(M)} reports" + (f"; not 100% real ticks: {bad}" if bad else " all 100% real ticks"))
    L = rp.legs(cont, contract)
    res["PRE"]["deal_pairing"] = (abs(L.pnl.sum() - c["net"]) <= 1.0, f"re-paired legs {L.pnl.sum():.2f} vs report net {c['net']:.2f}")
    if declaration:
        d = Path(declaration)
        first = min(Path(p).stat().st_mtime for p in runs.values())
        ok = d.exists() and d.stat().st_mtime < first
        res["PRE"]["declared_first"] = (ok, f"{d.name} {'written before' if ok else 'NOT before'} the first report")

    # ---- A
    pos = sum(1 for k, m in M.items() if k != "CONT" and m["net"] > 0)
    res["A"]["periods"] = (pos >= th["periods_pos_min"], f"{pos}/{len(periods)} periods positive")
    g = cagr(c["net"], c["deposit"], c["start"], c["end"])
    res["A"]["cagr"] = (g >= th["cagr_min"], f"CAGR {g * 100:.1f} %/yr ({c['start']} - {c['end']})")
    cp = rp.closing_pnls(cont)
    x = np.array([p for _, p, _ in cp])
    pfs, _ = st.pf_wr_ci(x, th["boot_iters"], th["block"])
    lo = float(np.percentile(pfs, 5))
    res["A"]["pf"] = (c["pf"] >= th["pf_min"] and lo >= th["pf_low_min"], f"PF {c['pf']:.2f}, 90 % lower bound {lo:.2f}")
    dds = {k: m["dd_rel_pct"] for k, m in M.items()}
    res["A"]["equity_dd"] = (all(v <= th["dd_max"] for v in dds.values()), "DD " + ", ".join(f"{k} {v:.1f}%" for k, v in dds.items()))
    wr = float((x > 0).mean() * 100) if len(x) else 0.0
    res["A"]["win_rate"] = (wr >= th["wr_min"], f"WR {wr:.1f} % (closing deals)")
    res["A"]["trades"] = (c["trades"] >= th["trades_min"], f"{int(c['trades'])} trades")
    days = len({t[:10] for t, _, _ in cp})
    res["A"]["close_days"] = (days >= th["close_days_min"], f"{days} distinct closing days")
    daily = rp.daily(cont)
    if bench is not None:
        cl = bench.close.values
        bd = dict(zip([t.date() for t in bench.time[1:]], cl[1:] / cl[:-1] - 1))
        a = st.nw_alpha(daily, bd)
        res["A"]["alpha"] = (not a["insufficient"] and a["t_alpha"] >= th["t_alpha_min"],
                             f"NW t(alpha) {a['t_alpha']:.2f}, beta {a.get('beta', float('nan')):.2f}, n {a['n']}")
    if m1 is not None:
        r = st.random_timing_null(L, m1, spread, contract)
        res["A"]["random_timing"] = (r["p"] < th["random_p_max"],
                                     f"EA net {r['ea_net']:+.0f} vs random P95 {r['null_p95']:+.0f}, p {r['p']:.3f}"
                                     + (" (basket EA: approximate)" if r["basket"] else ""))
        h = st.limit_touch_haircut(L, m1, spread, min_pf=th["touch_pf_min"])
        res["A"]["touch_fill"] = (h["ok"], h.get("msg") or f"{h['dropped_winners']} touched limit winners dropped: PF {h['pf_before']:.2f} -> {h['pf_after']:.2f}")

    # ---- POST
    if trials >= 10:
        d = st.deflated_sharpe(list(daily.values()), trials, rho)
        res["POST"]["dsr"] = (d["dsr"] >= th["dsr_min"], f"DSR {d['dsr']:.3f} (N {trials}, rho {rho}, Sharpe {d['sharpe_ann']:.2f})")
    else:
        res["POST"]["dsr"] = (True, f"N {trials} < 10: DSR not required (pass --trials = every config you tried)")

    # ---- INFO
    mc = st.mc_drawdown(x, [b for _, _, b in cp], c["deposit"], th["mc_iters"], th["block"])
    k = min(1.0, th["mc_dd_target"] / mc["p95"]) if mc.get("p95") else 1.0
    res["INFO"]["mc_dd95"] = (True, f"MC DD95 {mc.get('p95', float('nan')):.1f} % ({mc.get('mode')}) -> lot x{k:.2f} for {th['mc_dd_target']:.0f} %")
    if daily:
        cs = st.consistency(daily)
        res["INFO"]["consistency"] = (True, f"days+ {cs['days_pos']} %, weeks+ {cs['weeks_pos']} %, months+ {cs['months_pos']} %, losing-day streak {cs['loss_day_streak']}")

    scored = [v[0] for b in ("PRE", "A", "POST") for v in res[b].values()]
    pre_ok = all(v[0] for v in res["PRE"].values())
    res["verdict"] = "PASS" if all(scored) else ("FAIL PRE (run not trustworthy)" if not pre_ok else
                                                 "FAIL A" if not all(v[0] for v in res["A"].values()) else "FAIL POST")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cont", required=True, help="continuous-period report .htm")
    ap.add_argument("--periods", nargs="*", default=[], help="sub-period reports .htm")
    ap.add_argument("--bench", help="benchmark D1 bars CSV (time,close or MT5 export) for the alpha test")
    ap.add_argument("--m1", help="M1 bars CSV of the tested symbol (tester time) for random-timing / touch-fill")
    ap.add_argument("--spread", type=float, default=0.0, help="typical spread in price units (for --m1 tests)")
    ap.add_argument("--contract", type=float, default=100.0, help="contract size (XAUUSD 100, EURUSD 100000, BTC 1)")
    ap.add_argument("--trials", type=int, default=1, help="number of configurations tried for this idea")
    ap.add_argument("--rho", type=float, default=0.5, help="average correlation between the tried configurations")
    ap.add_argument("--declaration", help="file describing the candidate, written BEFORE the runs")
    ap.add_argument("--thresholds", help="JSON overriding DEFAULTS")
    ap.add_argument("--json", help="write the result here")
    a = ap.parse_args(argv)
    th = json.loads(Path(a.thresholds).read_text(encoding="utf-8")) if a.thresholds else None
    res = evaluate(a.cont, a.periods, th, load_bars(a.bench) if a.bench else None, load_bars(a.m1) if a.m1 else None,
                   a.spread, a.contract, a.trials, a.rho, a.declaration)
    for b in ("PRE", "A", "POST", "INFO"):
        for k, (ok, msg) in res[b].items():
            print(f"{b:5} {k:15} {'info' if b == 'INFO' else 'PASS' if ok else 'FAIL'}  {msg}")
    print(f"VERDICT: {res['verdict']}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
