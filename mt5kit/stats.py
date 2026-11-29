# -*- coding: utf-8 -*-
"""Statistics used by the gate.  Inputs are plain numpy arrays / dicts, so they work on any P&L source.

  pf(x)                               profit factor
  block_bootstrap_idx(n, k, block)    stationary block bootstrap indices (Politis-Romano), keeps loss streaks together
  pf_wr_ci(x)                         PF and win rate distributions -> use the 5 % percentile as a lower bound
  mc_drawdown(pnls, balances_before)  Monte Carlo max-DD percentiles from re-ordered trades (block bootstrap)
  deflated_sharpe(daily, n_trials)    Bailey & Lopez de Prado (2014) DSR on daily returns
  nw_alpha(ea_daily, bench_daily)     OLS alpha vs a benchmark with Newey-West (HAC) t-statistic
  random_timing_null(legs, m1)        EA net vs the same trades placed at random times
  limit_touch_haircut(legs, m1)       drop winning limit fills where price only touched the level
  consistency(daily)                  % positive days / weeks / months, longest losing-day streak
"""
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

_N = NormalDist()


def pf(x):
    x = np.asarray(x, float)
    gl = -x[x < 0].sum()
    return float(x[x > 0].sum() / gl) if gl > 0 else float("inf")


def block_bootstrap_idx(n, k, block, rng):
    """(k, n) index matrix; a new block starts with prob 1/block, blocks wrap around (circular)."""
    pos = np.arange(n)
    new = rng.random((k, n)) < 1.0 / max(1, block)
    new[:, 0] = True
    start = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(rng.integers(n, size=(k, n)), start, axis=1) + pos - start) % n


def pf_wr_ci(x, iters=5000, block=10, seed=5):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    pfs, wrs = np.empty(iters), np.empty(iters)
    for lo in range(0, iters, 500):
        k = min(500, iters - lo)
        for j, r in enumerate(x[block_bootstrap_idx(len(x), k, block, rng)]):
            pfs[lo + j], wrs[lo + j] = pf(r), (r > 0).mean() * 100
    return pfs, wrs


def mc_drawdown(pnls, balances_before=None, deposit=10000.0, iters=10000, block=10, seed=42):
    """Max drawdown % of re-ordered trade sequences.  With balances_before the trades are resampled as returns and
    compounded (right for lots that grow with equity); without, USD is added (right for fixed lots only)."""
    p = np.asarray(pnls, float)
    n = len(p)
    if n == 0:
        return dict(n=0)
    bb = None if balances_before is None else np.asarray(balances_before, float)
    comp = bb is not None and len(bb) == n and np.all(bb > 0)
    series = p / bb if comp else p
    rng = np.random.default_rng(seed)

    def dd(paths):
        eq = deposit * np.cumprod(1 + paths, axis=1) if comp else deposit + np.cumsum(paths, axis=1)
        eq = np.concatenate([np.full((len(eq), 1), deposit), eq], axis=1)
        pk = np.maximum.accumulate(eq, axis=1)
        return np.max((pk - eq) / pk * 100, axis=1)

    out = np.empty(iters)
    chunk = max(1, min(iters, 4_000_000 // n))
    for lo in range(0, iters, chunk):
        k = min(chunk, iters - lo)
        out[lo:lo + k] = dd(series[block_bootstrap_idx(n, k, block, rng)])
    return dict(n=n, mode="compounded" if comp else "usd_additive", observed=float(dd(series[None, :])[0]),
                p50=float(np.percentile(out, 50)), p95=float(np.percentile(out, 95)), p99=float(np.percentile(out, 99)),
                ruin50=float((out >= 50).mean()))


def deflated_sharpe(returns, n_trials=1, avg_corr=0.0, ann=252.0):
    """DSR = P(true Sharpe > best Sharpe expected from luck after n_trials).  Trials are deflated for correlation:
    N_eff = 1 + (N - 1)(1 - rho).  Without per-trial Sharpes the null variance 1/(T-1) is used (approximation)."""
    r = pd.Series(np.asarray(returns, float)).dropna()
    T = len(r)
    if T < 4:
        raise ValueError("need >= 4 returns")
    sd = r.std()
    sr = r.mean() / sd if sd > 1e-12 else 0.0
    sk, ku = float(r.skew()), float(r.kurt()) + 3.0          # pandas: bias-corrected, excess kurtosis

    def psr(bench):
        v = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
        return _N.cdf((sr - bench) * math.sqrt(T - 1) / math.sqrt(v)) if v > 1e-12 else float(sr > bench)

    n_eff = max(1.0, min(float(n_trials), 1 + (n_trials - 1) * (1 - min(max(avg_corr, 0), 1))))
    n = int(math.ceil(n_eff))
    g = 0.5772156649015329
    e_max = 0.0 if n <= 1 else math.sqrt(1 / (T - 1)) * ((1 - g) * _N.inv_cdf(1 - 1 / n) + g * _N.inv_cdf(1 - 1 / (n * math.e)))
    return dict(T=T, sharpe_ann=sr * math.sqrt(ann), skew=sk, kurt=ku, psr0=psr(0.0), n_trials=n_trials, n_eff=n_eff,
                e_max_sharpe_ann=e_max * math.sqrt(ann), dsr=psr(e_max))


def _ols_hac(y, X, lags):
    """OLS with Newey-West (Bartlett) covariance -> (coef, t)."""
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = (y - X @ b)[:, None] * X
    S = u.T @ u
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def nw_alpha(ea, bench, min_days=60):
    """ea, bench: {date: return}.  y = a + b0*bench_t + b1*bench_{t-1} + g*(|bench_t| - mean) + e.
    alpha = mean return net of directional beta (earning more on wide-range days stays alpha)."""
    bd = sorted(bench)
    prev = dict(zip(bd[1:], bd[:-1]))
    days = [d for d in sorted(ea) if d in bench and d in prev]
    n = len(days)
    if n < 20:
        return dict(n=n, insufficient=True, t_alpha=float("nan"))
    y = np.array([ea[d] for d in days])
    x0 = np.array([bench[d] for d in days])
    X = np.column_stack([np.ones(n), x0, [bench[prev[d]] for d in days], np.abs(x0) - np.abs(x0).mean()])
    lags = int(4 * (n / 100) ** (2 / 9))
    b, t = _ols_hac(y, X, lags)
    return dict(n=n, lags=lags, alpha_ann=float(b[0] * 252), t_alpha=float(t[0]), beta=float(b[1] + b[2]),
                insufficient=n < min_days)


def random_timing_null(L, m1, spread, contract, iters=2000, seed=11):
    """Each leg keeps side, lots and holding time (in M1 bars) but starts at a random bar of the EA's span.
    p = share of random copies whose net >= EA net.  ponytail: exits at the same holding time, not the EA's SL/TP
    path; legs are independent, so grid/basket EAs only get an approximate answer (flagged as basket)."""
    T, O, C = m1.time.values, m1.open.values, m1.close.values
    i0 = np.searchsorted(T, L.entry.values.astype("datetime64[ns]"))
    i1 = np.searchsorted(T, L.exit.values.astype("datetime64[ns]"))
    dur = np.maximum(i1 - i0, 1)
    lo, hi = int(i0.min()), int(min(i1.max(), len(T) - 1))
    rng = np.random.default_rng(seed)
    sg, lots = L.sign.values, L.lots.values
    nets = np.empty(iters)
    for k in range(iters):
        st = lo + (rng.random(len(L)) * np.maximum(hi - lo - dur, 1)).astype(np.int64)
        nets[k] = np.sum((sg * (C[np.minimum(st + dur, len(C) - 1)] - O[st]) - spread) * lots * contract)
    ea = float(L.pnl.sum())
    p = float((nets >= ea).mean())
    overlap = float((L.entry.values[1:] < L.exit.values[:-1]).mean()) if len(L) > 1 else 0.0
    return dict(ea_net=ea, null_p50=float(np.median(nets)), null_p95=float(np.percentile(nets, 95)), p=p, ok=p < 0.05,
                basket=overlap > 0.3, n=len(L))


def limit_touch_haircut(L, m1, spread, pen=0.10, min_pf=1.20):
    """Limit entries whose M1 bar went less than `pen` past the price may not have filled (queue).  Pessimistic:
    those winners are dropped, losers kept."""
    lim = L[L.otype.str.contains("limit")]
    if lim.empty:
        return dict(n_limit=0, ok=True, msg="no limit entries")
    j = np.searchsorted(m1.time.values, lim.entry.dt.floor("min").values.astype("datetime64[ns]"), side="right") - 1
    depth = np.where(lim.sign.values > 0, (lim.px_in.values - spread) - m1.low.values[j], m1.high.values[j] - lim.px_in.values)
    drop = lim.index[(depth < pen) & (lim.pnl.values > 0)]
    after = L.drop(drop).pnl.values
    return dict(n_limit=len(lim), n_touch=int((depth < pen).sum()), dropped_winners=len(drop), pf_before=pf(L.pnl.values),
                pf_after=pf(after), net_after=float(after.sum()), ok=pf(after) >= min_pf)


def consistency(daily):
    s = pd.Series(daily, dtype=float)
    s.index = pd.to_datetime(s.index)
    act = s[s != 0]
    wk = (1 + s).groupby(s.index.to_period("W")).prod() - 1
    mo = (1 + s).groupby(s.index.to_period("M")).prod() - 1
    streak = run = 0
    for v in act.values:
        run = run + 1 if v < 0 else 0
        streak = max(streak, run)
    pct = lambda x: round(float((x > 0).mean() * 100), 1) if len(x) else float("nan")
    return dict(days_pos=pct(act), weeks_pos=pct(wk[wk != 0]), months_pos=pct(mo), loss_day_streak=streak)
