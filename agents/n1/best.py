import numpy as np, pandas as pd, warnings
from statsmodels.tsa.arima.model import ARIMA

ANCHOR = 4.0      # RBI inflation target, long-run anchor for both components
W_FOOD = 0.4586   # CPI (Combined, base 2012) weight of food & beverages
RHO_NF_PRIOR = 0.85  # prior non-food persistence (monthly); updated from data each origin
PRIOR_N = 36         # prior weight, in months of evidence
RHO_F = 0.0       # food trend: none; future food m/m = seasonal + anchor + AR(1) carry-over
PHI_F = 0.3       # short-run AR(1) carry-over of last seasonally adjusted food m/m surprise
SHRINK_K = 2.0    # seasonal factors shrunk by n/(n+K)

def _bad(data):
    imp = data['cpi_yoy_imputed'].fillna(0).astype(int)
    return (imp == 1) | (imp.shift(1).fillna(0) == 1)

def _seasonals(lx, bad):
    m = lx.diff().where(~bad).dropna()
    g = m.groupby(m.index.month)
    # outlier-robust: winsorize residuals around calendar-month means at 2.5 robust sigmas, then re-average
    mu0 = g.transform('mean'); r = m - mu0
    sig = 1.4826 * float(np.median(np.abs(r))) + 1e-9
    m = mu0 + r.clip(-2.5 * sig, 2.5 * sig)
    g = m.groupby(m.index.month)
    mean = g.mean().reindex(range(1, 13))
    n = g.count().reindex(range(1, 13)).fillna(0)
    mean = mean.fillna(mean.mean())
    s = (mean - mean.mean()) * n / (n + SHRINK_K)
    return s - s.mean()

def _path(level, bad, H, rho, phi, last):
    """Log-level path j=1..H: seasonal + trend (yoy/12 decaying to anchor) + AR(1) on last SA m/m surprise."""
    lx = np.log(level.astype(float))
    s = _seasonals(lx, bad)
    a = np.log(1 + ANCHOR / 100) / 12
    t0 = (lx.iloc[-1] - lx.iloc[-13]) / 12
    e = 0.0
    if phi and not bad.iloc[-1]:
        e = (lx.iloc[-1] - lx.iloc[-2]) - s[last.month] - t0   # last month's SA deviation from trend
    out = []; cur = lx.iloc[-1]
    for j in range(1, H + 1):
        mon = (last + pd.DateOffset(months=j)).month
        cur = cur + s[mon] + a + (t0 - a) * rho ** j + e * phi ** j
        out.append(cur)
    return np.array(out)

def _avgpow(r):
    return r * (1 - r ** 12) / (1 - r) / 12 if r < 1 else 1.0

def _rho_nf(NF, bad):
    """Empirical-Bayes persistence of non-food deviations from target: slope (no constant) of
    next-12m non-food YoY deviation on current deviation, shrunk to the prior, mapped back to monthly rho."""
    lx = np.log(NF)
    y = (lx - lx.shift(12)) * 100 - ANCHOR
    y = y.where(~bad.rolling(13, min_periods=1).max().astype(bool))   # drop windows touching imputed months
    d = pd.concat([y, y.shift(-12)], axis=1).dropna()
    b0 = _avgpow(RHO_NF_PRIOR)
    n = len(d)
    if n >= 6:
        b = float((d.iloc[:, 0] * d.iloc[:, 1]).sum() / max((d.iloc[:, 0] ** 2).sum(), 1e-9))
        b = (n * b + PRIOR_N * b0) / (n + PRIOR_N)
    else:
        b = b0
    b = min(max(b, 0.05), 0.95)
    lo, hi = 1e-4, 0.9999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _avgpow(mid) < b: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def _structural(data, h):
    bad = _bad(data); last = data.index[-1]
    F = data['food_index'].astype(float); C = data['cpi_index'].astype(float)
    NF = (C - W_FOOD * F) / (1 - W_FOOD)
    fp = np.exp(_path(F, bad, h, RHO_F, PHI_F, last))
    nfp = np.exp(_path(NF, bad, h, _rho_nf(NF, bad), 0.0, last))
    cfut = W_FOOD * fp[-1] + (1 - W_FOOD) * nfp[-1]
    base = C.iloc[-1 - (12 - h)] if h < 12 else C.iloc[-1]
    return float((cfut / base - 1) * 100)


def _arima(data, h):
    y = data['cpi_yoy'].dropna().values
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = ARIMA(y, order=(1, 0, 1), trend='c').fit()
    return float(r.forecast(h)[-1])

def forecast(data, h):
    v = _structural(data, h)
    if h >= 12:   # at 12 months seasonal/base-effect information cancels; diversify the trend/anchor model
        try:
            a = _arima(data, h)
            if np.isfinite(a):
                v = 0.5 * v + 0.5 * a
        except Exception:
            pass
    return v
