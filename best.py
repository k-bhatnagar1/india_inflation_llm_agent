"""Structural base-effect model for India headline CPI YoY inflation.

Headline index I = w*F + (1-w)*N with F = food & beverages index (CPI-C 2012 weight w = 0.4586) and N the
implied non-food index. Each component's log level is projected month by month as
    calendar seasonal factor + underlying rate,
  * food: underlying rate = the 4% target from the first month (food level is a random walk with
    target drift: food momentum is not forecastable);
  * non-food: underlying rate starts at its last-12-month rate, net of the oil (Brent in rupees)
    pass-through already embedded in it (oil moves are one-off level shifts, not persistent inflation),
    and reverts geometrically (rho = 0.9/month) to the 4% target.
The forecast index path is compared with the KNOWN index 12 months before the target, so base effects
are exact. Seasonal factors: detrended (2x12 MA) monthly log changes over the last 8 years, shrunk by
n/(n+1); profile = average of monthly-means and a 3-harmonic Fourier fit (seasonal model averaging).
"""
import numpy as np, pandas as pd

W_FOOD = 0.4586                      # CPI(C) 2012 weight of food & beverages
TARGET = 4.0                         # RBI inflation target, %
ANCHOR = 100 * np.log(1 + TARGET / 100) / 12   # monthly log-% consistent with target
RHO = {"food": 0.0, "nonfood": 0.90}
OIL_BETA = 0.03                      # elasticity of non-food level to Brent in rupees (partial, taxed)
SEAS_YEARS = 8
SEAS_SHRINK = 1.0                    # n/(n+k) shrinkage of seasonal factors
SEAS_HARM = 3


def _components(data):
    I = data["cpi_index"].astype(float)
    F = data["food_index"].astype(float)
    N = (I - W_FOOD * F) / (1 - W_FOOD)
    return {"food": F, "nonfood": N}


def _seasonals(x, imputed):
    m = 100 * np.log(x).diff()
    bad = imputed.astype(bool) | imputed.shift(1, fill_value=0).astype(bool)
    m[bad] = np.nan
    trend = m.rolling(12, center=True, min_periods=10).mean().rolling(2, min_periods=1).mean()
    d = (m - trend).dropna()
    s = np.zeros(13)
    if len(d) < 12:
        return s
    d = d[d.index >= d.index.max() - pd.DateOffset(years=SEAS_YEARS)]
    # (a) monthly means
    sa = np.zeros(12)
    for mo in range(1, 13):
        v = d[d.index.month == mo]
        if len(v):
            sa[mo - 1] = v.mean() * len(v) / (len(v) + SEAS_SHRINK)
    # (b) smooth Fourier profile
    def X(months):
        return np.column_stack([f(2 * np.pi * k * months / 12) for k in range(1, SEAS_HARM + 1) for f in (np.sin, np.cos)])
    b = np.linalg.lstsq(X(d.index.month.values.astype(float)), d.values, rcond=None)[0]
    ny = len(d) / 12
    sb = X(np.arange(1, 13, dtype=float)) @ b * ny / (ny + SEAS_SHRINK)
    s[1:] = 0.5 * (sa - sa.mean()) + 0.5 * (sb - sb.mean())
    return s


def _oil(data):
    b = 100 * np.log(data["brent_usd"].astype(float).ffill() * data["usdinr"].astype(float).ffill())
    return b.diff().fillna(0.0)


def _path(x, imputed, h, rho, origin, oil=None):
    s = _seasonals(x, imputed)
    lx = 100 * np.log(x.dropna())
    mu0 = (lx.iloc[-1] - lx.iloc[-13]) / 12 if len(lx) > 12 else ANCHOR
    if oil is not None and len(oil) > 13:
        # strip the oil pass-through (1-month lag) embedded in the past-12m non-food rate
        mu0 -= OIL_BETA * oil.values[-13:-1].sum() / 12
    level = lx.iloc[-1]
    out = []
    mu = mu0
    for j in range(1, h + 1):
        mu = ANCHOR + (mu - ANCHOR) * rho
        level = level + s[(origin + pd.DateOffset(months=j)).month] + mu
        out.append(level)
    return np.exp(np.array(out) / 100)


def _forecast(data, h):
    origin = data.index[-1]
    imp = data["cpi_yoy_imputed"].fillna(0) if "cpi_yoy_imputed" in data else pd.Series(0, index=data.index)
    data = data.copy()
    data[["cpi_index", "food_index"]] = data[["cpi_index", "food_index"]].ffill()
    comps = _components(data)
    oil = _oil(data)
    paths = {k: _path(v, imp, h, RHO[k], origin, oil if k == "nonfood" else None) for k, v in comps.items()}
    I_path = W_FOOD * paths["food"] + (1 - W_FOOD) * paths["nonfood"]
    I_fc = I_path[-1]
    if h < 12:
        I_base = data["cpi_index"].iloc[-1 - (12 - h)]
    elif h == 12:
        I_base = data["cpi_index"].iloc[-1]
    else:
        I_base = I_path[h - 13]
    return float(100 * (I_fc / I_base - 1))


def forecast(data, h):
    last = float(data["cpi_yoy"].dropna().iloc[-1])
    if data["cpi_index"].notna().sum() < 26:
        return last
    try:
        v = _forecast(data, int(h))
    except Exception:
        return last
    return v if np.isfinite(v) else last
