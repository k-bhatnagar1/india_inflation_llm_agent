import numpy as np
import pandas as pd

# Two-component index-path model.
# Headline CPI index = W_FOOD * food index + (1 - W_FOOD) * non-food index (fixed-base Laspeyres,
# 2012 weights; food & beverages weight ~45.86%). Each component's month-on-month log change is
# forecast as (robust calendar-month seasonal) + (trend that decays toward the 4% target):
#   - food trend: transient shocks, fast reversion
#   - non-food (core+fuel+housing) trend: persistent, slow reversion
# Headline YoY at t+h is computed against the known base-period index (exact base effects).
W_FOOD = 0.4586
TARGET = 4.0
HL_FOOD = 3.0      # months
HL_NF = 18.0      # months
K_FOOD = 12        # months of SA momentum for starting food trend
K_NF = 12          # months of SA momentum for starting non-food trend
GAP_WIN = 6        # food level-gap reference window (months)
KAPPA = 0.25       # monthly reversion rate of the transient part of the SA food level gap
THETA = 0.5        # share of the food level gap that is transient (perishables); rest is a permanent level shift
SHRINK = True
NF_EWM_HL = 24.0   # EWMA half-life (months) of SA non-food MoM for the starting non-food trend


def _bad_mask(data):
    imp = data["cpi_yoy_imputed"].fillna(0).astype(int) == 1
    return imp | imp.shift(1, fill_value=False)


def _seasonals(m, bad):
    mm = m.copy()
    mm[bad] = np.nan
    # centred 2x12 moving average (seasonal-neutral trend), symmetric windows only
    w = np.r_[0.5, np.ones(11), 0.5] / 12.0
    filled = mm.interpolate(limit_area="inside")  # bridge excluded (imputed) months for the trend only
    trend = filled.rolling(13, center=True, min_periods=13).apply(lambda v: float(np.dot(v, w)), raw=True)
    dev = (mm - trend).dropna()
    if len(dev) < 12:
        return np.zeros(12)
    sc = 1.4826 * np.median(np.abs(dev.values - np.median(dev.values)))
    dev = dev.clip(-2.5 * sc, 2.5 * sc)
    s = np.zeros(12)
    for k in range(1, 13):
        v = dev.values[dev.index.month == k]
        if len(v) > 0:
            s[k - 1] = v.mean()
            if SHRINK and len(v) >= 2:
                # mild empirical-Bayes shrinkage of noisy calendar-month means: s^2/(s^2+SE^2)
                se2 = v.var(ddof=1) / len(v)
                s[k - 1] *= s[k - 1] ** 2 / (s[k - 1] ** 2 + se2 + 1e-12)
    return s - s.mean()


def _path(level, bad, K, hl, h, last_month):
    """Return forecast log-level increments (cumulative, %) for j=1..h."""
    logi = 100.0 * np.log(level)
    m = logi.diff()
    s = _seasonals(m, bad)
    sa = m - s[level.index.month.values - 1]
    sa[bad] = np.nan
    mu0 = sa.dropna().ewm(halflife=NF_EWM_HL).mean().iloc[-1]
    tgt = TARGET / 12.0
    rho = 0.5 ** (1.0 / hl)
    cum = np.zeros(h + 1)
    for j in range(1, h + 1):
        mon = (last_month - 1 + j) % 12
        cum[j] = cum[j - 1] + s[mon] + tgt + (mu0 - tgt) * rho ** j
    return cum


def _food_path(level, bad, h, last_month):
    """Food SA MoM is close to white noise (AR(1)~0.3 in 2013-16): forecast it as an AR(1)
    around the target rate, phi estimated on the expanding window and clipped to [0, 0.6]."""
    logi = 100.0 * np.log(level)
    m = logi.diff()
    s = _seasonals(m, bad)
    sa = m - s[level.index.month.values - 1]
    sa[bad] = np.nan
    tgt = TARGET / 12.0
    x = sa.dropna() - tgt
    x0, x1 = x.values[:-1], x.values[1:]
    phi = float(np.clip(np.dot(x0, x1) / np.dot(x0, x0), 0.0, 0.6)) if len(x) > 12 else 0.0
    last = sa.iloc[-1] if np.isfinite(sa.iloc[-1]) else tgt
    # perishable price spikes unwind: the SA food level reverts toward its recent average
    # (measured relative to a line rising at the target rate, so steady 4% inflation gives no gap)
    lvl = (sa.fillna(tgt) - tgt).cumsum()
    gap = float(lvl.iloc[-1] - lvl.iloc[-GAP_WIN:].mean())
    cum = np.zeros(h + 1)
    for j in range(1, h + 1):
        mon = (last_month - 1 + j) % 12
        cum[j] = cum[j - 1] + s[mon] + tgt + (last - tgt) * phi ** j
    rev = np.array([-THETA * gap * (1.0 - (1.0 - KAPPA) ** j) for j in range(h + 1)])
    return cum + rev


def forecast(data, h):
    cpi = data["cpi_index"].astype(float)
    food = data["food_index"].astype(float)
    nf = (cpi - W_FOOD * food) / (1.0 - W_FOOD)
    bad = _bad_mask(data)
    lm = data.index[-1].month
    cf = _food_path(food, bad, h, lm)
    cn = _path(nf, bad, K_NF, HL_NF, h, lm)
    f_h = food.iloc[-1] * np.exp(cf[h] / 100.0)
    n_h = nf.iloc[-1] * np.exp(cn[h] / 100.0)
    cpi_h = W_FOOD * f_h + (1.0 - W_FOOD) * n_h
    n = len(data)
    base = cpi.iloc[n - 1 + h - 12]
    yoy_model = 100.0 * (cpi_h / base - 1.0)
    yoy_now_idx = 100.0 * (cpi.iloc[-1] / cpi.iloc[n - 13] - 1.0)
    adj = float(data["cpi_yoy"].iloc[-1]) - yoy_now_idx
    if not np.isfinite(adj) or data["cpi_yoy_imputed"].iloc[-1] == 1:
        adj = 0.0
    return float(yoy_model + adj * (12 - h) / 12.0)
