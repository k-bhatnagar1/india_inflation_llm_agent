"""Structural index-path model for India headline CPI YoY.

Idea: YoY at t+h = I(t+h)/I(t+h-12) - 1. The denominator is known at the origin when h<=12 (base effect is exact).
The unknown future index path is built bottom-up from two components:
  food & beverages (weight 45.86%) and the derived non-food remainder,
each forecast month-on-month as  seasonal factor(calendar month) + trend,
where the trend starts at the recent seasonally adjusted momentum and decays geometrically toward an anchor.
Food trend reverts fast (transient shocks), non-food trend is persistent.
"""
import numpy as np, pandas as pd

W_FOOD = 0.4586          # CPI-Combined weight of food & beverages (2012 base)
TARGET = 4.0             # RBI inflation target (% per year)
RHO_FOOD = 0.50          # monthly persistence of food trend deviation from anchor (food shocks transient)
RHO_NF = 0.80            # monthly persistence of non-food trend deviation from anchor
K_FOOD = 12              # months used for recent SA food momentum
K_NF = 12                # months used for recent SA non-food momentum
ANCHOR_YEARS = 3         # trailing window for the long-run anchor
ANCHOR_W_TARGET = 1.0    # weight on the 4% target in the anchor
PHI_FOOD = 0.3           # AR(1) of the latest month's SA food surprise (short-run momentum, acf(1)~0.3 in 2013-16)
PHI_NF = 0.0
SEAS_SHRINK = 2.0        # seasonal factors scaled by n/(n+SEAS_SHRINK), n = years of data per month


def _seasonal(mom, imputed):
    """Calendar-month seasonal factors of a MoM series (% points), sum to zero.
    Deviations from a centred/trailing 12-month mean, averaged by calendar month; imputed months excluded."""
    x = mom.copy()
    x[imputed == 1] = np.nan
    base = x.rolling(12, min_periods=9, center=True).mean()
    base = base.fillna(x.rolling(12, min_periods=6).mean())
    dev = (x - base).dropna()
    if len(dev) < 12:
        return np.zeros(12)
    g = dev.groupby(dev.index.month)
    s = g.mean().reindex(range(1, 13)).fillna(0.0).values
    n = g.size().reindex(range(1, 13)).fillna(0).values
    s = (s - s.mean()) * n / (n + SEAS_SHRINK)
    return s - s.mean()


def _log_mom(idx):
    return 100 * np.log(idx).diff()


def forecast(data, h):
    d = data
    imp = d["cpi_yoy_imputed"].fillna(0)
    I = d["cpi_index"]; F = d["food_index"]
    N = (I - W_FOOD * F) / (1 - W_FOOD)
    ok = I.notna() & F.notna()
    I, F, N, imp = I[ok], F[ok], N[ok], imp[ok]
    mf, mn = _log_mom(F), _log_mom(N)
    sf, sn = _seasonal(mf, imp), _seasonal(mn, imp)
    months = mf.index.month
    saf = (mf - sf[months - 1]); san = (mn - sn[months - 1])
    saf[imp == 1] = np.nan; san[imp == 1] = np.nan
    tf = saf.dropna().iloc[-K_FOOD:].mean()
    tn = san.dropna().iloc[-K_NF:].mean()
    ef = saf.dropna().iloc[-1] - tf   # latest food surprise relative to its smoothed trend
    en = san.dropna().iloc[-1] - tn
    # anchor (monthly log %): blend of target and trailing average headline inflation
    yoy = d["cpi_yoy"].dropna()
    lr = yoy.iloc[-12 * ANCHOR_YEARS:].mean()
    anchor_ann = ANCHOR_W_TARGET * TARGET + (1 - ANCHOR_W_TARGET) * lr
    a = 100 * np.log(1 + anchor_ann / 100) / 12
    # simulate log index paths
    lf, ln = np.log(F.iloc[-1]), np.log(N.iloc[-1])
    last = F.index[-1]
    for j in range(1, h + 1):
        m = (last + pd.DateOffset(months=j)).month
        lf += (sf[m - 1] + a + (tf - a) * RHO_FOOD ** j + ef * PHI_FOOD ** j) / 100
        ln += (sn[m - 1] + a + (tn - a) * RHO_NF ** j + en * PHI_NF ** j) / 100
    Ih = W_FOOD * np.exp(lf) + (1 - W_FOOD) * np.exp(ln)
    # base: index 12 months before target (known if h<=12)
    tgt = last + pd.DateOffset(months=h)
    bdate = tgt - pd.DateOffset(months=12)
    if bdate in I.index:
        Ib = I.loc[bdate]
    else:
        return float(anchor_ann)
    return float(100 * (Ih / Ib - 1))
