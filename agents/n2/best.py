# Component index-path model. Headline CPI (fixed-weight Laspeyres, base 2012) = w*Food + (1-w)*NonFood,
# w = 0.4586 (food & beverages weight in CPI-Combined). Non-food index derived from headline and food.
# Each component index is simulated forward: log m-o-m = trend/12 + shrunk calendar-month seasonal.
# Component trend starts at the component's current YoY and decays to the 4% target:
#   food deviations are transient (fast decay), non-food (core-like) deviations are persistent (slow decay).
# Plus transitory carry-over of the latest seasonally adjusted m-o-m surprise: +phi*dev next month,
# reversed over the following two months (training-era SA food m-o-m ACF: +0.29, -0.12, -0.16),
# so the level effect is temporary and vanishes for h>=3.
# v12: food trend starts at the non-food YoY (food inflation shocks treated as relative-price level shocks).
# Headline YoY is then computed exactly against the known base-period headline index.
import numpy as np, pandas as pd, warnings

W_FOOD = 0.4586
ANCHOR = 4.0
RHO_FOOD = 0.80
RHO_NF = 0.90
K_SHRINK = 2.0
BETA_OIL = 0.035  # pass-through of rupee crude price YoY into non-food YoY (petrol/diesel ~4% of non-food x ~0.4)
PHI_FOOD = 0.3   # AR(1) carry-over of last month's seasonally adjusted surprise (food shocks spread over months)
PHI_NF = 0.2

def _imp_mask(data):
    if 'cpi_yoy_imputed' not in data: return pd.Series(False, index=data.index)
    imp = data['cpi_yoy_imputed'].fillna(0) == 1
    return imp | imp.shift(1, fill_value=False)

def _seasonals(idx, mask):
    mom = np.log(idx).diff()*100
    mom[mask] = np.nan
    mom = mom.dropna()
    g = mom.groupby(mom.index.month).mean().reindex(range(1, 13)).fillna(mom.mean())
    s = g - g.mean()
    n = len(mom)/12.0
    return s*(n/(n+K_SHRINK))

def _path(idx, s, c, rho, t, h, phi, last_ok):
    lp = np.log(idx.iloc[-1])*100
    dev = 0.0
    if last_ok:
        m_last = (np.log(idx.iloc[-1]) - np.log(idx.iloc[-2]))*100
        dev = m_last - s[t.month] - c/12.0
    for j in range(1, h+1):
        mo = (t + pd.DateOffset(months=j)).month
        lp += (ANCHOR + (c-ANCHOR)*rho**j)/12 + s[mo] + dev*phi*(1.0 if j == 1 else (-0.5 if j <= 3 else 0.0))
    return np.exp(lp/100)

def _structural(data, h):
    d = data.dropna(subset=['cpi_index', 'food_index'])
    P, F = d['cpi_index'], d['food_index']
    NF = (P - W_FOOD*F)/(1-W_FOOD)
    mask = _imp_mask(data).reindex(d.index).fillna(False)
    t = data.index[-1]
    ok = not bool(mask.iloc[-1])
    cf = (F.iloc[-1]/F.iloc[-13]-1)*100
    cn = (NF.iloc[-1]/NF.iloc[-13]-1)*100
    # strip the transitory fuel contribution from non-food YoY: with crude ~ random walk, past oil moves
    # do not repeat, so they should not be extrapolated into the underlying trend
    oil = (data['brent_usd']*data['usdinr']).dropna()
    if len(oil) >= 13 and oil.index[-1] == t:
        cn = cn - BETA_OIL*float(np.log(oil.iloc[-1]/oil.iloc[-13])*100)
    # robust underlying rate: median of the last 12 seasonally adjusted, oil-adjusted non-food m-o-m (x12),
    # averaged with the (oil-adjusted) YoY; the median ignores one-off level steps (tax/administered changes)
    sN = _seasonals(NF, mask)
    mm = (np.log(NF).diff()*100).iloc[-12:]
    sa = mm.values - sN.reindex(mm.index.month).values
    if len(oil) >= 13 and oil.index[-1] == t:
        sa = sa - BETA_OIL*(np.log(oil).diff()*100).reindex(mm.index).fillna(0.0).values
    okm = ~mask.reindex(mm.index).fillna(False).values
    if okm.sum() >= 6:
        cn = 0.5*cn + 0.5*12*float(np.median(sa[okm]))
    cf = cn   # food's underlying trend = non-food (core) trend; food rate shocks are not persistent
    Ff = _path(F, _seasonals(F, mask), cf, RHO_FOOD, t, h, PHI_FOOD, ok)
    Nf = _path(NF, _seasonals(NF, mask), cn, RHO_NF, t, h, PHI_NF, ok)
    Pf = W_FOOD*Ff + (1-W_FOOD)*Nf
    base = P.loc[t + pd.DateOffset(months=h-12)]
    return float((Pf/base-1)*100)


def _arima(data, h):
    from statsmodels.tsa.arima.model import ARIMA
    y = data['cpi_yoy'].dropna().astype(float).values
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return float(ARIMA(y, order=(1, 0, 1), trend='c').fit().forecast(h)[-1])
        except Exception:
            return float('nan')

def forecast(data, h):
    # At h=12 the base effect is fully unknown (all 12 m-o-m changes are forecasts), so the structural
    # model has no informational edge over a statistical model: average it 50/50 with ARIMA(1,0,1).
    # At h<12 part of the YoY is already in the data, so the structural model is used alone.
    s = _structural(data, h)
    if False and h >= 12:
        a = _arima(data, h)
        if np.isfinite(a):
            return float(0.5*s + 0.5*a)
    return s
