"""Component index-path model.
Headline CPI index = w*Food + (1-w)*NonFood (fixed 2012 basket, w=0.4586), so the non-food index is recovered
exactly-ish from the two published indices. Each component's future log m/m change =
seasonal factor (estimated from available history) + underlying SA inflation path:
 - food: last SA momentum decays fast (food shocks transient) to a medium-run anchor
 - non-food (core+fuel): persistent; trailing 12m SA average, slow reversion to anchor
YoY at t+h is then computed from the implied headline index path, capturing base effects exactly."""
import numpy as np, pandas as pd

W = 0.4586
SEAS_YEARS = 20
SEAS_HL = 4.0   # years; >0 = exponentially down-weight older years in seasonal factors
NF_K = 24            # months for non-food underlying
NF_HL = 12.0         # half-life (months) of non-food reversion to anchor
F_K = 1              # months for food momentum
F_PHI = 0.35         # monthly persistence of food SA momentum
F_MU = 'anchor'      # food long-run: 'anchor'
ANCHOR_TARGET = 4.0  # RBI target
ANCHOR_WT = 0.0      # weight on target vs trailing 36m headline in anchor
TRAIL = 100000
F_AR = 2             # order of AR for food SA m/m deviations, estimated at each origin (0 = fixed F_PHI)
F_AR_YEARS = 8
SEAS_ENDS = 'trail'
SA_ENDS = 'drop'   # 'trail' | 'drop' | 'hold' : handling of last 6 months lacking a centred MA
F_AR_ROBUST = True   # Huber IRLS instead of OLS for the food AR

def _seasonal(lm, ends=None):
    x = lm.dropna()
    x = x[~x.index.isin(BAD)]
    x = x[x.index >= x.index[-1] - pd.DateOffset(years=SEAS_YEARS)]
    c = x.rolling(12, center=True, min_periods=12).mean()
    tr = x.rolling(12, min_periods=6).mean()
    ends = ends or SEAS_ENDS
    if ends == 'drop':
        base = c
    elif ends == 'hold':
        base = c.ffill().bfill()
    else:
        base = c.fillna(tr).fillna(x.mean())
    dev = (x - base).dropna()
    if SEAS_HL > 0:
        age = (dev.index[-1] - dev.index).days / 365.25
        wts = pd.Series(0.5 ** (age / SEAS_HL), index=dev.index)
        s = (dev * wts).groupby(dev.index.month).sum() / wts.groupby(dev.index.month).sum()
    else:
        s = dev.groupby(dev.index.month).mean()
    s = s.reindex(range(1, 13)).fillna(0.0)
    return (s - s.mean()).to_dict()

def _sa(lidx):
    lm = lidx.diff().dropna()
    s = _seasonal(lm)                     # projection: use all months (most recent seasonal information)
    s_sa = _seasonal(lm, SA_ENDS)         # adjustment of history: exclude months without a centred MA, so a
                                          # fresh shock is not partly absorbed into its own seasonal factor
    return lm - np.array([s_sa[m] for m in lm.index.month]), s

BAD = pd.DatetimeIndex([])

def _structural(data, h):
    global BAD
    imp = data["cpi_yoy_imputed"].fillna(0) > 0
    # m/m changes touching an imputed (bridged) month are not informative: exclude them
    BAD = data.index[imp | imp.shift(1, fill_value=False)]
    d0 = data[["cpi_index", "food_index"]].dropna()
    lc = np.log(d0.cpi_index); lf = np.log(d0.food_index)
    ln = np.log((d0.cpi_index - W * d0.food_index) / (1 - W))
    saf, sf = _sa(lf); san, sn = _sa(ln)
    hy = (lc.diff(12).dropna().iloc[-TRAIL:].mean()) * 100
    A = (ANCHOR_WT * ANCHOR_TARGET + (1 - ANCHOR_WT) * hy) / 1200.0
    saf = saf[~saf.index.isin(BAD)]; san = san[~san.index.isin(BAD)]
    uf0 = saf.iloc[-F_K:].mean(); un0 = san.iloc[-NF_K:].mean()
    # food short-run dynamics: AR(F_AR) on food SA m/m (deviation from window mean), estimated at origin
    fdev = None
    if F_AR > 0:
        x = saf[saf.index >= saf.index[-1] - pd.DateOffset(years=F_AR_YEARS)]
        x = x - x.mean(); X = np.column_stack([x.shift(k).values for k in range(1, F_AR + 1)])
        ok = ~np.isnan(X).any(axis=1)
        if ok.sum() > 12 * F_AR:
            Xo, yo = X[ok], x.values[ok]
            coef = np.linalg.lstsq(Xo, yo, rcond=None)[0]
            if F_AR_ROBUST:   # Huber IRLS (k=1.345 robust sd) so single extreme months do not set the dynamics
                for _ in range(20):
                    r = yo - Xo @ coef; sc = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
                    u = np.abs(r) / (1.345 * sc); wt = np.where(u <= 1, 1.0, 1.0 / u)
                    sw = np.sqrt(wt); coef = np.linalg.lstsq(Xo * sw[:, None], yo * sw, rcond=None)[0]
            if np.abs(coef).sum() > 0.9: coef = coef * 0.9 / np.abs(coef).sum()
            hist = list(saf.iloc[-F_AR:].values - A)[::-1]   # most recent first, deviation from anchor
            fdev = []
            for j in range(h):
                nxt = float(np.dot(coef, hist[:F_AR])); fdev.append(nxt); hist.insert(0, nxt)
    last = lc.index[-1]
    F = d0.food_index.iloc[-1]; N = (d0.cpi_index.iloc[-1] - W * F) / (1 - W)
    # scale so that headline = W*F + (1-W)*N reproduces the published level
    path = {}
    LF, LN = np.log(F), np.log(N)
    for j in range(1, h + 1):
        d = last + pd.DateOffset(months=j)
        uf = A + (fdev[j - 1] if fdev is not None else (uf0 - A) * F_PHI ** j)
        un = A + (un0 - A) * 0.5 ** (j / NF_HL)
        LF += sf[d.month] + uf; LN += sn[d.month] + un
        path[d] = np.log(W * np.exp(LF) + (1 - W) * np.exp(LN))
    d = last + pd.DateOffset(months=h); b = d - pd.DateOffset(months=12)
    lb = lc.loc[b] if b in lc.index else path[b]
    return float((np.exp(path[d] - lb) - 1) * 100)


# Forecast combination at long horizons: at h<=3 the structural model holds exact information
# (base effects, seasonals) that a YoY time-series model lacks; at h>=6 both are mainly about the speed
# and level of mean reversion, estimated differently, so equal weights diversify model uncertainty.
COMB_W = {1: 1.0, 3: 1.0, 6: 1.0, 12: 1.0}
_cache = {}

def _arima(data, h):
    import warnings
    from statsmodels.tsa.arima.model import ARIMA
    y = data["cpi_yoy"].dropna()
    key = (y.index[-1], len(y))
    if key not in _cache:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = ARIMA(y.values, order=(1, 0, 1), trend="c").fit()
        _cache.clear(); _cache[key] = r.forecast(12)
    return float(_cache[key][h - 1])

def forecast(data, h):
    s = _structural(data, h)
    w = COMB_W.get(h, 1.0 if h <= 3 else 0.5)
    if w >= 1.0:
        return s
    a = _arima(data, h)
    if not np.isfinite(a):
        return s
    return float(w * s + (1 - w) * a)
