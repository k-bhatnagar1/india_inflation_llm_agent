import numpy as np, pandas as pd

W_FOOD = 0.4586          # CPI(C) 2012 weight of food & beverages
ANCHOR = 4.0             # RBI inflation target, % per year
RHO_F, RHO_N = 0.30, 0.95  # food momentum ~1 month; non-food (smooth 24m core) reverts with ~13m half-life
BETA_OIL = 0.02          # nf YoY pp per 1% (log) 12m change in rupee crude price, 1m lag (training-era OLS ~0.02)
K_F, K_N = 1, 24          # food: last SA month only; non-food: 12 SA months

def _prep(data):
    d = data[["cpi_index", "food_index"]].astype(float).copy()
    d["nf_index"] = (d.cpi_index - W_FOOD * d.food_index) / (1 - W_FOOD)
    bad = data.get("cpi_yoy_imputed", pd.Series(0, index=data.index)).fillna(0).astype(int)
    bad = (bad == 1) | (bad.shift(1).fillna(0) == 1)
    mom = 100 * np.log(d[["food_index", "nf_index"]]).diff()
    mom[bad.values] = np.nan
    mom.columns = ["food", "nf"]
    return d, mom

def _seasonal(m):
    m = m.dropna().iloc[-12 * 8:]
    # proper centred 2x12 moving average (half weights at the ends); shorter windows at sample edges
    w = np.r_[0.5, np.ones(11), 0.5]
    loc = m.rolling(13, center=True, min_periods=7).apply(
        lambda x: np.dot(x, w[:len(x)]) / w[:len(x)].sum() if len(x) == 13 else x.mean(), raw=True)
    dev = (m - loc).dropna()
    g = dev.groupby(dev.index.month)
    s = g.mean().reindex(range(1, 13)).fillna(0.0)
    # empirical-Bayes shrinkage: noise variance of each monthly mean vs dispersion of the means
    v = (g.var() / g.count()).reindex(range(1, 13)).fillna(np.inf)
    vm = v[np.isfinite(v)].mean() if np.isfinite(v).any() else 0.0
    tau2 = max(0.0, float(((s - s.mean()) ** 2).sum() / 11 - vm))
    s = s * (tau2 / (tau2 + v)).fillna(0.0)
    return s - s.mean()

def forecast(data, h):
    try:
        f = _forecast(data, h)
        if np.isfinite(f):
            return f
    except Exception:
        pass
    y = data['cpi_yoy'].dropna()
    return float(y.iloc[-1]) if len(y) else ANCHOR

def _forecast(data, h):
    d, mom = _prep(data)
    last = d.index[-1]
    a_m = 100 * np.log(1 + ANCHOR / 100) / 12
    paths = {}
    for c, rho, k, lvl in [("food", RHO_F, K_F, "food_index"), ("nf", RHO_N, K_N, "nf_index")]:
        s = _seasonal(mom[c])
        sa = (mom[c] - s.reindex(mom.index.month).values).dropna()
        tr = sa.iloc[-k:].mean() if len(sa) else a_m
        oil_next = 0.0
        if c == "nf":
            oil = 100 * np.log(data["brent_usd"].astype(float) * data["usdinr"].astype(float)).ffill()
            K = min(k, len(sa))
            if len(oil) >= K + 2 and np.isfinite(oil.iloc[-1]) and np.isfinite(oil.iloc[-2 - K]):
                # strip the (transitory) crude pass-through from the extrapolated non-food trend;
                # under a random-walk oil price only last month's change is still to pass through
                # distributed lag: half of a crude move shows up in the same month, half the next
                # (training-era monthly OLS: lag0 0.0055, lag1 0.0058)
                tr -= 0.5 * BETA_OIL * ((oil.iloc[-1] - oil.iloc[-1 - K]) + (oil.iloc[-2] - oil.iloc[-2 - K])) / K
                oil_next = 0.5 * BETA_OIL * (oil.iloc[-1] - oil.iloc[-2])
        logp = np.log(d[lvl].iloc[-1])
        for j in range(1, h + 1):
            mon = (last.month - 1 + j) % 12 + 1
            logp += (s[mon] + a_m + (tr - a_m) * rho ** j + (oil_next if j == 1 else 0.0)) / 100
        paths[c] = np.exp(logp)
    cpi_h = W_FOOD * paths["food"] + (1 - W_FOOD) * paths["nf"]
    if h < 12:
        base = d.cpi_index.iloc[-1 - (12 - h)]
    else:
        # base is the forecast index at t+h-12; for h=12 it's the origin
        base = d.cpi_index.iloc[-1] if h == 12 else np.nan
    return float(100 * (cpi_h / base - 1))
