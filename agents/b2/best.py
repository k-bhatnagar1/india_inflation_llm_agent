import numpy as np
import pandas as pd

W_FOOD = 0.4586  # CPI-Combined weight of food & beverages (2012 base)

DEFAULT = dict(
    target=4.0,          # RBI inflation target (% YoY)
    anchor_mix=0.0,      # weight on target vs historical component mean in the long-run anchor
    kf=1, kn=12,         # months of SA momentum (food, non-food)
    rho_f=0.3, rho_n=0.9,  # monthly persistence of momentum gap vs anchor
    trim=0.2,
    food_to_core=1.0,
    adapt_rho_f=True,
    food_follow_path=True,  # food anchor tracks the forecast non-food SA path (not frozen current trend)   # estimate food SA-mom AR(1) persistence recursively from available data    # weight of current non-food (core-like) trend in the food anchor
)


def _seasonal(x, trim):
    """Seasonal factors by calendar month of a monthly log-change series x (in %):
    deviations from a centered 2x12 MA, trimmed mean per month, re-centred to sum to zero."""
    ma = x.rolling(12, center=True).mean().rolling(2).mean().shift(-1)
    dev = (x - ma).dropna()
    s = np.zeros(13)
    for mth in range(1, 13):
        v = np.sort(dev[dev.index.month == mth].values)
        if len(v) == 0:
            continue
        k = int(np.floor(trim * len(v))) if len(v) >= 5 else 0
        v = v[k:len(v) - k] if k > 0 else v
        s[mth] = v.mean()
    s[1:] -= s[1:].mean()
    return s


def _ann_to_m(y):
    return np.log(1 + y / 100) / 12 * 100


def component_paths(data, h, p):
    d = data[data.cpi_index.notna()].copy()
    F = d.food_index
    N = (d.cpi_index - W_FOOD * F) / (1 - W_FOOD)
    imp = d.cpi_yoy_imputed == 1
    bad = imp | imp.shift(1, fill_value=False)
    months = [(d.index[-1] + pd.DateOffset(months=j)).month for j in range(1, h + 1)]
    out, info = {}, {}
    for name, I, k, rho in [("n", N, p["kn"], p["rho_n"]), ("f", F, p["kf"], p["rho_f"])]:
        x = np.log(I).diff() * 100
        xc = x.copy(); xc[bad] = np.nan
        s = _seasonal(xc, p["trim"])
        sa = (x - s[x.index.month]).dropna()
        mu = sa.iloc[-k:].mean()
        if name == "f" and p["adapt_rho_f"] and len(sa) >= 36:
            z = (sa - sa.rolling(12, min_periods=6).mean()).dropna()
            z0, z1 = z.iloc[:-1].values, z.iloc[1:].values
            rho = float(np.clip(np.dot(z0, z1) / np.dot(z0, z0), 0.0, 0.6))
        yoy = ((I / I.shift(12) - 1) * 100).dropna()
        hist = yoy.mean() if len(yoy) > 12 else p["target"]
        A = _ann_to_m(p["anchor_mix"] * p["target"] + (1 - p["anchor_mix"]) * hist)
        A0 = A
        if name == "f" and p["food_to_core"] > 0:
            A = (1 - p["food_to_core"]) * A + p["food_to_core"] * info["n_trend"]
        if name == "n":
            info["n_trend"] = sa.iloc[-12:].mean()
        if name == "n":
            info["n_sa_path"] = np.array([A + rho ** j * (mu - A) for j in range(1, h + 1)])
            info["n_A"] = A
        if name == "f" and p["food_follow_path"] and p["food_to_core"] > 0:
            # anchor shifts over the horizon with the non-food trend's convergence to its own anchor
            Aj = (1 - p["food_to_core"]) * A0 + p["food_to_core"] * (info["n_A"] + p["rho_n"] ** np.arange(1, h + 1) * (info["n_trend"] - info["n_A"]))
            path = np.array([s[m] + Aj[j - 1] + rho ** j * (mu - Aj[j - 1]) for j, m in zip(range(1, h + 1), months)])
        else:
            path = np.array([s[m] + A + rho ** j * (mu - A) for j, m in zip(range(1, h + 1), months)])
        out[name] = I.iloc[-1] * np.exp(np.cumsum(path) / 100)
    return d, out


def forecast_p(data, h, p=None):
    p = {**DEFAULT, **(p or {})}
    d, out = component_paths(data, h, p)
    cpi_h = W_FOOD * out["f"][-1] + (1 - W_FOOD) * out["n"][-1]
    base = d.cpi_index.iloc[len(d) - 1 + h - 12]  # index 12 months before target, known for h<=12
    return float((cpi_h / base - 1) * 100)


def forecast(data, h):
    return forecast_p(data, h)
