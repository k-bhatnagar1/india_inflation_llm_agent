"""Extra conventional benchmarks, added AFTER the one-shot agent test as harsher checks (documented).
SARIMA airline model on log CPI index (seasonal + exact base effect), UC local level on YoY, Atkeson-Ohanian 12m mean,
random forest and gradient boosting (direct, per horizon), constant 4%. All use only data up to each origin."""
import numpy as np, pandas as pd, warnings, sys
warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
D=pd.read_csv("/home/claude/work/full_data.csv",parse_dates=["date"]).set_index("date"); dates=D.index; N=len(D); HS=[1,3,6,12]
o0=dates.get_loc(pd.Timestamp("2016-01-01")); y=D.cpi_yoy.values; li=np.log(D.cpi_index.values)
out={k:{h:np.full(N,np.nan) for h in HS} for k in ["sarima","uc","ao12","rf","gbm","c4"]}
# features for ML
F=pd.DataFrame(index=dates)
for l in range(6): F[f"y{l}"]=D.cpi_yoy.shift(l)
for l in range(3): F[f"f{l}"]=D.food_yoy.shift(l); F[f"m{l}"]=D.cpi_mom.shift(l)
F["b12"]=np.log(D.brent_usd*D.usdinr).diff(12); F["b3"]=np.log(D.brent_usd*D.usdinr).diff(3); F["fx12"]=np.log(D.usdinr).diff(12)
F["mo_s"]=np.sin(2*np.pi*dates.month/12); F["mo_c"]=np.cos(2*np.pi*dates.month/12)
X=F.values
for i in range(o0,N):
    # SARIMA airline on log index
    s=li[:i+1]; s=s[~np.isnan(s)]
    try:
        fc=SARIMAX(s,order=(0,1,1),seasonal_order=(0,1,1,12)).fit(disp=False).forecast(12)
        for h in HS:
            base=li[i+h-12] if i+h-12<=i else np.nan
            out["sarima"][h][i]=(np.exp(fc[h-1]-base)-1)*100
    except Exception: pass
    try:
        yy=y[dates.get_loc(pd.Timestamp("2014-01-01")):i+1]; r=UnobservedComponents(yy,"llevel").fit(disp=False); lv=r.smoothed_state[0,-1]
        for h in HS: out["uc"][h][i]=lv
    except Exception: pass
    for h in HS:
        out["ao12"][h][i]=np.nanmean(y[i-11:i+1]); out["c4"][h][i]=4.0
        tr=[j for j in range(dates.get_loc(pd.Timestamp("2014-06-01")),i-h+1) if not np.isnan(X[j]).any() and not np.isnan(y[j+h])]
        if len(tr)<30 or np.isnan(X[i]).any(): continue
        Xt=X[tr]; yt=y[np.array(tr)+h]-y[tr]
        rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=0,n_jobs=-1).fit(Xt,yt); out["rf"][h][i]=y[i]+rf.predict(X[i:i+1])[0]
        gb=GradientBoostingRegressor(n_estimators=200,max_depth=2,learning_rate=0.05,subsample=0.8,random_state=0).fit(Xt,yt); out["gbm"][h][i]=y[i]+gb.predict(X[i:i+1])[0]
    if i%20==0: print(dates[i].date(),flush=True)
np.savez("/home/claude/work/final/extra_bench.npz",**{f"{k}_{h}":out[k][h] for k in out for h in HS}); print("done")
