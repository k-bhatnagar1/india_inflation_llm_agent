import numpy as np, pandas as pd, glob, os, json
from scipy import stats
W="/home/claude/work/"; F=W+"final/"
D=pd.read_csv(W+"full_data.csv",parse_dates=["date"]).set_index("date"); dates=D.index; N=len(D)
off=pd.read_csv(W+"macro_agent/data/raw/cpi_yoy_official.csv",parse_dates=["date"]).set_index("date").value.reindex(dates).values  # NaN for imputed months
cur=D.cpi_yoy.values; HS=[1,3,6,12]
z=np.load(W+"macro_agent/cache_comp_cpi.npz"); cd=pd.read_csv(W+"macro_agent/data/raw/cpi_yoy_official.csv",parse_dates=["date"]).date
def tofull(arr):
    s=pd.Series(arr,index=pd.DatetimeIndex(cd)); return s.reindex(dates).values
M={}
for k,lab in [("rw","Random walk"),("ar","AR (BIC)"),("arima","ARIMA(1,0,1)"),("var","VAR(2)"),("hand","Ridge (macro vars)"),("sbe","Seasonal base-effect (SBE)")]:
    M[lab]={h:tofull(z[f"{k}_{h}"]) for h in HS}
M["Average of 5 benchmarks"]={h:np.nanmean([M[l][h] for l in ["Random walk","AR (BIC)","ARIMA(1,0,1)","VAR(2)","Ridge (macro vars)"]],axis=0) for h in HS}
p7=np.load(W+"macro_agent/preds7_cpi.npz",allow_pickle=True); d7=pd.DatetimeIndex(p7["dates"])
for k,lab in [("static","Random-search agent (static)"),("adaptive","Random-search agent (adaptive)")]:
    M[lab]={h:pd.Series(p7[f"{k}_{h}"],index=d7).reindex(dates).values for h in HS}
xb=np.load(F+"extra_bench.npz")
for k,lab in [("sarima","SARIMA airline on CPI index"),("uc","Unobserved components (local level)"),("ao12","12-month average (Atkeson-Ohanian)"),("rf","Random forest"),("gbm","Gradient boosting"),("c4","Constant 4% (RBI target)")]:
    M[lab]={h:xb[f"{k}_{h}"] for h in HS}
agents=sorted(glob.glob(F+"preds_A*.npz"))
for p in agents:
    q=np.load(p,allow_pickle=True); M["LLM agent "+os.path.basename(p)[6:-4]]={h:q[f"h{h}"] for h in HS}
AG=[k for k in M if k.startswith("LLM agent A")]
if AG: M["LLM agent ensemble (mean of runs)"]={h:np.mean([M[a][h] for a in AG],axis=0) for h in HS}
BENCH=["AR (BIC)","ARIMA(1,0,1)","VAR(2)","Ridge (macro vars)","Average of 5 benchmarks","SARIMA airline on CPI index","12-month average (Atkeson-Ohanian)","Random forest","Gradient boosting","Constant 4% (RBI target)"]
def pos(d): return dates.get_loc(pd.Timestamp(d))
TEST=range(pos("2022-01-01"),N); VAL=range(pos("2017-01-01"),pos("2021-12-01")+1)
WIN={"Validation 2017-21":("val",None,None),"Full test 2022-Oct 2026":("test",None,None),
     "Ukraine shock (targets Feb-Dec 2022)":("test","2022-02-01","2022-12-01"),"Iran war (targets Mar-Oct 2026)":("test","2026-03-01","2026-10-01")}
def ids(win,h):
    kind,lo,hi=WIN[win]; base=TEST if kind=="test" else VAL; lim=N-1 if kind=="test" else pos("2021-12-01")
    out=[i for i in base if i+h<=lim and not np.isnan(off[i+h])]
    if lo: out=[i for i in out if pd.Timestamp(lo)<=dates[i+h]<=pd.Timestamp(hi)]
    return out
def err(m,h,I): return np.array([M[m][h][i]-off[i+h] for i in I])
def rel(m,h,I):
    e=err(m,h,I); r=np.array([cur[i]-off[i+h] for i in I])
    return np.sqrt(np.nanmean(e**2))/np.sqrt(np.mean(r**2)) if len(I) and not np.isnan(e).all() else np.nan
def dm(e1,e2,h):
    d=e1**2-e2**2; n=len(d); m=d.mean(); g=[((d-m)[k:]*(d-m)[:n-k]).mean() for k in range(h)]; v=(g[0]+2*sum(g[1:]))/n
    if v<=0: return np.nan
    s=m/np.sqrt(v)*np.sqrt((n+1-2*h+h*(h-1)/n)/n); return float(2*(1-stats.t.cdf(abs(s),n-1)))
rows=[]
for w in WIN:
    for h in HS:
        I=ids(w,h)
        if len(I)<3: continue
        for m in M: rows.append(dict(window=w,h=h,n=len(I),model=m,rel_rmse=rel(m,h,I)))
T=pd.DataFrame(rows); T.to_csv(F+"final_results.csv",index=False)
order=[m for m in M]
pt=T.pivot_table(index="model",columns=["window","h"],values="rel_rmse").reindex(order)
pd.set_option("display.width",250)
for w in WIN:
    if w in pt.columns.get_level_values(0): print("\n==",w,"(n:",dict(T[T.window==w].groupby("h").n.first()),")"); print(pt[w].round(3).to_string())
if AG:
    print("\n== Diebold-Mariano p-values, FULL TEST (two-sided, HLN). Negative sign = LLM model better")
    dmrows=[]
    for cand in ["LLM agent ensemble (mean of runs)"]+AG:
        for h in HS:
            I=ids("Full test 2022-Oct 2026",h); e1=err(cand,h,I)
            best=min(BENCH,key=lambda b:rel(b,h,I))
            for b in BENCH+["Random walk","Random-search agent (static)"]:
                e2=err(b,h,I); dmrows.append(dict(model=cand,h=h,vs=b+(" [best]" if b==best else ""),diff=np.sign(np.mean(e1**2)-np.mean(e2**2)),p=dm(e1,e2,h)))
    DM=pd.DataFrame(dmrows); DM.to_csv(F+"final_dm.csv",index=False)
    print(DM[DM.model.str.contains("ensemble")].pivot_table(index="vs",columns="h",values="p").round(3).to_string())
    print(DM[DM.model.str.contains("ensemble")].pivot_table(index="vs",columns="h",values="diff").to_string())
