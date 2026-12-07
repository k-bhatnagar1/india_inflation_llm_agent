import numpy as np, pandas as pd, json
from scipy import stats
W="/home/claude/work/"; F=W+"final/"
D=pd.read_csv(W+"full_data.csv",parse_dates=["date"]).set_index("date"); dates=D.index; N=len(D)
off=pd.read_csv(W+"macro_agent/data/raw/cpi_yoy_official.csv",parse_dates=["date"]).set_index("date").value.reindex(dates).values
cur=D.cpi_yoy.values; HS=[1,3,6,12]; t0=dates.get_loc(pd.Timestamp("2022-01-01"))
P={k:np.load(F+f"preds_{k}.npz",allow_pickle=True) for k in ["A1","A2","A3","A4","N1","N2"]}
xb=np.load(F+"extra_bench.npz")
M={k:{h:P[k][f"h{h}"] for h in HS} for k in P}
M["A ensemble"]={h:np.mean([M[k][h] for k in ["A1","A2","A3","A4"]],0) for h in HS}
M["N ensemble"]={h:np.mean([M[k][h] for k in ["N1","N2"]],0) for h in HS}
M["SARIMA"]={h:xb[f"sarima_{h}"] for h in HS}
def ids(h): return [i for i in range(t0,N) if i+h<=N-1 and not np.isnan(off[i+h])]
def rel(m,h):
    I=ids(h); e=np.array([M[m][h][i]-off[i+h] for i in I]); r=np.array([cur[i]-off[i+h] for i in I]); return np.sqrt(np.mean(e**2))/np.sqrt(np.mean(r**2))
def dm(a,b,h):
    I=ids(h); e1=np.array([M[a][h][i]-off[i+h] for i in I]); e2=np.array([M[b][h][i]-off[i+h] for i in I])
    d=e1**2-e2**2; n=len(d); m=d.mean(); g=[((d-m)[k:]*(d-m)[:n-k]).mean() for k in range(h)]; v=(g[0]+2*sum(g[1:]))/n
    s=m/np.sqrt(v)*np.sqrt((n+1-2*h+h*(h-1)/n)/n); return float(2*(1-stats.t.cdf(abs(s),n-1)))
rows=[]
for m in ["N1","N2","N ensemble","A1","A2","A3","A4","A ensemble","SARIMA"]:
    r={h:rel(m,h) for h in HS}; r["overall"]=float(np.exp(np.mean(np.log(list(r.values()))))); r["model"]=m; rows.append(r)
T=pd.DataFrame(rows).set_index("model")[[1,3,6,12,"overall"]]; print(T.round(3).to_string()); T.to_csv(F+"results_N.csv")
for h in HS: print("DM N ens vs A ens h",h,round(dm("N ensemble","A ensemble",h),3)," N ens vs SARIMA",round(dm("N ensemble","SARIMA",h),3))
for a in ["n1","n2"]:
    L=[json.loads(l) for l in open(f"/home/claude/agents/{a}/log.jsonl")]
    print(a,"tries",len(L),"best val",round(min(x["score"] for x in L if x["score"] is not None),4))
