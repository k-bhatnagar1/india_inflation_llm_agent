import numpy as np, pandas as pd
exec(open("analyze.py").read().split("rows=[]")[0])   # reuse loaders/definitions (M, ids, rel, dm ...)
for b in ["B1","B2"]:
    q=np.load(F+f"preds_{b}.npz",allow_pickle=True); M["Post-shock LLM agent "+b]={h:q[f"h{h}"] for h in HS}
M["Post-shock ensemble (B1,B2)"]={h:np.mean([M["Post-shock LLM agent B1"][h],M["Post-shock LLM agent B2"][h]],axis=0) for h in HS}
P24=range(pos("2024-01-01"),N)
def ids2(h,lo=None,hi=None):
    o=[i for i in P24 if i+h<N and not np.isnan(off[i+h])]
    return [i for i in o if lo is None or pd.Timestamp(lo)<=dates[i+h]<=pd.Timestamp(hi)]
rows=[]
for w,(lo,hi) in {"Origins Jan 2024-Oct 2026":(None,None),"Iran war (targets Mar-Oct 2026)":("2026-03-01","2026-10-01")}.items():
    for h in HS:
        I=ids2(h,lo,hi)
        for m in ["SARIMA airline on CPI index","Random forest","AR (BIC)","ARIMA(1,0,1)","VAR(2)","Ridge (macro vars)","Average of 5 benchmarks","LLM agent ensemble (mean of runs)","Post-shock LLM agent B1","Post-shock LLM agent B2","Post-shock ensemble (B1,B2)"]:
            rows.append(dict(window=w,h=h,n=len(I),model=m,rel=rel(m,h,I)))
T=pd.DataFrame(rows); T.to_csv(F+"final_results_B.csv",index=False)
for w in T.window.unique(): print("\n==",w, dict(T[T.window==w].groupby("h").n.first())); print(T[T.window==w].pivot_table(index="model",columns="h",values="rel").round(3).to_string())
print("\nDM: post-shock ensemble vs pre-shock A ensemble, origins 2024+")
for h in HS:
    I=ids2(h); print(h, round(dm(err("Post-shock ensemble (B1,B2)",h,I),err("LLM agent ensemble (mean of runs)",h,I),h),3), "B better" if np.mean(err("Post-shock ensemble (B1,B2)",h,I)**2)<np.mean(err("LLM agent ensemble (mean of runs)",h,I)**2) else "A better")
# mean forecast bias at h=12 (anchor story)
for m in ["LLM agent ensemble (mean of runs)","Post-shock ensemble (B1,B2)","Ridge (macro vars)"]:
    I=ids2(12); print("bias h=12",m,round(float(np.mean(err(m,12,I))),2))
