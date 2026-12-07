import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("figs.py").read().split("# ---- Fig A")[0])
exec(open("analyze.py").read().split("rows=[]")[0])
for b in ["B1","B2"]:
    q=np.load(F+f"preds_{b}.npz",allow_pickle=True); M["B "+b]={h:q[f"h{h}"] for h in HS}
M["B ens"]={h:np.mean([M["B B1"][h],M["B B2"][h]],axis=0) for h in HS}
ENS="LLM agent ensemble (mean of runs)"; G2=GRAY
def loadlog(ws): return [json.loads(l) for l in open(ws+"/log.jsonl")]
# ---------- FIG 1: hill climbing small multiples
ann={"a1":{1:("index-path model: exact base effect,\nfood / non-food split",(1.2,0.95)),8:("food: no momentum,\ndrifts at 4% target",(6.5,0.81)),13:("strip one-off oil\nfrom core trend",(12.5,0.79))},
     "a2":{1:("index-path model",(2.0,0.93)),4:("food shocks fade\nin about 1 month",(5.0,0.81)),12:("shrink noisy\nseasonal factors",(10.5,0.79)),16:("slow 24-month\ncore trend",(15.0,0.75))},
     "a3":{1:("headline-only index path",(1.5,0.95)),2:("split food / non-food",(4.5,0.86)),15:("2x12 seasonal filter",(12.5,0.80)),19:("long-memory\ncore trend",(17.5,0.76))},
     "a4":{1:("index-path model,\nanchor = half 4%, half trailing mean",(1.5,0.93)),3:("pure 4% RBI target anchor",(5.0,0.82)),16:("stronger seasonal\nshrinkage",(13.5,0.79))}}
fig,axs=plt.subplots(2,2,figsize=(12,7.6),sharey=True)
for ax,a in zip(axs.flat,["a1","a2","a3","a4"]):
    L=loadlog("/home/claude/agents/"+a); xs=np.array([r["n"] for r in L]); sc=np.array([r["score"] if r["score"] else np.nan for r in L])
    kept=np.array([r["kept"] for r in L]); best=np.minimum.accumulate(np.where(np.isnan(sc),9,sc))
    ax.axhline(1.0,color=G2,lw=1,ls=":"); ax.axhline(0.874,color=ORANGE,lw=1.4,ls="--")
    ax.text(xs.max()+0.6,0.874,"ARIMA\n0.874",fontsize=8,color="#52514e",va="center"); ax.text(xs.max()+0.6,1.0,"random\nwalk",fontsize=8,color="#52514e",va="center")
    ax.step(xs,best,where="post",color=BLUE,lw=2.2,zorder=2)
    ax.scatter(xs[~kept],np.clip(sc[~kept],None,1.05),s=26,color="#c3c2b7",zorder=3,label="rejected attempt")
    ax.scatter(xs[kept],sc[kept],s=46,color=BLUE,edgecolor="#fcfcfb",lw=1.5,zorder=4,label="kept (new best)")
    for n,(t,xy) in ann[a].items():
        y=sc[xs==n][0]; ax.annotate(t,(n,y),xytext=xy,fontsize=7.8,color="#0b0b0b",arrowprops=dict(arrowstyle="-",color="#9a9893",lw=0.8,shrinkA=2,shrinkB=3))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_title(f"Agent {a.upper()}: {len(L)} programs evaluated, final {np.nanmin(sc):.3f}",loc="left",fontsize=10)
    ax.set_xlim(0.3,xs.max()+3.2); ax.set_ylim(0.6,1.07); ax.set_xlabel("evaluation #",fontsize=9)
axs[0,0].set_ylabel("validation error vs random walk\n(lower = better)"); axs[1,0].set_ylabel("validation error vs random walk\n(lower = better)")
axs[0,0].legend(fontsize=8,frameon=False,loc="lower left")
fig.suptitle("Four independent LLM agents hill-climbing on 2017-21 data (each point = one program the agent wrote)",x=0.01,ha="left",fontweight="bold",fontsize=11.5)
plt.tight_layout(); plt.savefig(O+"fig1_hillclimbing.png",dpi=170); plt.close()
# ---------- FIG 2: test results by horizon
I={h:ids("Full test 2022-Oct 2026",h) for h in HS}
PRE=["AR (BIC)","ARIMA(1,0,1)","VAR(2)","Ridge (macro vars)","Average of 5 benchmarks"]
short={"AR (BIC)":"AR","ARIMA(1,0,1)":"ARIMA","VAR(2)":"VAR","Ridge (macro vars)":"Ridge","Average of 5 benchmarks":"Avg of 5","SARIMA airline on CPI index":"SARIMA","Random forest":"Rand. forest","Gradient boosting":"GBM","Constant 4% (RBI target)":"Const 4%"}
bpre={h:min(PRE,key=lambda b:rel(b,h,I[h])) for h in HS}; ball={h:min(BENCH,key=lambda b:rel(b,h,I[h])) for h in HS}
fig,ax=plt.subplots(figsize=(10.5,4.9)); x=np.arange(4); w=0.26
series=[([rel(bpre[h],h,I[h]) for h in HS],"#c3c2b7","Best standard benchmark (AR, ARIMA, VAR, ridge, average)",bpre),
        ([rel(ball[h],h,I[h]) for h in HS],"#7a7974","Best of all 11 conventional models (incl. seasonal ARIMA, random forest)",ball),
        ([rel(ENS,h,I[h]) for h in HS],BLUE,"LLM agents (average of 4 runs)",None)]
for k,(v,c,l,lab) in enumerate(series):
    ax.bar(x+(k-1)*w,v,w-0.03,color=c,label=l,zorder=2)
    for xi,vi,h in zip(x+(k-1)*w,v,HS):
        top=max([vi]+([rel("LLM agent "+a,h,I[h]) for a in ["A1","A2","A3","A4"]] if k==2 else []))
        ax.text(xi,top+0.015,f"{vi:.2f}",ha="center",fontsize=8.5,color="#0b0b0b",fontweight="bold" if k==2 else "normal")
        if lab: ax.text(xi,0.03,short[lab[h]],ha="center",va="bottom",rotation=90,fontsize=7.5,color="#0b0b0b" if k==0 else "#fcfcfb")
for j,a in enumerate(["A1","A2","A3","A4"]):
    ax.scatter(x+w+np.linspace(-0.07,0.07,4)[j],[rel("LLM agent "+a,h,I[h]) for h in HS],s=16,color="#0b0b0b",zorder=4,label="individual LLM runs" if j==0 else None)
ax.axhline(1,color="#0b0b0b",lw=1); ax.text(3.45,1.005,"random walk = 1.0",fontsize=8,ha="right",va="bottom",color="#52514e")
ax.set_xticks(x); ax.set_xticklabels([f"{h} month{'s' if h>1 else ''} ahead" for h in HS]); ax.set_ylim(0,1.2)
ax.set_ylabel("RMSE relative to random walk\n(lower = better)"); ax.legend(fontsize=7.8,frameon=False,loc="upper center",ncol=2,bbox_to_anchor=(0.5,1.03))
ax.set_title("Unseen test, Jan 2022 to Oct 2026: LLM agents have the lowest error at every horizon",loc="left")
plt.tight_layout(); plt.savefig(O+"fig2_test_results.png",dpi=170); plt.close()
# ---------- FIG 7: overall ranking (geometric mean across horizons)
R=pd.read_csv(F+"overall_ranking.csv"); R=R[~R.model.str.contains("Unobserved")].sort_values("geo_mean_all_h",ascending=False)
lab={"LLM agent ensemble (mean of runs)":"LLM agents, average of 4","Random-search agent (static)":"Earlier random-search agent (ours)"}
fig,ax=plt.subplots(figsize=(9,6.2)); yy=np.arange(len(R))
cols=[BLUE if m.startswith("LLM") else (AQUA if "Random-search" in m else "#9a9893") for m in R.model]
ax.barh(yy,R.geo_mean_all_h,color=cols,height=0.7,zorder=2)
for yi,v in zip(yy,R.geo_mean_all_h): ax.text(v+0.01,yi,f"{v:.2f}",va="center",fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels([lab.get(m,m) for m in R.model],fontsize=8.5); ax.axvline(1,color="#0b0b0b",lw=1)
ax.set_xlabel("Average error across 1, 3, 6 and 12 months (RMSE vs random walk, geometric mean; lower = better)",fontsize=8.5)
fig.suptitle("Overall 2022-26 test ranking: all four LLM runs beat every conventional model",x=0.01,ha="left",fontweight="bold",fontsize=10.5); ax.grid(axis="y",visible=False)
plt.tight_layout(); plt.savefig(O+"fig7_overall_ranking.png",dpi=170); plt.close()
# ---------- FIG 3: forecasts vs actual, 3m and 12m
fig,axs=plt.subplots(2,1,figsize=(11,7),sharex=True); t0=pos("2022-01-01")
for ax,h,bm in [(axs[0],3,"SARIMA airline on CPI index"),(axs[1],12,"Random forest")]:
    tg=[i+h for i in range(t0,N-h)]; dd=[dates[t] for t in tg]
    ax.axvspan(pd.Timestamp("2022-02-01"),pd.Timestamp("2022-12-31"),color=YEL,alpha=.13,lw=0); ax.axvspan(pd.Timestamp("2026-03-01"),pd.Timestamp("2026-10-31"),color="#e34948",alpha=.10,lw=0)
    ax.plot(dates[t0:],off[t0:],color="#0b0b0b",lw=2.2,label="Actual CPI inflation")
    ax.plot(dd,[M[bm][h][i] for i in range(t0,N-h)],color=ORANGE,lw=1.6,label=f"{short.get(bm,bm)}")
    ax.plot(dd,[M[ENS][h][i] for i in range(t0,N-h)],color=BLUE,lw=2,label="LLM agents (average of 4)")
    ax.axhline(4,color=G2,lw=1,ls=":"); ax.text(pd.Timestamp("2023-02-01"),4.05,"RBI target 4%",fontsize=7.5,ha="left",color="#52514e",va="bottom")
    ax.set_title(f"{h}-month-ahead forecasts, plotted at the month being forecast",loc="left",fontsize=10); ax.set_ylabel("YoY %"); ax.set_ylim(-1.2,8.6); ax.legend(fontsize=8,frameon=False,loc="lower left",ncol=3)
axs[0].text(pd.Timestamp("2022-02-10"),axs[0].get_ylim()[1]*0.93,"Ukraine shock",fontsize=8,color="#52514e"); axs[0].text(pd.Timestamp("2026-03-05"),axs[0].get_ylim()[1]*0.93,"Iran war",fontsize=8,color="#52514e")
plt.tight_layout(); plt.savefig(O+"fig3_forecasts_vs_actual.png",dpi=170); plt.close()
print("figs 1-3,7 ok",ball)
