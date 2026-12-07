exec(open("figs2.py").read().split("# ---------- FIG 1")[0])
from matplotlib.patches import Patch
# ---------- FIG 4: crisis windows
fig,axs=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={"width_ratios":[3,4]})
def bars(ax,win,hs,models,title,fn_ids):
    x=np.arange(len(hs)); n=len(models); w=0.8/n
    for k,(m,c,l) in enumerate(models):
        v=[rel(m,h,fn_ids(h)) for h in hs]; ax.bar(x+(k-(n-1)/2)*w,v,w-0.02,color=c,label=l,zorder=2)
        for xi,vi in zip(x+(k-(n-1)/2)*w,v): ax.text(xi,vi+0.02,f"{vi:.2f}",ha="center",fontsize=7.5)
    ax.axhline(1,color="#0b0b0b",lw=1); ax.set_xticks(x); ax.set_xticklabels([f"{h}m ahead" for h in hs]); ax.set_title(title,loc="left",fontsize=10)
    ax.legend(fontsize=7.5,frameon=False,loc="upper left")
uk=lambda h: ids("Ukraine shock (targets Feb-Dec 2022)",h)
bb={h:min(BENCH,key=lambda b:rel(b,h,uk(h))) for h in [1,3,6]}
M["_bestUK"]={h:M[bb[h]][h] if h in bb else None for h in [1,3,6]}
bars(axs[0],"uk",[1,3,6],[("_bestUK",GRAY,"Best conventional (hindsight)"),(ENS,BLUE,"LLM agents, trained to 2021")],
     "Ukraine shock, targets Feb-Dec 2022 (n = 6 to 11 months)",uk)
axs[0].set_ylim(0,1.25); axs[0].set_ylabel("RMSE relative to random walk")
P24=range(pos("2024-01-01"),N)
def ir(h): return [i for i in P24 if i+h<N and not np.isnan(off[i+h]) and pd.Timestamp("2026-03-01")<=dates[i+h]<=pd.Timestamp("2026-10-01")]
bi={h:min(BENCH,key=lambda b:rel(b,h,ir(h))) for h in HS}; M["_bestIR"]={h:M[bi[h]][h] for h in HS}
bars(axs[1],"ir",HS,[("_bestIR",GRAY,"Best conventional (hindsight)"),(ENS,BLUE,"LLM agents, trained to 2021"),("B ens",MAG,"LLM agents re-run after the shock (data to 2023)")],
     "Iran war, targets Mar-Oct 2026 (n = 8 months)",ir)
axs[1].set_ylim(0,1.25)
plt.tight_layout(); plt.savefig(O+"fig4_crisis_windows.png",dpi=170); plt.close()
print("UK best",bb,"IR best",bi)
# ---------- FIG 5: what changed after the shock: 12m forecasts 2024-26, A vs B
fig,ax=plt.subplots(figsize=(11,4.3)); h=12; tg=list(range(pos("2024-01-01"),N-h))
ax.axvspan(pd.Timestamp("2026-03-01"),pd.Timestamp("2026-10-31"),color="#e34948",alpha=.10,lw=0)
t0=pos("2024-06-01"); ax.plot(dates[t0:],off[t0:],color="#0b0b0b",lw=2.2,label="Actual CPI inflation")
ax.plot([dates[i+h] for i in tg],[M[ENS][h][i] for i in tg],color=BLUE,lw=2,label="LLM agents trained to 2021 (anchor: 4% RBI target)")
ax.plot([dates[i+h] for i in tg],[M["B ens"][h][i] for i in tg],color=MAG,lw=2,label="LLM agents re-run with data to 2023 (anchor: India's average since 2014)")
ax.axhline(4,color=GRAY,ls=":",lw=1); ax.set_ylabel("YoY %"); ax.legend(fontsize=8,frameon=False,loc="lower left")
ax.set_title("After seeing the 2022 shock, re-run agents raised their long-run anchor: worse in calm 2025, better when the Iran shock hit",loc="left",fontsize=10)
ax.text(pd.Timestamp("2026-03-08"),7.1,"Iran war",fontsize=8,color="#52514e"); ax.set_ylim(-0.5,7.6)
plt.tight_layout(); plt.savefig(O+"fig5_adaptation_12m.png",dpi=170); plt.close()
# ---------- FIG 6: convergent discovery matrix
ideas=["Forecast the index path (exact base effect)","Split food and non-food","Seasonal factors by calendar month","Anchor long run to 4% RBI target",
       "Food shocks short-lived (little or no momentum)","Shrink noisy seasonal factors","Strip one-off oil moves from core trend","Oil / rupee pass-through added forward",
       "Anchor = blend of 4% and recent inflation","Food prices revert after spikes","Food follows the non-food trend","Median (robust) seasonal factors"]
K,R,N0=2,1,0   # kept, tried-rejected, not tried
mat={"A1":[K,K,K,K,K,K,K,R,R,R,R,R],"A2":[K,K,K,K,K,K,K,R,R,R,N0,R],"A3":[K,K,K,K,K,K,N0,R,N0,K,R,N0],"A4":[K,K,K,K,K,K,N0,R,R,R,R,R]}
fig,ax=plt.subplots(figsize=(9.5,5.6)); col={K:BLUE,R:"#c3c2b7",N0:"#fcfcfb"}
for j,a in enumerate(mat):
    for i,v in enumerate(mat[a]):
        ax.add_patch(plt.Rectangle((j+0.06,len(ideas)-1-i+0.08),0.88,0.84,facecolor=col[v],edgecolor="#d9d8d3" if v==N0 else col[v],lw=1))
        ax.text(j+0.5,len(ideas)-1-i+0.5,{K:"in final model",R:"tried, rejected",N0:"not evaluated"}[v],ha="center",va="center",fontsize=7,color="#fcfcfb" if v==K else "#52514e")
ax.set_xlim(0,4); ax.set_ylim(0,len(ideas)); ax.set_xticks(np.arange(4)+0.5); ax.set_xticklabels([f"Agent {a}" for a in mat]); ax.xaxis.tick_top()
ax.set_yticks(np.arange(len(ideas))+0.5); ax.set_yticklabels(ideas[::-1],fontsize=8.5); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0); ax.axhline(len(ideas)-6,color="#0b0b0b",lw=0.8)
fig.suptitle("Convergent discovery: four runs that never saw each other kept the same six ideas",x=0.01,ha="left",fontweight="bold",fontsize=11)
plt.tight_layout(); plt.savefig(O+"fig6_convergent_discovery.png",dpi=170); plt.close()
print("figs 4-6 ok")
