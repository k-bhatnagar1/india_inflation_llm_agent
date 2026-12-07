exec(open("figs2.py").read().split("# ---------- FIG 1")[0])
import json
from matplotlib.animation import FuncAnimation, PillowWriter
S="SARIMA airline on CPI index"
L=[json.loads(l) for l in open("/home/claude/agents/a2/log.jsonl")]
lab=["index-path model (base effect + food/non-food)","food prices revert after spikes","core trend over 12 months","food momentum: last month only","anchor = 4% + recent average",
     "median seasonal factors","faster core reversion to 4%","mix with ARIMA at long horizons","persistent food trend","strip one-off oil from core",
     "add rupee pass-through","shrink noisy seasonal factors","2x12 seasonal filter","edge fix for seasonals","oil spread over 2 months","core trend over 24 months","slower core reversion"]
I={h:ids("Full test 2022-Oct 2026",h) for h in HS}
fr=[("data",k) for k in range(8)]+[("hill",k) for k in range(len(L)) for _ in range(2)]+[("hold",0)]*4+[("test",k) for k in range(0,55,2)]+[("hold2",0)]*3+[("res",k) for k in range(4)]+[("res",4)]*10
fig=plt.figure(figsize=(9,5))
def draw(f):
    fig.clf(); st,k=fr[f]; ax=fig.add_axes([0.09,0.13,0.88,0.7])
    step={"data":1,"hill":2,"hold":2,"test":3,"hold2":3,"res":4}[st]
    fig.text(0.02,0.94,["","Step 1 of 4: the data the agent is allowed to see","Step 2 of 4: the agent writes programs; the evaluator keeps only improvements",
             "Step 3 of 4: final program forecasts 2022-26 once, month by month","Step 4 of 4: error vs random walk on the unseen test (lower = better)"][step],fontsize=11,fontweight="bold")
    fig.text(0.02,0.885,"LLM research agent hill-climbing India's CPI inflation forecasts",fontsize=8.5,color="#52514e")
    if st=="data":
        n=int(pos("2014-01-01")+(pos("2021-12-01")-pos("2014-01-01"))*(k+1)/8)
        ax.plot(dates[pos("2014-01-01"):n+1],off[pos("2014-01-01"):n+1],color="#0b0b0b",lw=2); ax.set_xlim(pd.Timestamp("2014-01-01"),pd.Timestamp("2022-01-01")); ax.set_ylim(0,12)
        ax.axvspan(pd.Timestamp("2017-01-01"),pd.Timestamp("2021-12-31"),color=BLUE,alpha=.07,lw=0); ax.text(pd.Timestamp("2017-03-01"),11,"validation years (scored)",fontsize=8,color=BLUE)
        ax.text(pd.Timestamp("2014-03-01"),11,"explore freely",fontsize=8,color="#52514e"); ax.set_ylabel("CPI inflation, YoY %")
        ax.text(pd.Timestamp("2014-03-01"),0.6,"+ food CPI, month-on-month changes, Brent crude, rupee per dollar",fontsize=8,color="#52514e")
    elif st in("hill","hold"):
        kk=len(L)-1 if st=="hold" else k; xs=np.arange(1,kk+2); sc=np.array([L[j]["score"] for j in range(kk+1)]); kp=np.array([L[j]["kept"] for j in range(kk+1)])
        ax.axhline(0.874,color=ORANGE,ls="--",lw=1.3); ax.text(17.6,0.885,"ARIMA",fontsize=8,va="bottom"); ax.axhline(1,color=GRAY,ls=":"); ax.text(17.6,1.01,"random walk",fontsize=8,va="bottom")
        ax.step(xs,np.minimum.accumulate(sc),where="post",color=BLUE,lw=2.2)
        ax.scatter(xs[~kp],sc[~kp],color="#c3c2b7",s=36,zorder=3); ax.scatter(xs[kp],sc[kp],color=BLUE,s=50,zorder=4,edgecolor="#fcfcfb")
        r=L[kk]; ax.text(0.6,0.62,f"Try {kk+1}: {lab[kk]}  ->  {r['score']:.3f}  {'KEPT' if r['kept'] else 'rejected'}",fontsize=9,color=BLUE if r["kept"] else "#52514e",fontweight="bold")
        ax.set_xlim(0.5,20.5); ax.set_ylim(0.6,1.05); ax.set_xlabel("program number (agent A2)"); ax.set_ylabel("validation error vs random walk")
    elif st in("test","hold2"):
        kk=54 if st=="hold2" else k; h=3; t0=pos("2022-01-01"); idx=[i for i in range(t0,N-h)][:kk+1]
        ax.plot(dates[t0:],off[t0:],color="#c3c2b7",lw=1.5,ls="--"); ax.plot([dates[i+h] for i in idx],[off[i+h] for i in idx],color="#0b0b0b",lw=2,label="actual")
        ax.plot([dates[i+h] for i in idx],[M[S][h][i] for i in idx],color=ORANGE,lw=1.5,label="seasonal ARIMA")
        ax.plot([dates[i+h] for i in idx],[M[ENS][h][i] for i in idx],color=BLUE,lw=2,label="LLM agents (avg of 4)")
        ax.set_ylim(-0.5,9); ax.set_xlim(pd.Timestamp("2022-01-01"),pd.Timestamp("2026-12-01")); ax.legend(fontsize=8,frameon=False,loc="upper right"); ax.set_ylabel("CPI inflation, YoY %"); ax.set_title("3-month-ahead forecasts",loc="left",fontsize=9)
    else:
        x=np.arange(4); w=0.38; vb=[min(rel(b,h,I[h]) for b in BENCH) for h in HS]; ve=[rel(ENS,h,I[h]) for h in HS]
        for j in range(min(k,4)):
            ax.bar(x[j]-w/2,vb[j],w-0.03,color="#7a7974"); ax.bar(x[j]+w/2,ve[j],w-0.03,color=BLUE)
            ax.text(x[j]-w/2,vb[j]+0.02,f"{vb[j]:.2f}",ha="center",fontsize=9); ax.text(x[j]+w/2,ve[j]+0.02,f"{ve[j]:.2f}",ha="center",fontsize=9,fontweight="bold")
        ax.bar([0],[0],color="#7a7974",label="best of 11 conventional models"); ax.bar([0],[0],color=BLUE,label="LLM agents (avg of 4)")
        ax.axhline(1,color="#0b0b0b",lw=1); ax.set_xticks(x); ax.set_xticklabels(["1 month","3 months","6 months","12 months"]); ax.set_ylim(0,1.35); ax.legend(fontsize=8,frameon=False,loc="upper right"); ax.set_ylabel("RMSE vs random walk")
an=FuncAnimation(fig,draw,frames=len(fr),interval=300); an.save(O+"anim_pipeline.gif",writer=PillowWriter(fps=3.5),dpi=85); print("ok",len(fr))
