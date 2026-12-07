exec(open("figs2.py").read().split("# ---------- FIG 1")[0])
from matplotlib.animation import FuncAnimation, PillowWriter
t0=pos("2022-01-01"); O0=list(range(t0,N-1))
fig,ax=plt.subplots(figsize=(9,4.6))
def draw(k):
    ax.clear(); i=O0[k]; lo=pos("2020-01-01")
    ax.plot(dates[lo:i+1],off[lo:i+1],color="#0b0b0b",lw=2.2,label="Inflation known at forecast date")
    ax.plot(dates[i:],off[i:],color="#c3c2b7",lw=1.5,ls="--",label="What actually happened (hidden from models)")
    hs=[h for h in HS if i+h<N]
    for m,c,l in [("ARIMA(1,0,1)",ORANGE,"ARIMA forecast"),(ENS,BLUE,"LLM agents' forecast")]:
        ax.plot([dates[i]]+[dates[i+h] for h in hs],[off[i] if not np.isnan(off[i]) else cur[i]]+[M[m][h][i] for h in hs],color=c,lw=2,marker="o",ms=5,label=l)
    ax.axvline(dates[i],color="#9a9893",lw=0.8); ax.axhline(4,color="#9a9893",ls=":",lw=1)
    ax.axvspan(pd.Timestamp("2026-03-01"),pd.Timestamp("2026-10-31"),color="#e34948",alpha=.08,lw=0)
    ax.set_xlim(pd.Timestamp("2020-01-01"),pd.Timestamp("2027-11-01")); ax.set_ylim(-1,9); ax.set_ylabel("CPI inflation, YoY %")
    ax.set_title(f"Walk-forward test: forecast made in {dates[i].strftime('%b %Y')} for 1, 3, 6 and 12 months ahead",loc="left",fontsize=10)
    ax.legend(fontsize=7.5,frameon=False,loc="upper left",ncol=2)
an=FuncAnimation(fig,draw,frames=len(O0),interval=250); an.save(O+"anim_walkforward_llm.gif",writer=PillowWriter(fps=4),dpi=90); print("gif ok",len(O0))
