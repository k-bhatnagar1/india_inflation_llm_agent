exec(open("figs2.py").read().split("# ---------- FIG 1")[0])
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
S="SARIMA airline on CPI index"
# ---------- worked examples
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
cases=[("2025-04-01","Success: forecast made Apr 2025 for Jul 2025","Summer 2024 food spike (m/m +0.5, +1.3, +1.5%)\ndrops out of the 12-month window: agents expect\ninflation to fall sharply."),
       ("2026-05-01","Failure: forecast made May 2026 for Aug 2026","Oil shock building (Iran war). Agents assume food\nshocks fade and inflation drifts to 4%, so they\nunder-predict the rise.")]
for ax,(o,title,note) in zip(axs,cases):
    i=pos(o); h=3; lo=i-11
    ax.plot(dates[lo:i+1],off[lo:i+1],color="#0b0b0b",lw=2.2,marker="o",ms=3.5,label="Known at forecast date")
    t=dates[i+h]
    for v,c,l,mk in [(off[i],GRAY,"Random walk","s"),(M[S][h][i],ORANGE,"Seasonal ARIMA","D"),(M[ENS][h][i],BLUE,"LLM agents (avg of 4)","o")]:
        ax.plot([dates[i],t],[off[i],v],color=c,lw=1.3,ls="--"); ax.scatter([t],[v],color=c,s=60,marker=mk,zorder=4,label=f"{l}: {v:.2f}%")
    ax.scatter([t],[off[i+h]],color="#0b0b0b",marker="*",s=220,zorder=5,label=f"Actual: {off[i+h]:.2f}%")
    ax.axvline(dates[i],color="#c3c2b7",lw=1); ax.set_title(title,loc="left",fontsize=10); ax.set_ylabel("CPI inflation, YoY %")
    ax.text(0.02,0.04 if "Success" in title else 0.97,note,transform=ax.transAxes,fontsize=8,color="#52514e",va="bottom" if "Success" in title else "top")
    ax.legend(fontsize=7.5,frameon=False,loc="upper right")
axs[0].set_ylim(0,7.2); axs[1].set_ylim(0,7.0); axs[1].legend(fontsize=7.5,frameon=False,loc="lower right")
fig.suptitle("Worked examples, 3 months ahead (chosen by rule: largest win and largest loss vs seasonal ARIMA on the test set)",x=0.01,ha="left",fontsize=10.5,fontweight="bold")
plt.tight_layout(); plt.savefig(O+"fig8_worked_examples.png",dpi=170); plt.close()
# ---------- method diagram
fig,ax=plt.subplots(figsize=(12,5.2)); ax.set_xlim(0,12); ax.set_ylim(0,5.5); ax.axis("off")
def box(x,y,w,h,title,body,fc,ec):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=1.6))
    ax.text(x+w/2,y+h-0.28,title,ha="center",va="top",fontsize=10,fontweight="bold",color="#0b0b0b")
    ax.text(x+w/2,y+h-0.68,body,ha="center",va="top",fontsize=8,color="#52514e",linespacing=1.4)
def arrow(a,b,txt="",rad=0,ty=0.15):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=16,color="#52514e",lw=1.4,connectionstyle=f"arc3,rad={rad}"))
    if txt: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+ty,txt,ha="center",fontsize=7.8,color="#0b0b0b")
box(0.1,2.7,2.4,2.0,"1. Data + brief","Indian CPI, food CPI,\nBrent, INR/USD\nmonthly, only to Dec 2021\n+ research brief\n(task, rules, domain facts)","#f3f2ee","#9a9893")
box(3.2,2.7,2.6,2.0,"2. LLM agent","explores 2011-16 data,\nforms a hypothesis,\nwrites forecast(data, h)\nin Python","#e4eefb",BLUE)
box(6.5,2.7,2.6,2.0,"3. Evaluator","feeds only rows up to each\nforecast date; scores on\n2017-21 vs random walk;\nlogs note, score, code","#f3f2ee","#9a9893")
box(9.8,2.7,2.1,2.0,"4. Keep or reject","keep as best.py\nonly if score\nimproves\n(budget: 30 tries)","#f3f2ee","#9a9893")
box(3.2,0.15,5.9,1.6,"5. One-shot test (after the agent stops)","final best.py, unchanged, forecasts Jan 2022 - Oct 2026 month by month;\ncompared with 11 conventional models (ARIMA, VAR, seasonal ARIMA, random forest, ...)","#fdeee7",ORANGE)
arrow((2.5,3.75),(3.2,3.75)); arrow((5.8,3.75),(6.5,3.75),"program"); arrow((9.1,3.75),(9.8,3.75),"score")
ax.plot([10.85,10.85,4.5],[4.7,5.05,5.05],color="#52514e",lw=1.4); arrow((4.5,5.05),(4.5,4.72)); ax.text(7.7,5.15,"score + kept/rejected fed back: next hypothesis",ha="center",fontsize=8,color="#0b0b0b")

arrow((10.85,2.7),(9.1,1.4),"final best.py",rad=-0.2,ty=-0.05)
ax.text(0.1,0.3,"Hill climbing on code:\nthe agent proposes,\nthe evaluator decides.",fontsize=8.5,color="#2a78d6",fontweight="bold")
plt.tight_layout(); plt.savefig(O+"fig0_method_diagram.png",dpi=170); plt.close()
# ---------- hero image
fig,ax=plt.subplots(figsize=(12,5)); t0=pos("2016-01-01")
rng=np.random.default_rng(3)
for a in ["A1","A2","A3","A4"]:
    for h in [3,6,12]:
        idx=list(range(t0,N-h,1)); ax.plot([dates[i+h] for i in idx],[M["LLM agent "+a][h][i] for i in idx],color=BLUE,alpha=0.12,lw=1)
ax.plot(dates[t0:],off[t0:],color="#0b0b0b",lw=3)
ax.axvline(pd.Timestamp("2022-01-01"),color="#9a9893",lw=1,ls="--"); ax.text(pd.Timestamp("2021-12-01"),9.3,"what the agents saw  |  what they had to forecast",ha="center",fontsize=11,color="#52514e")
ax.set_ylim(-0.5,10); ax.set_yticks([]); ax.set_xticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.grid(False)
ax.text(dates[t0],0.1,"India CPI inflation (black) and 3-, 6- and 12-month forecasts from four LLM research agents (blue)",fontsize=10,color="#52514e")
plt.tight_layout(); plt.savefig(O+"fig_hero.png",dpi=170); plt.close(); print("ok")
