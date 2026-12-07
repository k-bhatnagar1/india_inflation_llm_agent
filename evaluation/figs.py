import json, glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#9a9893","axes.labelcolor":"#52514e","xtick.color":"#52514e","ytick.color":"#52514e","axes.titleweight":"bold",
  "axes.titlesize":11,"axes.grid":True,"grid.color":"#e6e5e0","grid.linewidth":0.8,"figure.facecolor":"#fcfcfb","axes.facecolor":"#fcfcfb","savefig.facecolor":"#fcfcfb"})
BLUE,ORANGE,AQUA,YEL,MAG,GRAY,INK="#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#9a9893","#0b0b0b"
F="/home/claude/work/final/"; O=F+"figs/"
# ---- Fig A: hill-climbing curves (validation score per evaluation) for the 4 A agents
def loadlog(ws): return [json.loads(l) for l in open(ws+"/log.jsonl")] if os.path.exists(ws+"/log.jsonl") else []
def hill(names,ref,title,fn):
    fig,ax=plt.subplots(figsize=(9,4.6)); cols=[BLUE,ORANGE,AQUA,MAG]
    for k,nm in enumerate(names):
        L=loadlog("/home/claude/agents/"+nm.lower())
        if not L: continue
        xs=[r["n"] for r in L]; sc=[r["score"] if r["score"] is not None else np.nan for r in L]
        best=np.fmin.accumulate(np.where(np.isnan(sc),np.inf,sc))
        ax.step(xs,best,where="post",color=cols[k],lw=2,label=f"Agent {nm}: best so far")
        ok=[(x,s) for x,s,r in zip(xs,sc,L) if not np.isnan(s) and s<1.6]
        kept=[(x,s) for x,s,r in zip(xs,sc,L) if r["kept"]]
        ax.scatter([a for a,_ in ok],[b for _,b in ok],s=14,color=cols[k],alpha=.35,lw=0)
        ax.scatter([a for a,_ in kept],[b for _,b in kept],s=40,facecolor=cols[k],edgecolor="#fcfcfb",lw=1.5,zorder=3)
    for v,lab,c in ref: ax.axhline(v,color=c,lw=1.2,ls="--"); ax.text(30.6,v,lab,va="center",fontsize=8.5,color="#52514e")
    ax.set_xlim(0.5,30.5); ax.set_xlabel("Evaluation number (each = one program the agent wrote and submitted)")
    ax.set_ylabel("Validation score (RMSE vs random walk,\ngeometric mean over 1/3/6/12m; lower = better)")
    ax.set_title(title,loc="left"); ax.legend(fontsize=8,frameon=False,loc="upper right"); plt.tight_layout(); plt.savefig(O+fn,dpi=170); plt.close()
hill(["A1","A2","A3","A4"],[(1.0,"Random walk",GRAY),(0.965,"AR (BIC)",GRAY),(0.874,"ARIMA",ORANGE)],
     "Hill climbing: four independent LLM agents searching for a better inflation model (2017-21 validation)","fig_hillclimb_A.png")
hill(["B1","B2"],[(1.0,"Random walk",GRAY),(0.830,"ARIMA",ORANGE)],"Re-research after the 2022 shock: agents with data to Dec 2023 (2019-23 validation)","fig_hillclimb_B.png")
print("hill ok")
