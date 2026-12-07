import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"]="DejaVu Sans"
BLUE,ORANGE,GREEN,GRAY,INK="#2a78d6","#eb6834","#1baf7a","#9a9893","#0b0b0b"
fig,ax=plt.subplots(figsize=(13,6.6),facecolor="white"); ax.set_xlim(0,13); ax.set_ylim(0,6.6); ax.axis("off")
def box(x,y,w,h,title,body,fc,ec,tsize=12.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.18",fc=fc,ec=ec,lw=2))
    ax.text(x+w/2,y+h-0.32,title,ha="center",va="top",fontsize=tsize,fontweight="bold",color=INK)
    ax.text(x+w/2,y+h-0.78,body,ha="center",va="top",fontsize=10.5,color="#3d3d3a",linespacing=1.45)
def arr(a,b,rad=0,c="#52514e",lw=2):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=20,color=c,lw=lw,connectionstyle=f"arc3,rad={rad}"))
# stage labels
for x,t in [(1.45,"1  INPUT"),(6.1,"2  HILL-CLIMBING LOOP  (2017-2021 validation)"),(11.1,"3  ONE-SHOT TEST")]:
    ax.text(x,6.3,t,ha="center",fontsize=11,fontweight="bold",color=GRAY)
ax.plot([2.95,2.95],[0.3,6.1],color="#e6e5e0",lw=1.5); ax.plot([9.35,9.35],[0.3,6.1],color="#e6e5e0",lw=1.5)
# input
box(0.15,2.2,2.6,3.6,"Data to Dec 2021","Indian CPI\nfood CPI\nBrent crude\nrupee / dollar\n\n+ research brief\n(task and rules)","#f3f2ee",GRAY)
# loop
box(3.5,3.65,2.7,2.15,"LLM agent","explores data,\nforms a hypothesis,\nwrites Python\nforecast(data, h)","#e4eefb",BLUE)
box(6.6,3.65,2.5,2.15,"Evaluator","runs the code,\nonly past data at\neach forecast date,\nscores vs random walk","#f3f2ee",GRAY)
box(5.05,0.75,2.7,2.05,"Keep or reject","better score: KEEP\nworse score: reject\n(max 30 tries)","#f3f2ee",GRAY)
arr((6.2,4.75),(6.6,4.75)); ax.text(6.4,5.95,"",ha="center")
arr((7.85,3.65),(7.0,2.8),rad=-0.15); ax.text(7.95,3.1,"score",fontsize=9.5)
arr((5.05,1.8),(4.6,3.65),rad=-0.25); ax.text(3.15,1.6,"feedback:\nnext\nhypothesis",fontsize=9.5,ha="left",color="#3d3d3a")
ax.text(6.15,0.3,"Agent A2:  0.835 → 0.806 → 0.725 → ... → 0.654   (ARIMA 0.874)",ha="center",fontsize=10,color=BLUE,fontweight="bold")
arr((2.75,4.0),(3.5,4.6))
# test
box(9.75,3.65,2.95,2.15,"Final model","the best program,\nfrozen, never\nchanged again","#f3f2ee",GRAY)
box(9.75,0.75,2.95,2.3,"Test once","Jan 2022 - Oct 2026\nvs 11 conventional models\n\nresult: 11% lower\nerror overall","#fdeee7",ORANGE)
arr((7.75,1.8),(9.75,4.2),rad=0.25); ax.text(8.0,1.05,"after the\nlast try",fontsize=9.5,ha="left",color="#3d3d3a"); arr((11.22,3.65),(11.22,3.05))

plt.savefig("figs/fig0_method_diagram.png",dpi=170,bbox_inches="tight",facecolor="white"); plt.close(); print("ok")
