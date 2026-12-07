"""Hill-climbing evaluator (VALIDATION ONLY). Usage:
  python evaluate.py --ws <workspace dir> --prog <candidate.py> --note "why you tried this"
The candidate must define  forecast(data, h) -> float : headline CPI YoY inflation (%) h months after the last row of `data`.
`data` = DataFrame of all monthly rows up to and including the forecast origin (never later rows).
Scored on origins Jan 2017..Dec 2021 where the target month is <= Dec 2021, h in {1,3,6,12}.
Score = geometric mean over h of RMSE(candidate)/RMSE(random walk). Lower is better. Max 30 evaluations per workspace.
A candidate is KEPT (copied to best.py) only if its score beats the current best."""
import argparse, importlib.util, json, os, re, shutil, sys, time, traceback, hashlib
import numpy as np, pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); MAXE=30; HS=[1,3,6,12]
ap=argparse.ArgumentParser(); ap.add_argument("--ws",required=True); ap.add_argument("--prog",required=True); ap.add_argument("--note",required=True)
a=ap.parse_args(); ws=os.path.abspath(a.ws); os.makedirs(ws+"/history",exist_ok=True)
logp=ws+"/log.jsonl"; log=[json.loads(l) for l in open(logp)] if os.path.exists(logp) else []
if len(log)>=MAXE: sys.exit(f"Budget exhausted: {MAXE} evaluations used. Your final model is best.py.")
src=open(a.prog).read()
bad=[p for p in [r"read_csv",r"\bopen\s*\(",r"urllib|requests|socket|subprocess",r"\b20(2[2-9])\b",r"/home/",r"os\.system"] if re.search(p,src)]
if bad: sys.exit(f"REJECTED (not counted): forbidden pattern(s) {bad}. Programs may not read files, use the network, or hard-code years >= 2022.")
D=pd.read_csv(HERE+"/india_macro_to_2021-12.csv",parse_dates=["date"]).set_index("date")
off=pd.read_csv(HERE+"/india_macro_to_2021-12.csv",parse_dates=["date"]).set_index("date").cpi_yoy.copy()
off[D.cpi_yoy_imputed==1]=np.nan   # imputed months are never scored as targets
dates=D.index; last=dates.get_loc(pd.Timestamp("2021-12-01")); o0=dates.get_loc(pd.Timestamp("2017-01-01"))
spec=importlib.util.spec_from_file_location("cand",a.prog); m=importlib.util.module_from_spec(spec)
t0=time.time()
try:
    spec.loader.exec_module(m); err={h:[] for h in HS}; rw={h:[] for h in HS}
    for h in HS:
        for i in range(o0,last+1):
            t=i+h
            if t>last or np.isnan(off.iloc[t]): continue
            v=float(m.forecast(D.iloc[:i+1].copy(),h))
            if not np.isfinite(v): raise ValueError(f"non-finite forecast at origin {dates[i].date()} h={h}")
            err[h].append(v-off.iloc[t]); rw[h].append(D.cpi_yoy.iloc[i]-off.iloc[t])
            if time.time()-t0>900: raise TimeoutError("evaluation exceeded 15 minutes; make the program faster")
    rel={h:float(np.sqrt(np.mean(np.square(err[h])))/np.sqrt(np.mean(np.square(rw[h])))) for h in HS}
    score=float(np.exp(np.mean(np.log(list(rel.values()))))); status="ok"
except Exception as e:
    rel=None; score=None; status="error: "+"".join(traceback.format_exception_only(type(e),e)).strip()[:400]
n=len(log)+1; shutil.copy(a.prog,f"{ws}/history/v{n:02d}.py")
prev=[r["score"] for r in log if r["score"] is not None]; best=min(prev) if prev else None
kept=score is not None and (best is None or score<best)
if kept: shutil.copy(a.prog,ws+"/best.py")
rec={"n":n,"time":time.strftime("%H:%M:%S"),"note":a.note,"status":status,"score":score,"rel_by_h":rel,"kept":kept,"best_before":best,"sha":hashlib.sha1(src.encode()).hexdigest()[:8],"secs":round(time.time()-t0,1)}
open(logp,"a").write(json.dumps(rec)+"\n")
print(json.dumps(rec,indent=1)); print(f"\n{'KEEP -> best.py' if kept else 'REJECT (best.py unchanged)'} | evaluations used {n}/{MAXE} | best so far {min([x for x in prev+[score] if x is not None]) if (prev or score) else None}")
