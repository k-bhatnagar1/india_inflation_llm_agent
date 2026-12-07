"""ONE-SHOT TEST of agent programs on Jan 2022..Oct 2026 origins. Truncation enforced: forecast() sees rows <= origin only.
Usage: python test_eval.py name1=path1.py name2=path2.py ...   -> caches forecasts to preds_<name>.npz"""
import sys, importlib.util, numpy as np, pandas as pd, os
D=pd.read_csv("/home/claude/work/full_data.csv",parse_dates=["date"]).set_index("date")
HS=[1,3,6,12]; dates=D.index; o0=dates.get_loc(pd.Timestamp("2016-01-01")); N=len(D)
for arg in sys.argv[1:]:
    name,path=arg.split("=",1)
    spec=importlib.util.spec_from_file_location("p_"+name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    out={}
    for h in HS:
        a=np.full(N,np.nan)
        for i in range(o0,N):
            if i+h>=N: continue
            a[i]=float(m.forecast(D.iloc[:i+1].copy(),h))
        out[f"h{h}"]=a
    np.savez(f"/home/claude/work/final/preds_{name}.npz",dates=np.array(dates.astype(str)),**out); print("done",name,flush=True)
