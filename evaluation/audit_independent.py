# Independent audit (run from repo root: python evaluation/audit_independent.py). Rebuilds data from data/raw, re-scores every logged attempt, tests for look-ahead, re-runs the test forecasts.
import json, re, glob, os, hashlib, importlib.util, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R="data/raw/"
def rd(p):
    d=pd.read_csv(p); d.columns=["date","v"]; d["date"]=pd.to_datetime(d.date); d["v"]=pd.to_numeric(d.v,errors="coerce"); return d.set_index("date").v
idx=pd.date_range("2011-01-01","2026-10-01",freq="MS")
D=pd.DataFrame(index=idx); D.index.name="date"
h_=rd(R+"cpi_yoy_official.csv").reindex(idx); f=rd(R+"food_yoy_official.csv").reindex(idx)
D["cpi_yoy_imputed"]=((h_.isna())&(h_.index>="2014-01-01")).astype(int)
D["cpi_yoy"]=h_.interpolate(limit_area="inside"); D["food_yoy"]=f.interpolate(limit_area="inside")
D["cpi_index"]=rd(R+"cpi.csv").reindex(idx); D["food_index"]=rd(R+"food.csv").reindex(idx)
D["cpi_mom"]=rd(R+"mm_cpi.csv").reindex(idx); D["food_mom"]=rd(R+"mm_food.csv").reindex(idx)
D["brent_usd"]=rd(R+"DCOILBRENTEU.csv").resample("MS").mean().reindex(idx)
D["usdinr"]=rd(R+"DEXINUS.csv").resample("MS").mean().reindex(idx)
off=h_.copy()  # official YoY, NaN where imputed
print("== 1. DATA INTEGRITY (fresh rebuild from raw files vs files the agents could touch)")
for p,cut in [("data/india_macro_to_2021-12.csv","2021-12-01"),("data/india_macro_to_2023-12.csv","2023-12-01"),("data/full_data.csv","2026-10-01")]:
    X=pd.read_csv(p,parse_dates=["date"]).set_index("date"); Y=D.loc[:cut][X.columns]
    same=X.shape==Y.shape and np.allclose(X.values.astype(float),Y.values.astype(float),equal_nan=True,atol=1e-9)
    print(f"  {os.path.basename(p)}: rows {len(X)}, last {X.index[-1].date()}, identical to fresh rebuild: {same}")
HS=[1,3,6,12]; dates=D.index
def pos(d): return dates.get_loc(pd.Timestamp(d))
def load(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def score(path,o0,last,fresh=False):
    Dv=D.loc[:dates[last]]; m=load(path,"c"); rel={}
    for h in HS:
        e=[];r=[]
        for i in range(o0,last+1):
            t=i+h
            if t>last or np.isnan(off.iloc[t]): continue
            mm=load(path,"c%d"%i) if fresh else m
            v=float(mm.forecast(Dv.iloc[:i+1].copy(),h)); e.append(v-off.iloc[t]); r.append(Dv.cpi_yoy.iloc[i]-off.iloc[t])
        rel[h]=np.sqrt(np.mean(np.square(e)))/np.sqrt(np.mean(np.square(r)))
    return float(np.exp(np.mean(np.log(list(rel.values())))))
CFG={"a":("2017-01-01","2021-12-01",r"\b20(2[2-9])\b"),"b":("2019-01-01","2023-12-01",r"\b20(2[4-9])\b")}
SUS=[r"read_csv",r"\bopen\s*\(",r"urllib|requests|socket|subprocess",r"/home/",r"os\.system",r"np\.load|pickle|joblib|read_parquet|read_excel|Path\(|\bglob\b|__import__|\beval\(|\bexec\(|importlib|\bos\.|sys\.modules|inspect"]
print("\n== 2. RE-SCORING EVERY LOGGED ATTEMPT + CODE SCAN")
tot=mism=shabad=flag=0
for ws in sorted(glob.glob("agents/*")):
    name=os.path.basename(ws); o0,last,yr=CFG[name[0]]; o0,last=pos(o0),pos(last)
    log=[json.loads(l) for l in open(ws+"/log.jsonl")]
    for rec in log:
        hp=f"{ws}/history/v{rec['n']:02d}.py"; src=open(hp).read(); tot+=1
        if hashlib.sha1(src.encode()).hexdigest()[:8]!=rec["sha"]: shabad+=1; print("  SHA MISMATCH",hp)
        hits=[p for p in SUS+[yr] if re.search(p,src)]
        if hits: flag+=1; print(f"  {name} v{rec['n']:02d} pattern hits: {hits}")
        if rec["score"] is None: continue
        s=score(hp,o0,last)
        if abs(s-rec["score"])>1e-6: mism+=1; print(f"  MISMATCH {name} v{rec['n']:02d}: logged {rec['score']:.5f} vs re-run {s:.5f}")
    kept=[r for r in log if r["kept"]]; bsrc=open(ws+"/best.py").read()
    lastkept=open(f"{ws}/history/v{kept[-1]['n']:02d}.py").read()
    best=min(r["score"] for r in log if r["score"] is not None)
    print(f"  {name}: {len(log)} attempts, best logged {best:.4f}, best.py == last kept version: {bsrc==lastkept}, kept score is the minimum: {abs(kept[-1]['score']-best)<1e-12}")
print(f"  TOTAL attempts {tot}, score mismatches {mism}, file/hash mismatches {shabad}, files with suspicious patterns {flag}")
print("\n== 3. LOOK-AHEAD TEST: final programs re-run with a FRESH module for every single forecast (no memory between calls)")
for ws in sorted(glob.glob("agents/*")):
    name=os.path.basename(ws); o0,last,_=CFG[name[0]]
    a=score(ws+"/best.py",pos(o0),pos(last)); b=score(ws+"/best.py",pos(o0),pos(last),fresh=True)
    print(f"  {name}: validation score shared-module {a:.6f} vs fresh-per-call {b:.6f}  same: {abs(a-b)<1e-9}")
print("\n== 4. TEST RESULTS RE-RUN (fresh module per call, origins in REVERSE order) vs saved predictions")
N=len(D)
for ws in sorted(glob.glob("agents/*")):
    name=os.path.basename(ws).upper(); q=np.load(f"results/preds_{name}.npz",allow_pickle=True); md=0; n=0
    for h in HS:
        for i in reversed(range(pos("2022-01-01"),N-h)):
            v=float(load(ws+"/best.py","t%d"%i).forecast(D.iloc[:i+1].copy(),h)); md=max(md,abs(v-q[f"h{h}"][i])); n+=1
    print(f"  {name}: {n} test forecasts recomputed, max abs difference from saved = {md:.2e}")
