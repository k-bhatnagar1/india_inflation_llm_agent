exec(open("analyze.py").read().split("rows=[]")[0])
M["Constant 4% (RBI target)"]={h:np.full(N,4.0) for h in HS}
em=pd.Series(cur,index=dates).expanding().mean().values
M["Expanding historical mean"]={h:em.copy() for h in HS}
M["Blend: 50% ARIMA + 50% 4%"]={h:0.5*M["ARIMA(1,0,1)"][h]+2.0 for h in HS}
ENS="LLM agent ensemble (mean of runs)"
out=[]
for lab,cond in [("Full test",lambda t:True),("Targets <= Dec 2025 (before CPI base change)",lambda t:dates[t]<=pd.Timestamp("2025-12-01"))]:
    print("\n==",lab)
    for h in HS:
        I=[i for i in ids("Full test 2022-Oct 2026",h) if cond(i+h)]
        r={m:round(rel(m,h,I),3) for m in ["Constant 4% (RBI target)","Expanding historical mean","Blend: 50% ARIMA + 50% 4%",*BENCH,ENS]}
        bb=min(BENCH,key=lambda b:r[b]); print(f"h={h} n={len(I)} LLM={r[ENS]} bestbench={bb}:{r[bb]} const4={r['Constant 4% (RBI target)']} histmean={r['Expanding historical mean']} ARIMA/4%blend={r['Blend: 50% ARIMA + 50% 4%']}  DM vs const4 p={dm(err(ENS,h,I),err('Constant 4% (RBI target)',h,I),h):.3f}")
        out.append(dict(sample=lab,h=h,n=len(I),**r))
pd.DataFrame(out).to_csv(F+"robustness.csv",index=False)
