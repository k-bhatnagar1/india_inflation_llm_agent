import pandas as pd, numpy as np, os, sys
sys.path.insert(0,"/home/claude/work/macro_agent")
R="/home/claude/work/macro_agent/data/raw/"
def rd(p):
    d=pd.read_csv(p); d.columns=["date","v"]; d["date"]=pd.to_datetime(d.date); d["v"]=pd.to_numeric(d.v,errors="coerce"); return d.set_index("date").v
idx=pd.date_range("2011-01-01","2026-10-01",freq="MS")
D=pd.DataFrame(index=idx); D.index.name="date"
h=rd(R+"cpi_yoy_official.csv").reindex(idx); f=rd(R+"food_yoy_official.csv").reindex(idx)
D["cpi_yoy_imputed"]=((h.isna())&(h.index>="2014-01-01")&(h.index<="2026-10-01")).astype(int)
D["cpi_yoy"]=h.interpolate(limit_area="inside"); D["food_yoy"]=f.interpolate(limit_area="inside")
D["cpi_index"]=rd(R+"cpi.csv").reindex(idx); D["food_index"]=rd(R+"food.csv").reindex(idx)
D["cpi_mom"]=rd(R+"mm_cpi.csv").reindex(idx); D["food_mom"]=rd(R+"mm_food.csv").reindex(idx)
D["brent_usd"]=rd(R+"DCOILBRENTEU.csv").resample("MS").mean().reindex(idx)
D["usdinr"]=rd(R+"DEXINUS.csv").resample("MS").mean().reindex(idx)
D.to_csv("/home/claude/work/full_data.csv")
os.makedirs("/home/claude/blind_data",exist_ok=True)
D.loc[:"2021-12-01"].to_csv("/home/claude/blind_data/india_macro_to_2021-12.csv")
print(D.loc["2019-12":"2020-07"].round(2)); print(D.tail(3).round(2)); print(D.isna().sum())
