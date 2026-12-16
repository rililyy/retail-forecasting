from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from catboost import CatBoostRegressor
import warnings
import joblib
import hashlib
import json
import os
MODELDIR=Path(__file__).resolve().parents[1]/"models"
MODELDIR.mkdir(exist_ok=True)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/reports/forecast'; OUT.mkdir(parents=True,exist_ok=True)
F=['avg_price','cpi_food_home','news_sentiment']
MODELS=['Seasonal Naive','SARIMA','SARIMAX','CatBoost']
def load(): return pd.read_csv(ROOT/'data/processed/retail_weekly.csv',parse_dates=['week_start'])
def series(df,cat):
 d=df[df.cat_id.eq(cat)].groupby('week_start').agg({'sales':'sum',**{f:'mean' for f in F}}).sort_index().asfreq('W-SAT'); d['cpi_food_home']=d['cpi_food_home'].shift(9); return d
def predict(d,scenario=None,models=MODELS, fitted=None):
 y=d.sales.to_numpy(); x=d[F].to_numpy(); future=x[-1] if scenario is None else np.asarray(scenario); base=y[-52:-48]; out={}
 if 'Seasonal Naive' in models:
  out['Seasonal Naive']=base
  if fitted is not None: fitted['Seasonal Naive']={'base':base}
 for name in ['SARIMA','SARIMAX']:
  if name not in models: continue
  ex=fx=None
  if name=='SARIMAX':
   ex=x[51:-1]; mu=ex.mean(0); sd=ex.std(0); sd[sd==0]=1; ex=(ex-mu)/sd; fx=np.tile((future-mu)/sd,(4,1))
  with warnings.catch_warnings():
   warnings.simplefilter('ignore'); fit=SARIMAX(y[52:]-y[:-52],exog=ex,order=(1,0,1),trend='c').fit(disp=False,maxiter=60)
  out[name]=base+np.asarray(fit.forecast(4,exog=fx))
  if fitted is not None: fitted[name]={"fit":fit,"base":base,"future_exog":fx,"scaling":(mu,sd) if name=="SARIMAX" else None}
 if 'CatBoost' in models:
  def feat(t,h,z):
   a=y[:t+1]; w=d.index[t]+pd.Timedelta(weeks=h); return [a[-k] for k in (1,2,4,8,13,26,52)]+[a[-k:].mean() for k in (4,8,13,26)]+[h,np.sin(w.isocalendar().week*2*np.pi/52),np.cos(w.isocalendar().week*2*np.pi/52),*z]
  a=[]; b=[]
  for t in range(51,len(y)-4):
   for h in range(1,5): a.append(feat(t,h,x[t])); b.append(y[t+h])
  m=CatBoostRegressor(iterations=100,depth=5,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False); m.fit(a,b); out['CatBoost']=m.predict([feat(len(y)-1,h,future) for h in range(1,5)])
  if fitted is not None: fitted['CatBoost']={'fit':m,'features':[feat(len(y)-1,h,future) for h in range(1,5)]}
 return {k:np.maximum(v,0) for k,v in out.items()}
def metrics(r):
 def calc(g):
  e=g.pred-g.actual; return pd.Series({'MAE':abs(e).mean(),'RMSE':np.sqrt((e**2).mean()),'WAPE':100*abs(e).sum()/g.actual.abs().sum(),'Bias':e.mean(),'coverage':100*((g.actual>=g.lower)&(g.actual<=g.upper)).mean() if 'lower' in g else np.nan})
 return r.groupby(['category','model']).apply(calc).reset_index()
def data_version():
 return hashlib.sha256((ROOT/"data/processed/retail_weekly.csv").read_bytes()).hexdigest()
def ready():
 try:
  meta=json.loads((MODELDIR/"metadata.json").read_text())
  return meta["version"]==data_version() and all((MODELDIR/f).is_file() for f in meta["files"]) and all((OUT/f).is_file() for f in ["forecast.csv","metrics.csv","validation_metrics.csv","backtest.csv"])
 except (OSError,ValueError,KeyError): return False
def evaluate(df):
 version=data_version()
 (MODELDIR/"metadata.json").unlink(missing_ok=True)
 saved=[]
 rows=[]; forecasts=[]
 for cat in sorted(df.cat_id.unique()):
  d=series(df,cat); split=d.index.searchsorted('2016-01-01'); split=split if split<len(d) else len(d)-20
  for t in list(range(104,split-3,12))+list(range(split,len(d)-3,4)):
   for model,p in predict(d.iloc[:t]).items():
    for h,v in enumerate(p,1): rows.append(dict(category=cat,model=model,phase='validation' if t<split else 'test',origin=d.index[t-1],date=d.index[t+h-1],horizon=h,actual=d.sales.iloc[t+h-1],pred=v))
  print(cat,flush=True)
 r=pd.DataFrame(rows); cal=r[r.phase=='validation'].copy(); cal['error']=abs(cal.actual-cal.pred); q=cal.groupby(['category','model','horizon']).error.quantile(.95).rename('radius'); r=r.join(q,on=['category','model','horizon']); r['lower']=(r.pred-r.radius).clip(lower=0); r['upper']=r.pred+r.radius
 r.to_csv(OUT/'backtest.csv',index=False); metrics(r[r.phase=='test']).to_csv(OUT/'metrics.csv',index=False); metrics(cal).to_csv(OUT/'validation_metrics.csv',index=False)
 for cat in sorted(df.cat_id.unique()):
  d=series(df,cat)
  best=metrics(cal).query("category == @cat").sort_values("WAPE").iloc[0].model
  fitted={}
  for model,p in predict(d,models=[best],fitted=fitted).items():
   filename=f"{cat}.joblib"
   joblib.dump({"model":model,"state":fitted[model],"last_week":str(d.index[-1]),"version":version},MODELDIR/filename)
   saved.append(filename)
   for h,v in enumerate(p,1):
    rad=q.loc[cat,model,h]; forecasts.append(dict(category=cat,model=model,horizon=h,date=d.index[-1]+pd.Timedelta(weeks=h),pred=v,lower=max(0,v-rad),upper=v+rad))
 pd.DataFrame(forecasts).to_csv(OUT/'forecast.csv',index=False)
 (MODELDIR/'metadata.tmp').write_text(json.dumps({'version':version,'files':saved,'last_week':str(df.week_start.max())}))
 os.replace(MODELDIR/'metadata.tmp',MODELDIR/'metadata.json')
if __name__=='__main__':
 if not ready(): evaluate(load())
