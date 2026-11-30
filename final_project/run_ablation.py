import argparse,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
FOLDS=[2016,2017,2018,2019,2022,2023]; CAT=['hometeam','visteam','month','weekday']; LAG=['lag_attendance']; STAT=['season_win','last10_win','last10_rf','last10_ra']; PERF=[s+'_'+k for k in ['home','away'] for s in STAT]
def load(path,max_year=2024):
    cols=['gid','date','gametype','hometeam','visteam','attendance','hruns','vruns','wteam','suspend']; chunks=[]
    with (zipfile.ZipFile(path).open('gameinfo.csv') if str(path).endswith('.zip') else open(path,'rb')) as f:
        for c in pd.read_csv(f,usecols=cols,dtype=str,chunksize=20000):
            yr=pd.to_numeric(c.date.str[:4],errors='coerce'); chunks.append(c.loc[yr.between(2007,max_year)&~yr.isin([2020,2021])&c.gametype.eq('regular')].copy())
    d=pd.concat(chunks,ignore_index=True); d.date=pd.to_datetime(d.date,format='%Y%m%d'); d['year']=d.date.dt.year; assert not d.gid.duplicated().any(); assert d[['hometeam','visteam']].notna().all().all()
    for c in ['attendance','hruns','vruns']: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['month']=d.date.dt.month.astype(str); d['weekday']=d.date.dt.dayofweek.astype(str); return d.sort_values(['date','gid']).reset_index(drop=True)
def features(d):
    h=d.loc[(d.wteam.eq(d.hometeam)|d.wteam.eq(d.visteam)) & d.suspend.isna() & d[['hruns','vruns']].notna().all(axis=1)]
    hist=pd.concat([pd.DataFrame({'team':h.hometeam,'date':h.date,'year':h.year,'gid':h.gid,'win':h.wteam.eq(h.hometeam).astype(float),'rf':h.hruns,'ra':h.vruns}),pd.DataFrame({'team':h.visteam,'date':h.date,'year':h.year,'gid':h.gid,'win':h.wteam.eq(h.visteam).astype(float),'rf':h.vruns,'ra':h.hruns})]).sort_values(['team','date','gid'])
    yrs=sorted(d.year.unique()); prev=dict(zip(yrs[1:],yrs[:-1])); attend=d[d.attendance.gt(0)]; means=attend.groupby(['year','hometeam']).attendance.mean(); league=attend.groupby('year').attendance.mean(); league_perf=hist.groupby('year')[['win','rf','ra']].mean()
    out=d[d.year.ge(2008)&d.attendance.gt(0)].copy().reset_index(drop=True); out['lag_attendance']=[means.get((prev[y],t),league.loc[prev[y]]) for y,t in zip(out.year,out.hometeam)]
    for side,teamcol in [('home','hometeam'),('away','visteam')]:
        names=[s+'_'+side for s in STAT]; out[names]=np.nan
        for (team,y),idx in out.groupby([teamcol,'year']).groups.items():
            g=hist[hist.team.eq(team)]; dates=g.date.to_numpy(); years=g.year.to_numpy(); vals=g[['win','rf','ra']].to_numpy(); cs=np.vstack([np.zeros(3),vals.cumsum(axis=0)]); prior=prev[y]; start=np.searchsorted(years,y,'left'); pstart=np.searchsorted(years,prior,'left'); end=np.searchsorted(dates,out.loc[idx,'date'].to_numpy(),'left'); assert (end>=start).all(); assert (dates[end[end>0]-1]<out.loc[idx,'date'].to_numpy()[end>0]).all()
            fallback=league_perf.loc[prior].to_numpy(); pmean=(cs[start]-cs[pstart])/(start-pstart) if start>pstart else fallback; season=np.divide(cs[end,0]-cs[start,0],end-start,out=np.full(len(end),pmean[0]),where=end>start); lo=np.maximum(pstart,end-10); recent=np.divide(cs[end]-cs[lo],(end-lo)[:,None],out=np.tile(fallback,(len(end),1)),where=(end>lo)[:,None]); out.loc[idx,names]=np.column_stack([season,recent])
    assert np.isfinite(out[LAG+PERF]).all().all(); return out

def model(nums,alpha):
    steps=[('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=not bool(nums)),CAT)]
    if nums: steps.append(('numeric',StandardScaler(),nums))
    return make_pipeline(ColumnTransformer(steps),Ridge(alpha=float(alpha)))
def bootstrap(f,cols,comparisons,group):
    losses=pd.DataFrame({c:abs(f.attendance-f[c]) for c in cols}); losses['group']=f[group].to_numpy(); sums=losses.groupby('group',sort=False)[cols].sum().to_numpy(); counts=losses.groupby('group',sort=False).size().to_numpy(); n=len(counts); ix=np.random.default_rng(42).integers(n,size=(2000,n)); draws=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)[:,None]; r={c:np.percentile(draws[:,i],[2.5,97.5]).tolist() for i,c in enumerate(cols)}
    for a,b in comparisons: r[a+' minus '+b]=np.percentile(draws[:,cols.index(a)]-draws[:,cols.index(b)],[2.5,97.5]).tolist()
    return r

def run(d,out):
    pred={y:d.loc[d.year.eq(y),['gid','date','hometeam','attendance','lag_attendance']].copy().reset_index(drop=True).rename(columns={'lag_attendance':'historical'}) for y in FOLDS+[2024]}; configs={'ridge_original':[],'ridge_context':LAG,'ridge_performance':LAG+PERF}; selected={}; tuning={}
    for name,nums in configs.items():
        scores=[]; fold_predictions=[]; grid=np.logspace(-3,3,13)
        for a in grid:
            values=[]; preds={}
            for y in FOLDS:
                tr=d[d.year.lt(y)]; va=d[d.year.eq(y)]; m=model(nums,a); m.fit(tr[CAT+nums],tr.attendance); p=m.predict(va[CAT+nums]); values.append(float(abs(va.attendance-p).mean())); preds[y]=p
            scores.append(float(np.mean(values))); fold_predictions.append(preds)
        i=int(np.argmin(scores)); a=grid[i]; selected[name]=float(a); tuning[name]=[{'alpha':float(p),'mean_mae':s} for p,s in zip(grid,scores)]
        for y in FOLDS: pred[y][name]=fold_predictions[i][y]
        tr=d[d.year.lt(2024)]; va=d[d.year.eq(2024)]; m=model(nums,a); m.fit(tr[CAT+nums],tr.attendance); pred[2024][name]=m.predict(va[CAT+nums]); print(name,a,scores[i],flush=True)
    cols=['historical',*configs]; comparisons=[('historical',c) for c in configs]+[('ridge_context','ridge_performance'),('ridge_original','ridge_context')]; results={'selected':selected,'tuning':tuning,'year_counts':{str(k):int(v) for k,v in d.groupby('year').size().items()},'seasons':{}}
    for y,f in pred.items():
        mae={c:float(abs(f.attendance-f[c]).mean()) for c in cols}; results['seasons'][y]={'n':len(f),'mae':mae,'gains':{a+' minus '+b:mae[a]-mae[b] for a,b in comparisons},'date_ci':bootstrap(f,cols,comparisons,'date'),'team_ci':bootstrap(f,cols,comparisons,'hometeam')}; f.to_csv(out/f'predictions_{y}.csv',index=False)
    (out/'results.json').write_text(json.dumps(results,indent=2)); return results
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--gameinfo',required=True);p.add_argument('--output',default='results');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);d=features(load(a.gameinfo));print('Eligible:',len(d),flush=True);run(d,out)
