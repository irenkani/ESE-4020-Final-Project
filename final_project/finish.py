import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from run_ablation import load,features,model,bootstrap,FOLDS,CAT,LAG,PERF
GRID=[{'max_depth':10,'min_samples_leaf':20},{'max_depth':16,'min_samples_leaf':10}]
RF={'n_estimators':64,'max_features':0.5,'random_state':42,'n_jobs':4}
CONFIGS={'ridge_original':[],'ridge_context':LAG,'ridge_performance':LAG+PERF,'forest_context':LAG,'forest_performance':LAG+PERF}
COLS=['historical',*CONFIGS]
COMPS=[('historical',c) for c in CONFIGS]+[('ridge_context','ridge_performance'),('ridge_original','ridge_context'),('forest_context','forest_performance'),('ridge_context','forest_context'),('ridge_performance','forest_performance')]
def forest(nums,params):
    return make_pipeline(ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT),('numeric','passthrough',nums)]),RandomForestRegressor(**RF,**params))
def summary(f):
    mae={c:float(abs(f.attendance-f[c]).mean()) for c in COLS}
    return {'n':len(f),'mae':mae,'gains':{a+' minus '+b:mae[a]-mae[b] for a,b in COMPS},'date_ci':bootstrap(f,COLS,COMPS,'date'),'team_ci':bootstrap(f,COLS,COMPS,'hometeam')}
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def develop(path,out):
    d=features(load(path)); result=json.loads((out/'results.json').read_text()); assert len(d)==36270
    pred={y:pd.read_csv(out/f'predictions_{y}.csv') for y in FOLDS+[2024]}
    for name in ['forest_context','forest_performance']:
        nums=CONFIGS[name]; candidate=[]
        for params in GRID:
            preds={}; scores=[]
            for y in FOLDS:
                tr=d[d.year.lt(y)]; va=d[d.year.eq(y)]; m=forest(nums,params); m.fit(tr[CAT+nums],tr.attendance); p=m.predict(va[CAT+nums]); assert va.gid.tolist()==pred[y].gid.tolist(); preds[y]=p; scores.append(float(abs(va.attendance-p).mean())); print(name,params,y,scores[-1],flush=True)
            candidate.append((float(np.mean(scores)),params,preds,scores))
        score,params,preds,_=min(candidate,key=lambda a:a[0]); result['selected'][name]=params; result['tuning'][name]=[{'params':p,'mean_mae':v,'fold_maes':dict(zip(map(str,FOLDS),sc))} for v,p,_,sc in candidate]
        for y in FOLDS: pred[y][name]=preds[y]
        tr=d[d.year.lt(2024)]; va=d[d.year.eq(2024)]; m=forest(nums,params); m.fit(tr[CAT+nums],tr.attendance); assert va.gid.tolist()==pred[2024].gid.tolist(); pred[2024][name]=m.predict(va[CAT+nums]); print('selected',name,params,score,flush=True)
    for y,f in pred.items():
        result['seasons'][str(y)]=summary(f); f.to_csv(out/f'predictions_{y}.csv',index=False)
    (out/'development.json').write_text(json.dumps(result,indent=2))
    protocol={'primary':'ridge_context minus ridge_performance; 2025 all eligible games; evidence of improvement if both 95% intervals above zero','secondary':'all other comparisons and sensitivity subset excluding ATH and TBA home games; no selection on test','training':'2008–2024 excluding 2020/2021; 2007 feature initialization; 2019 as previous eligible season for 2022','evaluation':'daily updating using strictly earlier scores; no 2025 attendance features/refitting; raw Retrosheet team codes, league fallback for missing prior team','selected':result['selected'],'forest_fixed':RF,'forest_grid':GRID,'features':CONFIGS,'comparisons':COMPS,'bootstrap':{'reps':2000,'seed':42,'clusters':['date','hometeam']},'source_sha256':digest(path),'code_sha256':{p:digest(p) for p in ['finish.py','run_ablation.py']}}
    (out/'frozen_protocol.json').write_text(json.dumps(protocol,indent=2)); print('Protocol frozen. No 2025 outcomes scored.',flush=True)
def test(path,out):
    assert not (out/'test_2025.json').exists(), 'Test already scored; do not rerun for selection.'
    p=json.loads((out/'frozen_protocol.json').read_text()); assert p['source_sha256']==digest(path); assert all(digest(k)==v for k,v in p['code_sha256'].items())
    d=features(load(path,2025)); tr=d[d.year.lt(2025)]; va=d[d.year.eq(2025)]; assert len(tr)==36270 and len(va)>2300
    f=va[['gid','date','hometeam','attendance','lag_attendance']].copy().reset_index(drop=True).rename(columns={'lag_attendance':'historical'})
    for name,nums in CONFIGS.items():
        m=forest(nums,p['selected'][name]) if name.startswith('forest') else model(nums,p['selected'][name]); m.fit(tr[CAT+nums],tr.attendance); f[name]=m.predict(va[CAT+nums])
    sub=f[~f.hometeam.isin(['ATH','TBA'])]; assert len(sub)<len(f); res={'all':summary(f),'without_temporary_home_teams':summary(sub),'excluded_n':len(f)-len(sub),'excluded_teams':['ATH','TBA']}; f.to_csv(out/'predictions_2025.csv',index=False); (out/'test_2025.json').write_text(json.dumps(res,indent=2)); print('Final holdout scored.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--gameinfo',required=True); a.add_argument('--test',action='store_true'); a=a.parse_args(); (test if a.test else develop)(a.gameinfo,Path('results'))
