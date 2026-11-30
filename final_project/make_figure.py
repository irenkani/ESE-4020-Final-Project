import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
D=json.load(open('results/development.json')); T=json.load(open('results/test_2025.json')); dev=D['seasons']['2024']; test=T['all']; sub=T['without_temporary_home_teams'];
labels={'historical':'Historical mean','ridge_original':'Original ridge','ridge_context':'Lagged ridge','ridge_performance':'Performance ridge','forest_context':'Lagged forest','forest_performance':'Performance forest'}
comps=[('historical minus ridge_original','Original ridge vs. floor'),('historical minus ridge_context','Lagged ridge vs. floor'),('historical minus ridge_performance','Performance ridge vs. floor'),('historical minus forest_context','Lagged forest vs. floor'),('historical minus forest_performance','Performance forest vs. floor'),('ridge_original minus ridge_context','Lagged vs. original ridge'),('ridge_context minus ridge_performance','Performance vs. lagged ridge'),('forest_context minus forest_performance','Performance vs. lagged forest'),('ridge_context minus forest_context','Lagged forest vs. lagged ridge'),('ridge_performance minus forest_performance','Performance forest vs. performance ridge')]
fmt=lambda x:f'{x:,.0f}'
ci=lambda x:'['+', '.join(map(fmt,x))+']'
def tab(caption,head,rows,label=None):
    return '\\begin{table}[htbp]\n\\centering\\small\n\\caption{'+caption+'}\n'+('\\label{'+label+'}\n' if label else '')+'\\begin{tabular}{l'+'r'*(len(head)-1)+'}\\toprule\n'+' & '.join(head)+r'\\'+'\\midrule\n'+'\n'.join(' & '.join(row)+r'\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n\\end{table}\n'
def maerows(s):return [[name,fmt(s['mae'][k]),ci(s['date_ci'][k]),ci(s['team_ci'][k])] for k,name in labels.items()]
def gainrows(s,cs):return [[name,fmt(s['gains'][k]),ci(s['date_ci'][k]),ci(s['team_ci'][k])] for k,name in cs]
# Figure focuses on the two nested comparisons across dev/test/sensitivity.
fig,ax=plt.subplots(figsize=(5.5,3.0)); cases=[('2024 ridge',dev,comps[6][0]),('2024 forest',dev,comps[7][0]),('2025 ridge',test,comps[6][0]),('2025 forest',test,comps[7][0]),('2025 excl. ridge',sub,comps[6][0]),('2025 excl. forest',sub,comps[7][0])]; ys=np.arange(len(cases))[::-1]
for kind,off,mark,label,color in [('date_ci',.12,'o','Date blocks','#345e9a'),('team_ci',-.12,'s','Home teams','#b36b31')]:
 vals=np.array([s['gains'][k] for _,s,k in cases]); bounds=np.array([s[kind][k] for _,s,k in cases]); ax.errorbar(vals,ys+off,xerr=np.vstack([vals-bounds[:,0],bounds[:,1]-vals]),fmt=mark,capsize=3,label=label,markersize=4,color=color)
ax.axvline(0,color='gray',ls='--',lw=.8);ax.set_yticks(ys,[x[0] for x in cases]);ax.set_xlabel('Paired MAE gain (attendees)');ax.legend(loc='upper right',fontsize=8,frameon=False);ax.grid(axis='x',alpha=.15);fig.tight_layout();fig.savefig('paired_gains.pdf');fig.savefig('paired_gains.png',dpi=200)
