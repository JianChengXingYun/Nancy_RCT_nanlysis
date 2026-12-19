# -*- coding: utf-8 -*-
import os, sys, argparse, pickle, warnings, time
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from analysis.utils.paths import MI, OUTPUT
BASE_DIR=str(MI)
OUT_DIR=str(OUTPUT / 'baseline_sensitivity' / 'LMM_chunks')
os.makedirs(OUT_DIR,exist_ok=True)
FILES={'A':'A_PANAS_included_completed_50_MI_long.csv','B':'B_PANAS_excluded_completed_50_MI_long.csv'}

def make_long(d,outcome,timepoints,groups):
    parts=[]
    for tp in timepoints:
        parts.append(d[['participant_id','condition',f'{outcome}_{tp.lower()}']].rename(columns={f'{outcome}_{tp.lower()}':'score'}).assign(time=tp))
    long=pd.concat(parts,ignore_index=True)
    for tp in timepoints[1:]:
        long[f'time_{tp}']=(long.time==tp).astype(int)
        for g in groups[1:]:
            safe={'E-book':'Ebook'}.get(g,g)
            long[f'{safe}_{tp}']=((long.condition==g)&(long.time==tp)).astype(int)
    return long

def fit_model(long,formula):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        fit=smf.mixedlm(formula,long,groups=long.participant_id).fit(reml=True,method='cg',maxiter=250,disp=False)
    if not fit.converged:
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter('always')
            fit=smf.mixedlm(formula,long,groups=long.participant_id).fit(reml=True,method='powell',maxiter=400,disp=False)
        w=list(w)+list(w2)
    names=list(fit.fe_params.index)
    cov=fit.cov_params().loc[names,names].to_numpy()
    meta={'converged':bool(fit.converged),'n_participants':int(long.participant_id.nunique()),'nobs':int(len(long)),
          'random_intercept_variance':float(fit.cov_re.iloc[0,0]),'residual_variance':float(fit.scale),
          'warnings':' | '.join(str(x.message) for x in w)}
    return fit.fe_params.to_numpy(),cov,meta

p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True);a=p.parse_args()
start,end=a.start,a.end
chunk={'start':start,'end':end,'fits':{}}
t0=time.time()
for skey,filename in FILES.items():
    d0=pd.read_csv(os.path.join(BASE_DIR,filename))
    d0['condition']=d0.condition.astype(str)
    for scale,outcome in [('PHQ-9','phq'),('GAD-7','gad')]:
        key=f'{skey}_{scale}'
        rows=[]
        for m in range(start,end+1):
            d=d0[d0.imputation_id==m].copy()
            long4=make_long(d,outcome,['T0','T2'],['ChatGPT','Nancy','E-book','WLC'])
            q4,u4,meta4=fit_model(long4,'score ~ time_T2 + Nancy_T2 + Ebook_T2 + WLC_T2')
            d3=d[d.condition.isin(['Nancy','ChatGPT','E-book'])].copy()
            long3=make_long(d3,outcome,['T0','T1','T2'],['ChatGPT','Nancy','E-book'])
            q3,u3,meta3=fit_model(long3,'score ~ time_T1 + time_T2 + Nancy_T1 + Ebook_T1 + Nancy_T2 + Ebook_T2')
            rows.append({'imputation_id':m,'fe4':q4,'cov4':u4,'meta4':meta4,'fe3':q3,'cov3':u3,'meta3':meta3})
        chunk['fits'][key]=rows
        print(f'{key}: fitted {start}-{end}',flush=True)
out=os.path.join(OUT_DIR,f'LMM_fits_{start:02d}_{end:02d}.pkl')
with open(out,'wb') as f: pickle.dump(chunk,f,protocol=pickle.HIGHEST_PROTOCOL)
print('saved',out,'elapsed',round(time.time()-t0,1),'sec')
