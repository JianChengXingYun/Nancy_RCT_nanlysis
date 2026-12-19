# -*- coding: utf-8 -*-
import os,pickle,glob
import numpy as np,pandas as pd,scipy.stats as st
from analysis.utils.paths import OUTPUT
OUT=str(OUTPUT / 'baseline_sensitivity')
CH=os.path.join(OUT,'LMM_chunks')

def pool_scalar(qvals,uvals,dfcom):
 q=np.asarray(qvals,float);u=np.asarray(uvals,float);m=len(q)
 qbar=q.mean();ubar=u.mean();B=q.var(ddof=1);T=ubar+(1+1/m)*B;se=np.sqrt(T)
 if B<1e-14 or ubar<1e-14: df=float(dfcom)
 else:
  r=(1+1/m)*B/ubar;df_old=(m-1)*(1+1/r)**2;lam=((1+1/m)*B)/T
  df_obs=((dfcom+1)/(dfcom+3))*dfcom*(1-lam);df=1/(1/df_old+1/df_obs) if df_obs>0 else df_old
 t=qbar/se;p=2*st.t.sf(abs(t),df);crit=st.t.ppf(.975,df)
 return {'estimate':qbar,'SE':se,'CI_low':qbar-crit*se,'CI_high':qbar+crit*se,'df':df,'P':p,'within_var':ubar,'between_var':B,'total_var':T}

def pool_joint(qmat,ucovs,dfcom):
 qmat=np.asarray(qmat,float);qbar=qmat.mean(axis=0);U=np.mean(np.stack(ucovs),axis=0);B=np.cov(qmat,rowvar=False,ddof=1)
 k=len(qbar);m=len(qmat);r=(1+1/m)*float(np.trace(B@np.linalg.pinv(U)))/k
 Ttilde=(1+r)*U;Fval=float(qbar.T@np.linalg.pinv(Ttilde)@qbar/k);t=k*(m-1)
 if t>4 and r>1e-12:
  a=r*t/(t-2);vstar=((dfcom+1)/(dfcom+3))*dfcom;c0=1/(t-4);c1=vstar-2*(1+a);c2=vstar-4*(1+a)
  z=(1/c2+c0*(a*a*c1/((1+a)**2*c2))+c0*(8*a*a*c1/((1+a)*c2**2)+4*a*a/((1+a)*c2))+c0*(4*a*a/(c2*c1)+16*a*a*c1/c2**3)+c0*(8*a*a/c2**2))
  df2=float(4+1/z)
 else: df2=float('inf')
 p=float(st.f.sf(Fval,k,df2)) if np.isfinite(df2) else float(st.chi2.sf(Fval*k,k))
 return {'D1_F':Fval,'df1':k,'df2':df2,'P':p,'r_D1':r}

chunks=[]
for p in sorted(glob.glob(os.path.join(CH,'LMM_fits_*.pkl'))):
 with open(p,'rb') as f: chunks.append(pickle.load(f))
print('chunks',[(c['start'],c['end']) for c in chunks])
rows=[];globals_=[];diags=[]
for skey in ['A','B']:
 for scale in ['PHQ-9','GAD-7']:
  key=f'{skey}_{scale}'
  allfits=[]
  for c in chunks: allfits.extend(c['fits'][key])
  allfits=sorted(allfits,key=lambda x:x['imputation_id'])
  assert len(allfits)==50 and [x['imputation_id'] for x in allfits]==list(range(1,51)),(key,len(allfits))
  fe4=np.vstack([x['fe4'] for x in allfits]);cov4=[x['cov4'] for x in allfits]
  fe3=np.vstack([x['fe3'] for x in allfits]);cov3=[x['cov3'] for x in allfits]
  # Four-arm T0/T2 CLDA LMM
  g4=pool_joint(fe4[:,2:5],[x[2:5,2:5] for x in cov4],501-5)
  globals_.append({'scheme':'A_PANAS_included' if skey=='A' else 'B_PANAS_excluded','scale':scale,
                   'model':'4-arm T0/T2 CLDA LMM','condition_by_time_D1_F':g4['D1_F'],'df1':g4['df1'],'df2':g4['df2'],'r_D1':g4['r_D1'],'P':g4['P']})
  contrasts4=[('Nancy vs ChatGPT',[0,0,1,0,0]),('Nancy vs E-book',[0,0,1,-1,0]),('Nancy vs WLC',[0,0,1,0,-1])]
  for name,cvec in contrasts4:
   q=[];u=[]
   cvec=np.asarray(cvec,float)
   for b,V in zip(fe4,cov4):q.append(cvec@b);u.append(cvec@V@cvec)
   pooled=pool_scalar(q,u,501-5)
   rows.append({'scheme':'A_PANAS_included' if skey=='A' else 'B_PANAS_excluded','scale':scale,
                'model':'4-arm T0/T2 CLDA LMM','comparison':name,**pooled})
  # Three-arm T0/T1/T2 CLDA LMM
  g3=pool_joint(fe3[:,3:7],[x[3:7,3:7] for x in cov3],376-7)
  globals_.append({'scheme':'A_PANAS_included' if skey=='A' else 'B_PANAS_excluded','scale':scale,
                   'model':'3-arm T0/T1/T2 CLDA LMM','condition_by_time_D1_F':g3['D1_F'],'df1':g3['df1'],'df2':g3['df2'],'r_D1':g3['r_D1'],'P':g3['P']})
  contrasts3=[('Nancy vs ChatGPT',[0,0,0,0,0,1,0]),('Nancy vs E-book',[0,0,0,0,0,1,-1])]
  for name,cvec in contrasts3:
   q=[];u=[];cvec=np.asarray(cvec,float)
   for b,V in zip(fe3,cov3):q.append(cvec@b);u.append(cvec@V@cvec)
   pooled=pool_scalar(q,u,376-7)
   rows.append({'scheme':'A_PANAS_included' if skey=='A' else 'B_PANAS_excluded','scale':scale,
                'model':'3-arm T0/T1/T2 CLDA LMM','comparison':name,**pooled})
  for x in allfits:
   for modelkey,meta in [('4-arm T0/T2 CLDA LMM',x['meta4']),('3-arm T0/T1/T2 CLDA LMM',x['meta3'])]:
    diags.append({'scheme':'A_PANAS_included' if skey=='A' else 'B_PANAS_excluded','scale':scale,
                  'model':modelkey,'imputation_id':x['imputation_id'],**meta})
res=pd.DataFrame(rows);glob=pd.DataFrame(globals_);diag=pd.DataFrame(diags)
res.to_csv(os.path.join(OUT,'lmm_pooled_contrasts.csv'),index=False,encoding='utf-8-sig')
glob.to_csv(os.path.join(OUT,'lmm_pooled_omnibus.csv'),index=False,encoding='utf-8-sig')
diag.to_csv(os.path.join(OUT,'lmm_fit_diagnostics.csv'),index=False,encoding='utf-8-sig')
pickle.dump({'contrasts':res,'omnibus':glob,'diagnostics':diag},open(os.path.join(OUT,'lmm_pooled_results.pkl'),'wb'))
print('\nContrasts:')
print(res[['scheme','scale','model','comparison','estimate','CI_low','CI_high','P']].round(4).to_string(index=False))
print('\nOmnibus:')
print(glob.round(4).to_string(index=False))
print('\nConvergence summary:')
print(diag.groupby(['scheme','scale','model']).converged.agg(['sum','count']).to_string())
print('Warnings',diag.warnings.fillna('').astype(bool).sum())
