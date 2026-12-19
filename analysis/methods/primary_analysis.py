"""Primary trial analyses retained in the manuscript (original imputation specification).

The original PMM draw/seed and pooling formulas are preserved. PANAS secondary
ITT estimates are produced by secondary_exploratory.py using updated Scheme A.
Use a separate output directory for the baseline GAD mismatch sensitivity.
"""
import json, math, warnings, time
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.imputation.mice import MICEData
import pandas as pd
from analysis.utils.xlsx_reader import sheet_rows
from analysis.utils.paths import DATA, OUTPUT
import argparse
from pathlib import Path
warnings.filterwarnings('ignore')
T=time.time()
parser = argparse.ArgumentParser(description="Primary ITT, observed-data and sensitivity analyses.")
parser.add_argument("--raw", default=str(DATA / "primary_trial_data.xlsx"))
parser.add_argument("--out", default=str(OUTPUT / "primary"))
parser.add_argument("--gad-mismatch-as-missing", action="store_true")
args = parser.parse_args()
INPUT=args.raw
OUT=Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
data=sheet_rows(INPUT)
H=data[0]; src=data[1:]
groups=['Nancy','ChatGPT','E-book','WLC']; name={'tnx':'Nancy','tgp':'ChatGPT','tpd（电子书）':'E-book','twt（等待组）':'WLC'}
PA_ITEMS=[1,3,5,9,10,13,15,16,18,20]
NA_ITEMS=[i for i in range(1,21) if i not in PA_ITEMS]
def f(x):
 try:
  if x is None or x=='':return np.nan
  y=float(x);return y if np.isfinite(y) else np.nan
 except: return np.nan
def score(row,prefix,scale):
 if scale=='PHQ': q=[f(row[H.index(prefix+f'_PHQ{i}')]) for i in range(1,10)];lo,hi=0,3
 elif scale=='GAD':q=[f(row[H.index(prefix+f'_GAD{i}')]) for i in range(1,8)];lo,hi=0,3
 elif scale=='PA':q=[f(row[H.index(prefix+f'_PANAS{i}')]) for i in PA_ITEMS];lo,hi=1,5
 elif scale=='NA':q=[f(row[H.index(prefix+f'_PANAS{i}')]) for i in NA_ITEMS];lo,hi=1,5
 elif scale=='BLRI':q=[f(row[H.index(prefix+f'_BLRI{i}')]) for i in range(1,10)];lo,hi=1,6
 else:raise ValueError(scale)
 if not all(np.isfinite(x) and lo<=x<=hi and float(x).is_integer() for x in q):return np.nan
 return float(sum(q))
records=[]
for row in src:
 g=name.get(row[1]);
 if not g:raise ValueError(row[1])
 rec={'id':row[0],'group':g,'sex':f(row[9]),'edu':f(row[10]),'age':f(row[11]),'t1_record':row[4]=='是','t2_record':row[5]=='是'}
 for t in ['T0','T1','T2']:
  for q in ['PHQ','GAD','PA','NA']:
   rec[t+'_'+q]=np.nan if t=='T1' and g=='WLC' else score(row,t,q)
 rec['T2_BLRI']=score(row,'T2','BLRI') if g in ['Nancy','ChatGPT'] else np.nan
 rec['days']=f(row[152]) if g in ['Nancy','ChatGPT'] else (f(row[165]) if g=='E-book' else np.nan)
 rec['duration']=f(row[154]) if g in ['Nancy','ChatGPT'] else (f(row[167]) if g=='E-book' else np.nan)
 rec['turns']=f(row[155]) if g in ['Nancy','ChatGPT'] else np.nan
 # no usage record = 0 use/duration, but conversations require presence to be meaningful
 if g!='WLC':
  if not np.isfinite(rec['days']):rec['days']=0.0
  if not np.isfinite(rec['duration']):rec['duration']=0.0
 records.append(rec)
assert len(records)==501,Counter(r['group'] for r in records)
print('load',Counter(r['group'] for r in records),'sec',round(time.time()-T,1),flush=True)
N=len(records); gnum=np.array([groups.index(r['group']) for r in records],int)
gdummy=np.column_stack([(gnum==i).astype(float) for i in range(1,4)])
dem=np.array([[r[k] for k in ['age','sex','edu']] for r in records],float)
obs={k:np.array([r[k] for r in records],float) for k in [t+'_'+q for t in ['T0','T1','T2'] for q in ['PHQ','GAD','PA','NA']]}
for q in ['PHQ','GAD','PA','NA']:
 assert sum(np.isfinite(obs['T0_'+q]))>=480
for g in groups:
 ids=np.where(gnum==groups.index(g))[0];print(' counts',g,[(q,int(np.isfinite(obs['T0_'+q][ids]).sum()),int(np.isfinite(obs['T1_'+q][ids]).sum()),int(np.isfinite(obs['T2_'+q][ids]).sum())) for q in ['PHQ','GAD','PA','NA']],flush=True)

results={'source':Path(INPUT).name,'n':501,'groups':{g:int(sum(gnum==i)) for i,g in enumerate(groups)},'score_rules':'PHQ=9 items 0–3, GAD=7 items 0–3; PANAS PA items 1,3,5,9,10,13,15,16,18,20, NA remainder; zero valid; WLC followup mapped to T2 by user instruction; BLRI sum of 9 scored item fields; no second reversal of exported scores'}
def asfloat(x):return float(x) if np.isfinite(x) else None
def describe(vals):
 v=np.asarray(vals,float); v=v[np.isfinite(v)];
 return {'n':len(v),'mean':asfloat(np.mean(v)) if len(v) else None,'sd':asfloat(np.std(v,ddof=1)) if len(v)>1 else None,'median':asfloat(np.median(v)) if len(v) else None,'q1':asfloat(np.quantile(v,.25)) if len(v) else None,'q3':asfloat(np.quantile(v,.75)) if len(v) else None,'min':asfloat(np.min(v)) if len(v) else None,'max':asfloat(np.max(v)) if len(v) else None}
base={}
for q in ['PHQ','GAD','PA','NA']:
 y=obs['T0_'+q];base[q]={g:describe(y[gnum==i]) for i,g in enumerate(groups)}
 gr=[y[(gnum==i)&np.isfinite(y)] for i in range(4)]
 F,p=stats.f_oneway(*gr);base[q]['test']={'F':float(F),'p':float(p),'df1':3,'df2':int(sum(len(x) for x in gr)-4)}
for attr in ['sex','edu','age']:
 x=np.array([r[attr] for r in records],float); vals=sorted(set(x[np.isfinite(x)]));cont=np.array([[sum((gnum==i)&(x==k)) for k in vals] for i in range(4)]);
 ch,p,dof,exp=stats.chi2_contingency(cont);base[attr]={'n':int(cont.sum()),'chi2':float(ch),'p':float(p),'df':int(dof),'categories':vals,'counts':cont.tolist()}
results['baseline']=base
pat={};ret={}
for q in ['PHQ','GAD','PA','NA']:
 pat[q]={};ret[q]={}
 for i,g in enumerate(groups):
  mask=gnum==i; a=np.isfinite(obs['T1_'+q]);b=np.isfinite(obs['T2_'+q]);
  pat[q][g]={'T0':int(np.isfinite(obs['T0_'+q][mask]).sum()),'T1':(None if g=='WLC' else int(a[mask].sum())),'T2':int(b[mask].sum()),'T1_T2':None if g=='WLC' else int((a&b&mask).sum()),'T1_only':None if g=='WLC' else int((a&~b&mask).sum()),'T2_only':None if g=='WLC' else int((~a&b&mask).sum()),'neither':None if g=='WLC' else int((~a&~b&mask).sum())}
  y=obs['T2_'+q]; ret[q][g]={'n':int(mask.sum()),'observed':int(np.isfinite(y[mask]).sum()),'rate':float(np.isfinite(y[mask]).mean())}
results['missingness']=pat;results['retention']=ret
for q in ['PHQ','GAD']:
 tab=np.array([[ret[q][g]['observed'],ret[q][g]['n']-ret[q][g]['observed']] for g in groups]);ch,p,df,_=stats.chi2_contingency(tab)
 results['retention'][q]['group_chisq']={'chi2':float(ch),'p':float(p),'df':int(df)}
# Aggregate audit of recorded GAD totals that exceed the permitted scale range.
stored_gad = np.array([f(row[H.index("T0_GAD7总分")]) for row in src])
gad_exceptions = np.isfinite(obs["T0_GAD"]) & (stored_gad > 21)
results["audit"] = {"out_of_range_stored_GAD": int(gad_exceptions.sum()),
                    "baseline_valid_GAD": int(np.isfinite(obs["T0_GAD"]).sum())}
# GLM missingness: T2 PHQ availability and other outcome
missreg={}
for q in ['PHQ','GAD']:
 y=np.isfinite(obs['T2_'+q]).astype(float)
 X=np.column_stack([np.ones(N),gdummy,obs['T0_PHQ'],obs['T0_GAD'],dem]); keep=np.isfinite(X).all(axis=1)
 model=sm.Logit(y[keep],X[keep]).fit(disp=0,maxiter=200)
 X0=np.delete(X[keep], [1,2,3],axis=1);mdl0=sm.Logit(y[keep],X0).fit(disp=0,maxiter=200)
 lr=2*(model.llf-mdl0.llf); cp=stats.chi2.sf(lr,3)
 names=['Intercept','ChatGPT','E-book','WLC','T0_PHQ','T0_GAD','Age','Sex','Education']
 missreg[q]={'n':int(keep.sum()),'group_LR_chi2':float(lr),'group_LR_p':float(cp),'coefficients':[{'term':k,'b':float(b),'OR':float(np.exp(b)),'ci_lo':float(np.exp(b-1.96*se)),'ci_hi':float(np.exp(b+1.96*se)),'p':float(p)} for k,b,se,p in zip(names,model.params,model.bse,model.pvalues)]}
results['attrition_logistic']=missreg
# OLS ANCOVA baseline adjust, adjust comparisons bonferroni

def fit_ols(y,x,gidx=None):
 if gidx is None:gidx=gnum
 gd=np.column_stack([(gidx==j).astype(float) for j in range(1,4)])
 X=np.column_stack([np.ones(len(y)),gd,x]);keep=np.isfinite(y)&np.isfinite(x)
 fit=sm.OLS(y[keep],X[keep]).fit()
 return fit,keep
pp={}; T1={}; BL={};eng={}
for q in ['PHQ','GAD','PA','NA']:
 y=obs['T2_'+q];x=obs['T0_'+q];d=np.array([r['days'] for r in records])
 elig=np.array([(g=='WLC' or (np.isfinite(di) and di>=21)) for g,di in zip([r['group'] for r in records],d)])
 keep=elig&np.isfinite(y)&np.isfinite(x)
 X=np.column_stack([np.ones(N),gdummy,x]);fit=sm.OLS(y[keep],X[keep]).fit(); n=int(keep.sum());
 baseline_mean=float(np.mean(x[keep]));mse=fit.mse_resid
 grmeans={};
 for j,g in enumerate(groups):
  b=np.array([1]+[1 if j==k else 0 for k in range(1,4)]+[baseline_mean],float)
  grmeans[g]=float(b@fit.params)
 comps=[]
 for j in (1,2,3):
  c=np.zeros(X.shape[1]);c[j]=-1
  tt=fit.t_test(c); eff=float(c@fit.params);se=float(np.sqrt(c@fit.cov_params()@c));raw=float(tt.pvalue)
  a=x[keep&(gnum==0)]; bb=x[keep&(gnum==j)]
  dfe=len(a)+len(bb)-2
  sd0=math.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(bb)-1)*np.var(bb,ddof=1))/dfe)
  comps.append({'contrast':'Nancy vs '+groups[j],'diff':eff,'se':se,'ci_lo':eff-stats.t.ppf(.975,fit.df_resid)*se,'ci_hi':eff+stats.t.ppf(.975,fit.df_resid)*se,'p_raw':raw,'hedges_g':abs(eff/sd0)*(1-3/(4*dfe-1)) if sd0>0 else None})
 padj=multipletests([z['p_raw'] for z in comps],method='bonferroni')[1];
 for z,pad in zip(comps,padj):z['p_bonferroni']=float(pad)
 z=fit.f_test(np.eye(3, X.shape[1],1));F=float(z.fvalue);df2=int(fit.df_resid)
 pp[q]={'n':n,'n_by_group':{g:int(sum(keep&(gnum==j))) for j,g in enumerate(groups)},'group_F':F,'group_p':float(z.pvalue),'df1':3,'df2':df2,'partial_eta_sq':float(3*F/(3*F+df2)),'adjusted_T2_means':grmeans,'comparisons':comps,'descriptive_by_group':{g:{t:describe(obs[t+'_'+q][keep&(gnum==j)]) for t in ['T0','T2']} for j,g in enumerate(groups)}}
 # T1 active arms only
 x=obs['T0_'+q];y=obs['T1_'+q];keep=(gnum<3)&np.isfinite(x)&np.isfinite(y)
 X=np.column_stack([np.ones(int(keep.sum())),(gnum[keep]==1).astype(float),(gnum[keep]==2).astype(float),x[keep]])
 fit=sm.OLS(y[keep],X).fit(); z=fit.f_test(np.eye(2,4,1));T1[q]={'n':int(keep.sum()),'F':float(z.fvalue),'p':float(z.pvalue),'n_by_group':{g:int(sum(keep&(gnum==j))) for j,g in enumerate(groups[:3])},'descriptive':{g:{t:describe(obs[t+'_'+q][keep&(gnum==j)]) for t in ['T0','T1']} for j,g in enumerate(groups[:3])},'comparisons':[]}
 for j in [1,2]:
  b=fit.params[j];se=fit.bse[j];T1[q]['comparisons'].append({'comparison':'Nancy vs '+groups[j],'diff':float(-b),'ci_lo':float(-b-stats.t.ppf(.975,fit.df_resid)*se),'ci_hi':float(-b+stats.t.ppf(.975,fit.df_resid)*se),'p_raw':float(fit.pvalues[j])})
results['PP']=pp;results['T1']=T1
bvals=np.array([r['T2_BLRI'] for r in records]);b1=bvals[(gnum==0)&np.isfinite(bvals)];b2=bvals[(gnum==1)&np.isfinite(bvals)]
t,p=stats.ttest_ind(b1,b2,equal_var=True); pooled=np.sqrt(((len(b1)-1)*np.var(b1,ddof=1)+(len(b2)-1)*np.var(b2,ddof=1))/(len(b1)+len(b2)-2));hedges=float((b1.mean()-b2.mean())/pooled*(1-3/(4*(len(b1)+len(b2)-2)-1)))
results['BLRI']={'Nancy':describe(b1),'ChatGPT':describe(b2),'t':float(t),'p':float(p),'Hedges_g':hedges}
# engagement metrics, pairwise Mann Whitney and Fisher
for metric in ['days','duration','turns']:
 e={}
 for j,g in enumerate(groups[:3]):
  vals=np.array([r[metric] for r in records if r['group']==g],float);e[g]=describe(vals)
 comps=[]
 for j in [1,2]:
  a=np.array([r[metric] for r in records if r['group']=='Nancy'],float);b=np.array([r[metric] for r in records if r['group']==groups[j]],float)
  a=a[np.isfinite(a)];b=b[np.isfinite(b)]
  if len(a) and len(b):
   U,p=stats.mannwhitneyu(a,b,alternative='two-sided');comps.append({'compare':'Nancy vs '+groups[j],'U':float(U),'p':float(p)})
 e['comparisons']=comps;eng[metric]=e
for k in [14,21]:
 eng['adherence_'+str(k)]={}
 for g in groups[:3]:
  v=np.array([r['days'] for r in records if r['group']==g]);eng['adherence_'+str(k)][g]={'n':int((v>=k).sum()),'total':len(v)}
 for j in [1,2]:
  c1=eng['adherence_'+str(k)]['Nancy']['n'];c2=eng['adherence_'+str(k)][groups[j]]['n'];n1=126;n2=126 if j==1 else 124
  OR,p=stats.fisher_exact([[c1,n1-c1],[c2,n2-c2]])
  eng['adherence_'+str(k)]['Nancy_vs_'+groups[j]]={'OR':float(OR),'p':float(p)}
results['engagement']=eng
print('done baseline,PP,T1,BLRI,engagement,logistic',round(time.time()-T,1),flush=True)

# ----------------------- MI, pooled ANCOVA and MNAR -----------------------
if args.gad_mismatch_as_missing:
 if gad_exceptions.sum()!=2: raise ValueError("Expected two out-of-range stored baseline GAD totals.")
 obs["T0_GAD"][gad_exceptions]=np.nan
qs=['PHQ','GAD','PA','NA']
scales={t+'_'+q:obs[t+'_'+q].copy() for t in ['T0','T1','T2'] for q in qs}
M=50
all_imputations=[]
chain_summaries=[]
for chain, mchain in enumerate([20,20,10]):
 np.random.seed(20261029+1009*chain)
 chain_d={}
 for j,g in enumerate(groups):
  ids=np.where(gnum==j)[0]
  colnames=['T0_'+q for q in qs]+([] if g=='WLC' else ['T1_'+q for q in qs])+['T2_'+q for q in qs]
  inputd={k:obs[k][ids].copy() for k in colnames}
  for u,k in enumerate(['age','sex','edu']):
   x=dem[ids,u].copy();bad=~np.isfinite(x)
   if bad.any(): x[bad]=np.random.choice(x[~bad],bad.sum(),replace=True)
   inputd[k]=x
  mice=MICEData(pd.DataFrame(inputd),k_pmm=5)
  mice.update_all(10)
  chain_d[g]=(ids,mice)
 ctemps=[]
 for it in range(mchain):
  d={k:v.copy() for k,v in scales.items()}
  d['age']=dem[:,0].copy();d['sex']=dem[:,1].copy();d['edu']=dem[:,2].copy()
  for g,(ids,mi) in chain_d.items():
   mi.update_all(1)
   for col in mi.data.columns:
    if col in d: d[col][ids]=np.asarray(mi.data[col],float)
  all_imputations.append(d)
  ctemps.append([float(np.mean(d['T2_PHQ'][gnum==0]-d['T0_PHQ'][gnum==0])),float(np.mean(d['T2_GAD'][gnum==0]-d['T0_GAD'][gnum==0]))])
 chain_summaries.append({'chain':chain+1,'m':mchain,'Nancy_PHQ_change':float(np.mean([x[0] for x in ctemps])),'Nancy_GAD_change':float(np.mean([x[1] for x in ctemps]))})
 print(' MICE chain',chain+1,mchain,'secs',round(time.time()-T,1),flush=True)
assert len(all_imputations)==M
results['MICE_diagnostics']={'m':50,'chain_lengths':[20,20,10],'initial_rounds':10,'between_saved_rounds':1,'PMM_candidate_donors':5,'imputation_by_arm':True,'chain_summaries':chain_summaries,'limitations':'MICE chain trace diagnostics and Monte Carlo error not yet independently validated; imputation with age and education ordinal'}

# fast ANCOVA for each imputed outcome: fit separate ANCOVA with baseline outcome

def ancova_fast(y,x,mask=None,interaction=False,baseline_center=None):
 if mask is None: mask=np.ones(len(y),bool)
 if interaction:
  bmean=float(np.mean(x[mask])) if baseline_center is None else baseline_center
  xc=x-bmean
  X=np.column_stack([np.ones(len(y)),gdummy,xc,gdummy*xc[:,None]])
 else: X=np.column_stack([np.ones(len(y)),gdummy,x])
 X=X[mask];yy=y[mask]
 b=np.linalg.lstsq(X,yy,rcond=None)[0]
 r=yy-X@b; df=len(yy)-X.shape[1];sig=float(r@r/df);U=sig*np.linalg.inv(X.T@X)
 return b,U,df

def rubin(qarray, uarray, df_complete):
 m=len(qarray);qb=float(np.mean(qarray));u=float(np.mean(uarray));between=float(np.var(qarray,ddof=1));tot=u+(1+1/m)*between
 se=float(np.sqrt(max(tot,0)));r=(1+1/m)*between/max(u,1e-300)
 nuold=(m-1)*(1+1/max(r,1e-300))**2
 fmi=(r+2/(nuold+3))/(1+r)
 nuobs=(df_complete+1)/(df_complete+3)*df_complete*(1-fmi)
 nu=1/(1/nuold+1/max(nuobs,1e-10))
 tv=qb/se if se>0 else 0
 p=float(2*stats.t.sf(abs(tv),nu))
 tcrit=float(stats.t.ppf(.975,nu))
 return {'diff':qb,'se':se,'ci_lo':qb-tcrit*se,'ci_hi':qb+tcrit*se,'p_raw':p,'df':float(nu),'within_var':u,'between_var':between}

MI={}
for q in ["PHQ","GAD"]:
 qs_fit=[];vs_fit=[];means={g:[] for g in groups}
 for d in all_imputations:
  y=d['T2_'+q];x=d['T0_'+q];b,u,df=ancova_fast(y,x)
  qs_fit.append(b);vs_fit.append(u)
  for j,g in enumerate(groups):means[g].append(float(np.mean(y[gnum==j]-x[gnum==j])))
 qs_fit=np.array(qs_fit);vs_fit=np.array(vs_fit)
 cmp=[]
 for j in [1,2,3]:
  rec=rubin(-qs_fit[:,j],vs_fit[:,j,j],501-5)
  rec['contrast']='Nancy vs '+groups[j]
  x=obs['T0_'+q];a=x[(gnum==0)&np.isfinite(x)];bb=x[(gnum==j)&np.isfinite(x)]
  sd0=math.sqrt(((len(a)-1)*np.var(a,ddof=1)+(len(bb)-1)*np.var(bb,ddof=1))/(len(a)+len(bb)-2))
  rec['cohen_d']=abs(rec['diff'])/sd0
  cmp.append(rec)
 pvec=np.array([r['p_raw'] for r in cmp]);pcorr=multipletests(pvec,method='holm')[1]
 for r,p in zip(cmp,pcorr):r['p_holm_within_outcome']=float(p)
 # pooled Wald on 3 treatment coefficients = illustrative multivariate pooled chi2
 between=np.cov(qs_fit[:,1:4].T,ddof=1);pooled=np.mean(vs_fit[:,1:4,1:4],axis=0)+(1+1/M)*between
 w=float(np.mean(qs_fit[:,1:4],axis=0)@np.linalg.inv(pooled)@np.mean(qs_fit[:,1:4],axis=0))
 MI[q]={'comparisons':cmp,'imputed_change':{g:float(np.mean(v)) for g,v in means.items()},'global_wald_chi2_approx':w,'global_wald_p_approx':float(stats.chi2.sf(w,3))}
results['ITT_MICE']=MI
all_comps=[r for q in ['PHQ','GAD'] for r in MI[q]['comparisons']]
all_p=multipletests([r['p_raw'] for r in all_comps],method='holm')[1]
for rec,p in zip(all_comps,all_p):rec['p_holm_six']=float(p)
print(' MICE ITT comparisons',[(q,[(z['contrast'],round(z['diff'],3),round(z['p_holm_six'],6)) for z in MI[q]['comparisons']]) for q in ['PHQ','GAD']],flush=True)
# PHQ baseline slope interaction ANCOVA and baseline common support range
moderators={}
for q in ['PHQ','GAD']:
 qv=[];uv=[];contrast_by_group={g:[] for g in groups[1:]}
 grand=float(np.nanmean(obs['T0_'+q]))
 for d in all_imputations:
  y=d['T2_'+q];x=d['T0_'+q]
  b,u,df=ancova_fast(y,x,interaction=True,baseline_center=grand)
  qv.append(b);uv.append(u)
 qv=np.array(qv);uv=np.array(uv)
 interactions=[]
 for j,g in enumerate(groups[1:],start=1):
  p=rubin(qv[:,4+j],uv[:,4+j,4+j],501-8)
  p['group']=g;interactions.append(p)
 standardized=[]
 for j,g in enumerate(groups[1:],start=1):
  p=rubin(-qv[:,j],uv[:,j,j],501-8);p['contrast']='Nancy vs '+g;standardized.append(p)
 # joint Wald of 3 interactions approximate using MI variances
 covB=np.cov(qv[:,5:8].T,ddof=1)
 cov=np.mean(uv[:,5:8,5:8],axis=0)+(1+1/M)*covB
 W=float(np.mean(qv[:,5:8],axis=0)@np.linalg.inv(cov)@np.mean(qv[:,5:8],axis=0))
 # range overlap across groups according to observed baseline (min to max intersection)
 L=max(float(np.nanmin(obs['T0_'+q][gnum==j])) for j in range(4));U=min(float(np.nanmax(obs['T0_'+q][gnum==j])) for j in range(4))
 restrict_recs={g:[] for g in groups[1:]}; sizes=[]
 for d in all_imputations:
  x=d['T0_'+q];y=d['T2_'+q];mask=(x>=L)&(x<=U)
  b,u,df=ancova_fast(y,x,mask=mask)
  sizes.append(int(mask.sum()))
  for j,g in enumerate(groups[1:],start=1): restrict_recs[g].append((float(-b[j]),float(u[j,j]),df))
 restrictions=[dict({'contrast':'Nancy vs '+g},**rubin([z[0] for z in restrict_recs[g]],[z[1] for z in restrict_recs[g]],int(np.mean([z[2] for z in restrict_recs[g]])))) for g in groups[1:]]
 moderators[q]={'baseline_mean_for_interaction':grand,'baseline_by_group_interactions':interactions,'baseline_interaction_omnibus_Wald_chi2_approx':W,'baseline_interaction_omnibus_p_approx':float(stats.chi2.sf(W,3)),'contrasts_at_grand_baseline_mean':standardized,'common_support_range':[L,U],'common_support_n_per_imputation':{'min':min(sizes),'max':max(sizes)},'common_support_contrasts':restrictions}
results['baseline_interaction_MI']=moderators
print(' Moderators finished',round(time.time()-T,1),flush=True)
# sensitivity: MNAR by two independent deltas; evaluate 50 imputations at each delta pair
sensitivity={}; tipping_all=[]
for q in ['PHQ','GAD']:
 mask_mis=~np.isfinite(obs['T2_'+q]);
 sensitivity[q]={'grid':[]}
 for dn in np.arange(0,5.001,.5):
  for dc in np.arange(0,5.001,.5):
   qs2=[];us2=[]
   for d in all_imputations:
    y=d['T2_'+q].copy();x=d['T0_'+q]
    sel=mask_mis&(gnum==0);y[sel]=np.minimum(y[sel]+dn,27 if q=='PHQ' else 21)
    sel=mask_mis&(gnum==1);y[sel]=np.minimum(y[sel]+dc,27 if q=='PHQ' else 21)
    b,u,df=ancova_fast(y,x)
    qs2.append(-b[1]);us2.append(u[1,1])
   rec=rubin(qs2,us2,501-5);rec['delta_Nancy']=float(dn);rec['delta_ChatGPT']=float(dc)
   sensitivity[q]['grid'].append(rec)
 # default ChatGPT=0 and Nancy varying case
 p0=[r for r in sensitivity[q]['grid'] if r['delta_ChatGPT']==0]
 sensitivity[q]['by_Nancy_delta_ChatGPT_0']=p0
# perform two focal comparisons Holm independently for each gridpoint
mnar_lookup={q:{(r['delta_Nancy'],r['delta_ChatGPT']):r for r in sensitivity[q]['grid']} for q in ['PHQ','GAD']}
for cell in mnar_lookup['PHQ']:
 rr=[mnar_lookup[q][cell] for q in ['PHQ','GAD']]
 corr=multipletests([x['p_raw'] for x in rr],method='holm')[1]
 for x,p in zip(rr,corr):x['p_holm_two_outcomes']=float(p)
for q in ['PHQ','GAD']:
 by=sensitivity[q]['by_Nancy_delta_ChatGPT_0'];non=[r for r in by if r['p_holm_two_outcomes']>=.05]
 sensitivity[q]['first_grid_tipping_with_ChatGPT_delta_0']=float(non[0]['delta_Nancy']) if non else None
 sensitivity[q]['favorable_grid_fraction']=float(np.mean([r['p_holm_two_outcomes']<.05 and r['diff']<0 for r in sensitivity[q]['grid']]))
results['MNAR']=sensitivity
print(' MNAR finished',[(q,sensitivity[q]['first_grid_tipping_with_ChatGPT_delta_0']) for q in ['PHQ','GAD']],round(time.time()-T,1),flush=True)
# Save completed clinical and affect scores locally; never include them in the public repository.
completed=[]
for m,d in enumerate(all_imputations,1):
 row={"imputation_id":m,"participant_id":[r["id"] for r in records],"condition":[r["group"] for r in records]}
 for wave in ["T0","T1","T2"]:
  for scale in qs:
   row[scale.lower()+"_"+wave.lower()]=d[wave+"_"+scale]
 completed.append(pd.DataFrame(row))
pd.concat(completed,ignore_index=True).to_csv(OUT/"primary_completed_50.csv",index=False)
# Group-level completed-data means for imputation diagnostics (Multimedia Appendix 5).
diagnostics=[]
for m,d in enumerate(all_imputations,1):
 for scale in ["PHQ","GAD"]:
  for j,g in enumerate(groups):
   diagnostics.append({"imputation":m,"outcome":scale,"condition":g,"T2_mean":float(np.mean(d["T2_"+scale][gnum==j]))})
pd.DataFrame(diagnostics).to_csv(OUT/"primary_imputation_means.csv",index=False)
# ---------------------------- longitudinal LMM -----------------------------
lmm={}
for q in ['PHQ','GAD']:
 lmm[q]={}
 for scope in ['four_group_T0_T2','active_T0_T1_T2']:
  Y=[]; XX=[]; IDS=[]
  for i,rec in enumerate(records):
   g=gnum[i]
   if scope.startswith('active') and g==3:continue
   times=['T0','T2'] if scope.startswith('four') else ['T0','T1','T2']
   for t in times:
    val=rec[t+'_'+q]
    if not np.isfinite(val):continue
    if scope.startswith('four'):
     # cLDA intercept at common baseline; T2 effect and group-specific T2 deviations
     ind=1 if t=='T2' else 0
     vec=[1,ind,ind*(g==1),ind*(g==2),ind*(g==3)]
    else:
     one=1 if t=='T1' else 0;two=1 if t=='T2' else 0
     vec=[1,one,two,one*(g==1),one*(g==2),two*(g==1),two*(g==2)]
    Y.append(float(val));XX.append(vec);IDS.append(i)
  Y=np.array(Y);XX=np.array(XX,float);IDS=np.array(IDS)
  fit=None;success=''
  try:
   mod=sm.MixedLM(Y,XX,groups=IDS)
   for mtd in ['lbfgs','bfgs','powell']:
    try:
     fit=mod.fit(reml=True,method=mtd,maxiter=1000,disp=False)
     if np.isfinite(fit.fe_params).all():success=mtd;break
    except Exception as ex:
     success=mtd+': '+str(ex)[:100]
  except Exception as e:success='ERROR: '+str(e)[:140]
  if fit is not None:
   j=2 if scope.startswith('four') else 5
   b=np.asarray(fit.fe_params,float)
   cv=np.asarray(fit.cov_params(),float)[:len(b),:len(b)]
   eff=-b[j];se=float(np.sqrt(cv[j,j]));zz=eff/se
   coef_test=[2,3,4] if scope.startswith('four') else [5,6]
   ccv=cv[np.ix_(coef_test,coef_test)];vv=b[coef_test]
   joint=float(vv@np.linalg.inv(ccv)@vv)
   lmm[q][scope]={'observations':int(len(Y)),'participants':int(len(np.unique(IDS))),'estimate':float(eff),'se':se,'ci_lo':float(eff-1.96*se),'ci_hi':float(eff+1.96*se),'p_nominal':float(2*stats.norm.sf(abs(zz))),'Wald_chi2':joint,'Wald_df':len(coef_test),'Wald_p':float(stats.chi2.sf(joint,len(coef_test))),'method':success,'converged':bool(fit.converged)}
  else:lmm[q][scope]={'error':success,'observations':len(Y)}
  print(' LMM',q,scope,lmm[q][scope].get('estimate','ERROR'),round(time.time()-T,1),flush=True)
results['LMM']=lmm
# --------------------------------- reliability, data quality ----------------------
reliability={};straightlining={}
for q in ['PHQ','GAD','PA','NA','BLRI']:
 reliability[q]={}
 for t in ['T0','T1','T2']:
  if q=='BLRI' and t!='T2':continue
  mat=[]
  for row in src:
   if q=='BLRI': cols=[t+f'_BLRI{i}' for i in range(1,10)]
   elif q=='PHQ':cols=[t+f'_PHQ{i}' for i in range(1,10)]
   elif q=='GAD':cols=[t+f'_GAD{i}' for i in range(1,8)]
   elif q=='PA':cols=[t+f'_PANAS{i}' for i in PA_ITEMS]
   else:cols=[t+f'_PANAS{i}' for i in NA_ITEMS]
   if t=='T1' and row[1]=='twt（等待组）':continue
   vec=[f(row[H.index(col)]) for col in cols]
   mat.append(vec)
  mat=np.array(mat,float);mat=mat[np.isfinite(mat).all(axis=1)]
  if len(mat)>5:
   v_total=np.var(mat.sum(axis=1),ddof=1);alpha=len(cols)/(len(cols)-1)*(1-np.sum(np.var(mat,axis=0,ddof=1))/v_total) if v_total>0 else np.nan
   reliability[q][t]={'n':int(len(mat)),'alpha':asfloat(alpha),'total_sd':float(np.std(mat.sum(axis=1),ddof=1)),'item_straightline_fraction':float(np.mean(np.all(mat==mat[:,[0]],axis=1)))}
for t in ['T0','T1','T2']:
 mat=[]
 for row in src:
  if t=='T1' and row[1]=='twt（等待组）':continue
  vec=[f(row[H.index(t+f'_PANAS{i}')]) for i in range(1,21)]
  mat.append(vec)
 mat=np.array(mat,float);mat=mat[np.isfinite(mat).all(axis=1)]
 straightlining[t]={'n':len(mat),'all20_identical':int(np.sum(np.all(mat==mat[:,[0]],axis=1))),'fraction':float(np.mean(np.all(mat==mat[:,[0]],axis=1)))} if len(mat) else {}
results['reliability']=reliability;results['PANAS_straightline']=straightlining

with open(OUT/'primary_results.json','w',encoding='utf-8') as fh:
 json.dump(results,fh,ensure_ascii=False,indent=2,allow_nan=False)
