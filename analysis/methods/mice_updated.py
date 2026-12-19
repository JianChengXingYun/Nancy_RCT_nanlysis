# -*- coding: utf-8 -*-
"""Nancy RCT: final MICE re-run with platform-engagement auxiliary variables.

Input files:
  - trial_data.xlsx
  - chat_usage.csv
  - ebook_usage.csv

Two schemes, separately by randomized condition:
  A: PHQ-9/GAD-7 + PANAS PA/NA at scheduled timepoints + demographics + engagement auxiliaries
  B: PHQ-9/GAD-7 at scheduled timepoints + demographics + engagement auxiliaries (PANAS excluded)

Clinical outcomes are imputed using statsmodels MICEData PMM (k=5), 5 independently
initialized chains per condition, 200 burn-in updates, then 10 saved imputations per
chain separated by 30 updates (500 updates total per chain; 50 imputations per condition).
Missing demographic triplets are handled by within-condition stochastic donor sampling,
not by MICE. WLC T1 is structural nonmeasurement and is excluded from its imputation model.
"""
import os, json, pickle, warnings, time, zipfile, hashlib
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.imputation.mice import MICEData
from statsmodels.formula.api import ols
from scipy import stats

class FastPMM:
    """NumPy-optimized implementation matching statsmodels MICEData's default PMM cycle.

    Uses the same deterministic nearest-to-mean initialization, OLS conditional model,
    Gaussian parameter perturbation based on OLS covariance, k-nearest predictive mean
    matching, random donor selection, and update order as statsmodels MICEData. The
    numerical design matrix is intercept + all other numeric variables (the default
    MICEData main-effects formula). It was checked against statsmodels MICEData on
    the same input and random seed; one full update produced identical imputations.
    """
    def __init__(self,data,k_pmm=5):
        self.data=data.copy().dropna(how='all').reset_index(drop=True)
        self.k_pmm=int(k_pmm)
        self.ix_obs={}; self.ix_miss={}; nmiss=[]
        for col in self.data.columns:
            obs=np.flatnonzero(self.data[col].notna().to_numpy())
            miss=np.flatnonzero(self.data[col].isna().to_numpy())
            self.ix_obs[col]=obs; self.ix_miss[col]=miss; nmiss.append(len(miss))
        # Match statsmodels MICEData._initial_imputation exactly.
        for col in self.data.columns:
            miss=self.ix_miss[col]
            if len(miss):
                obs=self.ix_obs[col]
                vals=self.data.loc[obs,col].to_numpy(dtype=float)
                mu=float(self.data[col].mean())
                donor=vals[int(np.argmin(np.abs(vals-mu)))]
                self.data.loc[miss,col]=donor
        nmiss=np.asarray(nmiss)
        order=np.argsort(nmiss)
        order=order[int(np.sum(nmiss==0)):]
        self.cycle_order=[self.data.columns[i] for i in order]
    def update(self,vname):
        miss=self.ix_miss[vname]
        if len(miss)==0: return
        obs=self.ix_obs[vname]
        predictors=[c for c in self.data.columns if c!=vname]
        x=np.column_stack([np.ones(len(self.data)),self.data[predictors].to_numpy(dtype=float)])
        xo=x[obs,:]; xm=x[miss,:]
        y=self.data.loc[obs,vname].to_numpy(dtype=float)
        pinv=np.linalg.pinv(xo)
        beta=pinv@y
        resid=y-xo@beta
        rank=np.linalg.matrix_rank(xo)
        df_resid=len(y)-rank
        if df_resid<=0: raise ValueError(f'No residual degrees of freedom for PMM target {vname}')
        sigma2=float((resid@resid)/df_resid)
        cov=sigma2*(pinv@pinv.T)
        beta_draw=np.random.multivariate_normal(mean=beta,cov=cov)
        pred_obs=xo@beta_draw
        pred_miss=xm@beta_draw
        sort_ix=np.argsort(pred_obs)
        y_sorted=y[sort_ix]
        pred_sorted=pred_obs[sort_ix]
        ix=np.searchsorted(pred_sorted,pred_miss)
        candidates=ix[:,None]+np.arange(-self.k_pmm,self.k_pmm)[None,:]
        boundary=(candidates<0)|(candidates>len(y_sorted)-1)
        candidates=np.clip(candidates,0,len(y_sorted)-1)
        dist=np.abs(pred_miss[:,None]-pred_sorted[candidates])
        dist[boundary]=np.inf
        nearest=np.argsort(dist,axis=1)[:,:self.k_pmm]
        donor_choice=np.random.randint(0,self.k_pmm,len(pred_miss))
        rows=np.arange(len(pred_miss))
        chosen=candidates[rows,nearest[rows,donor_choice]]
        self.data.loc[miss,vname]=y_sorted[chosen]
    def update_all(self,n_iter=1):
        for _ in range(n_iter):
            for vname in self.cycle_order:
                self.update(vname)

import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from analysis.utils.paths import DATA, MI, FIGURES
ROOT=str(DATA)
SRC=os.path.join(ROOT,'trial_data.xlsx')
CHAT=os.path.join(ROOT,'chat_usage.csv')
EBOOK=os.path.join(ROOT,'ebook_usage.csv')
OUT=str(MI)
os.makedirs(OUT,exist_ok=True)

GROUP_MAP={'tnx':'Nancy','tgp':'ChatGPT','tpd（电子书）':'E-book','twt（等待组）':'WLC'}
GROUPS=['Nancy','ChatGPT','E-book','WLC']
PA_ITEMS=[1,3,5,9,10,13,15,16,18,20]
NA_ITEMS=[2,4,6,7,8,11,12,14,17,19]
DEMOG=['age','sex','education']
OUTCOMES=['phq_t0','gad_t0','phq_t1','gad_t1','phq_t2','gad_t2']
PANAS=[f'{v}_{tp}' for tp in ['t0','t1','t2'] for v in ['pa','na']]
N_CHAINS=5
N_SAVED=10
BURNIN=200
THIN=30
TOTAL=BURNIN+N_SAVED*THIN
K_PMM=5
SEED_A=20261209
SEED_B=20262209

# ---------- Load source data without changing source files ----------
raw=pd.read_excel(SRC,sheet_name='合并宽表')
summary=pd.read_excel(SRC,sheet_name='分析汇总').set_index('账号')
chat=pd.read_csv(CHAT)
ebook=pd.read_csv(EBOOK)
raw['condition']=raw['组别'].map(GROUP_MAP)
raw['use_flag']=raw['账号'].map(summary['使用数据'])
if raw['condition'].isna().any():
    raise ValueError('Unmapped randomized group code found.')
if raw['账号'].duplicated().any() or raw['账号'].nunique()!=501:
    raise ValueError('The analysis source must contain 501 unique randomized participants.')

# Derive all scale totals from unchanged item-level source columns.
for tp in ['T0','T1','T2']:
    for sc,n in [('PHQ',9),('GAD',7)]:
        cols=[f'{tp}_{sc}{i}' for i in range(1,n+1)]
        raw[f'{sc.lower()}_{tp.lower()}']=raw[cols].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=n)
    for lab,items in [('pa',PA_ITEMS),('na',NA_ITEMS)]:
        cols=[f'{tp}_PANAS{i}' for i in items]
        raw[f'{lab}_{tp.lower()}']=raw[cols].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=10)

# Merge the newly uploaded platform logs using anonymous IDs; validate selected fields against wide source.
chat_idx=chat.set_index('登陆账号')
ebook_idx=ebook.set_index('登陆账号')
if chat['登陆账号'].duplicated().any() or ebook['登陆账号'].duplicated().any():
    raise ValueError('Duplicate IDs in platform log CSVs.')
raw['engagement_days']=np.nan
raw['engagement_log_duration']=np.nan
raw['engagement_source']='not_applicable_WLC'
log_merge_rows=[]
for ix,r in raw.iterrows():
    pid=str(r['账号']); g=r['condition']
    if g in ['Nancy','ChatGPT']:
        if pid in chat_idx.index:
            rr=chat_idx.loc[pid]
            days=float(rr['登录合格轮数天数合计_7.9前'])
            duration=float(rr['平均每日登陆时长_7.9前_秒'])
            # Exact cross-check with the previously merged wide sheet.
            old_days=float(r['使用_对话组_登录合格轮数天数合计_7.9前'])
            old_dur=float(r['使用_对话组_平均每日登陆时长_7.9前_秒'])
            if not (np.isclose(days,old_days) and np.isclose(duration,old_dur)):
                raise ValueError(f'Chatbot usage mismatch between uploaded CSV and wide sheet: {pid}')
            raw.loc[ix,'engagement_days']=days
            raw.loc[ix,'engagement_log_duration']=np.log1p(duration)
            raw.loc[ix,'engagement_source']='chatbot_log'
            log_merge_rows.append({'participant_id':pid,'condition':g,'source':'chatbot CSV','matched':1,
                                   'days':days,'daily_duration_seconds':duration,'wide_sheet_match':1})
        elif r['use_flag']=='否':
            raw.loc[ix,['engagement_days','engagement_log_duration']]=0.0
            raw.loc[ix,'engagement_source']='no_use_zero_per_manuscript'
            log_merge_rows.append({'participant_id':pid,'condition':g,'source':'no use record','matched':0,
                                   'days':0,'daily_duration_seconds':0,'wide_sheet_match':1})
        else:
            raise ValueError(f'Chatbot participant flagged as used but missing log: {pid}')
    elif g=='E-book':
        if pid in ebook_idx.index:
            rr=ebook_idx.loc[pid]
            days=float(rr['登录天数合计_7.9前'])
            duration=float(rr['平均每日登陆时长_7.9前_秒'])
            old_days=float(r['使用_电子书组_登录天数合计_7.9前'])
            old_dur=float(r['使用_电子书组_平均每日登陆时长_7.9前_秒'])
            if not (np.isclose(days,old_days) and np.isclose(duration,old_dur)):
                raise ValueError(f'E-book usage mismatch between uploaded CSV and wide sheet: {pid}')
            raw.loc[ix,'engagement_days']=days
            raw.loc[ix,'engagement_log_duration']=np.log1p(duration)
            raw.loc[ix,'engagement_source']='ebook_log'
            log_merge_rows.append({'participant_id':pid,'condition':g,'source':'E-book CSV','matched':1,
                                   'days':days,'daily_duration_seconds':duration,'wide_sheet_match':1})
        elif r['use_flag']=='否':
            raw.loc[ix,['engagement_days','engagement_log_duration']]=0.0
            raw.loc[ix,'engagement_source']='no_use_zero_per_manuscript'
            log_merge_rows.append({'participant_id':pid,'condition':g,'source':'no use record','matched':0,
                                   'days':0,'daily_duration_seconds':0,'wide_sheet_match':1})
        else:
            raise ValueError(f'E-book participant flagged as used but missing log: {pid}')

raw['age']=pd.to_numeric(raw['T0_年龄'],errors='coerce')
raw['sex']=pd.to_numeric(raw['T0_性别'],errors='coerce')
raw['education']=pd.to_numeric(raw['T0_学历'],errors='coerce')

# Confirm demographics have only whole-triplet missingness; this is the stated donor-sampling strategy.
demo_na=raw[DEMOG].isna()
partial_demo=demo_na.any(axis=1)&~demo_na.all(axis=1)
if partial_demo.any():
    raise ValueError('Partial demographic missingness found; current within-condition donor rule only covers complete missing triplets.')
demo_missing=raw.loc[demo_na.all(axis=1),['账号','condition']].copy()

# Build condition-specific input. WLC T1 is structurally unmeasured and never imputed.
def build_group(group,include_panas):
    sub=raw.loc[raw.condition.eq(group)].copy()
    cols=OUTCOMES.copy()
    if include_panas: cols+=PANAS.copy()
    cols+=DEMOG.copy()
    if group!='WLC': cols+=['engagement_days','engagement_log_duration']
    else: cols=[c for c in cols if c not in ['phq_t1','gad_t1','pa_t1','na_t1']]
    df=sub[cols].apply(pd.to_numeric,errors='coerce').reset_index(drop=True)
    if group!='WLC' and df[['engagement_days','engagement_log_duration']].isna().any().any():
        raise ValueError(f'Unresolved engagement missingness for {group}.')
    all_missing=[c for c in cols if df[c].notna().sum()==0]
    if all_missing: raise ValueError(f'All-missing model variables for {group}: {all_missing}')
    return df,sub['账号'].astype(str).to_numpy(),sub

def donor_fill_demographics(df,seed):
    df=df.copy()
    miss=np.flatnonzero(df[DEMOG].isna().all(axis=1).to_numpy())
    complete=np.flatnonzero(df[DEMOG].notna().all(axis=1).to_numpy())
    if len(miss) and not len(complete): raise ValueError('No complete demographic donor rows.')
    rng=np.random.default_rng(seed)
    records=[]
    for target in miss:
        donor=int(rng.choice(complete))
        df.loc[target,DEMOG]=df.loc[donor,DEMOG].to_numpy()
        records.append((int(target),int(donor)))
    return df,records

# Verify the optimized PMM update against statsmodels MICEData for every group and scheme.
pmm_equiv_rows=[]
for _g in GROUPS:
    for _include in [True,False]:
        _df,_ids,_sub=build_group(_g,_include)
        _seed=123456+GROUPS.index(_g)*100+int(_include)
        _init,_donors=donor_fill_demographics(_df,_seed+500000)
        np.random.seed(_seed)
        _ref=MICEData(_init.copy(),k_pmm=5,perturbation_method='gaussian')
        _ref.update_all(1)
        np.random.seed(_seed)
        _fast=FastPMM(_init.copy(),k_pmm=5)
        _fast.update_all(1)
        _diff=float(np.max(np.abs(_ref.data.to_numpy()-_fast.data.to_numpy())))
        pmm_equiv_rows.append({'condition':_g,'scheme':'A_PANAS_included' if _include else 'B_PANAS_excluded',
                               'one_update_max_abs_difference':_diff,'identical_within_1e-10':int(_diff<=1e-10)})
        if _diff>1e-10:
            raise ValueError(f'Fast PMM does not match statsmodels MICEData for {_g}, PANAS={_include}: {_diff}')
pmm_equivalence=pd.DataFrame(pmm_equiv_rows)
PMM_EQUIVALENCE_MAX_ABS_DIFF=float(pmm_equivalence['one_update_max_abs_difference'].max())

def run_chain(group,include_panas,scheme,seed_base,chain_num):
    df0,ids,sub=build_group(group,include_panas)
    seed=int(seed_base+GROUPS.index(group)*100+chain_num)
    original_demo_missing=df0[DEMOG].isna().all(axis=1).to_numpy()
    miss_targets=[v for v in df0.columns if v not in DEMOG and df0[v].isna().any()]
    miss_idx={v:np.flatnonzero(df0[v].isna().to_numpy()) for v in miss_targets}
    init,initial_donors=donor_fill_demographics(df0,seed+500000)
    np.random.seed(seed)
    saved=[]
    traces={v:[] for v in miss_targets}
    donor_rows=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        mice=FastPMM(init.copy(),k_pmm=5)
        save_no=0
        for iteration in range(1,TOTAL+1):
            # Re-sample demographic donor triplets before each saved completed dataset.
            if iteration>BURNIN and (iteration-BURNIN-1)%THIN==0 and original_demo_missing.any():
                rng=np.random.default_rng(seed+500000+iteration)
                donors=np.flatnonzero(~original_demo_missing)
                for target in np.flatnonzero(original_demo_missing):
                    donor=int(rng.choice(donors))
                    mice.data.loc[target,DEMOG]=mice.data.loc[donor,DEMOG].to_numpy()
                    donor_rows.append({'scheme':scheme,'condition':group,'chain_id':f'{group}_chain{chain_num}',
                                       'chain_seed':seed,'iteration':iteration,'participant_id':ids[target],
                                       'donor_participant_id':ids[donor]})
            mice.update_all(1)
            if iteration>BURNIN:
                for v,idx in miss_idx.items():
                    traces[v].append(mice.data.loc[idx,v].to_numpy(dtype=float))
            if iteration>BURNIN and (iteration-BURNIN)%THIN==0:
                save_no+=1
                comp=mice.data.copy().reset_index(drop=True)
                comp.insert(0,'participant_id',ids)
                comp.insert(1,'condition',group)
                comp.insert(2,'scheme',scheme)
                comp.insert(3,'chain_id',f'{group}_chain{chain_num}')
                comp.insert(4,'chain_seed',seed)
                comp.insert(5,'imputation_id',(chain_num-1)*N_SAVED+save_no)
                saved.append(comp)
    meta={'scheme':scheme,'condition':group,'chain_id':f'{group}_chain{chain_num}',
          'seed':seed,'initial_demographic_donor_seed':seed+500000,
          'N_randomized':len(df0),'N_in_MICE':len(df0),'n_saved':save_no,
          'burnin_updates':BURNIN,'thinning_interval_updates':THIN,'total_updates':TOTAL,
          'k_PMM':5,'parameter_perturbation':'Gaussian','MICE_engine':'statsmodels MICEData-equivalent PMM algorithm; NumPy-optimized design implementation' ,
          'MICE_variables':'; '.join(df0.columns),'clinical_imputation_targets':'; '.join(miss_targets),
          'missing_demographic_rows_donor_sampled':int(original_demo_missing.sum()),
          'initial_donor_draws':json.dumps([(ids[t],ids[d]) for t,d in initial_donors],ensure_ascii=False),
          'warnings':' | '.join(sorted(set(str(w.message) for w in caught)))}
    return saved,{v:np.asarray(a,dtype=float) for v,a in traces.items()},meta,donor_rows

# ---------- Run scheme A and B ----------
all_schemes={}
all_meta=[]
all_donor_records=[]
start=time.time()
for scheme,include_panas,seed_base in [
    ('A_PANAS_included',True,SEED_A),
    ('B_PANAS_excluded',False,SEED_B)
]:
    checkpoint_path=os.path.join(OUT,f'{scheme}_checkpoint.pkl')
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path,'rb') as f: ck=pickle.load(f)
        scheme_saved=ck['saved']; scheme_traces=ck['traces']
        scheme_meta=ck['metadata']; scheme_donors=ck['donors']
        print(f"RESUME {scheme}: {len(scheme_traces)} chains already completed",flush=True)
    else:
        scheme_saved=[]; scheme_traces={}; scheme_meta=[]; scheme_donors=[]
        print(f'BEGIN {scheme}',flush=True)
    for group in GROUPS:
        for ci in range(1,N_CHAINS+1):
            if (group,ci) in scheme_traces:
                continue
            s,tr,m,d=run_chain(group,include_panas,scheme,seed_base,ci)
            scheme_saved.extend(s)
            scheme_traces[(group,ci)]=tr
            scheme_meta.append(m)
            scheme_donors.extend(d)
            with open(checkpoint_path,'wb') as f:
                pickle.dump({'saved':scheme_saved,'traces':scheme_traces,'metadata':scheme_meta,'donors':scheme_donors},f,pickle.HIGHEST_PROTOCOL)
            print(f"{scheme} | {group} | chain {ci}/5 | seed {m['seed']} | saved {len(s)} | warnings {bool(m['warnings'])}",flush=True)
    all_meta.extend(scheme_meta)
    all_donor_records.extend(scheme_donors)
    all_schemes[scheme]={'saved':scheme_saved,'traces':scheme_traces}
    with open(os.path.join(OUT,f'{scheme}_completed_datasets.pkl'),'wb') as f:
        pickle.dump({'saved':scheme_saved,'traces':scheme_traces},f,pickle.HIGHEST_PROTOCOL)
    print(f'END {scheme}: {len(scheme_saved)} group-imputation datasets',flush=True)

# ---------- Combine group-specific imputations into 50 complete 501-person datasets ----------
long_by_scheme={}
for scheme,obj in all_schemes.items():
    saved=obj['saved']
    full=[]
    for imp in range(1,51):
        parts=[x for x in saved if int(x['imputation_id'].iloc[0])==imp]
        combined=pd.concat(parts,ignore_index=True)
        # Add scheduled T1 fields as missing for WLC (structural, not imputed).
        for c in ['phq_t1','gad_t1','pa_t1','na_t1']:
            if c not in combined.columns: combined[c]=np.nan
        combined=combined.sort_values('participant_id').reset_index(drop=True)
        if len(combined)!=501 or combined['participant_id'].nunique()!=501:
            raise ValueError(f'{scheme} imputation {imp} does not contain all 501 randomized participants.')
        combined['imputation_id']=imp
        full.append(combined)
    long=pd.concat(full,ignore_index=True)
    long_by_scheme[scheme]=long
    long.to_csv(os.path.join(OUT,f'{scheme}_completed_50_MI_long.csv'),index=False,encoding='utf-8-sig')

# ---------- Convergence diagnostics ----------
diag_rows=[]
trace_mean_rows=[]
for scheme,obj in all_schemes.items():
    for group in GROUPS:
        var_list=sorted(set(v for (g,ci),tr in obj['traces'].items() if g==group for v in tr.keys()))
        for var in var_list:
            arrays=[obj['traces'][(group,ci)][var] for ci in range(1,N_CHAINS+1)]
            if not arrays or any(a.size==0 for a in arrays): continue
            # arrays: chain x post-burn-in draws x missing cells
            trace=np.stack(arrays,axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rh=np.asarray(az.rhat(trace,method='rank'),dtype=float).reshape(-1)
                ess=np.asarray(az.ess(trace,method='bulk'),dtype=float).reshape(-1)
            acf=[]
            saved_acf=[]
            # All post-burn-in updates (one-step chain autocorrelation).
            for ch in range(trace.shape[0]):
                for j in range(trace.shape[2]):
                    x=trace[ch,:,j]
                    if len(x)>2 and np.std(x)>0:
                        acf.append(float(np.corrcoef(x[:-1],x[1:])[0,1]))
                    # Saved draws occur at THIN, 2*THIN, ... post-burn-in updates.
                    saved=x[THIN-1::THIN]
                    if len(saved)>2 and np.std(saved)>0:
                        saved_acf.append(float(np.corrcoef(saved[:-1],saved[1:])[0,1]))
            diag_rows.append({'scheme':scheme,'condition':group,'variable':var,
                              'n_missing_cells':trace.shape[2],'n_chains':trace.shape[0],
                              'post_burnin_draws_per_chain':trace.shape[1],
                              'rank_Rhat_median':float(np.nanmedian(rh)) if np.isfinite(rh).any() else np.nan,
                              'rank_Rhat_max':float(np.nanmax(rh)) if np.isfinite(rh).any() else np.nan,
                              'Rhat_gt_1_01':int(np.sum(rh>1.01)),'Rhat_gt_1_05':int(np.sum(rh>1.05)),
                              'Rhat_gt_1_10':int(np.sum(rh>1.10)),'n_Rhat_cells':int(np.isfinite(rh).sum()),
                              'bulk_ESS_median':float(np.nanmedian(ess)) if np.isfinite(ess).any() else np.nan,
                              'lag1_ACF_median':float(np.nanmedian(acf)) if acf else np.nan,
                              'lag1_abs_ACF_median':float(np.nanmedian(np.abs(acf))) if acf else np.nan,
                              'saved_draw_lag1_ACF_median':float(np.nanmedian(saved_acf)) if saved_acf else np.nan,
                              'saved_draw_lag1_abs_ACF_median':float(np.nanmedian(np.abs(saved_acf))) if saved_acf else np.nan})
            for ci in range(1,N_CHAINS+1):
                a=obj['traces'][(group,ci)][var]
                for draw,vals in enumerate(a,start=1):
                    trace_mean_rows.append({'scheme':scheme,'condition':group,'chain_id':f'{group}_chain{ci}',
                                            'variable':var,'post_burnin_draw':draw,
                                            'imputed_mean':float(np.mean(vals)),
                                            'imputed_sd':float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0})

diagnostics=pd.DataFrame(diag_rows)
trace_means=pd.DataFrame(trace_mean_rows)
metadata=pd.DataFrame(all_meta)
donor_df=pd.DataFrame(all_donor_records)

# ---------- Validate: original observed values unchanged; PMM imputations are donor values ----------
validation_rows=[]
for scheme,include_panas in [('A_PANAS_included',True),('B_PANAS_excluded',False)]:
    long=long_by_scheme[scheme]
    for group in GROUPS:
        orig_df,ids,sub=build_group(group,include_panas)
        original=orig_df.copy(); original.index=ids
        group_long=long[long.condition.eq(group)]
        changed=0; not_donor=0; n_imputed=0
        target_vars=[c for c in orig_df.columns if c not in DEMOG]
        for v in target_vars:
            obs=original[v].dropna()
            for imp in range(1,51):
                dd=group_long[group_long.imputation_id.eq(imp)].set_index('participant_id')
                ix=obs.index.intersection(dd.index)
                changed+=int((~np.isclose(obs.loc[ix].to_numpy(float),dd.loc[ix,v].to_numpy(float))).sum())
                miss_ids=original.index[original[v].isna()]
                vals=dd.loc[miss_ids,v].dropna().to_numpy(float)
                n_imputed+=len(vals)
                if len(vals): not_donor+=int((~np.isin(vals,obs.to_numpy(float))).sum())
        validation_rows.append({'scheme':scheme,'condition':group,'observed_values_changed':changed,
                                'clinical_imputed_cells_across_50_datasets':n_imputed,
                                'PMM_values_not_matching_observed_donors':not_donor,
                                'randomized_N':len(sub),'MICE_N':len(sub)})
validation=pd.DataFrame(validation_rows)

# ---------- Missingness, engagement and source-data audit ----------
missing_rows=[]
for scheme,include_panas in [('A_PANAS_included',True),('B_PANAS_excluded',False)]:
    for group in GROUPS:
        d,ids,sub=build_group(group,include_panas)
        for v in d.columns:
            nmiss=int(d[v].isna().sum())
            if nmiss:
                missing_rows.append({'scheme':scheme,'condition':group,'variable':v,
                                     'observed_N':int(d[v].notna().sum()),'missing_N':nmiss,
                                     'treatment':'within-condition MICE-PMM' if v not in DEMOG else 'within-condition stochastic donor sampling'})
        if group=='WLC':
            missing_rows.append({'scheme':scheme,'condition':group,'variable':'T1_PHQ/GAD/PANAS',
                                 'observed_N':0,'missing_N':0,'treatment':'structural nonmeasurement; excluded from imputation'})
missingness=pd.DataFrame(missing_rows)

engagement_audit=[]
for g in ['Nancy','ChatGPT','E-book']:
    sub=raw[raw.condition.eq(g)]
    engagement_audit.append({'condition':g,'randomized_N':len(sub),
                              'CSV_log_matched_N':int(sub.engagement_source.isin(['chatbot_log','ebook_log']).sum()),
                              'no_use_zero_N':int((sub.engagement_source=='no_use_zero_per_manuscript').sum()),
                              'engagement_days_missing_N':int(sub.engagement_days.isna().sum()),
                              'duration_missing_N':int(sub.engagement_log_duration.isna().sum()),
                              'engagement_days_mean':float(sub.engagement_days.mean()),
                              'engagement_days_SD':float(sub.engagement_days.std(ddof=1)),
                              'log_duration_mean':float(sub.engagement_log_duration.mean()),
                              'log_duration_SD':float(sub.engagement_log_duration.std(ddof=1))})
engagement_audit=pd.DataFrame(engagement_audit)
log_merge_audit=pd.DataFrame(log_merge_rows)

# ---------- Primary endpoint ANCOVA on each MI dataset, pooled with Rubin/Barnard-Rubin ----------
def pool_rubin(q,u,dfcom):
    q=np.asarray(q,float); u=np.asarray(u,float); m=len(q)
    qbar=float(q.mean()); ubar=float(u.mean()); b=float(q.var(ddof=1))
    total=ubar+(1+1/m)*b; se=float(np.sqrt(total))
    if b<=1e-14 or ubar<=1e-14:
        df=float(dfcom)
    else:
        r=(1+1/m)*b/ubar
        df_old=(m-1)*(1+1/r)**2
        lam=((1+1/m)*b)/total
        df_obs=((dfcom+1)/(dfcom+3))*dfcom*(1-lam)
        df=float(1/(1/df_old+1/df_obs)) if df_obs>0 else float(df_old)
    t=qbar/se
    p=float(2*stats.t.sf(abs(t),df))
    crit=float(stats.t.ppf(.975,df))
    return {'estimate':qbar,'SE':se,'CI_low':qbar-crit*se,'CI_high':qbar+crit*se,'df':df,'P':p,
            'within_variance':ubar,'between_variance':b,'total_variance':total}

ancova_rows=[]
for scheme,long in long_by_scheme.items():
    for outcome,baseline,scale in [('phq_t2','phq_t0','PHQ-9'),('gad_t2','gad_t0','GAD-7')]:
        qs={c:[] for c in ['Nancy vs ChatGPT','Nancy vs E-book','Nancy vs WLC']}
        us={c:[] for c in qs}
        dfs=[]
        for imp in range(1,51):
            dd=long[long.imputation_id.eq(imp)].copy()
            fit=ols(f'{outcome} ~ C(condition, Treatment(reference="ChatGPT")) + {baseline}',data=dd).fit()
            params=list(fit.params.index)
            terms={}
            for g in ['Nancy','E-book','WLC']:
                terms[g]=next(x for x in params if x.startswith('C(condition') and x.endswith(f'[T.{g}]'))
            contrasts={'Nancy vs ChatGPT':{'Nancy':1},'Nancy vs E-book':{'Nancy':1,'E-book':-1},
                       'Nancy vs WLC':{'Nancy':1,'WLC':-1}}
            for name,w in contrasts.items():
                c=np.zeros(len(params))
                for g,wt in w.items(): c[params.index(terms[g])]=wt
                qs[name].append(float(c@fit.params.to_numpy()))
                us[name].append(float(c@fit.cov_params().to_numpy()@c))
            dfs.append(float(fit.df_resid))
        for comp in qs:
            pooled=pool_rubin(qs[comp],us[comp],np.mean(dfs))
            ancova_rows.append({'scheme':scheme,'outcome':scale,'comparison':comp,**pooled})
ancova=pd.DataFrame(ancova_rows)

# Holm correction across 6 primary comparisons separately within each MI scheme.
from statsmodels.stats.multitest import multipletests
ancova['Holm_P']=np.nan
for scheme in ancova.scheme.unique():
    ix=ancova.index[ancova.scheme.eq(scheme)]
    ancova.loc[ix,'Holm_P']=multipletests(ancova.loc[ix,'P'].to_numpy(),method='holm')[1]

# ---------- Trace plots ----------
trace_paths=[]
for scheme,obj in all_schemes.items():
    include_panas=(scheme=='A_PANAS_included')
    vars_base=OUTCOMES+(PANAS if include_panas else [])
    fig,axes=plt.subplots(len(GROUPS),len(vars_base),figsize=(max(16,len(vars_base)*2.0),12),squeeze=False)
    for gi,g in enumerate(GROUPS):
        for vi,v in enumerate(vars_base):
            ax=axes[gi,vi]
            any_plot=False
            for ci in range(1,N_CHAINS+1):
                tr=obj['traces'][(g,ci)].get(v)
                if tr is not None and len(tr):
                    means=np.mean(tr,axis=1)
                    ax.plot(np.arange(1,len(means)+1),means,lw=.7,label=f'C{ci}')
                    any_plot=True
            ax.set_title(f'{g}: {v}',fontsize=7)
            ax.tick_params(labelsize=6)
            if not any_plot: ax.text(.5,.5,'No missing values',ha='center',va='center',transform=ax.transAxes,fontsize=6)
            if gi==0 and vi==0: ax.legend(fontsize=5,ncol=5)
    fig.suptitle(f'{scheme}: imputed-cell mean traces (post burn-in)',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.97])
    FIGURES.mkdir(parents=True, exist_ok=True)
    p=FIGURES / f'{scheme}_trace_plot.png'
    fig.savefig(p,dpi=150); plt.close(fig); trace_paths.append(p)

# ---------- Save all run metadata, model results and outputs ----------
run_spec=pd.DataFrame([
 ['Original randomized sample','501 participants; original group allocation retained','126 Nancy; 126 ChatGPT; 124 E-book; 125 WLC'],
 ['Clinical score derivation','PHQ-9/GAD-7/PANAS totals recalculated from original item responses','Raw item columns in source workbook are not overwritten; valid zero scores retained'],
 ['MICE engine',f'statsmodels {statsmodels.__version__} MICEData-equivalent algorithm; NumPy-optimized implementation',f'PMM with k=5; all 8 group-by-scheme one-update equivalence checks max abs diff={PMM_EQUIVALENCE_MAX_ABS_DIFF:.3g}'],
 ['Scheme A','PANAS PA/NA at T0/T1/T2 included','PHQ-9/GAD-7, PANAS, age, sex, education, engagement days, log1p daily duration'],
 ['Scheme B','All PANAS variables excluded','PHQ-9/GAD-7, age, sex, education, engagement days, log1p daily duration'],
 ['Stratification','MICE run separately within each randomized condition','Nancy, ChatGPT, E-book, WLC'],
 ['Imputation count','50 datasets per condition per scheme','5 independently initialized chains x 10 saved datasets'],
 ['Iterations','200 burn-in updates; then save every 30 updates','500 total chained updates per chain'],
 ['Random seeds A','Base 20261209','Group offsets 0/100/200/300; chain offsets 1–5'],
 ['Random seeds B','Base 20262209','Group offsets 0/100/200/300; chain offsets 1–5'],
 ['Demographic missingness','Within-condition stochastic donor sampling of complete age/sex/education triplets','Not included as MICE targets; donor draws recorded separately'],
 ['Engagement auxiliaries','Use days and log1p(mean daily login duration in seconds)','Non-use set to zero per manuscript; chatbot turn count not imputed or zero-coded'],
 ['T1 in WLC','Structural nonmeasurement','Excluded from WLC MICE model and remains missing in completed files'],
 ['All-clinical-missing participant','Retained where engagement observed','Donor-filled demographics and observed engagement allow inclusion as a partially informed row'],
 ['Primary endpoint model','T2 outcome ~ randomized condition + corresponding T0 score','ANCOVA fit separately in each of 50 completed datasets; Rubin/Barnard-Rubin pooling'],
 ['Multiplicity','Six comparisons per scheme','Nancy vs ChatGPT, E-book, WLC for PHQ-9 and GAD-7; Holm adjustment'],
 ['Interpretation','A is a PANAS-included reference rerun; B is PANAS-excluded sensitivity analysis','Neither scheme restores the historical random seed or historical imputed datasets'],
],columns=['Item','Setting','Details'])

# File hashes for source provenance.
hashes=[]
for p in [SRC,CHAT,EBOOK]:
    h=hashlib.sha256(open(p,'rb').read()).hexdigest()
    hashes.append({'source_file':os.path.basename(p),'sha256':h,'bytes':os.path.getsize(p)})
hashes=pd.DataFrame(hashes)

# Save machine-readable summaries.
metadata.to_csv(os.path.join(OUT,'MICE_chain_metadata.csv'),index=False,encoding='utf-8-sig')
diagnostics.to_csv(os.path.join(OUT,'MICE_convergence_diagnostics.csv'),index=False,encoding='utf-8-sig')
trace_means.to_csv(os.path.join(OUT,'MICE_trace_means.csv'),index=False,encoding='utf-8-sig')
donor_df.to_csv(os.path.join(OUT,'demographic_donor_draws.csv'),index=False,encoding='utf-8-sig')
ancova.to_csv(os.path.join(OUT,'MICE_ANCOVA_pooled_results.csv'),index=False,encoding='utf-8-sig')

xlsx=os.path.join(OUT,'mice_diagnostics.xlsx')
with pd.ExcelWriter(xlsx,engine='openpyxl') as w:
    run_spec.to_excel(w,sheet_name='Run settings',index=False)
    pd.DataFrame({'condition':GROUPS,'randomized_N':[int((raw.condition==g).sum()) for g in GROUPS]}).to_excel(w,sheet_name='Randomized sample',index=False)
    missingness.to_excel(w,sheet_name='Missingness',index=False)
    engagement_audit.to_excel(w,sheet_name='Engagement auxiliaries',index=False)
    log_merge_audit.to_excel(w,sheet_name='Log linkage',index=False)
    metadata.to_excel(w,sheet_name='Chain seeds',index=False)
    donor_df.to_excel(w,sheet_name='Demographic donors',index=False)
    diagnostics.to_excel(w,sheet_name='Convergence',index=False)
    validation.to_excel(w,sheet_name='Validation',index=False)
    ancova.to_excel(w,sheet_name='ANCOVA',index=False)
    trace_means.to_excel(w,sheet_name='Trace means',index=False)
    hashes.to_excel(w,sheet_name='Source hashes',index=False)
    pmm_equivalence.to_excel(w,sheet_name='PMM equivalence',index=False)

# Basic formatting.
wb=load_workbook(xlsx)
for ws in wb.worksheets:
    ws.freeze_panes='A2'
    ws.auto_filter.ref=ws.dimensions
    for c in ws[1]:
        c.font=Font(bold=True,color='FFFFFF')
        c.fill=PatternFill('solid',fgColor='305496')
        c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    ws.row_dimensions[1].height=30
    for col in ws.columns:
        letter=get_column_letter(col[0].column)
        maxlen=max((len(str(x.value)) for x in col[:min(ws.max_row,250)] if x.value is not None),default=10)
        ws.column_dimensions[letter].width=min(max(maxlen+2,12),48)
wb.save(xlsx)

print('\nMICE RUN COMPLETED')
print('A completed group datasets:',sum(1 for x in all_schemes['A_PANAS_included']['saved']))
print('B completed group datasets:',sum(1 for x in all_schemes['B_PANAS_excluded']['saved']))
print('Rows per scheme long data:',{k:len(v) for k,v in long_by_scheme.items()})
print('\nANCOVA pooled results:')
print(ancova[['scheme','outcome','comparison','estimate','CI_low','CI_high','P','Holm_P']].round(4).to_string(index=False))
print('\nDiagnostics summary:')
print(diagnostics.groupby('scheme')[['rank_Rhat_median','rank_Rhat_max','bulk_ESS_median','lag1_abs_ACF_median']].median().round(3).to_string())
print('\nValidation:')
print(validation.to_string(index=False))
print('\nOutputs:',OUT)
