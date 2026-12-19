# -*- coding: utf-8 -*-
"""Reproduction of the full updated MNAR sensitivity grid.
Recalculate the Step 6 full MNAR delta grid (121 scenarios x two outcomes x
four frozen-data specifications), with Rubin/Barnard-Rubin and within-scenario
two-outcome Holm correction. Input values remain unchanged.

"""
from pathlib import Path
import argparse,itertools
from analysis.utils.paths import DATA, MI, OUTPUT, all_missing_clinical_ids
import numpy as np
import pandas as pd
from scipy import stats
GRID=np.array(list(itertools.product(np.arange(0,5.1,.5),repeat=2)))
LABELS=["Original MICE rerun (A, PANAS included)","Updated MICE A (PANAS included; 500 updates)","New MICE (B, PANAS excluded)","New MICE B excluding all-clinical-missing case"]

def pool(q,u,dfcom):
    m=len(q);est=q.mean(0);U=u.mean(0);B=q.var(0,ddof=1);T=U+(1+1/m)*B;se=np.sqrt(T)
    with np.errstate(divide="ignore",invalid="ignore"):
        r=(1+1/m)*B/U;old=(m-1)*(1+1/r)**2;lam=(1+1/m)*B/T
        obs=(dfcom+1)/(dfcom+3)*dfcom*(1-lam)
        df=1/(1/old+1/obs)
    df=np.where((B<=1e-14)|(U<=1e-14),dfcom,df)
    crit=stats.t.ppf(.975,df)
    return est,se,est-crit*se,est+crit*se,df,2*stats.t.sf(abs(est/se),df),U,B

def run_grid(d,raw,label):
    rows=[]
    for outcome,pref,n in [("PHQ-9","phq",9),("GAD-7","gad",7)]:
        x=raw[[f"T2_{pref.upper()}{i}" for i in range(1,n+1)]].apply(pd.to_numeric,errors="coerce")
        observed=x.where(x.isin([0,1,2,3])).sum(axis=1,min_count=n).notna()
        avail=dict(zip(raw["账号"].astype(str),observed))
        Q=[];U=[];dfs=[];sds=[]
        for _,dd in d.groupby("imputation_id"):
            g=dd.condition.replace({"GPT-5.4":"ChatGPT"}).to_numpy()
            base=dd[pref+"_t0"].to_numpy(float);y=dd[pref+"_t2"].to_numpy(float)
            missing=~dd.participant_id.astype(str).map(avail).fillna(False).to_numpy(bool)
            N=g=="Nancy";G=g=="ChatGPT"
            X=np.column_stack([np.ones(len(dd)),N,g=="E-book",g=="WLC",base])
            valid=np.isfinite(X).all(1)&np.isfinite(y)
            X=X[valid];y=y[valid];N=N[valid];G=G[valid];missing=missing[valid];base=base[valid]
            # Each column is an independent hypothetical missing-score scenario.
            Y=np.clip(y[:,None]+(N&missing)[:,None]*GRID[:,0]+(G&missing)[:,None]*GRID[:,1],0,3*n)
            iv=np.linalg.inv(X.T@X);beta=iv@X.T@Y;res=Y-X@beta;df=len(y)-X.shape[1]
            Q.append(beta[1]);U.append((res**2).sum(0)/df*iv[1,1]);dfs.append(df)
            a,b=base[N],base[G];sds.append(np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)))
        est,se,lo,hi,df,p,within,between=pool(np.asarray(Q),np.asarray(U),np.mean(dfs))
        sd=np.mean(sds)
        for i,(dn,dg) in enumerate(GRID):
            rows.append([label,dn,dg,outcome,est[i],se[i],lo[i],hi[i],df[i],p[i],abs(est[i])/sd,sd,within[i],between[i]])
    d=pd.DataFrame(rows,columns=["Scheme","Delta_Nancy","Delta_GPT54","Outcome","Estimate_Nancy_minus_GPT54","SE","CI_low","CI_high","df","P_raw","Cohen_d_abs","baseline_SD","within_variance","between_variance"])
    for _,ix in d.groupby(["Delta_Nancy","Delta_GPT54"]).groups.items():
        p=d.loc[ix,"P_raw"].to_numpy();order=np.argsort(p); adj=np.empty(2);adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*[2,1]));d.loc[ix,"P_Holm_2outcomes"]=adj
    return d.sort_values(["Delta_Nancy","Delta_GPT54","Outcome"],ascending=[True,True,False])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x,default in [("raw",DATA/"trial_data.xlsx"),("original",MI/"original_method_A_50.csv"),("a",MI/"A_PANAS_included_completed_50_MI_long.csv"),("b",MI/"B_PANAS_excluded_completed_50_MI_long.csv"),("out",OUTPUT/"mnar")]:p.add_argument("--"+x,default=str(default))
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(a.raw,sheet_name="合并宽表")
    O,A,B=[pd.read_csv(x) for x in [a.original,a.a,a.b]]
    for d in (O,A,B):assert d.imputation_id.nunique()==50 and d.groupby("imputation_id").size().eq(501).all()
    excluded=all_missing_clinical_ids(raw)
    assert len(excluded)==1, "Expected one all-clinical-missing Nancy case."
    ds=[O,A,B,B.loc[~B.participant_id.astype(str).isin(excluded)]]
    results=pd.concat([run_grid(d,raw,l) for d,l in zip(ds,LABELS)],ignore_index=True)
    results.to_csv(out/"MNAR_full_grid.csv",index=False)
    tipping=[]
    for (scheme,outcome,dg),d in results.groupby(["Scheme","Outcome","Delta_GPT54"],sort=False):
        ns=d.loc[d.P_Holm_2outcomes.ge(.05)].sort_values("Delta_Nancy")
        if len(ns):
            r=ns.iloc[0];tipping.append([scheme,outcome,dg,r.Delta_Nancy,r.Estimate_Nancy_minus_GPT54,r.P_Holm_2outcomes])
        else:tipping.append([scheme,outcome,dg,np.nan,np.nan,np.nan])
    pd.DataFrame(tipping,columns=["Scheme","Outcome","Delta_GPT54","First_Delta_Nancy_nonsignificant","Estimate_at_tipping","Holm_P_at_tipping"]).to_csv(out/"MNAR_tipping_surface.csv",index=False)
if __name__=="__main__":main()
