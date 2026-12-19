# -*- coding: utf-8 -*-
"""
Nancy vs GPT-5.4 interim-to-endpoint change and endpoint ANCOVA sensitivity.
This script reads the frozen 50-imputation long datasets and the raw item-level workbook,
then recomputes the T1-T2 change-score interaction and T2 ANCOVA contrasts.
The delta-adjusted MNAR grid is computed by mnar_sensitivity.py. It does not modify source questionnaire responses or re-run MICE.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from analysis.utils.paths import DATA, MI
RAW=DATA/"trial_data.xlsx"
A_OLD=MI/"original_method_A_50.csv"
A_NEW=MI/"A_PANAS_included_completed_50_MI_long.csv"
B_NEW=MI/"B_PANAS_excluded_completed_50_MI_long.csv"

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
    p=float(2*stats.t.sf(abs(qbar/se),df))
    crit=float(stats.t.ppf(.975,df))
    return qbar,se,qbar-crit*se,qbar+crit*se,df,p

def load_raw():
    d=pd.read_excel(RAW,sheet_name="合并宽表")
    for tp in ["T0","T1","T2"]:
        for scale,n in [("PHQ9",9),("GAD7",7)]:
            cols=[f"{tp}_{scale[:-1]}{i}" for i in range(1,n+1)]
            d[f"{tp}_{scale}_calc"]=d[cols].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=n)
    return d

def t1_t2_mi(long):
    rows=[]
    for outcome,label in [("phq","PHQ-9"),("gad","GAD-7")]:
        q=[];u=[];dfc=[];sd0=[]
        for imp,dd in long.groupby("imputation_id"):
            groups={}
            for g in ["Nancy","ChatGPT"]:
                z=dd[dd.condition.eq(g)][[f"{outcome}_t1",f"{outcome}_t2"]].dropna()
                delta=z[f"{outcome}_t2"]-z[f"{outcome}_t1"]
                groups[g]=delta
            a,b=groups["Nancy"],groups["ChatGPT"]
            q.append(a.mean()-b.mean())
            u.append(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
            dfc.append(len(a)+len(b)-2)
            x=dd[dd.condition.eq("Nancy")][f"{outcome}_t1"].dropna()
            y=dd[dd.condition.eq("ChatGPT")][f"{outcome}_t1"].dropna()
            sd0.append(np.sqrt(((len(x)-1)*x.var(ddof=1)+(len(y)-1)*y.var(ddof=1))/(len(x)+len(y)-2)))
        est,se,lo,hi,df,p=pool_rubin(q,u,np.mean(dfc))
        rows.append({"Outcome":label,"Estimate":est,"SE":se,"CI_low":lo,"CI_high":hi,
                     "df":df,"P":p,"Cohen_d":abs(est)/np.mean(sd0)})
    out=pd.DataFrame(rows)
    out["Holm_P"]=multipletests(out.P,method="holm")[1]
    return out

def ancova_mi(long):
    rows=[]
    for outcome,base,label in [("phq_t2","phq_t0","PHQ-9"),("gad_t2","gad_t0","GAD-7")]:
        q=[];u=[];dfc=[];sd0=[]
        for imp,dd in long.groupby("imputation_id"):
            g=dd.condition.to_numpy()
            X=np.column_stack([np.ones(len(dd)),(g=="Nancy").astype(float),(g=="E-book").astype(float),
                               (g=="WLC").astype(float),dd[base].to_numpy(float)])
            y=dd[outcome].to_numpy(float)
            good=np.isfinite(X).all(axis=1)&np.isfinite(y)
            X=X[good];y=y[good]
            inv=np.linalg.inv(X.T@X);beta=inv@(X.T@y)
            resid=y-X@beta;dfres=len(y)-X.shape[1];mse=resid@resid/dfres
            q.append(beta[1]);u.append(mse*inv[1,1]);dfc.append(dfres)
            a=dd[dd.condition.eq("Nancy")][base].dropna()
            b=dd[dd.condition.eq("ChatGPT")][base].dropna()
            sd0.append(np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)))
        est,se,lo,hi,df,p=pool_rubin(q,u,np.mean(dfc))
        rows.append({"Outcome":label,"Estimate":est,"SE":se,"CI_low":lo,"CI_high":hi,
                     "df":df,"P":p,"Cohen_d":abs(est)/np.mean(sd0)})
    out=pd.DataFrame(rows)
    out["Holm_P_2outcomes"]=multipletests(out.P,method="holm")[1]
    return out

def main():
    for label,path in [("Original method A",A_OLD),("Updated A with PANAS",A_NEW),("Updated B without PANAS",B_NEW)]:
        d=pd.read_csv(path)
        print("\\n",label)
        print("T1-T2 interaction")
        print(t1_t2_mi(d).round(4).to_string(index=False))
        print("T2 ANCOVA")
        print(ancova_mi(d).round(4).to_string(index=False))
    

if __name__=="__main__":
    main()
