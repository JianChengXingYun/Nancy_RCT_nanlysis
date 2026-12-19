# -*- coding: utf-8 -*-
"""Reproduction of the final secondary and exploratory analyses.
Reproduce the 2026-12-09 additional statistical workbook using frozen MICE A/B
and observed item-level data. No new imputation or modification of raw data.

Outputs only aggregated results and deidentified trajectory plots.
"""
import argparse
from analysis.utils.paths import DATA, MI, OUTPUT, FIGURES
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = ["ChatGPT", "Nancy", "E-book", "WLC"]
GROUP_MAP = {"tnx":"Nancy","tgp":"ChatGPT","tpd（电子书）":"E-book","twt（等待组）":"WLC"}
MOD = {"Age":("age",[1,2,3,4]),"Sex":("sex",[1,2]),"Educational attainment":("education3",[1,2,3])}
SCALES = {"PHQ-9":("phq","PHQ",9),"GAD-7":("gad","GAD",7)}

def pool(q,u,dfcom):
    q,u=np.asarray(q,float),np.asarray(u,float)
    m=len(q); est=q.mean(); U=u.mean(); B=q.var(ddof=1); T=U+(1+1/m)*B
    se=np.sqrt(T)
    if B<1e-14 or U<1e-14: df=dfcom
    else:
        r=(1+1/m)*B/U; old=(m-1)*(1+1/r)**2
        lam=(1+1/m)*B/T; obs=(dfcom+1)/(dfcom+3)*dfcom*(1-lam)
        df=1/(1/old+1/obs) if obs>0 else old
    crit=stats.t.ppf(.975,df)
    return est,se,est-crit*se,est+crit*se,2*stats.t.sf(abs(est/se),df)

def d1(q,u,dfcom):
    # D1 Wald pooling with finite-sample Reiter adjustment; same formula as
    # baseline_sensitivity.py.
    q=np.asarray(q,float); U=np.mean(u,axis=0); B=np.cov(q,rowvar=False,ddof=1)
    m,k=q.shape; r=(1+1/m)*np.trace(B@np.linalg.pinv(U))/k
    est=q.mean(0); f=est@np.linalg.pinv((1+r)*U)@est/k
    t=k*(m-1)
    if t>4 and r>1e-12:
        a=r*t/(t-2); vstar=(dfcom+1)/(dfcom+3)*dfcom
        c0=1/(t-4); c1=vstar-2*(1+a); c2=vstar-4*(1+a)
        z=(1/c2+c0*a*a*c1/((1+a)**2*c2)+c0*(8*a*a*c1/((1+a)*c2**2)+4*a*a/((1+a)*c2))
          +c0*(4*a*a/(c2*c1)+16*a*a*c1/c2**3)+c0*8*a*a/c2**2)
        df2=4+1/z
    else: df2=np.inf
    return f,k,df2,stats.f.sf(f,k,df2) if np.isfinite(df2) else stats.chi2.sf(f*k,k)

def holm(d,source="P"):
    p=d[source].to_numpy(float); order=np.argsort(p); adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    d["Holm_adjusted_P"]=adjusted
    return d

def read_mi(path):
    d=pd.read_csv(path)
    assert d.imputation_id.nunique()==50 and d.groupby("imputation_id").size().eq(501).all()
    assert not d.duplicated(["imputation_id","participant_id"]).any()
    d["condition"]=d["condition"].replace({"GPT-5.4":"ChatGPT"})
    assert set(d.condition)==set(GROUPS)
    d["education3"]=np.select([d.education.le(3),d.education.eq(4),d.education.ge(5)],[1,2,3],default=np.nan)
    return d

def ols(X,y):
    X=np.asarray(X,float); y=np.asarray(y,float)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    rank=np.linalg.matrix_rank(X)
    if rank!=X.shape[1]: raise ValueError("Rank-deficient design")
    df=len(y)-rank; iv=np.linalg.inv(X.T@X)
    beta=iv@X.T@y; residual=y-X@beta
    return beta,iv*(residual@residual)/df,df

def group_dummies(d):
    return np.column_stack([d.condition.eq(g).astype(float) for g in GROUPS[1:]])

def mod_dummies(d,name):
    col,lev=MOD[name]
    if not set(d[col].unique())<=set(lev): raise ValueError(f"Unknown coding: {name}")
    return np.column_stack([d[col].eq(v).astype(float) for v in lev[1:]])

def moderator(data):
    omnibus=[]; sensitivity=[]; follow=[]
    for outcome,(pref,_,_) in SCALES.items():
        for mod in MOD:
            for adjusted in (False,True):
                q,u,dfcs=[],[],[]
                for _,d in data.groupby("imputation_id"):
                    G=group_dummies(d); M=mod_dummies(d,mod)
                    I=(G[:,:,None]*M[:,None,:]).reshape(len(d),-1)
                    X=np.column_stack([np.ones(len(d)),G,M,d[pref+"_t0"]])
                    if adjusted:
                        X=np.column_stack([X,*[mod_dummies(d,other) for other in MOD if other!=mod]])
                    X=np.column_stack([X,I])
                    b,c,df=ols(X,d[pref+"_t2"])
                    k=I.shape[1];q.append(b[-k:]);u.append(c[-k:,-k:]);dfcs.append(df)
                f,k,v,p=d1(q,u,np.mean(dfcs))
                row=[outcome,mod,f,k,v,p,501]
                (sensitivity if adjusted else omnibus).append(row)
                if mod=="Sex" and not adjusted:
                    for j,g in enumerate(GROUPS[1:]):
                        est,se,lo,hi,p=pool(np.asarray(q)[:,j],np.asarray(u)[:,j,j],np.mean(dfcs))
                        follow.append([outcome,g+" vs ChatGPT",est,se,lo,hi,p])
    h=["Outcome","Moderator","D1_F","df1","df2","P","N"]
    omni=pd.DataFrame(omnibus,columns=h);omni["Interaction_terms"]=omni.df1
    sens=pd.DataFrame(sensitivity,columns=h).rename(columns={"D1_F":"D1_F_adjusted","P":"P_adjusted"})
    fup=pd.DataFrame(follow,columns=["Outcome","Contrast","Female_minus_male_difference","SE","CI_low","CI_high","P"])
    return holm(omni),holm(fup),sens

def panas(data):
    means=[];omni=[];pair=[]
    for outcome,pref in [("Positive affect","pa"),("Negative affect","na")]:
        center=data[pref+"_t0"].mean()
        # Workbook matched only when centering within each imputation;
        # reported pooled baseline mean is the mean of these centers.
        Q=[];U=[];dfs=[]
        for _,d in data.groupby("imputation_id"):
            X=np.column_stack([np.ones(len(d)),group_dummies(d),d[pref+"_t0"]-d[pref+"_t0"].mean()])
            b,c,df=ols(X,d[pref+"_t2"]);Q.append(b);U.append(c);dfs.append(df)
        Q,U=np.asarray(Q),np.asarray(U); df=np.mean(dfs)
        f,k,v,p=d1(Q[:,1:4],U[:,1:4,1:4],df)
        omni.append([outcome,f,k,v,p])
        C=np.column_stack([np.ones(4),np.vstack([np.zeros(3),np.eye(3)]),np.zeros(4)])
        for j,g in enumerate(GROUPS):
            c=C[j];est,se,lo,hi,p=pool(Q@c,np.einsum("i,mij,j->m",c,U,c),df)
            means.append([outcome,g,est,se,lo,hi,center])
        for j in (0,2,3):
            c=C[1]-C[j];est,se,lo,hi,p=pool(Q@c,np.einsum("i,mij,j->m",c,U,c),df)
            pair.append([outcome,"Nancy vs "+GROUPS[j],est,se,lo,hi,p])
    return (pd.DataFrame(means,columns=["Outcome","Condition","Adjusted_T2_mean","SE","CI_low","CI_high","Pooled_baseline_mean"]),
            pd.DataFrame(omni,columns=["Outcome","D1_F","df1","df2","P"]),
            holm(pd.DataFrame(pair,columns=["Outcome","Comparison","Adjusted_difference","SE","CI_low","CI_high","P"])))

def observed(raw,out):
    d=pd.read_excel(raw,sheet_name="合并宽表")
    d["condition"]=d["组别"].map(GROUP_MAP)
    assert len(d)==501 and d.condition.notna().all()
    sums=[];paired=[];coverage=[];ebook=[]
    for outcome,(pref,scale,n) in SCALES.items():
        for t in ["T0","T1","T2"]:
            x=d[[f"{t}_{scale}{i}" for i in range(1,n+1)]].apply(pd.to_numeric,errors="coerce")
            d[f"{pref}_{t}"]=x.where(x.isin([0,1,2,3])).sum(axis=1,min_count=n)
        d.loc[d.condition.eq("WLC"),f"{pref}_T1"]=np.nan
        fig,axes=plt.subplots(1,4,figsize=(13,4),sharey=True)
        for ax,g in zip(axes,GROUPS):
            dd=d.loc[d.condition.eq(g),[f"{pref}_{t}" for t in ["T0","T1","T2"]]]
            times=[0,2] if g=="WLC" else [0,1,2]
            v=dd.iloc[:,times]
            for row in v.to_numpy(): ax.plot(times,row,color="0.55",alpha=.17,lw=.7)
            for ti in [0,1,2]:
                if ti not in times:
                    sums.append([outcome,g,"T1",0,*[np.nan]*5]); continue
                t=["T0","T1","T2"][ti];x=dd.iloc[:,ti].dropna()
                N=len(x);m=x.mean();sd=x.std();se=sd/np.sqrt(N);c=stats.t.ppf(.975,N-1)*se
                sums.append([outcome,g,t,N,m,sd,se,m-c,m+c])
            ax.plot(times,v.mean().to_numpy(),color="#116a75",marker="o",lw=2)
            ax.set_title(g);ax.set_xticks(times,[["T0","T1","T2"][i] for i in times]);ax.set_ylim(0,3*n)
        axes[0].set_ylabel(outcome+" score");fig.tight_layout()
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES/f"{pref}_observed_trajectories.png",dpi=180);plt.close(fig)
        ee=d.loc[d.condition.eq("E-book"),[f"{pref}_{t}" for t in ["T0","T1","T2"]]].dropna()
        changes={}
        for i,j in [(0,1),(1,2),(0,2)]:
            x=ee.iloc[:,j]-ee.iloc[:,i];N=len(x);m=x.mean();se=x.std()/np.sqrt(N);t=m/se;c=stats.t.ppf(.975,N-1)*se
            r=[outcome,f"T{i} to T{j}",N,m,m-c,m+c,t,2*stats.t.sf(abs(t),N-1),int((x>0).sum()),int((x<0).sum()),int((x==0).sum())]
            paired.append(r);changes[i,j]=r
        a,b,c=changes[0,1],changes[1,2],changes[0,2]
        means_sd=[f"{ee.iloc[:,i].mean():.2f} ({ee.iloc[:,i].std():.2f})" for i in range(3)]
        ebook.append([outcome,N,*means_sd,*b[3:8],b[8],100*b[8]/N,b[9],b[10],*a[3:6],a[7],*c[3:6],c[7]])
    for g in ["Nancy","ChatGPT"]:
        v=d[d.condition.eq(g)]
        x=pd.to_numeric(v["使用_对话组_登录合格轮数天数合计_7.9前"],errors="coerce").fillna(0)
        N=len(x);days=x.sum();early_login=pd.to_numeric(v["使用_对话组_登录天数合计_6.25前"],errors="coerce").sum()
        early_valid=pd.to_numeric(v["使用_对话组_登录合格轮数天数合计_6.25前"],errors="coerce").sum()
        coverage.append([g,N,days,N*28,100*days/(N*28),x.mean(),x.std(),x.median(),x.quantile(.25),x.quantile(.75),int((x>=1).sum()),int((x==0).sum()),int((x>=14).sum()),int((x>=21).sum()),early_login,early_valid,100*early_valid/early_login])
    return (pd.DataFrame(sums,columns=["Outcome","Condition","Time","N","Mean","SD","SE","CI_low","CI_high"]),
            pd.DataFrame(paired,columns=["Outcome","Interval","N","Mean_change","CI_low","CI_high","t","P","Worsened_n","Improved_n","Unchanged_n"]),
            pd.DataFrame(ebook,columns=["Outcome","N","T0_mean_SD","T1_mean_SD","T2_mean_SD","T1_to_T2_change","T1_to_T2_CI_low","T1_to_T2_CI_high","t_df","P_T1_T2","Worsened_n","Worsened_pct","Improved_n","Unchanged_n","T0_to_T1_change","T0_to_T1_CI_low","T0_to_T1_CI_high","P_T0_T1","T0_to_T2_change","T0_to_T2_CI_low","T0_to_T2_CI_high","P_T0_T2"]),
            pd.DataFrame(coverage,columns=["Condition","Randomized_N","Valid_use_days_total","Scheduled_participant_days","Valid_use_days_per_scheduled_day_pct","Mean_valid_use_days","SD_valid_use_days","Median_valid_use_days","Q1","Q3","Participants_with_1plus_valid_day","Participants_0_valid_days","Participants_14plus_valid_days","Participants_21plus_valid_days","Earlier_6.25_extract_total_login_days","Earlier_6.25_extract_valid_days","Earlier_6.25_extract_valid_day_fraction_pct"]))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x,default in [("raw",DATA/"trial_data.xlsx"),("a",MI/"A_PANAS_included_completed_50_MI_long.csv"),("b",MI/"B_PANAS_excluded_completed_50_MI_long.csv"),("out",OUTPUT/"secondary")]: p.add_argument("--"+x,default=str(default))
    args=p.parse_args(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    A,B=read_mi(args.a),read_mi(args.b)
    names=["ITT_moderator_D1","Sex_followups","Moderator_adjusted_sens","PANAS_T2_adjusted","PANAS_overall_tests","PANAS_pairwise","Trajectory_summary","Ebook_change_intervals","Ebook_paired_T1_T2","15turn_usage"]
    for name,data in zip(names,[*moderator(B),*panas(A),*observed(args.raw,out)]):
        data.to_csv(out/(name+".csv"),index=False)
if __name__=="__main__":main()
