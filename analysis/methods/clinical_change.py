# -*- coding: utf-8 -*-
"""Reproduction of the final complete-case clinical-change tests.
Reproduce complete-case clinical change rates and exploratory tests in current
Table 9. Source: linked four-arm item-level workbook; no imputed binary tests.

"""
from pathlib import Path
import argparse
from analysis.utils.paths import DATA, MI, OUTPUT
import numpy as np
import pandas as pd
from scipy import stats

GROUP_MAP={"tnx":"Nancy","tgp":"GPT-5.4","tpd（电子书）":"E-book","twt（等待组）":"WLC"}
GROUPS=["Nancy","GPT-5.4","E-book","WLC"]
OUTCOMES=["Responder","Remission","Reliable improvement","Reliable deterioration"]
SEED=20261211
DRAWS=200000

def holm(p):
    p=np.asarray(p,float);order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def wilson(e,n):
    if not n: return np.nan,np.nan
    ci=stats.binomtest(e,n).proportion_ci(confidence_level=.95,method="wilson")
    return ci.low,ci.high

def omnibus(table,rng):
    # Conditional Monte Carlo Pearson chi-square under fixed margins, NOT
    # the probability-ordering version of Fisher-Freeman-Halton.
    statistic,p,df,expected=stats.chi2_contingency(table,correction=False)
    if (expected<5).any():
        r,c=table.sum(1),table.sum(0)
        samples=stats.random_table.rvs(r,c,size=DRAWS,random_state=rng)
        vals=((samples-expected)**2/expected).sum(axis=(1,2))
        p=(1+np.count_nonzero(vals>=statistic-1e-10))/(DRAWS+1)
        method="Conditional Monte Carlo Pearson chi-square"
    else: method="Pearson chi-square"
    return statistic,p,method

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",default=str(DATA/"trial_data.xlsx"));p.add_argument("--out",default=str(OUTPUT/"clinical_change"))
    p.add_argument("--a",default=str(MI/"A_PANAS_included_completed_50_MI_long.csv"))
    p.add_argument("--b",default=str(MI/"B_PANAS_excluded_completed_50_MI_long.csv"))
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(a.raw,sheet_name="合并宽表")
    raw["condition"]=raw["组别"].map(GROUP_MAP)
    assert len(raw)==501 and raw.condition.notna().all()
    rates=[];alltests=[];pairs=[]
    rng=np.random.default_rng(SEED)
    for label,prefix,n,cutoff in [("PHQ-9","PHQ",9,6),("GAD-7","GAD",7,5)]:
        score={}
        for wave in ("T0","T2"):
            x=raw[[f"{wave}_{prefix}{i}" for i in range(1,n+1)]].apply(pd.to_numeric,errors="coerce")
            score[wave]=x.where(x.isin([0,1,2,3])).sum(axis=1,min_count=n)
        t0,t2=score["T0"],score["T2"]
        valid=t0.notna()&t2.notna()
        for name in OUTCOMES:
            eligible=valid&(t0.ge(5) if name=="Remission" else True)
            flags={"Responder":t0.gt(0)&t2.le(.5*t0),"Remission":t2.lt(5),
                   "Reliable improvement":(t2-t0).le(-cutoff),"Reliable deterioration":(t2-t0).ge(cutoff)}
            table=[]
            for g in GROUPS:
                e=int((eligible&raw.condition.eq(g)&flags[name]).sum())
                den=int((eligible&raw.condition.eq(g)).sum()); lo,hi=wilson(e,den)
                rates.append([label,name,g,e,den,e/den,lo,hi]);table.append([e,den-e])
            table=np.asarray(table);stat,pv,method=omnibus(table,rng)
            alltests.append([label,name,stat,pv,method])
            for j in range(1,4):
                odds,pv=stats.fisher_exact(table[[0,j]],alternative="two-sided")
                pairs.append([label,name,"Nancy vs "+GROUPS[j],odds,pv])
    rates=pd.DataFrame(rates,columns=["Scale","Outcome","Condition","Events","N","Proportion","CI_low","CI_high"])
    tests=pd.DataFrame(alltests,columns=["Scale","Outcome","Chi_square","P","Method"])
    pairs=pd.DataFrame(pairs,columns=["Scale","Outcome","Comparison","OR","P"])
    tests["Holm_P"]=holm(tests.P); pairs["Holm_P"]=holm(pairs.P)
    rates.to_csv(out/"clinical_change_rates.csv",index=False)
    tests.to_csv(out/"clinical_change_omnibus.csv",index=False)
    pairs.to_csv(out/"clinical_change_pairwise.csv",index=False)
    mi_rates(a.a,a.b).to_csv(out/"clinical_change_mi.csv",index=False)
def pool_rubin(q,u,dfcom):
    q=np.asarray(q,float); u=np.asarray(u,float); m=len(q)
    qb=q.mean(); ub=u.mean(); b=q.var(ddof=1); total=ub+(1+1/m)*b; se=np.sqrt(total)
    if b<1e-14: df=float(dfcom)
    else:
        r=((1+1/m)*b/ub) if ub>0 else np.inf
        dfold=(m-1)*(1+1/r)**2 if np.isfinite(r) else m-1
        lam=((1+1/m)*b/total) if total>0 else 0
        dfobs=((dfcom+1)/(dfcom+3))*dfcom*(1-lam)
        df=1/(1/dfold+1/dfobs) if dfobs>0 else dfold
    crit=stats.t.ppf(.975,df)
    return qb,qb-crit*se,qb+crit*se

def pool_rate(events,denoms):
    q=[]; u=[]; rates=[]
    for e,n in zip(events,denoms):
        rates.append(e/n)
        ee=e+.5 if e==0 or e==n else float(e)
        nn=n+1 if e==0 or e==n else float(n)
        q.append(np.log(ee/(nn-ee))); u.append(1/ee+1/(nn-ee))
    qb,lo,hi=pool_rubin(q,u,max(np.mean(denoms)-1,1))
    inv=lambda x:1/(1+np.exp(-x))
    return inv(qb),inv(lo),inv(hi),np.mean(rates)


def mi_rates(a_file,b_file):
    """Descriptive pooled rates (logit scale, Rubin/Barnard-Rubin)."""
    rows=[]
    for scheme,path in [("A",a_file),("B",b_file)]:
        d=pd.read_csv(path)
        assert d.imputation_id.nunique()==50 and d.groupby("imputation_id").size().eq(501).all()
        d["condition"]=d.condition.replace({"ChatGPT":"GPT-5.4"})
        for scale,prefix,threshold in [("PHQ-9","phq",6),("GAD-7","gad",5)]:
            for g in GROUPS:
                ev={k:[] for k in OUTCOMES}; den={k:[] for k in OUTCOMES}
                for _,di in d.groupby("imputation_id"):
                    sub=di[di.condition.eq(g)]
                    a=sub[prefix+"_t0"].to_numpy(); b=sub[prefix+"_t2"].to_numpy()
                    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError("Incomplete clinical imputation")
                    delta=b-a
                    flags={"Responder":(a>0)&(b<=.5*a),"Remission":(a>=5)&(b<5),
                           "Reliable improvement":delta<=-threshold,"Reliable deterioration":delta>=threshold}
                    for k,f in flags.items():
                        ev[k].append(int(f.sum()))
                        den[k].append(int((a>=5).sum()) if k=="Remission" else len(a))
                for k in OUTCOMES:
                    p,l,h,mean=pool_rate(ev[k],den[k])
                    rows.append([scheme,scale,g,k,p,l,h,mean])
    return pd.DataFrame(rows,columns=["Scheme","Scale","Condition","Outcome","Pooled_rate","CI_low","CI_high","Mean_rate"])

if __name__=="__main__":main()
