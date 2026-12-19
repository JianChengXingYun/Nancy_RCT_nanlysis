# -*- coding: utf-8 -*-
"""Baseline-imbalance sensitivity analyses for Nancy RCT.
Uses frozen MI datasets; does not modify the MI inputs.
"""
import os, sys, json, hashlib, warnings, argparse, time
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from analysis.utils.paths import DATA, MI, OUTPUT
BASE_DIR = str(MI)
RAW_PATH = DATA / "trial_data.xlsx"
OUT_DIR = str(OUTPUT / "baseline_sensitivity")
os.makedirs(OUT_DIR, exist_ok=True)
GROUPS = ["ChatGPT", "Nancy", "E-book", "WLC"]
SCHEMES = {
    "A": ("A_PANAS_included", os.path.join(BASE_DIR, "A_PANAS_included_completed_50_MI_long.csv")),
    "B": ("B_PANAS_excluded", os.path.join(BASE_DIR, "B_PANAS_excluded_completed_50_MI_long.csv")),
}


def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw():
    raw=pd.read_excel(RAW_PATH,sheet_name="合并宽表")
    raw["condition"]=raw["组别"].map({"tnx":"Nancy","tgp":"ChatGPT","tpd（电子书）":"E-book","twt（等待组）":"WLC"})
    for scale,n in [("PHQ",9),("GAD",7)]:
        cols=[f"T0_{scale}{i}" for i in range(1,n+1)]
        raw[f"T0_{scale}_sum"]=raw[cols].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=n)
    return raw


def pool_scalar(qvals,uvals,dfcom_vals):
    q=np.asarray(qvals,float); u=np.asarray(uvals,float); m=len(q)
    qbar=float(q.mean()); ubar=float(u.mean()); B=float(q.var(ddof=1)); T=ubar+(1+1/m)*B
    se=float(np.sqrt(T))
    if B < 1e-14 or ubar < 1e-14:
        df=float(np.mean(dfcom_vals))
    else:
        r=(1+1/m)*B/ubar
        df_old=(m-1)*(1+1/r)**2
        lam=((1+1/m)*B)/T
        dfcom=float(np.mean(dfcom_vals))
        df_obs=((dfcom+1)/(dfcom+3))*dfcom*(1-lam)
        df=float(1/(1/df_old+1/df_obs)) if df_obs>0 else float(df_old)
    tval=qbar/se if se>0 else np.nan
    p=float(2*st.t.sf(abs(tval),df)) if np.isfinite(df) else np.nan
    crit=float(st.t.ppf(.975,df)) if np.isfinite(df) else 1.96
    return {"estimate":qbar,"SE":se,"CI_low":qbar-crit*se,"CI_high":qbar+crit*se,
            "df":df,"P":p,"within_var":ubar,"between_var":B,"total_var":T}


def pool_joint(qmat, umat_list, dfcom):
    """D1 pooled multivariate Wald test (Li, Raghunathan & Rubin; Reiter small-sample df)."""
    qmat=np.asarray(qmat,float)
    qbar=qmat.mean(axis=0)
    Ubar=np.mean(np.stack(umat_list),axis=0)
    B=np.cov(qmat,rowvar=False,ddof=1)
    k=len(qbar); m=qmat.shape[0]
    r=(1+1/m)*float(np.trace(B@np.linalg.pinv(Ubar)))/k
    Ttilde=(1+r)*Ubar
    Fval=float(qbar.T@np.linalg.pinv(Ttilde)@qbar/k)
    t=k*(m-1)
    if t>4 and r>1e-12:
        a=r*t/(t-2)
        vstar=((dfcom+1)/(dfcom+3))*dfcom
        c0=1/(t-4)
        c1=vstar-2*(1+a)
        c2=vstar-4*(1+a)
        z=(1/c2 + c0*(a*a*c1/((1+a)**2*c2)) +
           c0*(8*a*a*c1/((1+a)*c2**2)+4*a*a/((1+a)*c2)) +
           c0*(4*a*a/(c2*c1)+16*a*a*c1/c2**3) + c0*(8*a*a/c2**2))
        df2=float(4+1/z)
    else:
        df2=float("inf")
    p=float(st.f.sf(Fval,k,df2)) if np.isfinite(df2) else float(st.chi2.sf(Fval*k,k))
    return {"D1_F":Fval,"df1":k,"df2":df2,"P":p,"r_D1":r,"qbar":qbar,"Ttilde":Ttilde}


def get_contrast(fit, weights):
    names=list(fit.params.index)
    c=np.zeros(len(names))
    for term,wt in weights.items():
        c[names.index(term)]=wt
    q=float(c@fit.params.to_numpy())
    u=float(c@fit.cov_params().to_numpy()@c)
    return q,u,float(fit.df_resid)


def group_term(g):
    return f'C(condition, Treatment(reference="ChatGPT"))[T.{g}]'


def run_ancova(mi_df, outcome, baseline, subset_ids=None):
    comps={"Nancy vs ChatGPT":{"Nancy":1},"Nancy vs E-book":{"Nancy":1,"E-book":-1},"Nancy vs WLC":{"Nancy":1,"WLC":-1}}
    q={k:[] for k in comps}; u={k:[] for k in comps}; dfs={k:[] for k in comps}
    jq=[]; ju=[]; dfcom_vals=[]
    for m in range(1,51):
        d=mi_df[mi_df.imputation_id==m].copy()
        if subset_ids is not None:
            d=d[d.participant_id.isin(subset_ids)].copy()
        fit=smf.ols(f'{outcome} ~ C(condition, Treatment(reference="ChatGPT")) + {baseline}',data=d).fit()
        for comp,weights in comps.items():
            qv,uv,dfc=get_contrast(fit,{group_term(g):wt for g,wt in weights.items()})
            q[comp].append(qv); u[comp].append(uv); dfs[comp].append(dfc)
        terms=[group_term(g) for g in ["Nancy","E-book","WLC"]]
        jq.append(fit.params[terms].to_numpy())
        ju.append(fit.cov_params().loc[terms,terms].to_numpy())
        dfcom_vals.append(float(fit.df_resid))
    rows=[{"comparison":c,**pool_scalar(q[c],u[c],dfs[c])} for c in comps]
    return pd.DataFrame(rows),pool_joint(jq,ju,float(np.mean(dfcom_vals)))


def run_interaction(mi_df, outcome, baseline, base_mean):
    base_c=baseline+"_centered"
    comps={"Nancy vs ChatGPT":{"Nancy":1},"Nancy vs E-book":{"Nancy":1,"E-book":-1},"Nancy vs WLC":{"Nancy":1,"WLC":-1}}
    q={k:[] for k in comps}; u={k:[] for k in comps}; dfs={k:[] for k in comps}
    slope_terms={g:f'{group_term(g)}:{base_c}' for g in ["Nancy","E-book","WLC"]}
    slope_q={g:[] for g in slope_terms}; slope_u={g:[] for g in slope_terms}; slope_df={g:[] for g in slope_terms}
    jq=[]; ju=[]
    for m in range(1,51):
        d=mi_df[mi_df.imputation_id==m].copy()
        d[base_c]=d[baseline]-base_mean
        fit=smf.ols(f'{outcome} ~ C(condition, Treatment(reference="ChatGPT")) * {base_c}',data=d).fit()
        for comp,weights in comps.items():
            qv,uv,dfc=get_contrast(fit,{group_term(g):wt for g,wt in weights.items()})
            q[comp].append(qv);u[comp].append(uv);dfs[comp].append(dfc)
        terms=[slope_terms[g] for g in ["Nancy","E-book","WLC"]]
        jq.append(fit.params[terms].to_numpy())
        ju.append(fit.cov_params().loc[terms,terms].to_numpy())
        for g in slope_terms:
            qv,uv,dfc=get_contrast(fit,{slope_terms[g]:1})
            slope_q[g].append(qv);slope_u[g].append(uv);slope_df[g].append(dfc)
    cond_rows=[{"comparison_at_mean_baseline":c,**pool_scalar(q[c],u[c],dfs[c])} for c in comps]
    slope_rows=[{"slope_contrast_vs_ChatGPT":g,**pool_scalar(slope_q[g],slope_u[g],slope_df[g])} for g in slope_terms]
    return pd.DataFrame(cond_rows),pd.DataFrame(slope_rows),pool_joint(jq,ju,float(len(mi_df[mi_df.imputation_id==1]) - 8))


def run_change_score(mi_df,outcome,baseline):
    comps={"Nancy vs ChatGPT":{"Nancy":1},"Nancy vs E-book":{"Nancy":1,"E-book":-1},"Nancy vs WLC":{"Nancy":1,"WLC":-1}}
    q={k:[] for k in comps};u={k:[] for k in comps};dfs={k:[] for k in comps};jq=[];ju=[]
    for m in range(1,51):
        d=mi_df[mi_df.imputation_id==m].copy()
        d["change_score"]=d[outcome]-d[baseline]
        fit=smf.ols('change_score ~ C(condition, Treatment(reference="ChatGPT"))',data=d).fit()
        for comp,weights in comps.items():
            qv,uv,dfc=get_contrast(fit,{group_term(g):wt for g,wt in weights.items()})
            q[comp].append(qv);u[comp].append(uv);dfs[comp].append(dfc)
        terms=[group_term(g) for g in ["Nancy","E-book","WLC"]]
        jq.append(fit.params[terms].to_numpy());ju.append(fit.cov_params().loc[terms,terms].to_numpy())
    rows=[{"comparison":c,**pool_scalar(q[c],u[c],dfs[c])} for c in comps]
    return pd.DataFrame(rows),pool_joint(jq,ju,float(len(mi_df[mi_df.imputation_id==1]) - 4))


def make_long(d,outcome,timepoints,groups):
    parts=[]
    for tp in timepoints:
        parts.append(d[["participant_id","condition",f"{outcome}_{tp.lower()}"]]
                     .rename(columns={f"{outcome}_{tp.lower()}":"score"}).assign(time=tp))
    long=pd.concat(parts,ignore_index=True)
    for tp in timepoints[1:]:
        long[f"time_{tp}"]=(long.time==tp).astype(int)
        for g in groups[1:]:
            safe={"E-book":"Ebook"}.get(g,g)
            long[f"{safe}_{tp}"]=((long.condition==g)&(long.time==tp)).astype(int)
    return long


def fit_lmm_one_scheme(mi_df, scheme_key, scale, outcome):
    fe4=[]; cov4=[]; meta4=[]
    fe3=[]; cov3=[]; meta3=[]
    for m in range(1,51):
        d=mi_df[mi_df.imputation_id==m].copy()
        lg=make_long(d,outcome,["T0","T2"],GROUPS)
        f4=smf.mixedlm("score ~ time_T2 + Nancy_T2 + Ebook_T2 + WLC_T2",lg,groups=lg.participant_id).fit(
            reml=True,method="powell",maxiter=400,disp=False)
        names=list(f4.fe_params.index)
        fe4.append(f4.fe_params.to_numpy())
        cov4.append(f4.cov_params().loc[names,names].to_numpy())
        meta4.append({"scheme":scheme_key,"scale":scale,"model":"4-arm T0/T2 CLDA LMM","imputation_id":m,
                      "converged":bool(f4.converged),"n_participants":lg.participant_id.nunique(),"nobs":len(lg),
                      "random_intercept_variance":float(f4.cov_re.iloc[0,0]),"residual_variance":float(f4.scale)})
        d3=d[d.condition.isin(["Nancy","ChatGPT","E-book"])].copy()
        lg3=make_long(d3,outcome,["T0","T1","T2"],["ChatGPT","Nancy","E-book"])
        f3=smf.mixedlm("score ~ time_T1 + time_T2 + Nancy_T1 + Ebook_T1 + Nancy_T2 + Ebook_T2",lg3,groups=lg3.participant_id).fit(
            reml=True,method="powell",maxiter=400,disp=False)
        names3=list(f3.fe_params.index)
        fe3.append(f3.fe_params.to_numpy())
        cov3.append(f3.cov_params().loc[names3,names3].to_numpy())
        meta3.append({"scheme":scheme_key,"scale":scale,"model":"3-arm T0/T1/T2 CLDA LMM","imputation_id":m,
                      "converged":bool(f3.converged),"n_participants":lg3.participant_id.nunique(),"nobs":len(lg3),
                      "random_intercept_variance":float(f3.cov_re.iloc[0,0]),"residual_variance":float(f3.scale)})
        if m%10==0:
            print(f"{scheme_key} {scale}: {m}/50 imputations fitted",flush=True)
    fe4=np.vstack(fe4); fe3=np.vstack(fe3)
    def contrast_pool(qmat,ucovs,weights,dfcom):
        qvals=[];uvals=[]
        for qv,uv in zip(qmat,ucovs):
            c=np.asarray(weights,float)
            qvals.append(float(c@qv));uvals.append(float(c@uv@c))
        return pool_scalar(qvals,uvals,[dfcom]*len(qvals))
    # 4-arm model fixed effects: Intercept, time_T2, Nancy_T2, Ebook_T2, WLC_T2
    int4=pool_joint(fe4[:,2:5], [c[2:5,2:5] for c in cov4])
    c4=[]
    c4.append({"comparison":"Nancy vs ChatGPT","contrast":[0,0,1,0,0]})
    c4.append({"comparison":"Nancy vs E-book","contrast":[0,0,1,-1,0]})
    c4.append({"comparison":"Nancy vs WLC","contrast":[0,0,1,0,-1]})
    out4=[]
    for item in c4:
        out4.append({"scheme":scheme_key,"scale":scale,"model":"4-arm T0/T2 CLDA LMM",
                     "comparison":item["comparison"],**contrast_pool(fe4,cov4,item["contrast"],501-5)})
    # 3-arm model fixed effects: Intercept, time_T1, time_T2, Nancy_T1, Ebook_T1, Nancy_T2, Ebook_T2
    int3=pool_joint(fe3[:,3:7], [c[3:7,3:7] for c in cov3])
    c3=[{"comparison":"Nancy vs ChatGPT","contrast":[0,0,0,0,0,1,0]},
        {"comparison":"Nancy vs E-book","contrast":[0,0,0,0,0,1,-1]}]
    out3=[]
    for item in c3:
        out3.append({"scheme":scheme_key,"scale":scale,"model":"3-arm T0/T1/T2 CLDA LMM",
                     "comparison":item["comparison"],**contrast_pool(fe3,cov3,item["contrast"],376-7)})
    global_rows=[{"scheme":scheme_key,"scale":scale,"model":"4-arm T0/T2 CLDA LMM",
                  "condition_by_time_Wald_chi2":int4["Wald_chi2"],"df":int4["df"],"P":int4["P"]},
                 {"scheme":scheme_key,"scale":scale,"model":"3-arm T0/T1/T2 CLDA LMM",
                  "condition_by_time_Wald_chi2":int3["Wald_chi2"],"df":int3["df"],"P":int3["P"]}]
    return pd.DataFrame(out4+out3),pd.DataFrame(global_rows),pd.DataFrame(meta4+meta3)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=["ols","lmm"],required=True)
    parser.add_argument("--scheme",choices=["A","B"])
    args=parser.parse_args()
    raw=load_raw()
    baseline_means={"phq_t0":raw.T0_PHQ_sum.mean(),"gad_t0":raw.T0_GAD_sum.mean()}
    raw_index=raw.set_index(raw["账号"].astype(str))
    common_ids={
        "PHQ-9":set(raw.loc[raw.T0_PHQ_sum.notna()&raw.T0_PHQ_sum.between(3,23),"账号"].astype(str)),
        "GAD-7":set(raw.loc[raw.T0_GAD_sum.notna()&raw.T0_GAD_sum.between(1,19),"账号"].astype(str))}
    if args.task=="ols":
        anc=[]; interact=[]; slopes=[]; interglobal=[]; common=[]; changes=[]; changeglobal=[]
        for key,(scheme_name,path) in SCHEMES.items():
            d=pd.read_csv(path)
            d["condition"]=pd.Categorical(d.condition,categories=GROUPS)
            for outcome,baseline,scale,bmean in [("phq_t2","phq_t0","PHQ-9",baseline_means["phq_t0"]),
                                                ("gad_t2","gad_t0","GAD-7",baseline_means["gad_t0"])]:
                r,j=run_ancova(d,outcome,baseline)
                r.insert(0,"scale",scale);r.insert(0,"scheme",scheme_name)
                r["omnibus_condition_D1_F"]=j["D1_F"];r["omnibus_df1"]=j["df1"];r["omnibus_df2"]=j["df2"];r["omnibus_r_D1"]=j["r_D1"];r["omnibus_P"]=j["P"]
                anc.append(r)
                ir,sr,ij=run_interaction(d,outcome,baseline,bmean)
                ir.insert(0,"scale",scale);ir.insert(0,"scheme",scheme_name);interact.append(ir)
                sr.insert(0,"scale",scale);sr.insert(0,"scheme",scheme_name);slopes.append(sr)
                interglobal.append({"scheme":scheme_name,"scale":scale,"interaction_D1_F":ij["D1_F"],
                                    "df1":ij["df1"],"df2":ij["df2"],"r_D1":ij["r_D1"],"P":ij["P"]})
                cr,cj=run_change_score(d,outcome,baseline)
                cr.insert(0,"scale",scale);cr.insert(0,"scheme",scheme_name);changes.append(cr)
                changeglobal.append({"scheme":scheme_name,"scale":scale,"change_score_omnibus_D1_F":cj["D1_F"],
                                     "df1":cj["df1"],"df2":cj["df2"],"r_D1":cj["r_D1"],"P":cj["P"]})
                sr2,j2=run_ancova(d,outcome,baseline,subset_ids=common_ids[scale])
                sr2.insert(0,"scale",scale);sr2.insert(0,"scheme",scheme_name);sr2["N_common_support"]=len(common_ids[scale])
                sr2["omnibus_condition_D1_F"]=j2["D1_F"];sr2["omnibus_df1"]=j2["df1"];sr2["omnibus_df2"]=j2["df2"];sr2["omnibus_r_D1"]=j2["r_D1"];sr2["omnibus_P"]=j2["P"]
                common.append(sr2)
        anc=pd.concat(anc,ignore_index=True)
        # Holm correction across the six primary comparisons separately within each MI scheme.
        anc["Holm_P_six_comparisons"]=np.nan
        for scheme in anc.scheme.unique():
            idx=anc.index[anc.scheme==scheme]
            anc.loc[idx,"Holm_P_six_comparisons"]=multipletests(anc.loc[idx,"P"].to_numpy(),method="holm")[1]
        # Descriptive baseline summaries from original observed values.
        base_desc=[]
        for scale,col in [("PHQ-9","T0_PHQ_sum"),("GAD-7","T0_GAD_sum")]:
            for g,sub in raw.groupby("condition"):
                x=sub[col].dropna()
                base_desc.append({"scale":scale,"condition":g,"n_observed":len(x),"mean":x.mean(),"SD":x.std(ddof=1),
                                  "min":x.min(),"max":x.max(),"missing":sub[col].isna().sum()})
        # Common support membership by arm.
        cs_desc=[]
        for scale,ids in common_ids.items():
            for g,sub in raw.groupby("condition"):
                n=int(sub["账号"].astype(str).isin(ids).sum())
                cs_desc.append({"scale":scale,"condition":g,"N_in_common_support":n,"range":"3-23" if scale=="PHQ-9" else "1-19"})
        out=os.path.join(OUT_DIR,"ols_results.pkl")
        payload={"ancova":anc,"interaction_conditional":pd.concat(interact,ignore_index=True),
                 "interaction_slopes":pd.concat(slopes,ignore_index=True),"interaction_global":pd.DataFrame(interglobal),
                 "common_support":pd.concat(common,ignore_index=True),"change_score":pd.concat(changes,ignore_index=True),
                 "change_global":pd.DataFrame(changeglobal),"baseline_descriptives":pd.DataFrame(base_desc),
                 "common_support_counts":pd.DataFrame(cs_desc)}
        pd.to_pickle(payload,out)
        for k,v in payload.items(): v.to_csv(os.path.join(OUT_DIR,f"{k}.csv"),index=False,encoding="utf-8-sig")
        print("OLS sensitivity analyses completed.")
        print("ANCOVA Nancy vs ChatGPT:")
        print(anc[anc.comparison=="Nancy vs ChatGPT"][["scheme","scale","estimate","CI_low","CI_high","P","Holm_P_six_comparisons"]].to_string(index=False))
        print("Interaction omnibus:")
        print(payload["interaction_global"].to_string(index=False))
        print("Common support Nancy vs ChatGPT:")
        print(payload["common_support"][payload["common_support"].comparison=="Nancy vs ChatGPT"][["scheme","scale","estimate","CI_low","CI_high","P","N_common_support"]].to_string(index=False))
        print("Change score Nancy vs ChatGPT:")
        print(payload["change_score"][payload["change_score"].comparison=="Nancy vs ChatGPT"][["scheme","scale","estimate","CI_low","CI_high","P"]].to_string(index=False))
    elif args.task=="lmm":
        if not args.scheme: raise SystemExit("--scheme A or B required for LMM task")
        scheme_name,path=SCHEMES[args.scheme]
        d=pd.read_csv(path)
        d["condition"]=d.condition.astype(str)
        all_res=[];all_global=[];all_meta=[]
        for scale,outcome in [("PHQ-9","phq"),("GAD-7","gad")]:
            print(f"Starting {scheme_name} {scale} LMM models",flush=True)
            r,g,m=fit_lmm_one_scheme(d,scheme_name,scale,outcome)
            all_res.append(r);all_global.append(g);all_meta.append(m)
        res=pd.concat(all_res,ignore_index=True);glob=pd.concat(all_global,ignore_index=True);meta=pd.concat(all_meta,ignore_index=True)
        res.to_csv(os.path.join(OUT_DIR,f"LMM_{args.scheme}_contrasts.csv"),index=False,encoding="utf-8-sig")
        glob.to_csv(os.path.join(OUT_DIR,f"LMM_{args.scheme}_omnibus.csv"),index=False,encoding="utf-8-sig")
        meta.to_csv(os.path.join(OUT_DIR,f"LMM_{args.scheme}_fit_diagnostics.csv"),index=False,encoding="utf-8-sig")
        pd.to_pickle({"contrasts":res,"omnibus":glob,"diagnostics":meta},os.path.join(OUT_DIR,f"LMM_{args.scheme}.pkl"))
        print("LMM contrasts:")
        print(res[["scale","model","comparison","estimate","CI_low","CI_high","P"]].to_string(index=False))
        print("LMM omnibus:")
        print(glob.to_string(index=False))
        print("Convergence:",meta.groupby("model").converged.agg(["sum","count"]).to_dict())

if __name__=="__main__": main()
