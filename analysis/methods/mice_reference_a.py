# Nancy RCT: reproducible MICE runs (statsmodels 0.14.6)
# Reference re-run of the original MICE specification for the updated sensitivity analyses.
import numpy as np, pandas as pd
from statsmodels.imputation.mice import MICEData
from analysis.utils.paths import DATA, MI
MI.mkdir(parents=True,exist_ok=True)

INPUT = DATA / "trial_data.xlsx"
GROUP_MAP = {"tnx":"Nancy","tgp":"ChatGPT","tpd（电子书）":"E-book","twt（等待组）":"WLC"}
PA_ITEMS = [1,3,5,9,10,13,15,16,18,20]
NA_ITEMS = [2,4,6,7,8,11,12,14,17,19]
BASE = {"phq_t0":"T0_PHQ9_calc","gad_t0":"T0_GAD7_calc",
        "phq_t1":"T1_PHQ9_calc","gad_t1":"T1_GAD7_calc",
        "phq_t2":"T2_PHQ9_calc","gad_t2":"T2_GAD7_calc",
        "age":"T0_年龄","sex":"T0_性别","education":"T0_学历"}
PANAS = {"pa_t0":"T0_PA_calc","na_t0":"T0_NA_calc",
         "pa_t1":"T1_PA_calc","na_t1":"T1_NA_calc",
         "pa_t2":"T2_PA_calc","na_t2":"T2_NA_calc"}
GROUPS=["Nancy","ChatGPT","E-book","WLC"]

raw=pd.read_excel(INPUT,sheet_name="合并宽表")
raw["condition"]=raw["组别"].map(GROUP_MAP)
for tp in ["T0","T1","T2"]:
    for sc,n in [("PHQ",9),("GAD",7)]:
        cols=[f"{tp}_{sc}{i}" for i in range(1,n+1)]
        raw[f"{tp}_{sc}{n}_calc"]=raw[cols].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=n)
    for lab,items in [("PA",PA_ITEMS),("NA",NA_ITEMS)]:
        cols=[f"{tp}_PANAS{i}" for i in items]
        raw[f"{tp}_{lab}_calc"]=raw[cols].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=10)

def input_group(group, include_panas):
    vmap=dict(BASE)
    if include_panas: vmap.update(PANAS)
    if group=="WLC": vmap={k:v for k,v in vmap.items() if not k.endswith("_t1")}
    sub=raw.loc[raw.condition==group]
    d=pd.DataFrame({k:pd.to_numeric(sub[v],errors="coerce").to_numpy() for k,v in vmap.items()})
    ids=sub["账号"].astype(str).to_numpy()
    keep=~d.isna().all(axis=1)
    return d.loc[keep].reset_index(drop=True),ids[keep],ids[~keep],ids

def run_chain(group, include_panas, chain, seed, n_saved, burnin, thin, scheme):
    d,ids,excluded,all_ids=input_group(group,include_panas)
    np.random.seed(seed)
    mice=MICEData(d.copy(),k_pmm=5,perturbation_method="gaussian")
    saved=[]
    total=burnin+(n_saved-1)*thin
    save_points=set(burnin+j*thin for j in range(n_saved))
    j=0
    for it in range(1,total+1):
        mice.update_all(1)
        if it in save_points:
            j+=1
            z=mice.data.copy().reset_index(drop=True)
            z.insert(0,"participant_id",ids); z.insert(1,"condition",group)
            if len(excluded):
                add=pd.DataFrame({"participant_id":excluded,"condition":group})
                for c in d.columns: add[c]=np.nan
                z=pd.concat([z,add],ignore_index=True)
            order={pid:i for i,pid in enumerate(all_ids)}
            z["_o"]=z.participant_id.map(order)
            z=z.sort_values("_o").drop(columns="_o")
            z.insert(0,"imputation_id",j); z.insert(0,"chain_id",chain)
            z.insert(0,"seed",seed); z.insert(0,"scheme",scheme)
            saved.append(z)
    return saved

all_A=[]
for gi,g in enumerate(GROUPS):
    for ci,n in enumerate([20,20,10],start=1):
        seed=20261208+gi*100+(ci-1)
        ss=run_chain(g,True,f"{g}_chain{ci}",seed,n,10,1,"A_original_method")
        off=sum([20,20,10][:ci-1])
        for x in ss: x["imputation_id"]+=off
        all_A.extend(ss)
pd.concat(all_A,ignore_index=True).to_csv(MI / "original_method_A_50.csv",index=False)
