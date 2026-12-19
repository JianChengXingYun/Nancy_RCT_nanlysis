# -*- coding: utf-8 -*-
"""Reproduction of the aggregate data-integrity, missingness and safety counts.
Data validation, observed missingness and aggregate safety alert counts.
No raw response texts, account IDs, or clinical narratives are exported.

"""
import argparse
from analysis.utils.paths import DATA, OUTPUT
from pathlib import Path
import pandas as pd
import numpy as np

GROUP_MAP={"tnx":"Nancy","tgp":"GPT-5.4","tpd（电子书）":"E-book","twt（等待组）":"WLC"}
PA=[1,3,5,9,10,13,15,16,18,20]
NA=[2,4,6,7,8,11,12,14,17,19]

def count_integrity(raw_path):
    d=pd.read_excel(raw_path,sheet_name="合并宽表")
    d["condition"]=d["组别"].map(GROUP_MAP)
    assert len(d)==501 and d.condition.notna().all()
    assert d["账号"].nunique()==501
    rows=[];counts=[]
    for tp in ["T0","T1","T2"]:
        for prefix,n,valid,stored in [
            ("PHQ",9,[0,1,2,3],f"{tp}_PHQ9总分"),
            ("GAD",7,[0,1,2,3],f"{tp}_GAD7总分"),
            ("PA",10,[1,2,3,4,5],f"{tp}_积极情感总分"),
            ("NA",10,[1,2,3,4,5],f"{tp}_消极情感总分")]:
            cols=[f"{tp}_PANAS{i}" for i in (PA if prefix=="PA" else NA)] if prefix in ("PA","NA") else [f"{tp}_{prefix}{i}" for i in range(1,n+1)]
            x=d[cols].apply(pd.to_numeric,errors="coerce")
            total=x.where(x.isin(valid)).sum(axis=1,min_count=n)
            reported=pd.to_numeric(d[stored],errors="coerce")
            for g,z in d.groupby("condition"):
                structural=(g=="WLC" and tp=="T1")
                a=total.loc[z.index];b=reported.loc[z.index]
                eligible=a.notna()&b.notna();mismatch=eligible&~np.isclose(a,b,equal_nan=True)
                rows.append([g,tp,prefix,len(z),int(a.notna().sum()),int(a.isna().sum()),structural,int(eligible.sum()),int(mismatch.sum()),int((x.loc[z.index].notna()&~x.loc[z.index].isin(valid)).sum().sum())])
                if prefix in ["PHQ","GAD"]:
                    counts.append([g,tp,prefix,len(z),int(a.notna().sum()),np.nan if structural else int(a.isna().sum()),structural])
    item9=pd.to_numeric(d["T0_PHQ9"],errors="coerce").where(lambda x:x.isin([0,1,2,3]))
    n=int(item9.notna().sum());flag=int(item9.ge(2).sum())
    screening=pd.DataFrame([{"Randomized":len(d),"Valid_item9":n,"Missing_item9":len(d)-n,"Item9_ge2":flag,"Percent_all":100*flag/len(d),"Percent_valid":100*flag/n}])
    return (pd.DataFrame(rows,columns=["Condition","Time","Scale","Randomized_N","Valid_item_total","Unscoreable","Structurally_unmeasured","Comparable_stored_totals","Stored_total_mismatch","Out_of_range_numeric_items"]),
            pd.DataFrame(counts,columns=["Condition","Time","Scale","Randomized_N","Scoreable_N","Missing_N","Structurally_unmeasured"]),
            screening)

def alerts(all_path,reviewed_path):
    # Read only columns required for counting, excluding private conversation text.
    a=pd.read_excel(all_path,sheet_name="明细",usecols=["记录ID","账号类型","违规类别","用户名"])
    k=pd.read_excel(reviewed_path,sheet_name="保留明细",usecols=["记录ID","账号类型","复核类别","复核结果","用户名"])
    t=pd.read_excel(reviewed_path,sheet_name="已剔除测试账号",usecols=["记录ID"])
    a=a[a["账号类型"].isin(["nancy","gpt"])]
    k=k[k["账号类型"].isin(["nancy","gpt"])]
    assert a["记录ID"].is_unique and k["记录ID"].is_unique
    assert set(k["记录ID"])<=set(a["记录ID"])
    false=a[~a["记录ID"].isin(k["记录ID"])]
    n=len(k);other=int((k["复核类别"].eq("自伤自杀")&k["复核结果"].eq("保留-他人")).sum())
    suicide=int(k["复核类别"].eq("自伤自杀").sum())
    summary=[["Automated alerts (including separately excluded test records)",len(a)+len(t)],
             ["Test-account alerts",len(t)],["Non-test alerts in two immediate chatbot groups",len(a)],
             ["False positives",len(false)],["Retained alerts",n],["Unique retained accounts",k["用户名"].nunique()],
             ["Retained self-harm/suicide alerts referring to others",other],
             ["Percent of self-harm/suicide alerts referring to others",100*other/suicide]]
    cat=k.groupby(["账号类型","复核类别"]).size().rename("Retained_alerts").reset_index()
    accounts=k.groupby("账号类型")["用户名"].nunique().rename("Unique_retained_accounts").reset_index()
    fp=false.groupby("违规类别").size().rename("False_positive_alerts").reset_index()
    totals=k.groupby("复核类别").size().rename("Retained_alerts").reset_index()
    totals["Percent"]=100*totals.Retained_alerts/n
    return pd.DataFrame(summary,columns=["Metric","Count_or_percent"]),cat,accounts,fp,totals

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x,default in [("raw",DATA/"trial_data.xlsx"),("alerts-all",DATA/"alerts_all.xlsx"),("alerts-reviewed",DATA/"alerts_reviewed.xlsx"),("out",OUTPUT/"data_safety")]:p.add_argument("--"+x,default=str(default))
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    tables=[*count_integrity(args.raw),*alerts(args.alerts_all,args.alerts_reviewed)]
    names=["data_integrity","observed_missingness","screening_item9","alert_summary","alerts_by_group_and_category","retained_account_counts","false_positives_by_category","retained_alert_categories"]
    for name,d in zip(names,tables):d.to_csv(out/(name+".csv"),index=False)
if __name__=="__main__":main()
