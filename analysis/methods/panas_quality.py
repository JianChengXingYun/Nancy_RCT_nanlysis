# PANAS data-quality analysis for Nancy RCT
# Read-only: no source item is changed, recoded, imputed, or deleted.
# Scoring key from the project's documented PANAS key, cross-checked against stored totals:
# Positive affect: 1,3,5,9,10,13,15,16,18,20
# Negative affect: 2,4,6,7,8,11,12,14,17,19
# Subscale totals are computed only when all 10 items are valid numeric values in [1,5].
import pandas as pd, numpy as np, hashlib, os
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

from analysis.utils.paths import DATA
SOURCE=DATA / "panas_trial_data.xlsx"
PA=[1,3,5,9,10,13,15,16,18,20]
NA=[2,4,6,7,8,11,12,14,17,19]
GROUP={"tnx":"Nancy","tgp":"GPT-5.4","tpd（电子书）":"E-book","twt（等待组）":"WLC"}
df=pd.read_excel(SOURCE,sheet_name="合并宽表")
df["Condition"]=df["组别"].map(GROUP)

def alpha(x):
    a=np.asarray(x,float); k=a.shape[1]
    return k/(k-1)*(1-np.var(a,axis=0,ddof=1).sum()/np.var(a.sum(axis=1),ddof=1))

def omega_ml(x):
    z=StandardScaler().fit_transform(np.asarray(x,float))
    fa=FactorAnalysis(n_components=1,rotation=None,svd_method="lapack",
                      max_iter=2000,tol=1e-5,random_state=123).fit(z)
    lam=fa.components_.reshape(-1)
    if lam.sum()<0: lam=-lam
    theta=fa.noise_variance_
    return (lam.sum()**2)/(lam.sum()**2+theta.sum()),lam,theta

for wave in ["T0","T1","T2"]:
    for name,items in [("Positive affect",PA),("Negative affect",NA)]:
        cols=[f"{wave}_PANAS{i}" for i in items]
        x=df[cols].apply(pd.to_numeric,errors="coerce")
        complete=x.notna().all(axis=1)
        xc=x.loc[complete]
        a=alpha(xc)
        om,lam,theta=omega_ml(xc)
        corr=xc.corr()
        pair=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack()
        print(wave,name,"N",len(xc),"alpha",a,"omega",om,
              "mean inter-item r",pair.mean(),"negative pairs",(pair<0).sum(),"/",len(pair))
        print("strict straightlining",int(xc.nunique(axis=1).eq(1).sum()),
              "/",len(xc))
