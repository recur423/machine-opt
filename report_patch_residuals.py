"""Match layout pairs by their coarse strain separation before comparing mesh errors."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from patch_verification import approximate,make_menus,static_model,updated
from strain_ablation import grouped_interval
from strain_exchange import ID


KEY=(*ID,"scenario")


def summarize(root,mesh,predictors):
    forecasts,pairs=[],[]
    for case in make_menus(root,"external",mesh):
        case.head=approximate(case,predictors)
        after=updated(case,(case.first,))
        available=np.arange(len(case.f))!=case.first
        actual=case.f[available,2:].max(axis=1)<=1+1e-8
        for name,responses in (("static",case.head),("one_observation",after)):
            errors=np.abs(responses[available]-case.f[available])
            predicted=responses[available,2:].max(axis=1)<=1+1e-8
            forecasts.append(dict(**case.id,model=name,strain_absolute_error=errors[:,2:].mean(),
                                  falsely_feasible=(predicted&~actual).sum(),candidates=len(errors)))
        residual=case.f[:,2:]-case.c[:,2:]
        for i,j in combinations(range(len(case.c)),2):
            overlap=case.overlap[i,j]
            if overlap!=0 and overlap<=.5:
                continue
            pairs.append(dict(**case.id,overlap="disjoint" if overlap==0 else "overlapping",
                              coarse_gap=np.abs(case.c[i,2:]-case.c[j,2:]).mean(),
                              fine_error_gap=np.abs(residual[i]-residual[j]).mean()))
    score=pd.DataFrame(forecasts)
    pair=pd.DataFrame(pairs)
    pair["bin"]=pd.cut(pair.coarse_gap,[-1e-10,.005,.020,.05,.2,np.inf]).astype(str)
    g=pair.groupby([*KEY,"bin","overlap"]).fine_error_gap.agg(["size","mean"]).unstack("overlap").dropna()
    g.columns=[f"{name}_{kind}" for name,kind in g.columns]
    g=g.reset_index()
    g["disjoint_minus_overlapping"]=g.mean_disjoint-g.mean_overlapping
    score.to_csv(root/f"patch_residual_forecast_audit_{mesh}x.csv",index=False)
    g.to_csv(root/f"patch_overlap_matched_{mesh}x.csv",index=False)
    p=g.groupby(ID).disjoint_minus_overlapping.mean()
    print(mesh,len(g),"matched bins",len(p),"independent starts",p.mean(),grouped_interval(p))


def main():
    root=Path("results")
    predictors=static_model(make_menus(root,"train",2))
    for mesh in (2,4):
        summarize(root,mesh,predictors)


if __name__=="__main__":
    main()

