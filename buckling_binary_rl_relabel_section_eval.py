"""Independent replay of fine-mesh residual predictors on frozen BX verification layouts."""
from concurrent.futures import ProcessPoolExecutor,as_completed

import numpy as np
import pandas as pd

from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_eval import CASES,TAG
from buckling_binary_rl_relabel_section_features import BASE,KEY,PHYS,dataset,score
from buckling_service_policy import model_fit


def limits(values):
    return np.max(np.column_stack(((values[:,:2]-1.05)/.02,(.95-values[:,2])/.05)),axis=1)


def run():
    train=pd.read_csv(path(STEM+"repair_section_features"))
    assert set(train.case).isdisjoint(CASES)
    checks=pd.read_csv(path(STEM+TAG+"paths_4x"))
    raw=checks.drop_duplicates(["case","target","removed","added"]).assign(sampling="frozen_routes")
    jobs=[(case,u.target.unique().item(),u) for case,u in raw.groupby("case")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        profiles=[f.result() for f in as_completed(pool.submit(dataset,x) for x in jobs)]
    candidate=pd.concat(profiles,ignore_index=True)
    beginning=train[[k+"_1x" for k in KEY]].to_numpy()
    answer=train[[k+"_4x" for k in KEY]].to_numpy()-beginning
    coarse=candidate[[k+"_1x" for k in KEY]].to_numpy()
    fine=candidate[[k+"_4x" for k in KEY]].to_numpy()
    truth=limits(fine)<=0.
    output=[]
    near=np.minimum(np.abs(coarse[:,:2]-1.05).min(axis=1),np.abs(coarse[:,2]-.95))<=.025
    for name,cols in (("coarse",()),("residual",BASE),("section_residual",(*BASE,*PHYS))):
        pred=coarse.copy()
        if cols:
            X=train[list(cols)].to_numpy()
            Z=candidate[list(cols)].to_numpy()
            for j in range(3):
                f=model_fit(X,answer[:,j])
                pred[:,j]+=f.predict(Z)
        risk=limits(pred)
        output.append(candidate.assign(method=name,out_axial=pred[:,0],out_lateral=pred[:,1],out_buckling=pred[:,2],
                                       risk=risk,estimated_pass=risk<=0.,passed_4x=truth,near_coarse_limit=near))
    tab=pd.concat(output,ignore_index=True)
    save(tab,TAG+"section_residual_predictions")
    stats=pd.concat([score(tab).assign(subset="all"),score(tab[tab.near_coarse_limit]).assign(subset="near_limit")],ignore_index=True)
    save(stats,TAG+"section_residual_results")
    print(stats.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
