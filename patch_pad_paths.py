"""Audit solid displacement and support load sharing for changed post-observation moves."""
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from patch_recourse_policy import parse_cells
from patch_uncertainty import EXTERNAL_STARTS,PADS,pad_operator
from strain_exchange import ElasticStrain,ID


def change(row,step):
    added=np.array(parse_cells(row[f"stage{step}_hard"]),dtype=int)
    removed=np.array(parse_cells(row[f"stage{step}_soft"]),dtype=int)
    return added,removed,None


def context(case, raw, selected):
    family,material,warm,scenario=case
    drop=raw.loc[case]
    choices=selected.loc[case]
    common=drop.loc[tuple(choices.loc["fine_shared",["first","second"]])]
    tailored=drop.loc[tuple(choices.loc["fine_adaptive",["first","second"]])]
    records=[]
    for division in (2,4):
        z,_,phase,patch,_,envs=ready(family,material,warm,dict(EXTERNAL_STARTS)[warm],division)
        mesh=envs[0].fine
        support=pad_operator(mesh,division,PADS[scenario])
        c_left,c_right=PADS[scenario]
        pads=(pad_operator(mesh,division,(c_left,0.)),pad_operator(mesh,division,(0.,c_right)))
        ref=ElasticStrain(envs,division,phase,patch,protected=patch,
                         boundary_operator=pad_operator(mesh,division,PADS[0])).solve(z,verify=True)
        model=ElasticStrain(envs,division,phase,patch,protected=patch,boundary_operator=support)
        layouts=[("start",z)]
        for name,row in (("shared",common),("adaptive",tailored)):
            mid=modified(z,change(row,1))
            end=modified(mid,change(row,2))
            layouts.extend([(name+"_first",mid),(name+"_second",end)])
        for label,layout in layouts:
            response,u=model.solve(layout,verify=True,displacements=True)
            relative=response/ref
            force=[-(part@u).sum(axis=0) for part in pads]
            for k in range(2):
                ext=float(model.f[1::2,k].sum())
                records.append(dict(family=family,material=material,warm=warm,scenario=scenario,division=division,
                                    route_state=label,load=k,relative_c=relative[k],
                                    relative_s=relative[2+k],pad_left_reaction=force[0][k],
                                    pad_right_reaction=force[1][k],
                                    other_vertical_reaction=-ext-force[0][k]-force[1][k]))
    return records


def main():
    root=Path("results")
    raw=pd.read_csv(root/"patch_uncertainty_external_2x_pads.csv").set_index([*ID,"scenario","first","second"])
    data=pd.read_csv(root/"patch_recourse_decisions_2x_pads_two.csv")
    comparison=data[data.method.isin(["fine_shared","fine_adaptive"])]
    status=comparison.pivot(index=[*ID,"scenario"],columns="method",values="feasible")
    improved=status[(~status.fine_shared)&status.fine_adaptive]
    choices=comparison.set_index([*ID,"scenario","method"])
    rows=[]
    for case in improved.index:
        rows.extend(context(case,raw,choices))
    save_rows(root/"patch_pad_load_paths.csv",rows)
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__=="__main__":
    main()

