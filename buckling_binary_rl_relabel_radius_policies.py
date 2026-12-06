"""Validate the minimal-span witness and test same-budget learned policies under its constraint."""
import joblib
import pandas as pd

from buckling_binary_rl_features import Model,quality
from buckling_binary_rl_paired_material import rank_margin,set_solver
from buckling_binary_rl_policy import REF,run_fine,search
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_fit import WEIGHTS
from buckling_binary_rl_relabel_replay_locality import displacement


def run():
    set_solver()
    measured=pd.read_csv(path(STEM+"repair_LM01_radius_path_4x"))
    case=measured.case.unique().item()
    target=measured.target.unique().item()
    radius=int(measured.column_distance.max())
    e=Model(case,REF,target,8)
    observed=[]
    for x in measured.sort_values("step").itertuples(index=False):
        z=e.measure((int(x.removed),int(x.added)),full=True)
        assert z["force"]<1.e-7 and z["eigen"]<1.e-6
        observed.append(dict(case=case,target=target,radius=radius,step=x.step,removed=x.removed,added=x.added,**z))
    table=pd.DataFrame(observed)
    save(table,"repair_LM01_radius_path_8x")
    print("eightfold witness",int(table.passed.sum()),"/",len(table),
          "min buckling",table.buckling.min(),"max flex",table[["axial","lateral"]].max().max(),flush=True)
    models=joblib.load(WEIGHTS)
    guidance=["energy_margin","archive_immediate","archive_q","matched_immediate","matched_q","repair_immediate","repair_q",
              "archive_graph_q","matched_graph_q","repair_graph_q"]
    condition=lambda env,a,b:displacement(env,a,b)[0]<=radius
    entries=[]
    for limit in (2,4,8):
        for label in guidance:
            physical=label=="energy_margin"
            row,trace=search(case,target,"energy" if physical else label,limit,6,models,
                             beam_key=rank_margin if physical else quality,candidate_filter=condition)
            row.update(method=label,column_radius=radius)
            entries.append((None,row,trace))
    summary,actions=run_fine((case,target,entries))
    save(pd.DataFrame(summary),"repair_LM01_local_policies")
    save(pd.DataFrame(actions),"repair_LM01_local_paths_4x")
    print(pd.DataFrame(summary).pivot(index="method",columns="quota",values="verified_prefix").to_string(),flush=True)


if __name__=="__main__":
    run()
