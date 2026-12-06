"""Rerun the selected policies without loading cached fine responses for action choices."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from credit_control import MATERIALS_FRESH, save_rows
from multiload_coarse_policy import FEATURES, ID, TEST_LOAD, TEST_SHAPE, TEST_STARTS, coarse_features
from multiload_planning import expand, layout_key
from multiload_value import fit
from rl_redesign import BASE_LOAD
from rl_topology import Problem


def replay(family, material, warm, division, models):
    shape, loads, phases = TEST_SHAPE[family], TEST_LOAD[family], MATERIALS_FRESH[material]
    seed = dict(TEST_STARTS)[warm]
    begin = perf_counter()
    z,_ = Problem(family,BASE_LOAD[family],phases,1,shape=shape).initial(warm,seed)
    prior_seconds = perf_counter()-begin
    coarse = [Problem(family,load,phases,1,shape=shape) for load in loads]
    forces = np.column_stack([env.fine.f for env in coarse])
    begin = perf_counter()
    coarse0, actions, layouts, initial_trials = expand(coarse,1,forces,z,0,None)
    features = coarse_features(coarse[0],actions,initial_trials,coarse0,loads)
    root_seconds = perf_counter()-begin
    scores = {"coarse_greedy":(initial_trials/coarse0).max(axis=1),
              "coarse_additive":features[:,FEATURES.index("additive_score")]}
    begin = perf_counter()
    scores["fitted_one"] = models[0].predict(features)
    predict_one = perf_counter()-begin
    begin = perf_counter()
    scores["fitted_two"] = models[1].predict(features)
    predict_two = perf_counter()-begin
    begin = perf_counter()
    scores["fitted_additive_residual"] = scores["coarse_additive"]+models[2].predict(features)
    durations = {"coarse_greedy":0.,"coarse_additive":0.,"fitted_one":predict_one,
                 "fitted_two":predict_two,"fitted_additive_residual":perf_counter()-begin}
    selected = {name:int(np.argmin(score)) for name,score in scores.items()}
    fine = [Problem(family,load,phases,division,shape=shape) for load in loads]

    def compliance(design):
        assert design.sum()==z.sum()
        return np.array([env.fine.solve(design[env.parent])[0] for env in fine])

    coarse_paths={}
    for j in set(selected.values()):
        t=perf_counter()
        _,_,next_layouts,c2=expand(coarse,1,forces,layouts[j],1,layout_key(z))
        assert len(next_layouts)>0
        k=int(np.argmin((c2/coarse0).max(axis=1)))
        coarse_paths[j]=(next_layouts[k],perf_counter()-t)

    # Fine responses are first used after material exchange choices are fixed.
    reference=compliance(z)
    verified=[]
    for name,j in selected.items():
        final_layout,second_seconds=coarse_paths[j]
        t=perf_counter()
        first_c=compliance(layouts[j])
        final_c=compliance(final_layout)
        seconds=perf_counter()-t
        ratio=min(1.,(first_c/reference).max(),(final_c/reference).max())
        verified.append(dict(family=family,material=material,warm=warm,method=name,
                             division=division,action=j,final_ratio=ratio,
                             first_a=first_c[0],first_b=first_c[1],second_a=final_c[0],second_b=final_c[1],
                             hard_count=int(z.sum()),additional_full_load_solves=4,
                             warm_seconds=prior_seconds,root_seconds=root_seconds,
                             second_seconds=second_seconds,predict_seconds=durations[name],fine_seconds=seconds))
    return verified


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--division",type=int,default=2)
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    root=Path("results")
    tag="_pilot" if args.pilot else ""
    train=pd.read_csv(root/"multiload_coarse_train_2x.csv")
    expected=pd.read_csv(root/f"multiload_coarse_policy_{args.division}x{tag}.csv").query(
        'restriction == "new_load_and_mesh"')
    x=train[FEATURES].to_numpy()
    targets=(train.fine_one,train.fine_two,train.fine_two-train.additive_score)
    models=[fit(x,y) for y in targets]
    records=[]
    for family,material,warm in expected[ID].drop_duplicates().itertuples(index=False,name=None):
        records.extend(replay(family,material,warm,args.division,models))
        print(family,material,warm,"validated",len(records),flush=True)
    results=pd.DataFrame(records)
    joined=results.merge(expected,on=[*ID,"method"],suffixes=("","_expected"),validate="one_to_one")
    assert len(joined)==len(results) and joined.action.eq(joined.action_expected).all()
    np.testing.assert_allclose(joined.final_ratio,joined.final_ratio_expected,atol=0,rtol=1e-8)
    cols=["first_a","first_b","second_a","second_b"]
    targets=["c1_fine_a","c1_fine_b","c2_fine_a","c2_fine_b"]
    np.testing.assert_allclose(joined[cols],joined[targets],atol=0,rtol=1e-8)
    save_rows(root/f"multiload_coarse_online_{args.division}x{tag}.csv",records)
    print("max relative error",np.max(np.abs(joined[cols].to_numpy()/joined[targets].to_numpy()-1)))


if __name__=="__main__":
    main()

