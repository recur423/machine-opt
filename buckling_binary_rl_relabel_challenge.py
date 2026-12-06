"""Stress-test corrected rewards on all previously unfinished immediate-and-physics cases."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product

import joblib
import pandas as pd

from buckling_binary_rl_features import quality
from buckling_binary_rl_paired_material import check_case
from buckling_binary_rl_policy import SAME_BEAM,path,search
from buckling_binary_rl_relabel import STEM,save
from buckling_binary_rl_relabel_fit import WEIGHT_FILE


MODES=("relabel_immediate","relabel_q")
TAG="challenge_"
MODEL=None


def prepare():
    tables=(
        ("BT","binary_search_rl_verified","binary_search_rl_paths_4x",
         ("energy","continuity","immediate"),"verified_gain"),
        ("BV","paired_binary_rl_cross_arm_verified","paired_binary_rl_cross_arm_paths_4x",
         ("energy","energy_margin","immediate"),"gain_4x"),
    )
    selected=[]
    for group,results,layouts,controls,gain in tables:
        a=pd.read_csv(path(results))
        a=a[a.quota.eq(12)]
        physical=pd.read_csv(path(layouts))
        for case,g in a.groupby("case"):
            h=g.set_index("method")
            if h.loc[list(controls),"complete_4x"].any():
                continue
            old=h.loc["fitted_q"]
            initial=h.loc["immediate"]
            selected.append(dict(group=group,case=case,target=old.target,steps=old.steps,
                                 original_q_prefix=old.verified_prefix,original_q_gain=old[gain],
                                 original_immediate_prefix=initial.verified_prefix,original_immediate_gain=initial[gain],
                                 best_mechanical_prefix=h.loc[list(controls[:-1]),"verified_prefix"].max()))
            numeric=physical[physical.case.eq(case)]
            numeric=numeric[["removed","added","axial","lateral","buckling","force","eigen","passed"]]
            numeric=numeric.drop_duplicates(["removed","added"])
            dest=path(STEM+TAG+"memo_4x_"+case)
            if not dest.exists():
                save(numeric,TAG+"memo_4x_"+case)
    selection=pd.DataFrame(selected)
    save(selection,TAG+"selection")
    return selection


def init():
    global MODEL
    MODEL=joblib.load(WEIGHT_FILE)


def coarse(job):
    n,t,method=job
    row,route=search(n,t,method,12,SAME_BEAM,MODEL,beam_key=quality)
    z=[dict(case=n,target=t,method=method,step=i,removed=r,added=a)
       for i,(r,a) in enumerate(route)]
    print(n,method,row["coarse_prefix"],"/",row["steps"],flush=True)
    return row,z


def fine(item):
    import buckling_binary_rl_paired_material as p
    p.STEM=STEM+TAG
    return check_case(item)


if __name__=="__main__":
    f=prepare()
    print(f.to_string(index=False),flush=True)
    jobs=[(r.case,r.target,m) for r in f.itertuples(index=False) for m in MODES]
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        coarse_runs=list(pool.map(coarse,jobs))
    info=pd.DataFrame([r for r,_ in coarse_runs])
    points=pd.DataFrame([z for _,a in coarse_runs for z in a])
    save(info,TAG+"coarse")
    save(points,TAG+"paths_1x")
    check=[(n,g.target.unique().item(),g,points[points.case.eq(n)]) for n,g in info.groupby("case")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        judged=[x.result() for x in as_completed(pool.submit(fine,batch) for batch in check)]
    stats=pd.concat([a for a,_ in judged],ignore_index=True).merge(f,on=["case","target","steps"],validate="many_to_one")
    save(stats,TAG+"verified")
    save(pd.concat([b for _,b in judged],ignore_index=True),TAG+"paths_4x")
    print(stats[["case","method","steps","verified_prefix","original_q_prefix","original_immediate_prefix"]]
          .sort_values(["case","method"]).to_string(index=False),flush=True)
