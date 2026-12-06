"""Fine-grid validation of all frozen material paths at eight equal layer-pair exchanges."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_paired_service_data import CASES, MASKS, path
from buckling_paired_service_policy import MANIFEST
from buckling_paired_exchange_transitions import BUCKLING_FLOOR, REF, solver


def main(suffix=""):
    steps=pd.read_csv(path("paired_service_paths"+suffix))
    plans=pd.read_csv(path("paired_service_2x"+suffix))
    accepted=steps[steps.accepted].copy()
    prior=path("paired_service_layer_curves_4x")
    cached=pd.read_csv(prior) if suffix and prior.exists() else pd.DataFrame()
    jobs=[]
    reused=[]
    for n in CASES:
        a=accepted.loc[accepted.case.eq(n),["source","target"]].drop_duplicates()
        edges=[]
        for s,t in a.itertuples(index=False,name=None):
            same=(cached[cached.case.eq(n)&cached.source.eq(s)&cached.target.eq(t)]
                  if not cached.empty else cached)
            if len(same)==18:
                reused.append(same)
            else:
                edges.append((s,t,"fraction"))
        if edges:
            jobs.extend((n,h,4,edges) for h in MASKS)
    with ProcessPoolExecutor(max_workers=5) as pool:
        trajectories=pd.concat([*reused,*pool.map(solver,jobs)],ignore_index=True)
    trajectories.to_csv(path("paired_service_layer_curves_4x"+suffix),index=False)
    margins=trajectories.groupby(["case","source","target"]).agg(
        axial=("axial","max"),lateral=("lateral","max"),minimum_buckling=("buckling","min"),
        states=("step","size"),eigen_error=("eigen_error","max"),force_error=("force_error","max"),
        volume_variants=("same_hard_volume","nunique"))
    assert margins.states.eq(18).all() and margins.volume_variants.eq(1).all()
    # Consistency of the affine-stiffness compliance bound at all sampled fractions.
    violation=-np.inf
    for _,a in trajectories.groupby(["case","material","source","target"]):
        a=a.sort_values("progress")
        ends=a[["axial","lateral"]].to_numpy()
        t=a.progress.to_numpy()[:,None]
        excess=ends-((1.-t)*ends[0]+t*ends[-1])
        violation=max(violation,float(excess.max()))
    assert violation<=3.e-9
    margins.to_csv(path("paired_service_layer_transition_margins_4x"+suffix))
    data=[]
    checked=[]
    for row in plans.itertuples():
        final=REF
        unused=False
        act=accepted[accepted.case.eq(row.case)&accepted.cap.eq(row.cap)&accepted.policy.eq(row.policy)]
        fixed=[]
        for move in act.sort_values("attempt").itertuples():
            vals=margins.loc[(row.case,move.source,move.target)]
            limits=bool(max(vals.axial,vals.lateral)<=row.cap*(1.+1.e-10))
            spectral=bool(vals.minimum_buckling>=BUCKLING_FLOOR)
            checked.append(dict(case=row.case,cap=row.cap,policy=row.policy,source=move.source,target=move.target,
                                cost=move.weight,axial=vals.axial,lateral=vals.lateral,
                                initial_load_floor_ratio=vals.minimum_buckling,passed_compliance=limits,
                                passed_buckling=spectral,reachable_before_check=not unused))
            if not unused and limits and spectral:
                assert final==move.source
                final=move.target
                fixed.append(move.weight)
            else:
                unused=True
        h=[]
        for m in MASKS:
            tab=pd.read_csv(path(f"{row.case}_{m}_4x_{MANIFEST}{suffix}")).set_index("state")
            h.append(tab.loc[final,"exact"]/tab.loc[REF,"exact"]-1.)
        data.append(dict(case=row.case,cap=row.cap,policy=row.policy,gain_4x=min(h),final=final,
                         layer_stop=unused,used_after_check=sum(fixed),paired_after_check=fixed.count(2)))
    summary=pd.DataFrame(data)
    audit=pd.DataFrame(checked)
    summary.to_csv(path("paired_service_layers_4x"+suffix),index=False)
    audit.to_csv(path("paired_service_layer_path_audit_4x"+suffix),index=False)
    contrasts=[]
    rng=np.random.default_rng(3299)
    for cap,t in summary.groupby("cap"):
        p=t.pivot(index="case",columns="policy",values="gain_4x")
        for a,b in (("paired_q","single_physics"),("paired_physics","single_physics"),
                    ("paired_q","paired_physics"),("paired_q","paired_immediate"),
                    ("paired_rollout","paired_physics")):
            v=100.*(p[a]-p[b]).to_numpy()
            lo,hi=np.quantile(rng.choice(v,(20000,len(v))).mean(axis=1),[.025,.975])
            contrasts.append(dict(cap=cap,policy=a,baseline=b,delta_pp=v.mean(),low=lo,high=hi,
                                  wins=int((v>1.e-6).sum()),losses=int((v< -1.e-6).sum())))
    report=pd.DataFrame(contrasts)
    report.to_csv(path("paired_service_layers_paired_4x"+suffix),index=False)
    print(summary.groupby(["cap","policy"])[["gain_4x","layer_stop","paired_after_check"]].mean().round(5))
    print("unique tested trajectories",len(margins),"stiffness bound maximum excess",violation)
    print(report.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--stable",action="store_true")
    a=p.parse_args()
    main("_stable" if a.stable else "")
