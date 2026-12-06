"""Step-size sensitivity for the two largest effects on distinct single-brace geometries."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_consistent_service import ResponseTape
from buckling_interface_policy import ALLOWANCE, CAP
from buckling_joint_estimator_policy import ROOT
from buckling_joint_prospective import CASES, path


MODELS=("learn_return","learn_immediate")
ETA=1.25


def recompute(entry):
    n,a,b=entry
    rows=[]
    halves=ResponseTape(CASES[n],4,.04375)
    for s in (ROOT,a,b):
        halves.observe(s)
    old=pd.read_csv(path(f"{n}_4x")).set_index("state")
    current=pd.DataFrame(halves.observed.values()).set_index("state")
    for step,raw in ((.0875,old),(.04375,current)):
        root=raw.loc[ROOT]
        k=ALLOWANCE.index(ETA)
        capacities=[f"capacity_1_{k}"+suffix for suffix in ("","_face","_linear_edge")]
        for policy,state in zip(MODELS,(a,b)):
            r=raw.loc[state]
            ratios=[r[col]/root[col] for col in capacities]
            c=r.initial_c/root.initial_c
            eligible=c<=CAP*(1.+1.e-9)
            rows.append(dict(case=n,policy=policy,state=state,step=step,ratio_c=c,
                             gain2=max(0.,min(ratios[:2])-1.) if eligible else 0.,
                             gain3=max(0.,min(ratios)-1.) if eligible else 0.,
                             ratio_projected=ratios[0],ratio_face=ratios[1],ratio_edge=ratios[2],
                             initial_service_load=root.service_load,service_load=r.service_load,
                             governing=r.governing,max_residual=r.max_residual))
    current.assign(case=n).reset_index().to_csv(path(f"{n}_matched_half_step_observed"),index=False)
    return pd.DataFrame(rows)


def main():
    p=pd.concat([pd.read_csv(path(f"{n}_selection_4x")) for n,c in CASES.items() if c.split=="single"])
    w=p[p.allowance.eq(ETA)&p.policy.isin(MODELS)].pivot(index="case",columns="policy",values="gain")
    diff=(w.learn_return-w.learn_immediate).abs().sort_values(ascending=False)
    leading=diff.index.to_series().groupby(lambda n:n[:-1],sort=False).first().head(2).tolist()
    records=[]
    for n in leading:
        g=p[p.case.eq(n)&p.allowance.eq(ETA)].set_index("policy")
        records.append((n,*(g.loc[m,"state"] for m in MODELS)))
    with ProcessPoolExecutor(max_workers=2) as pool:
        results=pd.concat(pool.map(recompute,records),ignore_index=True)
    results.to_csv(path("matched_half_step"),index=False)
    tab=results.pivot(index=["case","step"],columns="policy",values=["gain2","gain3"])
    print((100.*(tab.xs("learn_return",axis=1,level=1)-tab.xs("learn_immediate",axis=1,level=1))).round(6),
          flush=True)


if __name__=="__main__":
    main()