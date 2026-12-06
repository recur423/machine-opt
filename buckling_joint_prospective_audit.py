"""Check query budgets and locate the mechanical limits at frozen Y endpoints."""
from collections import Counter

import numpy as np
import pandas as pd

from buckling_interface_policy import ALLOWANCE, CAP, GEOMETRY
from buckling_joint_estimator_policy import ROOT
from buckling_joint_prospective import CASES, path
from buckling_single_rail import children, decode


def main():
    plans=pd.read_csv(path("paths"))
    observed={d:pd.read_csv(path(f"observed_{d}x")) for d in (1,2,4)}
    selected={d:pd.read_csv(path(f"selected_{d}x")) for d in (2,4)}
    keys=["case","allowance","policy"]
    expected={n:{ROOT} for n in CASES}
    for key,rows in plans.groupby(keys,sort=False):
        n,_,_=key
        rows=rows.sort_values("step")
        ref,first,last=rows.state
        assert ref==ROOT and decode(first) in set(children(decode(ROOT)))
        assert decode(last) in set(children(decode(first)))
        assert rows.prior_nonlinear_rows.tolist()==[0,1,2]
        expected[n].update((first,last))
    for n,r in observed[1].groupby("case"):
        assert set(r.state)==expected[n]
    for n,r in observed[2].groupby("case"):
        assert set(r.state)==expected[n]
    for n,r in observed[4].groupby("case"):
        ref=selected[2].loc[selected[2].case.eq(n),"state"]
        assert set(r.state)==set(ref)|{ROOT}

    q=selected[4].merge(selected[2][[*GEOMETRY,"state","gain"]],on=GEOMETRY,
                       suffixes=("","_2x"),validate="one_to_one")
    assert q.state.eq(q.state_2x).all()
    rows=[]
    for key,n in q.groupby("case"):
        curve=observed[4][observed[4].case.eq(key)].set_index("state")
        ref=curve.loc[ROOT]
        for result in n.itertuples(index=False):
            v=curve.loc[result.state]
            col=f"capacity_1_{ALLOWANCE.index(result.allowance)}"
            ratios=[v[c]/ref[c] for c in (col,col+"_face",col+"_linear_edge")]
            eligible=v.initial_c<=ref.initial_c*(CAP+1.e-9)
            assert eligible==result.eligible
            np.testing.assert_allclose(result.gain,max(0.,min(ratios[:2])-1.) if eligible else 0.,atol=1.e-12)
            np.testing.assert_allclose(result.gain3,max(0.,min(ratios)-1.) if eligible else 0.,atol=1.e-12)
            limits=["bulk" if v[c]>=v.service_load*(1.-1.e-9) else name for c,name in
                    ((col,"projected"),(col+"_face","face"),(col+"_linear_edge","edge"))]
            rows.append(dict(case=key,geometry=result.geometry,split=result.split,phase=result.phase,
                             allowance=result.allowance,policy=result.policy,state=result.state,
                             gain=result.gain,gain3=result.gain3,gain_2x=result.gain_2x,
                             eligible=eligible,compliance_ratio=v.initial_c/ref.initial_c,
                             bulk_governing=v.governing,bulk_ratio=v.service_load/ref.service_load,
                             projected_ratio=ratios[0],face_ratio=ratios[1],edge_ratio=ratios[2],
                             limiting_2=limits[np.argmin(ratios[:2])],
                             limiting_3=limits[np.argmin(ratios)]))
    out=pd.DataFrame(rows)
    out.to_csv(path("endpoint_diagnostics"),index=False)

    result=[]
    for key,group in out.groupby(["split","allowance","phase"]):
        w=group.pivot(index="geometry",columns="policy",values=["gain","gain3"])
        for m,b in (("learn_full","bond_two"),("learn_full","immediate_first_learn_last"),
                    ("legacy_full","bond_two")):
            t=100.*(w["gain"][m]-w["gain"][b])
            result.append(dict(split=key[0],allowance=key[1],phase=key[2],policy=m,baseline=b,
                               mean_pp=t.mean(),wins=sum(t>1.e-7),losses=sum(t<-1.e-7),
                               gain3_pp=100.*(w["gain3"][m]-w["gain3"][b]).mean()))
    pd.DataFrame(result).to_csv(path("phase_diagnostics"),index=False)

    compare=[]
    for key,g in out[out.policy.isin(("bond_two","learn_full","immediate_first_learn_last"))].groupby(
            ["split","case","phase","allowance"]):
        w=g.set_index("policy")
        a=w.loc["learn_full"]
        b=w.loc["bond_two"]
        c=w.loc["immediate_first_learn_last"]
        compare.append(dict(split=key[0],case=key[1],phase=key[2],allowance=key[3],
                            final_learned=a.state,final_mechanics=b.state,
                            final_matched_immediate=c.state,
                            gain_pp=100.*(a.gain-b.gain),gain3_pp=100.*(a.gain3-b.gain3),
                            immediate_difference_pp=100.*(a.gain-c.gain),
                            delta_linear_edge_pp=100.*(a.edge_ratio-b.edge_ratio),
                            delta_face_pp=100.*(a.face_ratio-b.face_ratio),
                            delta_projected_pp=100.*(a.projected_ratio-b.projected_ratio)))
    pd.DataFrame(compare).to_csv(path("case_diagnostics"),index=False)
    supplement=[]
    rng=np.random.default_rng(491)
    for (split,eta),g in out.groupby(["split","allowance"]):
        for col in ("gain","gain3"):
            w=g.pivot_table(index="geometry",columns="policy",values=col)
            t=100.*(w.learn_return-w.learn_immediate)
            lo,hi=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
            omit=(t.sum()-t)/(len(t)-1)
            supplement.append(dict(split=split,allowance=eta,score=col,mean_pp=t.mean(),
                                   low=lo,high=hi,wins=sum(t>1.e-7),losses=sum(t<-1.e-7),
                                   min_leave_one_geometry_out_pp=omit.min(),
                                   max_leave_one_geometry_out_pp=omit.max()))
    extra=pd.DataFrame(supplement)
    extra.to_csv(path("matched_mechanical_last"),index=False)
    print(extra.round(5).to_string(index=False),flush=True)
    print("verified policies",len(out),"paths",len(plans),"layout counts",
          {d:len(v) for d,v in observed.items()},"eligible",Counter(out.eligible),flush=True)
    print(out[out.allowance.eq(1.25)].groupby(["split","policy"]).limiting_2.value_counts())
    

if __name__=="__main__":
    main()